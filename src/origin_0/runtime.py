"""One clock and one bounded observation history per simulator environment."""

from bisect import bisect_left
from collections import deque
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .conditioning import robodojo_dim_mask, text_key
from .geometry import (SIDES, TCP, array, camera_to_base, commands, encode_pose, pose_matrix,
                       resolve_mount, robodojo_decode, x5_camera_poses, x5_link_poses,
                       x5_scaled_intrinsics)

HZ = HORIZON = 15
SIZE = (240, 320)
VIEWS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
VIEW_IDS = (0, 2, 3)
ENCODER_IDS = ((0, 2), (0, 3), (8, 2), (8, 3), (0, -1))
DECODER_IDS = ((0, 2), (0, 3), (0, -1), (0, -1), (0, -1))


@dataclass
class Frame:
    step: int
    world: np.ndarray
    pose: np.ndarray
    valid: np.ndarray
    video: torch.Tensor
    intrinsics: np.ndarray
    extrinsics: np.ndarray
    views: np.ndarray


def frame_from_obs(obs, step, world):
    state = obs["state"]
    base_from_world = np.linalg.inv(world)
    pose = np.zeros((5, 10), dtype=np.float32)
    valid = np.zeros_like(pose, dtype=bool)
    for i, side in enumerate(SIDES):
        link = base_from_world @ pose_matrix(state[f"{side}_ee_pose"])
        grip = array(state[f"{side}_ee_joint_state"], (1,), "gripper")[0]
        if not -1e-4 <= grip <= 1.0001:
            raise ValueError("Gripper outside [0, 1]")
        pose[i] = encode_pose(link @ TCP, grip)
        valid[i] = True
        pose[i + 2, :6] = array(state[f"{side}_arm_joint_state"], (6,), "joints", np.float32)
        valid[i + 2, :6] = True

    video = torch.full((3, 3, *SIZE), -1., dtype=torch.bfloat16)
    ks = np.tile(np.eye(3, dtype=np.float32), (3, 1, 1))
    es = np.tile(np.eye(4, dtype=np.float32), (3, 1, 1))
    views = np.zeros(3, dtype=bool)
    for i, key in enumerate(VIEWS):
        camera = obs["vision"].get(key)
        if camera is None and i:
            continue
        if camera is None:
            raise ValueError("Missing head camera")
        rgb = np.asarray(camera["color"])
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8 or not rgb.size:
            raise ValueError(f"{key}: expected decoded RGB uint8 HWC")
        h, w = rgb.shape[:2]
        pixels = torch.from_numpy(rgb.copy()).permute(2, 0, 1).float()
        if (h, w) != SIZE:
            pixels = F.interpolate(pixels[None], SIZE, mode="bilinear",
                                   align_corners=False, antialias=True)[0]
        video[i] = pixels * (2. / 255.) - 1.
        k = array(camera["intrinsic_matrix"], (3, 3), "intrinsics", np.float32)
        if (min(k[0, 0], k[1, 1]) <= 0 or not np.allclose(k[2], [0, 0, 1])
                or np.linalg.det(k) <= 0):
            raise ValueError("Invalid pinhole intrinsics")
        k[0] *= SIZE[1] / w
        k[1] *= SIZE[0] / h
        ks[i] = k
        es[i] = camera_to_base(camera["extrinsics_matrix"], base_from_world)
        views[i] = True
    return Frame(step, world, pose, valid, video, ks, es, views)


def inputs(frames, text, device):
    """Dense time-major history with independent camera and action masks."""
    def stack(key, dtype):
        return torch.as_tensor(np.stack([getattr(f, key) for f in frames]),
                               device=device, dtype=dtype).unsqueeze(0)

    n = len(frames)
    context, mask = text
    pose = stack("pose", torch.bfloat16)
    valid = stack("valid", torch.bool)
    decoder_pose = pose[:, -1].clone()
    decoder_pose[:, 2:] = 0
    decoder_valid = valid[:, -1].clone()
    decoder_valid[:, 2:] = False
    views = stack("views", torch.bool)
    return dict(
        video=torch.stack([f.video for f in frames])[None].to(device),
        camera_intrinsics=stack("intrinsics", torch.bfloat16),
        camera_extrinsics=stack("extrinsics", torch.bfloat16),
        camera_valid=views, view_valid=views,
        view_ids=torch.tensor([VIEW_IDS], device=device),
        video_timestamps=torch.tensor([[(f.step - frames[-1].step) / HZ for f in frames]],
                                      dtype=torch.float32, device=device),
        encoder_pose=pose, encoder_pose_valid=valid,
        encoder_pose_target_ids=torch.tensor([ENCODER_IDS], device=device),
        text_context=context[None, None].expand(1, n, -1, -1).contiguous().to(device),
        text_context_mask=mask[None, None].expand(1, n, -1).contiguous().to(device),
        decoder_pose=decoder_pose, decoder_valid=decoder_valid,
        target_ids=torch.tensor([DECODER_IDS], device=device),
        dim_valid=decoder_valid.clone(),
        action_times=(torch.arange(1, HORIZON + 1, dtype=torch.float64) / HZ).float()[None].to(device),
        prediction_dt=torch.ones(1, device=device, dtype=torch.float32),
    )


class Episode:
    def __init__(self, mount):
        self.mount = mount
        self.frames = deque(maxlen=5)
        self.step = -1
        self.last_prediction = -HORIZON
        self.instruction = None

    def observe(self, obs):
        info = obs["additional_info"]
        step = self.step + 1
        observed = info.get("timestep", step)
        if (info["frequency"] != HZ or isinstance(observed, bool)
                or not isinstance(observed, (int, np.integer)) or observed != step):
            raise ValueError("Expected consecutive 15 Hz control observations from step zero")
        if step > self.last_prediction + HORIZON:
            raise ValueError("Missed a replan boundary")
        instruction = obs.get("instruction") or obs.get("instructions")
        if isinstance(instruction, (tuple, list)):
            instruction = instruction[0] if len(instruction) == 1 else None
        text_key(instruction)
        if self.instruction is not None and self.instruction != instruction:
            raise ValueError("Instruction changed without reset")
        world = resolve_mount(obs["state"], self.mount)
        if self.frames and not np.allclose(world, self.frames[-1].world, atol=1e-5, rtol=0):
            raise ValueError("Base moved during episode")
        if step % HORIZON == 0:
            self.frames.append(frame_from_obs(obs, step, world))
        self.instruction = instruction
        self.step = step

    @torch.inference_mode()
    def predict(self, model, cache, endpoints, device):
        if self.step != self.last_prediction + HORIZON:
            raise ValueError("Prediction requested outside a replan boundary")
        latest = self.frames[-1]
        batch = inputs(self.frames, cache.read(self.instruction), device)
        result = commands(model(**batch), endpoints, latest.pose, latest.world)
        self.last_prediction = self.step
        return result


ROBODOJO_HZ = ROBODOJO_CHUNK = 25
ROBODOJO_SIZE = (336, 448)
ROBODOJO_DEFAULT_SLOTS = 15


def _robodojo_select_history(observed, current, fps, seconds=8):
    seen = sorted({s for s in observed if 0 <= s <= current})
    if fps <= 0 or not seen or seen[-1] != current:
        raise ValueError("History requires a positive fps and a captured current step.")

    def nearest(steps, target):
        i = bisect_left(steps, target)
        return min(steps[max(0, i - 1):i + 1], key=lambda s: (abs(s - target), s))

    anchors = set()
    for target, lo, hi in ((round(fps / 2), 0, fps - 1), (3 * fps, fps, 4 * fps)):
        if current >= target:
            candidates = seen[bisect_left(seen, lo):bisect_left(seen, hi + 1)]
            if candidates:
                anchors.add(nearest(candidates, target))
    recent, wrists = set(), set()
    for age in range(seconds + 1):
        target = current - age * fps
        if target < 0:
            break
        step = nearest(seen, target)
        if abs(step - target) <= fps / 2:
            recent.add(step)
            if age <= 4:
                wrists.add(step)
    selected = anchors | recent
    older = [s for s in seen if s < current - seconds * fps and s not in selected]
    if len(older) > 4:
        older = [older[round(i * (len(older) - 1) / 3)] for i in range(4)]
    steps = tuple(sorted(selected | set(older)))
    return steps, tuple(s in wrists for s in steps), tuple((s - current) / fps for s in steps)


def robodojo_frame_from_obs(obs, calib):
    """Capture one RoboDojo frame with the pinned X5 calibration (no obs cameras)."""
    state = obs["state"]
    links = x5_link_poses(state, calib)
    rotation = links[:, :3, :3]
    pose = np.zeros((5, 10), dtype=np.float32)
    valid = np.zeros((5, 10), dtype=bool)
    for i, side in enumerate(SIDES):
        pose[i, :3] = links[i, :3, 3] + rotation[i] @ calib.tcp_offset
        pose[i, 3:9] = rotation[i][:, :2].T.reshape(6)
        pose[i, 9] = array(state[f"{side}_ee_joint_state"], (1,), f"{side}_ee_joint_state")[0]
        valid[i, :] = True
        pose[i + 2, :6] = array(state[f"{side}_arm_joint_state"], (6,), f"{side}_arm_joint_state", np.float32)
        valid[i + 2, :6] = True
    frames_rgb = []
    for key in VIEWS:
        rgb = np.asarray(obs["vision"][key]["color"])
        if rgb.ndim != 3 or rgb.shape[:2] != calib.image_size or rgb.shape[2] != 3 \
                or rgb.dtype != np.uint8:
            raise ValueError(f"{key}: expected decoded RGB uint8 HWC at {calib.image_size}")
        frames_rgb.append(rgb)
    pixels = torch.from_numpy(np.stack(frames_rgb).copy()).permute(0, 3, 1, 2).float()
    pixels = F.interpolate(pixels, ROBODOJO_SIZE, mode="bilinear",
                           align_corners=False, antialias=True)
    video = (pixels * (2.0 / 255.0) - 1.0).to(torch.bfloat16)
    intrinsics = x5_scaled_intrinsics(ROBODOJO_SIZE, calib)
    return Frame(step=0, world=np.eye(4), pose=pose, valid=valid, video=video,
                 intrinsics=intrinsics, extrinsics=x5_camera_poses(links, calib),
                 views=np.ones(3, dtype=bool))


class RobodojoEpisode:
    """Bounded sparse history. Control rate and chunk length stay pinned."""

    def __init__(self, calib, slots=ROBODOJO_DEFAULT_SLOTS):
        if slots < 15:
            raise ValueError("RoboDojo sparse history needs at least 15 slots")
        self.calib = calib
        self.slots = int(slots)
        self.control_hz = ROBODOJO_HZ
        self.replan_steps = ROBODOJO_CHUNK
        self.frames = []
        self.instruction = None

    def observe(self, obs):
        instruction = obs.get("instruction") or obs.get("instructions")
        if isinstance(instruction, (tuple, list)):
            instruction = instruction[0] if len(instruction) == 1 else None
        text_key(instruction)
        frame = robodojo_frame_from_obs(obs, self.calib)
        self.frames.append(frame)
        if len(self.frames) > 6:
            old = self.frames[-7]
            if old.video.shape[0] > 1:
                old.video = old.video[:1].clone()
        self.instruction = instruction

    @torch.inference_mode()
    def predict(self, model, cache, low, high, device):
        if not self.frames:
            raise ValueError("Prediction requested without observations")
        step = len(self.frames) - 1
        steps, wrist, offsets = _robodojo_select_history(
            range(0, self.control_hz * step + 1, self.control_hz),
            self.control_hz * step, self.control_hz)
        missing = self.slots - len(steps)
        if missing < 0:
            raise ValueError("Selected RoboDojo history exceeds configured slots")
        dim_mask = robodojo_dim_mask()
        video = torch.zeros(1, self.slots, 3, 3, *ROBODOJO_SIZE, dtype=torch.bfloat16)
        intrinsics = torch.zeros(1, self.slots, 3, 3, 3, dtype=torch.bfloat16)
        extrinsics = torch.zeros(1, self.slots, 3, 4, 4, dtype=torch.bfloat16)
        camera_valid = torch.zeros(1, self.slots, 3, dtype=torch.bool)
        pose = torch.zeros(1, self.slots, 5, 10, dtype=torch.bfloat16)
        pose_valid = torch.zeros(1, self.slots, 5, 10, dtype=torch.bool)
        for slot, (tick, use_wrist) in enumerate(zip(steps, wrist), start=missing):
            frame = self.frames[tick // self.control_hz]
            kept = min(3, frame.video.shape[0])
            video[0, slot, :kept] = frame.video[:kept]
            intrinsics[0, slot] = torch.as_tensor(frame.intrinsics)
            extrinsics[0, slot] = torch.as_tensor(frame.extrinsics)
            camera_valid[0, slot, 0] = True
            if use_wrist:
                camera_valid[0, slot, 1:] = True
            pose[0, slot] = torch.as_tensor(frame.pose)
            pose_valid[0, slot] = torch.as_tensor(frame.valid) & torch.as_tensor(dim_mask)
        view_valid = camera_valid[:, :, :1].expand(-1, -1, 3).contiguous()
        context, mask = cache.read(self.instruction)
        times = [-float(step)] * missing + list(offsets)
        batch = dict(
            video=video.to(device),
            camera_intrinsics=intrinsics.to(device),
            camera_extrinsics=extrinsics.to(device),
            camera_valid=camera_valid.to(device),
            view_valid=view_valid.to(device),
            view_ids=torch.tensor([VIEW_IDS], device=device),
            video_timestamps=torch.tensor([times], dtype=torch.float32, device=device),
            encoder_pose=pose.to(device),
            encoder_pose_valid=pose_valid.to(device),
            encoder_pose_target_ids=torch.tensor([ENCODER_IDS], device=device),
            text_context=context[None, None].expand(1, self.slots, -1, -1).contiguous().to(device),
            text_context_mask=mask[None, None].expand(1, self.slots, -1).contiguous().to(device),
            decoder_pose=pose[:, -1].clone().to(device),
            decoder_valid=pose_valid[:, -1].clone().to(device),
            target_ids=torch.tensor([DECODER_IDS], device=device),
            dim_valid=torch.as_tensor(dim_mask, device=device)[None],
            action_times=(torch.arange(1, self.replan_steps + 1, dtype=torch.float32)
                          / self.control_hz)[None].to(device),
            prediction_dt=torch.ones(1, device=device),
        )
        normalized = model(**batch)[0, 0].float().cpu().numpy()
        if normalized.shape != (self.replan_steps, 5, 10) or not np.isfinite(normalized).all():
            raise ValueError("Invalid RoboDojo action prediction")
        return robodojo_decode(normalized, low, high, self.frames[-1].pose, self.calib)
