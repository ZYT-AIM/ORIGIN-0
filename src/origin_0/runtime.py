"""One clock and one bounded observation history per simulator environment."""

from collections import deque
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .conditioning import text_key
from .geometry import SIDES, TCP, array, camera_to_base, commands, encode_pose, pose_matrix, resolve_mount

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
