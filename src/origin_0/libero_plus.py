from collections import deque
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.transform import Rotation

from .geometry import array, decode_pose, encode_pose, transform

HZ = 20
HORIZON = 20
SIZE = (256, 256)
VIEWS = ("cam_head", "cam_wrist")
VIEW_IDS = (0, 1)
HISTORY_OFFSETS = (-80, -60, -40, -20, 0)
TARGET_IDS = ((0, -1),) * 5
ENCODER_IDS = ((0, -1), (4, -1), *TARGET_IDS[2:])
SOURCE_EEF_T_FLU = np.array([[0., 0., 1., 0.], [0., -1., 0., 0.],
                             [1., 0., 0., 0.], [0., 0., 0., 1.]])


@dataclass
class _Observation:
    step: int
    world: np.ndarray
    pose: np.ndarray
    images: tuple
    intrinsics: np.ndarray
    extrinsics: np.ndarray


@dataclass
class _Frame:
    step: int
    world: np.ndarray
    pose: np.ndarray
    video: torch.Tensor
    intrinsics: np.ndarray
    extrinsics: np.ndarray


def _world_from_eef(pose):
    pose = array(pose, (7,), "ee_pose")
    quat = pose[3:]
    norm = np.linalg.norm(quat)
    if not np.isfinite(norm) or norm < 1e-12:
        raise ValueError("Invalid ee_pose quaternion")
    w, x, y, z = quat / norm
    out = np.eye(4)
    out[:3, :3] = [[1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)],
                   [2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)],
                   [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)]]
    out[:3, 3] = pose[:3]
    return out


def _parse(obs, step):
    state = obs["state"]
    world = transform(state["world_from_base"], "world_from_base")
    base_from_world = np.linalg.inv(world)
    base_from_eef = base_from_world @ _world_from_eef(state["ee_pose"]) @ SOURCE_EEF_T_FLU
    grip = array(state["ee_joint_state"], (1,), "ee_joint_state")[0]
    pose = np.zeros((5, 10), dtype=np.float32)
    pose[0] = encode_pose(base_from_eef, grip)
    pose[1, :7] = array(state["arm_joint_state"], (7,), "arm_joint_state", np.float32)
    images, intrinsics, extrinsics = [], [], []
    for key in VIEWS:
        camera = obs["vision"][key]
        rgb = np.asarray(camera["color"])
        if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8 or not rgb.size:
            raise ValueError(f"{key}: expected decoded RGB uint8 HWC")
        height, width = rgb.shape[:2]
        k = array(camera["intrinsic_matrix"], (3, 3), f"{key} intrinsics", np.float32)
        if min(k[0, 0], k[1, 1]) <= 0 or not np.allclose(k[2], [0, 0, 1]):
            raise ValueError(f"{key}: invalid pinhole intrinsics")
        k[0] *= SIZE[1] / width
        k[1] *= SIZE[0] / height
        camera_to_world = transform(camera["extrinsics_matrix"], f"{key} extrinsics")
        images.append(rgb.copy(order="C"))
        intrinsics.append(k)
        extrinsics.append((base_from_world @ camera_to_world).astype(np.float32))
    return _Observation(step, world, pose, tuple(images), np.stack(intrinsics), np.stack(extrinsics))


def _image(rgb):
    pixels = torch.from_numpy(rgb).permute(2, 0, 1).float()
    if rgb.shape[:2] != SIZE:
        pixels = F.interpolate(pixels[None], SIZE, mode="bilinear", align_corners=False, antialias=True)[0]
    return (pixels * (2.0 / 255.0) - 1.0).to(torch.bfloat16)


def inputs(frames, text, device):
    if not frames:
        raise ValueError("No captured frames")

    def stack(key):
        return torch.as_tensor(np.stack([getattr(f, key) for f in frames]),
                               device=device, dtype=torch.bfloat16)[None]

    n = len(frames)
    context, mask = text
    pose = stack("pose")
    pose_valid = torch.zeros_like(pose, dtype=torch.bool)
    pose_valid[:, :, 0] = True
    pose_valid[:, :, 1, :7] = True
    decoder_pose = torch.zeros_like(pose[:, -1])
    decoder_pose[:, 0] = pose[:, -1, 0]
    decoder_valid = torch.zeros_like(decoder_pose, dtype=torch.bool)
    decoder_valid[:, 0] = True
    return dict(
        video=torch.stack([f.video for f in frames])[None].to(device),
        camera_intrinsics=stack("intrinsics"),
        camera_extrinsics=stack("extrinsics"),
        camera_valid=torch.ones(1, n, len(VIEWS), dtype=torch.bool, device=device),
        view_valid=torch.ones(1, n, len(VIEWS), dtype=torch.bool, device=device),
        view_ids=torch.tensor([VIEW_IDS], device=device),
        video_timestamps=torch.tensor([[(f.step - frames[-1].step) / HZ for f in frames]],
                                      dtype=torch.float32, device=device),
        encoder_pose=pose, encoder_pose_valid=pose_valid,
        encoder_pose_target_ids=torch.tensor([ENCODER_IDS], device=device),
        text_context=context[None, None].expand(1, n, -1, -1).contiguous().to(device),
        text_context_mask=mask[None, None].expand(1, n, -1).contiguous().to(device),
        decoder_pose=decoder_pose, decoder_valid=decoder_valid,
        target_ids=torch.tensor([TARGET_IDS], device=device), dim_valid=decoder_valid.clone(),
        action_times=(torch.arange(1, HORIZON + 1, dtype=torch.float64) / HZ).float()[None].to(device),
        prediction_dt=torch.ones(1, dtype=torch.float32, device=device),
    )


def decode(prediction, low, high, latest):
    if not torch.is_tensor(prediction) or prediction.shape != (1, 1, HORIZON, 5, 10):
        raise ValueError("Invalid LIBERO-Plus action prediction shape")
    low = array(low, (10,), "lower action bounds", np.float32)
    high = array(high, (10,), "upper action bounds", np.float32)
    normalized = prediction[0, 0, :, 0].detach().float().cpu().numpy()
    values = (normalized + 1.0) * 0.5 * (high - low) + low
    if not np.isfinite(values).all():
        raise ValueError("Non-finite LIBERO-Plus actions")
    anchor = decode_pose(latest.pose[0])
    actions = []
    for row in values:
        target = latest.world @ (anchor @ decode_pose(row)) @ SOURCE_EEF_T_FLU
        q = Rotation.from_matrix(target[:3, :3]).as_quat()[[3, 0, 1, 2]]
        actions.append(dict(
            ee_pose=np.concatenate([target[:3, 3], -q if q[0] < 0 else q]),
            ee_joint_state=np.array([float(row[9] >= np.float32(0.9))]),
        ))
    return actions


class LiberoPlusEpisode:
    control_hz = HZ
    replan_steps = HORIZON

    def __init__(self):
        self.frames = deque(maxlen=len(HISTORY_OFFSETS))
        self._capture_origin = 0
        self._head_calibration = None
        self.reset()

    def reset(self):
        self.frames.clear()
        self.instruction = None
        self.step = None
        self._latest = None

    def new_task(self):
        self.reset()
        self._head_calibration = None

    def observe(self, obs):
        info = obs["additional_info"]
        step = info["step_index"]
        if (info.get("frequency", HZ) != HZ or isinstance(step, (bool, np.bool_))
                or not isinstance(step, (int, np.integer)) or step < 0
                or (self.step is not None and step < self.step)):
            raise ValueError("Expected nondecreasing step_index at 20 Hz")
        instruction = obs.get("instruction", obs.get("instructions"))
        if isinstance(instruction, (list, tuple)):
            instruction = instruction[0] if instruction else None
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("Missing instruction")
        latest = _parse(obs, int(step))
        if (step - self._capture_origin) % HORIZON == 0:
            self._capture(latest)
        self.step, self.instruction, self._latest = latest.step, instruction.strip(), latest

    def _capture(self, obs):
        if self.frames and self.frames[-1].step == obs.step:
            return
        video = torch.stack([_image(rgb) for rgb in obs.images])
        k, e = obs.intrinsics.copy(), obs.extrinsics.copy()
        if self._head_calibration is None:
            self._head_calibration = k[0].copy(), e[0].copy()
        k[0], e[0] = self._head_calibration
        self.frames.append(_Frame(obs.step, obs.world, obs.pose, video, k, e))

    def selected_frames(self):
        if self.step is None:
            return []
        by_step = {frame.step: frame for frame in self.frames}
        return [by_step[s] for offset in HISTORY_OFFSETS if (s := self.step + offset) in by_step]

    @torch.inference_mode()
    def predict(self, model, cache, low, high, device):
        if self._latest is None:
            raise ValueError("Prediction requested without observations")
        self._capture_origin = self.step
        self._capture(self._latest)
        frames = self.selected_frames()
        prediction = model(**inputs(frames, cache.read(self.instruction), device))
        return decode(prediction, low, high, self._latest)
