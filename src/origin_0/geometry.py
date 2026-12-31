"""World link6 <-> base TCP and pinhole camera transforms for Aloha-AgileX."""

import hashlib
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

SIDES = ("left", "right")
TCP_OFFSET = 0.15557
TCP = np.eye(4)
TCP[0, 3] = TCP_OFFSET
LINK = np.linalg.inv(TCP)
# The fallback is valid only for this checked dual-arm mount and URDF.
CONFIG_SHA = "a4f043d2d4b44cca5ec47fb498a3194da3f87ff9530dcbfdcee1539a44423d57"
URDF_SHA = "097c59fb19a7b482249c6097df8319586ea7cfd268c015516f103b289a7e761a"


def array(value, shape, name, dtype=np.float64):
    a = np.asarray(value)
    if a.shape != shape or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError(f"Invalid {name}, expected finite numeric {shape}")
    result = a.astype(dtype)
    if not np.isfinite(result).all():
        raise ValueError(f"Out of range: {name}")
    return result


def transform(value, name):
    t = array(value, (4, 4), name)
    r = t[:3, :3]
    if (not np.allclose(t[3], [0, 0, 0, 1], atol=1e-7)
            or not np.allclose(r.T @ r, np.eye(3), atol=1e-4)
            or not np.isclose(np.linalg.det(r), 1, atol=1e-4)):
        raise ValueError(f"Invalid rigid transform: {name}")
    return t


def pose_matrix(pose):
    p = array(pose, (7,), "xyz + wxyz")
    if abs(np.linalg.norm(p[3:]) - 1) > 1e-3:
        raise ValueError("Invalid wxyz quaternion")
    m = np.eye(4)
    m[:3, :3] = Rotation.from_quat(p[[4, 5, 6, 3]]).as_matrix()
    m[:3, 3] = p[:3]
    return m


def matrix_pose(m):
    xyzw = Rotation.from_matrix(m[:3, :3]).as_quat()
    q = xyzw[[3, 0, 1, 2]]
    return np.concatenate([m[:3, 3], -q if q[0] < 0 else q]).astype(np.float32)


def verified_mount(directory):
    directory = Path(directory)
    raw = (directory / "config.yml").read_bytes()
    if hashlib.sha256(raw).hexdigest() != CONFIG_SHA:
        raise ValueError("Unverified Aloha-AgileX calibration")
    cfg = yaml.safe_load(raw)
    urdf = (directory / cfg["urdf_path"]).read_bytes()
    if (hashlib.sha256(urdf).hexdigest() != URDF_SHA or not cfg["dual_arm"]
            or cfg["gripper_bias"] != 0.12 or cfg["move_group"] != ["fl_link6", "fr_link6"]
            or len(cfg["robot_pose"]) != 1):
        raise ValueError("Aloha-AgileX URDF or EE reference mismatch")
    return pose_matrix(cfg["robot_pose"][0])


def resolve_mount(state, mount):
    if "world_from_base" not in state:
        if mount is None:
            raise ValueError("Missing world_from_base and verified embodiment")
        return mount
    value = transform(state["world_from_base"], "world_from_base")
    if mount is not None and not np.allclose(value, mount, atol=1e-5, rtol=0):
        raise ValueError("Observation conflicts with verified installation")
    return value


def camera_to_base(extrinsics, base_from_world):
    cv = np.asarray(extrinsics)
    if cv.shape == (3, 4):
        cv = np.vstack([cv, [0, 0, 0, 1]])
    return (base_from_world @ np.linalg.inv(transform(cv, "extrinsics_matrix"))).astype(np.float32)


def encode_pose(tcp, grip):
    return np.r_[tcp[:3, 3], tcp[:3, :2].T.reshape(6), grip].astype(np.float32)


def decode_pose(row):
    # Gram-Schmidt on the first two rotation columns, in the original precision.
    a, b = row[None, 3:6], row[None, 6:9]
    a = a / np.linalg.norm(a, axis=-1, keepdims=True).clip(min=1e-8)
    b = b - (a * b).sum(axis=-1, keepdims=True) * a
    b = b / np.linalg.norm(b, axis=-1, keepdims=True).clip(min=1e-8)
    m = np.eye(4)
    m[:3, :3] = np.stack([a, b, np.cross(a, b)], axis=-1)[0].astype(np.float32)
    m[:3, 3] = row[:3]
    return transform(m, "predicted pose")


def denormalize(prediction, endpoints):
    if prediction.shape != (1, 1, 15, 5, 10) or not prediction.isfinite().all():
        raise ValueError("Invalid action prediction")
    z = prediction[0, 0, :, :2].float().cpu().numpy()
    lower, upper = endpoints
    return (z + 1.) * 0.5 * (upper - lower) + lower


def commands(prediction, endpoints, anchor_pose, world_from_base):
    values = denormalize(prediction, endpoints)
    anchors = [decode_pose(row) for row in anchor_pose[:2]]
    actions = []
    for pair in values:
        step = {}
        for side, anchor, row in zip(SIDES, anchors, pair):
            # All deltas in this chunk share the measured anchor.
            target = world_from_base @ ((anchor @ decode_pose(row)) @ LINK)
            step[f"{side}_ee_pose"] = matrix_pose(target)
            step[f"{side}_ee_joint_state"] = np.clip(row[9:10], 0., 1.).astype(np.float32)
        actions.append(step)
    return actions


X5_CONFIG_SHA = "f42692f59ee2d8952991ca85301cd60cf28145ab2444582dc0b15ec6e2b8d354"
X5_URDF_SHA = "7aaa308a1a5b6a213d914db86ba09ddd6252f25cb498ac9a148bfa6c7166a423"
X5_TCP_OFFSET = np.array([0.15757000232458113, -0.000002, -0.00014011256450891494])
X5_ENV_FROM_BASE = np.array([[0, -1, 0, 0], [1, 0, 0, -0.45], [0, 0, 1, 0.765], [0, 0, 0, 1]], dtype=np.float64)
X5_BASE_FROM_ENV = np.linalg.inv(X5_ENV_FROM_BASE)
X5_BASE_FROM_HEAD = np.array(
    [[0, -np.sqrt(0.75), 0.5, 0.04],
     [-1, 0, 0, 0],
     [0, -0.5, -np.sqrt(0.75), 0.543],
     [0, 0, 0, 1]], dtype=np.float64)
X5_LINK6_FROM_CAMERA = np.array(
    [[-0.000007346410, -0.500029574, 0.866008328, 0.0848420522],
     [-1.0, 0.000003673422, -0.000006362052, -0.000000204539],
     [0.0, -0.866008328, -0.500029574, 0.05093968094],
     [0.0, 0.0, 0.0, 1.0]], dtype=np.float64)
X5_IMAGE_SIZE = (480, 640)
X5_INTRINSICS = np.array(
    [[[f, 0, 320], [0, f, 240], [0, 0, 1]]
     for f in (640 * 10 / 22.212, 640 * 13 / 20.955, 640 * 13 / 20.955)], dtype=np.float64)


class X5Calibration:
    """Pinned RoboDojo camera and TCP calibration loaded from embodiment files."""

    def __init__(self, tcp_offset, env_from_base, base_from_head, link6_from_camera,
                 image_size, intrinsics):
        self.tcp_offset = np.asarray(tcp_offset, dtype=np.float64)
        self.env_from_base = transform(env_from_base, "env_from_base")
        self.base_from_env = np.linalg.inv(self.env_from_base)
        self.base_from_head = transform(base_from_head, "base_from_head")
        self.link6_from_camera = transform(link6_from_camera, "link6_from_camera")
        self.image_size = tuple(int(v) for v in image_size)
        self.intrinsics = np.asarray(intrinsics, dtype=np.float64)
        if (self.tcp_offset.shape != (3,) or self.image_size != X5_IMAGE_SIZE
                or self.intrinsics.shape != (3, 3, 3)):
            raise ValueError("Invalid X5 calibration shapes")


def load_x5_embodiment(directory):
    """Read and pin the RoboDojo X5 embodiment. ``base_from_env`` is the inverse of ``env_from_base``."""
    directory = Path(directory)
    raw = (directory / "config.yml").read_bytes()
    if hashlib.sha256(raw).hexdigest() != X5_CONFIG_SHA:
        raise ValueError("Unverified X5 calibration")
    cfg = yaml.safe_load(raw)
    urdf = (directory / cfg["urdf_path"]).read_bytes()
    if hashlib.sha256(urdf).hexdigest() != X5_URDF_SHA:
        raise ValueError("X5 URDF mismatch")
    calib = X5Calibration(
        cfg["tcp_offset"], cfg["env_from_base"], cfg["base_from_head"],
        cfg["link6_from_camera"], cfg["image_size"], cfg["intrinsics"])
    if (not np.allclose(calib.tcp_offset, X5_TCP_OFFSET, atol=0, rtol=0)
            or not np.allclose(calib.env_from_base, X5_ENV_FROM_BASE, atol=0, rtol=0)
            or not np.allclose(calib.base_from_head, X5_BASE_FROM_HEAD, atol=1e-12, rtol=0)
            or not np.allclose(calib.link6_from_camera, X5_LINK6_FROM_CAMERA, atol=1e-12, rtol=0)
            or not np.allclose(calib.intrinsics, X5_INTRINSICS, atol=1e-12, rtol=0)):
        raise ValueError("X5 calibration does not match the pinned RoboDojo contract")
    return calib


def x5_scaled_intrinsics(video_size, calib):
    height, width = video_size
    return (np.diag([width / calib.image_size[1], height / calib.image_size[0], 1])
            @ calib.intrinsics).astype(np.float32)


def x5_link_poses(state, calib):
    poses = np.stack([array(state[f"{side}_ee_pose"], (7,), f"{side}_ee_pose") for side in SIDES])
    links = np.tile(np.eye(4), (2, 1, 1))
    links[:, :3, :3] = Rotation.from_quat(poses[:, [4, 5, 6, 3]]).as_matrix()
    links[:, :3, 3] = poses[:, :3]
    return calib.base_from_env @ links


def x5_camera_poses(links, calib):
    return np.stack([calib.base_from_head, *(links @ calib.link6_from_camera)]).astype(np.float32)


def x5_rotation_from_columns(values):
    x, y = np.split(values, 2, axis=-1)
    x = x / np.linalg.norm(x, axis=-1, keepdims=True).clip(min=1e-8)
    y = y - (x * y).sum(axis=-1, keepdims=True) * x
    y = y / np.linalg.norm(y, axis=-1, keepdims=True).clip(min=1e-8)
    return np.stack([x, y, np.cross(x, y)], axis=-1)


def robodojo_decode(normalized, low, high, anchor_pose, calib):
    """Decode one normalized RoboDojo chunk to EE actions ``[K, 16]``."""
    values = (normalized + 1.0) * 0.5 * (high - low) + low
    ee = []
    for e in (0, 1):
        delta = values[:, e]
        anchor = x5_rotation_from_columns(anchor_pose[e, 3:9]).astype(np.float64)
        rotation = anchor @ x5_rotation_from_columns(delta[:, 3:9])
        tcp = anchor_pose[e, :3] + delta[:, :3] @ anchor.T
        xyz = (tcp - rotation @ calib.tcp_offset) @ calib.env_from_base[:3, :3].T + calib.env_from_base[:3, 3]
        quat = Rotation.from_matrix(calib.env_from_base[:3, :3] @ rotation).as_quat()[:, [3, 0, 1, 2]]
        grip = delta[:, 9:10].clip(0, 1)
        ee.extend([xyz, quat, grip])
    return np.concatenate(ee, axis=1).astype(np.float32)
