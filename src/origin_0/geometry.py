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
