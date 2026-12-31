"""Frozen action endpoints and language conditioning."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .geometry import array

STATS = {
    "eef/left": "33aeaf8025f7f18cd085b3a2ff5fcf1e5e6cc6288719ec1cf1313084d82e7c4d",
    "eef/right": "2b90d52279a907367baf0bb7bb4c816dcc6132f51ed2ca35c3aa2440cedac343",
    "joint/arx5/left": "ef302984758d70a1a8a9f9f649f3406ac57ae367d7afc729905285c94ab36529",
    "joint/arx5/right": "6ec0efdd468a7d9f229f24530eb8724d7b7e0e226f35d68115fa14bdc11b3201",
}


def read_stats(root):
    stats = {}
    for key, digest in STATS.items():
        data = (Path(root) / (key + ".json")).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Wrong Clean statistics: {key}")
        fields = json.loads(data)
        if fields["dataset_name"] != "RoboTwin-Clean" or fields["target_key"] != key:
            raise ValueError(f"Wrong target: {key}")
        shape = (10,) if key.startswith("eef/") else (6,)
        mean = array(fields["mean"], shape, "mean", np.float32)
        std = array(fields["std"], shape, "std", np.float32)
        scale = np.where(std == 0, 1., std)
        if (std < 0).any() or (mean - scale >= mean + scale).any():
            raise ValueError(f"Invalid scale: {key}")
        stats[key] = (mean - scale, mean + scale)
    return stats


ROBODOJO_STATS = {
    "eef/left": "19a2a1274d5230982d104640b08719fb8eb8ba6ce9906813b0014ef597a9cba5",
    "eef/right": "9005b122365e57ed0afa2f9c394af93df2ac178ffdc5e6dd701b22ed7f220cd3",
    "joint/arx5/left": "bc8154e986e88cb3f0d9b3f17351f335c81a9a14c3b00e0f907e0bd504eaf236",
    "joint/arx5/right": "84083abdbb78e185600b18f9e11b470d7c1e42c7b1f3f0e8bdb48ae6ff6376f6",
}
ROBODOJO_TARGET_KEYS = tuple(ROBODOJO_STATS)
ROBODOJO_TARGET_WIDTHS = (10, 10, 6, 6)
ROBODOJO_SLOTS = 5
ROBODOJO_SLOT_WIDTH = 10


def robodojo_dim_mask():
    mask = np.zeros((ROBODOJO_SLOTS, ROBODOJO_SLOT_WIDTH), dtype=bool)
    for row, width in enumerate(ROBODOJO_TARGET_WIDTHS):
        mask[row, :width] = True
    return mask


PRETRAIN_STATS = {
    "eef/left": "711472a741b46bf6fe9ca3c3efdfb6c1756001d858bec7397e3b92e11bd6fd04",
    "eef/right": "9c34a77fffc92ed00b7f902c50be6fabe8e44a40dc0df73d25695dc2c17898cf",
}


def read_pretrain_eef(root):
    """Return quantile endpoints for the published co-trained EEF statistics."""
    stats = {}
    for key, digest in PRETRAIN_STATS.items():
        data = (Path(root) / (key + ".json")).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Wrong pretrained statistics: {key}")
        fields = json.loads(data)
        if fields.get("target_key") != key or fields.get("normalization") != "quantile":
            raise ValueError(f"Wrong pretrained statistics target: {key}")
        q01 = array(fields["q01"], (10,), f"{key}/q01", np.float32)
        q99 = array(fields["q99"], (10,), f"{key}/q99", np.float32)
        stats[key] = (q01, q99)
    return stats


def pretrain_robotwin_endpoints(root):
    stats = read_pretrain_eef(root)
    return np.stack([stats["eef/left"], stats["eef/right"]], axis=1)


def read_pretrain_robodojo_stats(root):
    """Pack pretrained EEF quantiles into the RoboDojo ``[5, 10]`` slot layout."""
    stats = read_pretrain_eef(root)
    low = np.zeros((ROBODOJO_SLOTS, ROBODOJO_SLOT_WIDTH), dtype=np.float32)
    high = np.zeros_like(low)
    for row, key in enumerate(("eef/left", "eef/right")):
        low[row], high[row] = stats[key]
    return low, high


def read_quantile_stats(root):
    """Return ``(low, high)`` arrays of shape ``[5, 10]`` from packaged RoboDojo stats."""
    root = Path(root)
    low = np.zeros((ROBODOJO_SLOTS, ROBODOJO_SLOT_WIDTH), dtype=np.float32)
    high = np.zeros_like(low)
    for row, (key, width) in enumerate(zip(ROBODOJO_TARGET_KEYS, ROBODOJO_TARGET_WIDTHS)):
        data = (root / (key + ".json")).read_bytes()
        if hashlib.sha256(data).hexdigest() != ROBODOJO_STATS[key]:
            raise ValueError(f"Wrong RoboDojo statistics: {key}")
        fields = json.loads(data)
        if fields.get("target_key") != key:
            raise ValueError(f"Wrong RoboDojo statistics target: {key}")
        q01 = array(fields["q01"], (width,), f"{key}/q01", np.float32)
        q99 = array(fields["q99"], (width,), f"{key}/q99", np.float32)
        low[row, :width] = q01
        high[row, :width] = q99
    return low, high


LIBERO_PLUS_STATS_SHA256 = "d7d8d4a8c3f8982d2596bdccf192c4abfcc6778023f8440c9b3f2b19419911b7"


def read_libero_plus_stats(statsdir):
    data = (Path(statsdir) / "eef.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != LIBERO_PLUS_STATS_SHA256:
        raise ValueError("LIBERO-Plus statistics SHA-256 mismatch")

    def unique_fields(pairs):
        fields = dict(pairs)
        if len(fields) != len(pairs):
            raise ValueError("Invalid LIBERO-Plus statistics schema")
        return fields

    fields = json.loads(data, object_pairs_hook=unique_fields)
    if (not isinstance(fields, dict) or fields.keys() != {"target_key", "q01", "q99"}
            or fields["target_key"] != "eef"):
        raise ValueError("Invalid LIBERO-Plus statistics schema")
    endpoints = []
    for key in ("q01", "q99"):
        values = fields[key]
        if not isinstance(values, list) or any(type(value) not in (int, float) for value in values):
            raise ValueError(f"Invalid LIBERO-Plus statistics {key}")
        with np.errstate(over="ignore"):
            endpoints.append(array(values, (10,), key, np.float32))
    low, high = endpoints
    if (low >= high).any():
        raise ValueError("Invalid LIBERO-Plus statistics bounds")
    return low, high


def compose_prompt(instruction):
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("Missing instruction")
    text = instruction.strip()
    return "Task: " + text + ("" if text.endswith(".") else ".")


def text_key(instruction):
    prompt = compose_prompt(instruction)
    return hashlib.sha256(prompt.encode()).hexdigest() + ".t5_len128.wan22ti2v5b.pt"


def policy_text(context, mask):
    """Apply the original zero-padding and all-valid policy mask."""
    if (not torch.is_tensor(context) or not context.is_floating_point()
            or context.shape != (128, 4096) or not context.isfinite().all()
            or not torch.is_tensor(mask) or mask.shape != (128,)
            or not ((mask == 0) | (mask == 1)).all() or not mask.any()):
        raise ValueError("Invalid text context or mask")
    context = context.to(torch.bfloat16).clone()
    context[~mask.bool()] = 0
    return context, torch.ones_like(mask, dtype=torch.bool)
