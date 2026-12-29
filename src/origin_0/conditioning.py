"""Frozen Clean z-score endpoints and language conditioning."""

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
