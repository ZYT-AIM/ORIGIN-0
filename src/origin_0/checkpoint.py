"""Strict readers for published native weights. Validate the complete file before deserialization."""

import hashlib
from pathlib import Path

import torch

from .asset_layout import (DEFAULT, COTRAIN, COTRAIN_ROBODOJO, LIBERO_PLUS,
                           PRETRAIN_VARIANTS, ROBODOJO, WEIGHTS)
from .models.policy import MODULES, ORIGIN_0

DIGESTS = {
    DEFAULT: "2f72d9bc20f433b5de278d8363abe3af2091c91681f34077f99cadd45ff0571e",
    COTRAIN: "63840eb5820be614c8c2fc3939686f5d9a2666b41e1e2d35bc889b4c98f1be41",
    COTRAIN_ROBODOJO: "63840eb5820be614c8c2fc3939686f5d9a2666b41e1e2d35bc889b4c98f1be41",
    ROBODOJO: "d7a051c3fb04624214d87ca8a173c6cc6587ea656e41a7e0a09d48ca7cb5f8db",
    LIBERO_PLUS: "a0728cf37e755e761cde4d81254a5859cd7f959061e91651a115153fd393f549",
}
CONTRACT = {
    "time_unit": "seconds", "temporal_phase_hz": 60,
    "action_layout": "B,C,K,G,D", "action_time": "target_state",
    "target_base": ["eef", "base"],
    "joint_family": ["panda", "agibot_g1", "piper", "r5a", "arx5"],
    "target_side": ["left", "right"], "num_target_embeddings": 9,
}
COTRAIN_CONTRACT = {**CONTRACT, "num_target_embeddings": 11}
CONTRACTS = {
    DEFAULT: CONTRACT, COTRAIN: COTRAIN_CONTRACT,
    COTRAIN_ROBODOJO: COTRAIN_CONTRACT, ROBODOJO: CONTRACT, LIBERO_PLUS: CONTRACT,
}
ROBODOJO_STEP = 50000
LIBERO_PLUS_STEP = 40000


def validate_state(module, state, name):
    expected = module.state_dict()
    if not isinstance(state, dict) or state.keys() != expected.keys():
        raise ValueError(f"{name}: checkpoint parameter names do not match")
    for key, ref in expected.items():
        value = state[key]
        if (not isinstance(value, torch.Tensor) or value.shape != ref.shape
                or value.dtype != ref.dtype or value.layout != torch.strided):
            raise ValueError(f"{name}.{key}: invalid tensor shape, dtype or layout")


def checked_file(path, expected):
    path = Path(path)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError("Asset SHA-256 mismatch")
        stream.seek(0)
        return torch.load(stream, map_location="cpu", weights_only=True)


def load_policy(assets, device, variant=DEFAULT):
    """Validate the native release and load only the three action-path modules."""
    if variant not in (DEFAULT, *PRETRAIN_VARIANTS):
        raise ValueError(f"Unknown inference variant: {variant!r}")
    weights = checked_file(Path(assets) / WEIGHTS[variant], DIGESTS[variant])
    required = MODULES.keys() | {"latent_state_predictor", "inverse_latent_action_encoder",
                                "torch_dtype", "model_contract", "action_decoder_type"}
    if not isinstance(weights, dict) or weights.keys() != required:
        raise ValueError("Invalid checkpoint structure")
    if weights["torch_dtype"] != "torch.bfloat16" or weights["action_decoder_type"] != "flow_matching":
        raise ValueError("Incompatible checkpoint dtype or action decoder")
    if weights["model_contract"] != CONTRACTS[variant]:
        raise ValueError("Incompatible checkpoint model contract")
    with torch.random.fork_rng(devices=[]):
        model = ORIGIN_0(variant)
    for name in MODULES:
        layer = getattr(model, name)
        validate_state(layer, weights[name], name)
        layer.load_state_dict(weights[name], strict=True, assign=True)
    return model.eval().requires_grad_(False).to(device)


def load_robodojo(assets, device):
    """Validate the packaged RoboDojo weight and load the three action-path modules."""
    weights = checked_file(Path(assets) / WEIGHTS[ROBODOJO], DIGESTS[ROBODOJO])
    required = MODULES.keys() | {"latent_state_predictor", "inverse_latent_action_encoder",
                                "torch_dtype", "model_contract", "action_decoder_type", "step"}
    if not isinstance(weights, dict) or weights.keys() != required:
        raise ValueError("Invalid RoboDojo checkpoint structure")
    if (weights["torch_dtype"] != "torch.bfloat16" or weights["action_decoder_type"] != "flow_matching"
            or weights["step"] != ROBODOJO_STEP):
        raise ValueError("Incompatible RoboDojo checkpoint metadata")
    if weights["model_contract"] != CONTRACT:
        raise ValueError("Incompatible RoboDojo checkpoint model contract")
    with torch.random.fork_rng(devices=[]):
        model = ORIGIN_0(ROBODOJO)
    for name in MODULES:
        layer = getattr(model, name)
        validate_state(layer, weights[name], name)
        layer.load_state_dict(weights[name], strict=True, assign=True)
    return model.eval().requires_grad_(False).to(device)


def load_libero_plus(root, device):
    weights = checked_file(Path(root) / WEIGHTS[LIBERO_PLUS], DIGESTS[LIBERO_PLUS])
    required = MODULES.keys() | {"latent_state_predictor", "inverse_latent_action_encoder",
                                "torch_dtype", "model_contract", "action_decoder_type", "step"}
    if not isinstance(weights, dict) or weights.keys() != required:
        raise ValueError("Invalid LIBERO-Plus checkpoint structure")
    if (weights["torch_dtype"] != "torch.bfloat16" or weights["action_decoder_type"] != "flow_matching"
            or type(weights["step"]) is not int or weights["step"] != LIBERO_PLUS_STEP):
        raise ValueError("Incompatible LIBERO-Plus checkpoint metadata")
    if weights["model_contract"] != CONTRACTS[LIBERO_PLUS]:
        raise ValueError("Incompatible LIBERO-Plus checkpoint model contract")
    with torch.random.fork_rng(devices=[]):
        model = ORIGIN_0(LIBERO_PLUS)
    for name in MODULES:
        layer = getattr(model, name)
        validate_state(layer, weights[name], name)
        layer.load_state_dict(weights[name], strict=True, assign=True)
    return model.eval().requires_grad_(False).to(device)
