"""Native module boundaries and the one-window action prior."""

from contextlib import nullcontext
from importlib.resources import files

import torch
from torch import nn
import yaml

from .encoders.world_transformer import WorldTransformer
from .predictors.latent_action_predictor import LatentActionPredictor
from .decoders.flow_matching_action_decoder import FlowMatchingActionDecoder
from .helpers.packing import Rows, packed_flash_attention

MODULES = {
    "observation_encoder": WorldTransformer,
    "latent_action_predictor": LatentActionPredictor,
    "action_decoder": FlowMatchingActionDecoder,
}


class ORIGIN_0(nn.Module):
    """The three modules used to produce actions at inference."""

    def __init__(self, variant="robotwin_clean"):
        super().__init__()
        configs = {
            "robotwin_clean": "robotwin_clean",
            "cotrain_pretrain_robotwin": "cotrain_pretrain_robotwin",
            "cotrain_pretrain_robodojo": "cotrain_pretrain_robotwin",
            "robodojo": "robodojo",
            "libero_plus": "robotwin_clean",
        }
        self.libero_plus = variant == "libero_plus"
        if variant not in configs:
            raise ValueError(f"Unknown inference variant: {variant!r}")
        path = files("origin_0") / "configs" / f"{configs[variant]}.yaml"
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        if config.keys() != MODULES.keys():
            raise ValueError("Unexpected policy architecture")
        for name, build in MODULES.items():
            self.add_module(name, build(**config[name]).to(dtype=torch.bfloat16))

    def forward(self, *, decoder_pose, decoder_valid, target_ids, dim_valid,
                action_times, prediction_dt, **observation):
        backend = packed_flash_attention() if self.libero_plus and decoder_pose.is_cuda else nullcontext()
        with backend:
            return self._forward(decoder_pose, decoder_valid, target_ids, dim_valid,
                                 action_times, prediction_dt, observation)

    def _forward(self, decoder_pose, decoder_valid, target_ids, dim_valid,
                 action_times, prediction_dt, observation):
        state = self.observation_encoder(**observation)[:, -1]
        valid = dim_valid.any(-1)
        rows = Rows(valid.any(-1))
        prior = rows.apply(self.latent_action_predictor, state, prediction_dt=prediction_dt)["loc"]
        query_valid = valid[:, None, :].expand(-1, action_times.shape[1], -1)
        decoded = self.action_decoder(
            prior, action_step_timestamps=action_times, query_valid=query_valid,
            decoder_pose=decoder_pose, decoder_pose_valid=decoder_valid,
            target_ids=target_ids, state_tokens=state,
            dim_valid=None if self.libero_plus else dim_valid[:, None],
            sample_noise=self.libero_plus,
        )
        return decoded["loc"][:, None]  # B, window, control step, target, dimension
