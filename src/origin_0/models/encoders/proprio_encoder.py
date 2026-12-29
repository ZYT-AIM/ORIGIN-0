"""Encode each arm's pose and joints with the original factorized target IDs."""
from typing import Optional

import torch
import torch.nn as nn

from ..layers.target_embedding import FactorizedTargetEmbedding
from .pose9_encoder import Pose9Encoder


class ProprioEncoder(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        encoder_pose_dim: int = 0,
        num_encoder_pose_targets: int = 0,
        num_encoder_pose_target_embeddings: Optional[int] = None,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.encoder_pose_dim = int(encoder_pose_dim)
        self.num_encoder_pose_targets = int(num_encoder_pose_targets)
        self.num_encoder_pose_target_embeddings = int(
            num_encoder_pose_target_embeddings
            if num_encoder_pose_target_embeddings is not None
            else (num_encoder_pose_targets if num_encoder_pose_targets <= 1 else max(4, num_encoder_pose_targets))
        )
        if (self.encoder_pose_dim > 0) != (self.num_encoder_pose_targets > 0):
            raise ValueError(
                f'encoder_pose_dim and num_encoder_pose_targets must be enabled '
                f'together, got encoder_pose_dim={self.encoder_pose_dim}, '
                f'num_encoder_pose_targets={self.num_encoder_pose_targets}'
            )
        if self.encoder_pose_dim > 0:
            self.encoder_pose_encoder = Pose9Encoder(
                self.encoder_pose_dim, hidden_dim, eps=eps,
            )
            self.encoder_pose_target_emb = FactorizedTargetEmbedding(
                self.num_encoder_pose_target_embeddings, hidden_dim,
            )
            nn.init.trunc_normal_(self.encoder_pose_target_emb.weight, std=0.02)
        else:
            raise ValueError("ORIGIN_0 requires proprioceptive pose slots")

    def forward(self, encoder_pose, encoder_pose_valid, encoder_pose_target_ids):
        G = self.num_encoder_pose_targets
        if encoder_pose.ndim != 3 or encoder_pose.shape[1:] != (G, self.encoder_pose_dim):
            raise ValueError(
                f'encoder_pose must be [B*T, {G}, {self.encoder_pose_dim}], got '
                f'{tuple(encoder_pose.shape)}'
            )
        BT = encoder_pose.shape[0]
        if encoder_pose_valid is None:
            pose_dim_valid_bt = torch.ones_like(encoder_pose, dtype=torch.bool)
        else:
            pose_dim_valid_bt = encoder_pose_valid.reshape(
                BT, G, self.encoder_pose_dim,
            ).to(torch.bool)
        pose_valid_bt = pose_dim_valid_bt.any(dim=-1)
        pose_token = self.encoder_pose_encoder(encoder_pose, pose_dim_valid_bt)
        if encoder_pose_target_ids is None:
            target_ids = self.encoder_pose_target_emb.default_ids(G, encoder_pose.device).unsqueeze(0)
        else:
            target_ids = encoder_pose_target_ids.to(
                device=encoder_pose.device, dtype=torch.long,
            )
            if target_ids.ndim == 2:
                target_ids = target_ids.unsqueeze(0)
            if target_ids.shape[0] not in (1, BT):
                if BT % target_ids.shape[0] != 0:
                    raise ValueError("encoder_pose_target_ids cannot broadcast over B*T")
                target_ids = target_ids.repeat_interleave(
                    BT // target_ids.shape[0], dim=0,
                )
        pose_token = pose_token + self.encoder_pose_target_emb(
            target_ids,
        ).to(dtype=pose_token.dtype)
        # Same defense-in-depth zeroing as the motion token above.
        pose_token = torch.where(
            pose_valid_bt.view(BT, G, 1),
            pose_token,
            torch.zeros_like(pose_token),
        )
        return pose_token.contiguous(), pose_valid_bt.contiguous()
