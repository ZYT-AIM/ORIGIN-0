"""Shared per-dimension MLP for pose and optional target-state scalars.

Used by both the encoder proprio path and the action-decoder query path so the
two sides see the same feature geometry. Weights are NOT tied: one produces
proprio tokens, the other is added onto action queries.
"""
import torch
import torch.nn as nn

from ..layers.rms_norm import RMSNorm


class Pose9Encoder(nn.Module):
    """Map ``[..., pose_dim]`` to ``[..., hidden_dim]`` with one MLP per scalar.

    Translation is in metres while rot6d lives in ``[-1, 1]``; a dedicated
    ``Linear(1, hidden)`` first layer lets each dim absorb its own scale.
    The bank is shared across targets — callers that need to tell targets
    apart add their own embedding afterwards. Invalid scalar dimensions are
    masked after their MLP and before the per-dimension features are summed.
    """

    def __init__(
        self,
        pose_dim: int,
        hidden_dim: int,
        eps: float = 1e-6,
    ):
        super().__init__()
        pose_dim = int(pose_dim)
        hidden_dim = int(hidden_dim)
        if pose_dim <= 0:
            raise ValueError(f'pose_dim must be > 0, got {pose_dim}')
        self.pose_dim = pose_dim
        self.hidden_dim = hidden_dim
        self.dim_mlp = nn.ModuleList([
            nn.Sequential(
                nn.Linear(1, hidden_dim),
                RMSNorm(hidden_dim, eps=eps),
                nn.ReLU(inplace=True),
                nn.Linear(hidden_dim, hidden_dim),
                RMSNorm(hidden_dim, eps=eps),
            )
            for _ in range(pose_dim)
        ])

    def forward(
        self,
        pose: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        if pose.shape[-1] != self.pose_dim:
            raise ValueError(
                f'pose last dim must be {self.pose_dim}, got {tuple(pose.shape)}'
            )
        if valid.shape != pose.shape:
            raise ValueError(
                f'valid must have the same shape as pose, got '
                f'{tuple(valid.shape)} vs {tuple(pose.shape)}'
            )
        leading = pose.shape[:-1]
        flat = pose.reshape(-1, self.pose_dim).to(self.dim_mlp[0][0].weight.dtype)
        flat_valid = valid.reshape(-1, self.pose_dim).to(
            device=flat.device, dtype=flat.dtype,
        )
        feat = self.dim_mlp[0](flat[:, 0:1]) * flat_valid[:, 0:1]
        for d in range(1, self.pose_dim):
            feat = feat + (
                self.dim_mlp[d](flat[:, d:d + 1]) * flat_valid[:, d:d + 1]
            )
        return feat.view(*leading, self.hidden_dim)
