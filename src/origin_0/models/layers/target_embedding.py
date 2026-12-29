"""One target lookup contract shared by encoder and decoder."""
import torch
from torch import nn


class FactorizedTargetEmbedding(nn.Embedding):
    """Embed [base/family, side] pairs; side -1 contributes zero.

    EEF/base use rows 0/1. Optional left/right rows 2/3 are shared with
    joint families in rows 4..8. Each instance owns its weights, retaining the
    ``weight`` state-dict key used by existing encoder/decoder checkpoints.
    """

    @staticmethod
    def default_ids(num_targets: int, device) -> torch.Tensor:
        """Default pose slots are single EEF, left EEF, right EEF, base."""
        return torch.tensor([[0, -1], [0, 2], [0, 3], [1, -1]], device=device)[:num_targets]

    def forward(self, target_ids: torch.Tensor) -> torch.Tensor:
        base, side = target_ids.unbind(-1)
        primary = super().forward(base)
        additive = super().forward(side.clamp_min(0))
        return primary + torch.where((side >= 0).unsqueeze(-1), additive, 0)
