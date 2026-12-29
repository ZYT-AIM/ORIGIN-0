"""Encode a 4D base- or image-frame goal into one context token."""
import math
from typing import Optional

import torch
import torch.nn as nn

from ..layers import RMSNorm


def _signed_log(x: torch.Tensor, x0: float) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(x.abs() / x0)


def _rope_inv_freq(num_freqs: int, theta: float) -> torch.Tensor:
    return 1.0 / (
        float(theta)
        ** (torch.arange(num_freqs, dtype=torch.float32) / float(num_freqs))
    )


class GoalPointEncoder(nn.Module):
    """Dual-branch encoder for ``(t,x,y,z)`` or ``(t,u,v,pad)``."""

    def __init__(
        self,
        hidden_dim: int = 1024,
        in_dim: int = 4,
        num_freqs: int = 8,
        mid_dim: int = 256,
        log_x0: float = 1.0,
        t_rope_theta: float = 1e4,
        r_gate: float = 0.05,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.in_dim = int(in_dim)
        self.num_freqs = int(num_freqs)
        self.log_x0 = float(log_x0)
        self.t_rope_theta = float(t_rope_theta)
        self.r_gate = float(r_gate)
        if self.in_dim != 4:
            raise ValueError(f"GoalPointEncoder requires in_dim=4, got {self.in_dim}")
        self.register_buffer(
            "freqs",
            (2.0 ** torch.arange(self.num_freqs, dtype=torch.float32)) * math.pi,
            persistent=False,
        )
        self.register_buffer(
            "polar_freqs",
            2.0 ** torch.arange(self.num_freqs, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "t_freqs",
            _rope_inv_freq(self.num_freqs, self.t_rope_theta),
            persistent=False,
        )
        self.mlp_base_frame = nn.Sequential(
            nn.Linear(self._polar_feature_dim(), mid_dim),
            nn.GELU(),
            nn.Linear(mid_dim, self.hidden_dim),
        )
        self.mlp_image_frame = nn.Sequential(
            nn.Linear(self._image_feature_dim(), mid_dim),
            nn.GELU(),
            nn.Linear(mid_dim, self.hidden_dim),
        )
        self.null_emb = nn.Parameter(torch.empty(1, self.hidden_dim))
        nn.init.trunc_normal_(self.null_emb, std=0.02)
        self.final_norm = RMSNorm(self.hidden_dim, eps=eps)

    def _image_feature_dim(self) -> int:
        return 3 + 6 * self.num_freqs

    def _polar_feature_dim(self) -> int:
        return 8 * self.num_freqs + 6

    def _time_features(self, time: torch.Tensor) -> torch.Tensor:
        phases = (
            time.unsqueeze(-1)
            * self.t_freqs.view(1, 1, -1).to(dtype=time.dtype)
        )
        periodic = torch.cat([torch.sin(phases), torch.cos(phases)], dim=-1)
        normalized = _signed_log(time, 1.0) / math.log1p(self.t_rope_theta)
        return torch.cat([periodic.flatten(start_dim=1), normalized], dim=1)

    def _image_features(self, goal_point: torch.Tensor) -> torch.Tensor:
        time, uv = goal_point[:, :1], goal_point[:, 1:3]
        phases = (
            uv.unsqueeze(-1) * self.freqs.view(1, 1, -1).to(dtype=uv.dtype)
        )
        periodic = torch.cat([torch.sin(phases), torch.cos(phases)], dim=-1)
        return torch.cat(
            [self._time_features(time), periodic.flatten(start_dim=1), uv],
            dim=1,
        )

    def _polar_features(self, goal_point: torch.Tensor) -> torch.Tensor:
        time, xyz = goal_point[:, :1], goal_point[:, 1:4]
        x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
        radius = torch.linalg.norm(xyz, dim=1)
        xy_radius = torch.sqrt(x * x + y * y + 1e-6)
        azimuth = torch.atan2(y, x)
        elevation = torch.atan2(z, xy_radius)
        log_radius = torch.log1p(radius / self.log_x0)
        frequencies = self.polar_freqs.view(1, -1).to(dtype=xyz.dtype)
        azimuth_phases = azimuth.unsqueeze(-1) * frequencies
        elevation_phases = elevation.unsqueeze(-1) * frequencies
        angles = torch.cat([
            torch.sin(azimuth_phases),
            torch.cos(azimuth_phases),
            torch.sin(elevation_phases),
            torch.cos(elevation_phases),
            elevation.unsqueeze(-1),
        ], dim=1)
        angles = angles * (radius / (radius + self.r_gate)).unsqueeze(-1)
        radius_phases = log_radius.unsqueeze(-1) * frequencies
        radius_features = torch.cat([
            log_radius.unsqueeze(-1),
            torch.sin(radius_phases),
            torch.cos(radius_phases),
        ], dim=1)
        return torch.cat([
            self._time_features(time),
            angles,
            radius_features,
            _signed_log(xyz, self.log_x0),
        ], dim=1)

    def forward(
        self,
        goal_point: torch.Tensor,
        mode: Optional[torch.Tensor] = None,
        is_pad: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        dtype = self.mlp_base_frame[0].weight.dtype
        goal_point = goal_point.to(dtype=dtype)
        mode = self._as_flag(mode, goal_point)
        is_pad = self._as_flag(is_pad, goal_point)
        base = self.mlp_base_frame(self._polar_features(goal_point))
        image = self.mlp_image_frame(self._image_features(goal_point))
        encoded = torch.where(mode, image, base)
        encoded = torch.where(
            is_pad, self.null_emb.to(dtype=encoded.dtype), encoded,
        )
        return self.final_norm(encoded)

    @staticmethod
    def _as_flag(
        flag: Optional[torch.Tensor], goal_point: torch.Tensor,
    ) -> torch.Tensor:
        if flag is None:
            return torch.zeros(
                goal_point.shape[0],
                1,
                dtype=torch.bool,
                device=goal_point.device,
            )
        flag = flag.to(device=goal_point.device, dtype=torch.bool)
        if flag.numel() != goal_point.shape[0]:
            flag = flag.reshape(goal_point.shape[0], -1).all(dim=1)
        return flag.reshape(-1, 1)
