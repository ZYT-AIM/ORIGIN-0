"""RoboTwin pinhole cameras, rays in the robot base frame."""
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class CameraPluckerEncoder(nn.Module):
    """Per-patch Plücker ray embedding from camera intrinsics + extrinsics.

    Args:
        hidden_dim: Output feature dim. MUST equal the WorldTransformer
            ``hidden_dim`` so the embedding can be added to the vision tokens
            (asserted by the WorldTransformer at build time).
        patch_size: (ph, pw) — must match the vision ``patch_embed`` so the
            Plücker token grid aligns with the vision token grid.
        eps: Numerical floor for ray-direction normalization.
    """

    def __init__(
        self,
        hidden_dim: int = 1024,
        patch_size: Tuple[int, int] = (16, 16),
        eps: float = 1e-6,
        fixed_inject_norm: Optional[float] = None,
        soft_norm_cap: Optional[float] = None,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.patch_size = (int(patch_size[0]), int(patch_size[1]))
        self.eps = float(eps)

        # 6 Plücker channels (dir[3] + moment[3]) -> hidden, same patchification
        # as the vision patch_embed so token counts / order match exactly.
        self.patch_embed = nn.Conv2d(
            6, self.hidden_dim,
            kernel_size=self.patch_size, stride=self.patch_size,
        )
        # Learned fallback for frames with no valid camera data.
        self.no_camera_emb = nn.Parameter(torch.empty(1, 1, self.hidden_dim))
        nn.init.trunc_normal_(self.no_camera_emb, std=0.02)
        self.fixed_inject_norm = None if fixed_inject_norm is None else float(fixed_inject_norm)
        self.soft_norm_cap = None if soft_norm_cap is None else float(soft_norm_cap)
        if self.fixed_inject_norm is not None and self.soft_norm_cap is not None:
            raise ValueError(
                'fixed_inject_norm and soft_norm_cap are mutually exclusive '
                '(both control the injection magnitude).'
            )

    def _pixel_rays_camera(
        self, intrinsics: torch.Tensor, H: int, W: int,
    ) -> torch.Tensor:
        device = intrinsics.device
        # Pixel centres; u = column (x), v = row (y). Row-major flatten (v outer, u inner)
        # matches how Conv2d output is later flattened (H outer, W inner).
        vs = torch.arange(H, device=device, dtype=torch.float32) + 0.5
        us = torch.arange(W, device=device, dtype=torch.float32) + 0.5
        grid_v, grid_u = torch.meshgrid(vs, us, indexing="ij")  # [H, W] each
        ones = torch.ones_like(grid_u)
        pix = torch.stack([grid_u.reshape(-1), grid_v.reshape(-1), ones.reshape(-1)], dim=0)  # [3, H*W]

        K_inv = torch.linalg.inv(intrinsics)                    # [BT, 3, 3]
        cam = K_inv @ pix.unsqueeze(0)                          # [BT, 3, H*W] -> [x_n, y_n, 1]
        dirs_pin = cam / cam.norm(dim=1, keepdim=True).clamp_min(self.eps)  # pinhole
        return dirs_pin

    def forward(
        self,
        intrinsics: torch.Tensor,
        extrinsics: torch.Tensor,
        valid: torch.Tensor,
        H: int,
        W: int,
    ) -> torch.Tensor:
        B, T = intrinsics.shape[0], intrinsics.shape[1]
        BT = B * T
        conv_dtype = self.patch_embed.weight.dtype
        valid_flat = valid.reshape(BT).to(torch.bool)
        ph, pw = self.patch_size
        num_patches = (H // ph) * (W // pw)
        device_type = intrinsics.device.type
        output_dtype = torch.get_autocast_dtype(device_type) if torch.is_autocast_enabled(device_type) else conv_dtype
        tokens = self.no_camera_emb.to(dtype=output_dtype).expand(BT, num_patches, self.hidden_dim).clone()

        # Missing matrices are storage placeholders, never camera geometry.
        # Select calibrated rows before inversion, ray math and convolution.
        if bool(valid_flat.any()):
            with torch.autocast(device_type=device_type, enabled=False):
                K = intrinsics.reshape(BT, 3, 3)[valid_flat].float()
                E = extrinsics.reshape(BT, 4, 4)[valid_flat].float()
                dir_cam = self._pixel_rays_camera(K, H, W)
                R = E[:, :3, :3]
                o = E[:, :3, 3]
                dir_base = R @ dir_cam
                o_exp = o.unsqueeze(-1).expand(-1, -1, dir_base.shape[-1])
                moment = torch.cross(o_exp, dir_base, dim=1)
                plucker = torch.cat([dir_base, moment], dim=1).reshape(-1, 6, H, W).to(conv_dtype)
            encoded = self.patch_embed(plucker).flatten(2).transpose(1, 2)
            tokens[valid_flat] = encoded

        if self.fixed_inject_norm is not None:
            tokens = F.normalize(tokens, dim=-1, eps=self.eps) * self.fixed_inject_norm

        if self.soft_norm_cap is not None:
            C = self.soft_norm_cap
            r = torch.sqrt(tokens.pow(2).sum(dim=-1, keepdim=True) + self.eps)  # [BT, N, 1]
            scale = C * torch.tanh(r / C) / r
            tokens = tokens * scale.to(dtype=tokens.dtype)

        return tokens
