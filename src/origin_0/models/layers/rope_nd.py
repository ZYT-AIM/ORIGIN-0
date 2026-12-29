"""
N-dimensional Rotary Position Embedding (RoPE) plus the apply helper.
"""
from typing import Optional

import torch
import torch.nn as nn


def apply_rope(
    x: torch.Tensor,
    freqs_cis: torch.Tensor,
) -> torch.Tensor:
    """
    Apply RoPE.

    Args:
        x: tensor of shape (..., num_heads, head_dim).
        freqs_cis: tensor of shape (..., head_dim//2), dtype=torch.complex64.

    Returns:
        x_out: tensor of shape (..., num_heads, head_dim).
    """
    freqs_cis = freqs_cis.unsqueeze(-2)  # ..., 1, head_dim/2
    # ..., num_heads, head_dim/2
    x_complex = torch.view_as_complex(x.float().view(*x.shape[:-1], -1, 2))
    x_out = torch.view_as_real(x_complex * freqs_cis).flatten(-2)  # ..., num_heads, head_dim
    return x_out.type_as(x)


class RoPEND(nn.Module):
    """
    N-Dimensional RoPE.

    This class is intended to be used in the following way:
    1. Create an instance of RoPEND. This instance will hold the precomputed cis.
    2. Before each forward pass, call `get_freqs_cis` to get the `freqs_cis` tensor for this iteration.
    3. During the forward pass, pass the `freqs_cis` tensor to each attention layer, and call
        `apply` just before each attention operation. The rope is shared across all attention layers
        and all heads.
    Refs:
    - RoFormer: https://arxiv.org/abs/2104.09864

    Args:
        dim (int): The multi-head attention dimension, should be divisible by len(max_shape) * 2.
        max_shape (tuple): Specify the maximum size of the N-dimensional grid.
           For example, for 1D text, it's (L,), for 2D image, it's (H, W), for 3D video, it's (T, H, W).
        theta_base (float): The base of the theta.
    """

    def __init__(
        self,
        dim: int,
        max_shape: tuple[int, ...],
        theta_base: float = 10000.0,
    ):
        super().__init__()
        self.dim = dim
        self.max_shape = max_shape
        self.n_dims = len(max_shape)
        self.theta_base = theta_base

        assert self.dim % (self.n_dims * 2) == 0, f'dim ({dim}) must be divisible by {self.n_dims * 2}'
        self.dim_per_axis = self.dim // self.n_dims

    def _precompute_freqs_cis(self, device: torch.device) -> torch.Tensor:
        """
        Calculate the cis(freqs) for each position in the N-dimensional grid.

        Args:
            device: The device to place the tensor.

        Returns:
            freqs_cis (torch.Tensor): Complex tensor of shape (*max_shape, dim//2).
        """
        # 计算单个维度的频率衰减因子 (大小为 dim_per_axis // 2)
        dim_range = torch.arange(0, self.dim_per_axis, 2, dtype=torch.float32, device=device)
        freqs = 1.0 / (self.theta_base ** (dim_range / self.dim_per_axis))

        # 为 N 个维度分别生成 1D 坐标向量
        axis_coords = [torch.arange(size, device=device) for size in self.max_shape]

        # 使用 meshgrid 生成 N 维坐标点阵 (indexing='ij' 保持原有的维度顺序)
        meshgrids = torch.meshgrid(*axis_coords, indexing='ij')

        freqs_cis_list = []
        for i in range(self.n_dims):
            # 获取当前维度在所有网格点上的坐标，并展平为一维数组
            pos = meshgrids[i].flatten().float()

            # 计算当前维度的位置频率: [N_points, dim_per_axis / 2]
            axis_freqs = torch.outer(pos, freqs)

            # 转换为复数极坐标表示 cis(x) = cos(x) + i * sin(x)
            axis_cis = torch.polar(torch.ones_like(axis_freqs), axis_freqs)
            freqs_cis_list.append(axis_cis)

        # 将所有维度的复数特征在最后一个特征维度拼接起来
        # 拼接后的形状: [N_points, dim // 2]
        freqs_cis = torch.cat(freqs_cis_list, dim=-1)

        # 恢复成 N 维网格的形状: [*max_shape, dim // 2]
        freqs_cis = freqs_cis.reshape(*self.max_shape, -1)

        return freqs_cis

    def get_freqs_cis(
        self,
        actual_shape: tuple[int, ...],
        device: torch.device,
    ) -> torch.Tensor:
        """
        Get the precomputed RoPE tensor. If not yet computed, register it.

        Args:
            actual_shape (tuple): The actual shape of the N-dimensional grid.
            device: The device to place the tensor.

        Returns:
            sliced_freqs_cis (torch.Tensor): Complex tensor of shape (*actual_shape, dim//2).
        """
        # 1. 检查并初始化预计算缓存
        if not hasattr(self, 'freqs_cis'):
            self.register_buffer('freqs_cis',
                                 self._precompute_freqs_cis(device),
                                 persistent=False)

        # 2. 校验传入的实际形状是否合法
        assert len(actual_shape) == self.n_dims, f"actual_shape must have {self.n_dims} dims"
        for actual, max_val in zip(actual_shape, self.max_shape):
            assert actual <= max_val, f"actual_shape {actual_shape} cannot exceed {self.max_shape}"

        # 3. 动态生成切片对象 (等价于 self.freqs_cis[:s1, :s2, ...])
        # freqs_cis 的形状是 (*max_shape, dim // 2)
        slices = tuple(slice(0, s) for s in actual_shape)

        # 4. 从预计算的全局张量中截取实际需要的部分
        sliced_freqs_cis = self.freqs_cis[slices]

        return sliced_freqs_cis

    def get_freqs_cis_from_positions(
        self,
        positions: torch.Tensor,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        """Continuous temporal RoPE for floating seconds, including history < 0."""
        if self.n_dims != 1:
            raise NotImplementedError("Explicit temporal positions require 1D RoPE")
        device = positions.device if device is None else device
        positions = positions.to(device=device, dtype=torch.float32)
        bands = torch.arange(0, self.dim, 2, device=device, dtype=torch.float32)
        frequencies = 60.0 / self.theta_base ** (bands / self.dim)
        angles = positions[..., None] * frequencies
        return torch.polar(torch.ones_like(angles), angles)
