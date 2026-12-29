"""
N-dimensional sinusoidal absolute position encoding.
"""
import torch
import torch.nn as nn


class SinusoidalPEND(nn.Module):
    """
    N-Dimensional Sinusoidal Absolute Position Encoding.

    Supports arbitrary dimensions:
    - 1D: text sequences (L,)
    - 2D: images (H, W)
    - 3D: videos (T, H, W)
    - etc.

    Args:
        dim (int): Embedding dimension, should be divisible by 2 * n_dims.
        max_shape (tuple): Maximum size of the N-dimensional grid.
            For example: (L,) for 1D, (H, W) for 2D, (T, H, W) for 3D.
        theta_base (float): Base value for frequency scaling. Default: 10000.0.
        normalize (bool): Whether to normalize position coordinates to [0, 1]. Default: False.
    """

    def __init__(
        self,
        dim: int,
        max_shape: tuple,
        theta_base: float = 10000.0,
        normalize: bool = False,
    ):
        super().__init__()
        self.dim = dim
        self.max_shape = max_shape
        self.n_dims = len(max_shape)
        self.theta_base = theta_base
        self.normalize = normalize

        assert self.dim % (2 * self.n_dims) == 0, (
            f"dim ({dim}) must be divisible by 2 * n_dims ({2 * self.n_dims})"
        )
        self.dim_per_axis = self.dim // self.n_dims

    def _build_position_encoding(self, device: torch.device) -> torch.Tensor:
        """
        Build N-dimensional sinusoidal position encoding.

        Args:
            device (torch.device): The device to place the tensor.

        Returns:
            pe: Position encoding tensor of shape (*max_shape, dim).
        """
        # Generate coordinate grids for each dimension
        coords = []
        for i, size in enumerate(self.max_shape):
            coord = torch.arange(size, dtype=torch.float32, device=device)
            if self.normalize:
                coord = coord / (size - 1) if size > 1 else coord
            coords.append(coord)

        # Create meshgrid: each element has shape (*max_shape,)
        grids = torch.meshgrid(*coords, indexing='ij')

        # Compute frequency bands
        # For each dimension, we use dim_per_axis // 2 frequency bands
        num_bands = self.dim_per_axis // 2
        freq_bands = torch.arange(num_bands, dtype=torch.float32, device=device)
        freq_bands = self.theta_base ** (2 * freq_bands / self.dim_per_axis)

        # Build position encoding for each dimension
        pe_list = []
        for dim_idx in range(self.n_dims):
            # Get position coordinates for this dimension: (*max_shape,)
            pos = grids[dim_idx]

            # Compute angles: (*max_shape, num_bands)
            angles = pos.unsqueeze(-1) / freq_bands.unsqueeze(0)

            # Apply sin and cos: (*max_shape, num_bands * 2)
            pe_dim = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
            pe_list.append(pe_dim)

        # Concatenate all dimensions: (*max_shape, dim)
        pe = torch.cat(pe_list, dim=-1)

        return pe

    def forward(
        self,
        actual_shape: tuple,
        device: torch.device,
    ) -> torch.Tensor:
        """
        Get position encoding for a given shape.

        Args:
            actual_shape (tuple): Actual shape of the grid (e.g., (H, W) for 2D).
            device (torch.device): The device to place the tensor.

        Returns:
            pe: Position encoding tensor of shape (*shape, dim).
        """
        if not hasattr(self, 'pe'):
            self.register_buffer('pe',
                                 self._build_position_encoding(device),
                                 persistent=False)
        assert len(actual_shape) == self.n_dims, (
            f"shape must have {self.n_dims} dimensions, got {len(actual_shape)}"
        )
        for actual, max_val in zip(actual_shape, self.max_shape):
            assert actual <= max_val, (
                f"shape {actual_shape} exceeds max_shape {self.max_shape}"
            )

        # Slice the precomputed position encoding
        slices = tuple(slice(0, s) for s in actual_shape)
        return self.pe[slices]
