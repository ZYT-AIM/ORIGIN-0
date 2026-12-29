"""Continuous seconds encoding at the pretrained 60Hz physical phase scale."""
import torch


def _sinusoidal_1d(
    positions: torch.Tensor,
    dim: int,
    theta_base: float = 10000.0,
) -> torch.Tensor:
    """1D sinusoidal PE matching ``SinusoidalPEND`` (n_dims=1, normalize=False).

    Args:
        positions: floating seconds of any shape ``[...]``.
        dim: Output embedding dim (must be even).
        theta_base: Frequency base.

    Returns:
        Tensor of shape ``[..., dim]``.
    """
    if dim % 2 != 0:
        raise ValueError(f"sinusoidal PE dim must be even, got {dim}")
    pos = positions.float() * 60.0
    num_bands = dim // 2
    freq_bands = torch.arange(num_bands, dtype=torch.float32, device=pos.device)
    freq_bands = theta_base ** (2 * freq_bands / dim)
    angles = pos.unsqueeze(-1) / freq_bands  # [..., num_bands]
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
