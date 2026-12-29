"""
SwiGLU activation feed-forward network.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SwiGLU(nn.Module):
    """
    SwiGLU activation function.

    Args:
        dim (int): Dimension of the input tensor.
        hidden_dim (int): Hidden dimension for the feed-forward network.
        multiple_of (int): Value to ensure hidden dimension is a multiple of this value. Defaults to 8.
        bias (bool): Whether to use bias in the linear layers. Defaults to True.
    """

    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        multiple_of: int = 8,
        bias: bool = True,
    ):
        super().__init__()
        hidden_dim = int(2 * hidden_dim / 3)
        hidden_dim = multiple_of * ((hidden_dim + multiple_of - 1) // multiple_of)

        self.w1 = nn.Linear(dim, hidden_dim, bias=bias)
        self.w2 = nn.Linear(hidden_dim, dim, bias=bias)
        self.w3 = nn.Linear(dim, hidden_dim, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))
