"""
Self-attention module with optional RoPE.
"""
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .rms_norm import RMSNorm
from .rope_nd import apply_rope
from ..helpers.packing import attention


class SelfAttention(nn.Module):
    """
    Self-Attention module.

    Args:
        dim (int): Dimension of the input tensor.
        num_heads (int): Number of attention heads.
        head_dim (int): Dimension of each attention head. Defaults to 64.
        qkv_bias (bool): Whether to use bias in QKV projections. Defaults to True.
        proj_bias (bool): Whether to use bias in output projection. Defaults to True.
        dropout (float): Dropout rate. Defaults to 0.0.
        qk_norm (bool): Whether to RMS-normalise q and k per head before the dot
            product ("QK-norm"). Without it nothing bounds the attention logits,
            and a layer can sharpen its softmax indefinitely by growing
            ``||W_q|| ||W_k||`` -- the entropy-collapse failure mode. Enabling it
            adds two ``head_dim``-sized gains (``norm_q`` / ``norm_k``) and makes
            the logit scale an explicit, weight-decayed parameter instead of an
            unbounded by-product of the projections. Defaults to False, which
            leaves the module bit-identical to the un-normalised version (the
            ``nn.Identity`` placeholders hold no parameters, so the state_dict
            and the init RNG stream are unchanged).
        eps (float): Epsilon of the QK RMSNorms. Defaults to 1e-6.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        head_dim: int = 64,
        qkv_bias: bool = True,
        proj_bias: bool = True,
        dropout: float = 0.0,
        qk_norm: bool = False,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.dropout = dropout
        self.qk_norm = bool(qk_norm)

        self.wqkv = nn.Linear(dim, num_heads * head_dim * 3, bias=qkv_bias)
        self.wo = nn.Linear(num_heads * head_dim, dim, bias=proj_bias)
        self.norm_q = RMSNorm(head_dim, eps=eps) if self.qk_norm else nn.Identity()
        self.norm_k = RMSNorm(head_dim, eps=eps) if self.qk_norm else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        rope_freqs_cis: Optional[torch.Tensor] = None,
        is_causal: bool = False,
        attn_mask: Optional[torch.Tensor] = None,
        segments=None,
        segment_masks=None,
    ) -> torch.Tensor:
        """
        Forward pass for Self-Attention.

        Args:
            x (torch.Tensor): Input tensor of shape (B, N, C).
            rope_freqs_cis (torch.Tensor, optional): RoPE frequencies. Defaults to None.
            is_causal (bool): Whether to use causal attention. Defaults to False.
            attn_mask (torch.Tensor, optional): Attention mask forwarded to
                ``F.scaled_dot_product_attention``. Shape conventions follow PyTorch:
                a bool mask where True indicates positions to attend to, or a float mask
                added to the attention logits. Mutually exclusive with ``is_causal=True``.
                Defaults to None.

        Returns:
            torch.Tensor: Output tensor of shape (B, N, C).
        """
        qkv = self.wqkv(x).reshape(*x.shape[:-1], 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=-3)
        # QK-norm before RoPE: RoPE is a rotation, so it is norm-preserving and
        # the order does not change magnitudes, but normalising first keeps the
        # rotation acting on unit-RMS vectors (same order as wan_video_dit).
        q, k = self.norm_q(q), self.norm_k(k)
        if rope_freqs_cis is not None:
            q = apply_rope(q, rope_freqs_cis)
            k = apply_rope(k, rope_freqs_cis)
        if segments is not None:
            out = attention(q, k, v, segments, segments, causal=is_causal,
                            dropout=0.0,
                            masks=segment_masks)
            return self.wo(out.flatten(-2))
        B, N = x.shape[:2]
        q, k, v = [t.transpose(1, 2) for t in [q, k, v]]
        attn_out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=0.0,
            is_causal=is_causal,
        )
        attn_out = attn_out.transpose(1, 2).reshape(B, N, self.num_heads * self.head_dim)
        attn_out = self.wo(attn_out)

        return attn_out
