"""
Cross-attention module with optional RoPE on Q/K.
"""
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .rms_norm import RMSNorm
from .rope_nd import apply_rope
from ..helpers.packing import attention

class CrossAttention(nn.Module):
    """
    Cross-Attention module.

    Args:
        dim (int): Dimension of the input tensor.
        num_heads (int): Number of attention heads.
        head_dim (int): Dimension of each attention head. Defaults to 64.
        qkv_bias (bool): Whether to use bias in QKV projections. Defaults to True.
        proj_bias (bool): Whether to use bias in output projection. Defaults to True.
        dropout (float): Dropout rate. Defaults to 0.0.
        qk_norm (bool): Whether to RMS-normalise q and k per head before the dot
            product ("QK-norm"). Applied on both the dense and the
            packed-segment paths. Defaults to False, which leaves the module
            bit-identical to the un-normalised version (the ``nn.Identity``
            placeholders hold no parameters). See
            :class:`~.self_attention.SelfAttention` for the rationale.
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

        self.wq = nn.Linear(dim, num_heads * head_dim, bias=qkv_bias)
        self.wkv = nn.Linear(dim, num_heads * head_dim * 2, bias=qkv_bias)
        self.wo = nn.Linear(num_heads * head_dim, dim, bias=proj_bias)
        self.norm_q = RMSNorm(head_dim, eps=eps) if self.qk_norm else nn.Identity()
        self.norm_k = RMSNorm(head_dim, eps=eps) if self.qk_norm else nn.Identity()

    def forward(
        self,
        x_q: torch.Tensor,
        x_kv: Optional[torch.Tensor] = None,
        rope_freqs_cis_q: Optional[torch.Tensor] = None,
        rope_freqs_cis_k: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
        kv_flat: Optional[torch.Tensor] = None,
        query_segments=None,
        key_segments=None,
    ) -> torch.Tensor:
        """
        Forward pass for Cross-Attention.

        Two modes:
          * Dense (default): ``x_q`` is ``(B, N_q, C)``, ``x_kv`` is
            ``(B, N_kv, C)``; attention runs via SDPA (optionally masked).
          * Segments: ``x_q`` and ``kv_flat`` are packed ``(total, C)`` tokens and
            ``query_segments`` / ``key_segments`` pair each query segment with its
            own key segment (see ``helpers.packing.attention``).
        """
        if query_segments is not None:
            q = self.norm_q(self.wq(x_q).reshape(-1, self.num_heads, self.head_dim))
            kv = self.wkv(kv_flat).reshape(-1, 2, self.num_heads, self.head_dim)
            k, v = kv.unbind(1)
            k = self.norm_k(k)
            if rope_freqs_cis_q is not None:
                q = apply_rope(q, rope_freqs_cis_q)
            if rope_freqs_cis_k is not None:
                k = apply_rope(k, rope_freqs_cis_k)
            out = attention(q, k, v, query_segments, key_segments,
                            dropout=0.0)
            return self.wo(out.flatten(-2))
        B, N_q, _ = x_q.shape
        q = self.wq(x_q).reshape(B, N_q, self.num_heads, self.head_dim)
        # QK-norm before RoPE (RoPE is norm-preserving; see SelfAttention).
        q = self.norm_q(q)
        if rope_freqs_cis_q is not None:
            q = apply_rope(q, rope_freqs_cis_q)

        # ---- Dense SDPA path ----
        _, N_kv, _ = x_kv.shape
        kv = self.wkv(x_kv).reshape(B, N_kv, 2, self.num_heads, self.head_dim)
        k, v = kv.unbind(dim=2)
        k = self.norm_k(k)
        if rope_freqs_cis_k is not None:
            k = apply_rope(k, rope_freqs_cis_k)
        q, k, v = [t.transpose(1, 2) for t in [q, k, v]]
        attn_out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=0.0,
        )
        attn_out = attn_out.transpose(1, 2).reshape(B, N_q, self.num_heads * self.head_dim)
        attn_out = self.wo(attn_out)

        return attn_out
