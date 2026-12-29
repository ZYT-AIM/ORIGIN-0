"""
LatentActionPredictor: Refines learnable latent action tokens by cross-attending
to WorldTransformer state tokens.

Outputs refined action latent tokens [B, T_video, num_action_tokens, hidden_dim].
The downstream ActionDecoder turns these tokens into delta-action predictions.
"""
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from ..helpers.time import _sinusoidal_1d
from ..layers.cross_attention import CrossAttention
from ..layers.rms_norm import RMSNorm
from ..layers.self_attention import SelfAttention
from ..layers.swiglu import SwiGLU


class LatentActionPredictorLayer(nn.Module):
    """
    Latent action layer: cross-attn(action_q ← state_kv) + self-attn(action) + FFN.

    Follows SpaceTimeEncoderLayer style: Pre-RMSNorm + residual + SwiGLU FFN + SDPA backend selection.
    No temporal attention (each timestep processed independently).
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        head_dim: int = 64,
        ffn_ratio: int = 4,
        qkv_bias: bool = True,
        proj_bias: bool = True,
        ffn_bias: bool = True,
        dropout: float = 0.0,
        eps: float = 1e-6,
        qk_norm: bool = False,
    ):
        super().__init__()
        self.cross_attn = CrossAttention(
            dim=dim,
            num_heads=num_heads,
            head_dim=head_dim,
            qkv_bias=qkv_bias,
            proj_bias=proj_bias,
            dropout=dropout,
            qk_norm=qk_norm,
            eps=eps,
        )
        self.self_attn = SelfAttention(
            dim=dim,
            num_heads=num_heads,
            head_dim=head_dim,
            qkv_bias=qkv_bias,
            proj_bias=proj_bias,
            dropout=dropout,
            qk_norm=qk_norm,
            eps=eps,
        )
        self.ffn = SwiGLU(dim, dim * ffn_ratio, bias=ffn_bias)
        self.cross_attn_q_norm = RMSNorm(dim, eps=eps)
        self.cross_attn_kv_norm = RMSNorm(dim, eps=eps)
        self.self_attn_norm = RMSNorm(dim, eps=eps)
        self.ffn_norm = RMSNorm(dim, eps=eps)

    def forward(
        self,
        action_tokens: torch.Tensor,
        state_tokens: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            action_tokens: [B*T, num_action_tokens, C]
            state_tokens:  [B*T, num_state_tokens, C]

        Returns:
            action_tokens: [B*T, num_action_tokens, C]
        """
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            action_tokens = action_tokens + self.cross_attn(
                self.cross_attn_q_norm(action_tokens),
                self.cross_attn_kv_norm(state_tokens),
            )

        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            action_tokens = action_tokens + self.self_attn(
                self.self_attn_norm(action_tokens))

        action_tokens = action_tokens + self.ffn(self.ffn_norm(action_tokens))

        return action_tokens


class LatentActionPredictor(nn.Module):
    """
    Refines learnable action latent tokens by cross-attending to state tokens.

    Args:
        hidden_dim: Internal embedding dimension (matches WorldTransformer.hidden_dim).
        state_token_dim: Dimension of input state tokens (WorldTransformer.out_channels).
        num_action_tokens: Number of learnable action tokens. Defaults to 32.
        num_latent_action_predictor_layers: Number of latent action layers. Defaults to 6.
        num_heads: Number of attention heads. Defaults to 16.
        head_dim: Dimension of each attention head. Defaults to 64.
        ffn_ratio: Ratio of FFN hidden dim to hidden_dim. Defaults to 4.
        qkv_bias: Use bias in QKV projections. Defaults to True.
        proj_bias: Use bias in attention output projection. Defaults to True.
        ffn_bias: Use bias in FFN (SwiGLU) layers. Defaults to True.
        dropout: Dropout rate in attention. Defaults to 0.0.
        eps: Epsilon for RMSNorm and the head LayerNorm. Defaults to 1e-6.
        predict_scale: When True, grow a parallel scale head (Linear → LayerNorm →
            ReLU → Linear) with completely independent parameters that shares
            the transformer trunk with the loc head. Used to parameterize the
            per-element std of a Gaussian likelihood (e.g. NLL between the
            predicted prior and a posterior action target). Defaults to False
            (forward returns only ``'loc'``).
        min_scale: Floor added to the softplus-activated scale output; keeps
            ``log σ`` bounded so the Gaussian NLL cannot diverge. Only consulted
            when ``predict_scale=True``. Defaults to 0.01.
    """

    def __init__(
        self,
        hidden_dim: int = 1024,
        state_token_dim: int = 1024,
        num_action_tokens: int = 32,
        num_latent_action_predictor_layers: int = 6,
        num_heads: int = 16,
        head_dim: int = 64,
        ffn_ratio: int = 4,
        qkv_bias: bool = True,
        proj_bias: bool = True,
        ffn_bias: bool = True,
        dropout: float = 0.0,
        eps: float = 1e-6,
        qk_norm: bool = False,
        predict_scale: bool = False,
        min_scale: float = 0.01,
        enable_latent_action_predictor_time_encoding: bool = False,
    ):
        super().__init__()
        if min_scale < 0:
            raise ValueError(f'min_scale must be >= 0, got {min_scale}')
        self.hidden_dim = hidden_dim
        self.state_token_dim = state_token_dim
        self.num_action_tokens = num_action_tokens
        self.num_latent_action_predictor_layers = num_latent_action_predictor_layers
        self.predict_scale = predict_scale
        self.min_scale = float(min_scale)
        self.enable_latent_action_predictor_time_encoding = bool(enable_latent_action_predictor_time_encoding)

        # State token projection (only if state_token_dim != hidden_dim)
        if state_token_dim != hidden_dim:
            self.state_proj = nn.Linear(state_token_dim, hidden_dim)
        else:
            self.state_proj = nn.Identity()

        # Learnable action tokens [1, num_action_tokens, hidden_dim], orthogonal init
        self.action_tokens = nn.Parameter(torch.empty(1, num_action_tokens, hidden_dim))
        nn.init.orthogonal_(self.action_tokens[0])

        # Stack of latent action layers
        self.latent_action_predictor_layers = nn.ModuleList([
            LatentActionPredictorLayer(
                dim=hidden_dim,
                num_heads=num_heads,
                head_dim=head_dim,
                ffn_ratio=ffn_ratio,
                qkv_bias=qkv_bias,
                proj_bias=proj_bias,
                ffn_bias=ffn_bias,
                dropout=dropout,
                eps=eps,
                qk_norm=qk_norm,
            )
            for _ in range(num_latent_action_predictor_layers)
        ])
        self.final_norm = RMSNorm(hidden_dim, eps=eps)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.norm = nn.LayerNorm(hidden_dim, eps=eps)
        self.act = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)

        # Scale head: mirror of the loc head with fully independent params.
        # Shares the transformer trunk (cross/self-attn + FFN + final_norm).
        if predict_scale:
            self.scale_fc1 = nn.Linear(hidden_dim, hidden_dim, bias=False)
            self.scale_norm = nn.LayerNorm(hidden_dim, eps=eps)
            self.scale_act = nn.ReLU(inplace=True)
            self.scale_fc2 = nn.Linear(hidden_dim, hidden_dim)
        else:
            self.scale_fc1 = None
            self.scale_norm = None
            self.scale_act = None
            self.scale_fc2 = None

        self.prediction_dt_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            RMSNorm(hidden_dim, eps=eps),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            RMSNorm(hidden_dim, eps=eps),
        ) if self.enable_latent_action_predictor_time_encoding else None

    def forward(
        self, state_tokens: torch.Tensor, prediction_dt: torch.Tensor | None = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            prediction_dt: [B, T] integer prediction intervals in the video/action clock.
            state_tokens: [B, T_video, num_state_tokens, state_token_dim] from WorldTransformer.

        Returns:
            dict with keys:
                - ``loc``:   [B, T_video, num_action_tokens, hidden_dim] refined
                  action tokens (always present).
                - ``scale``: [B, T_video, num_action_tokens, hidden_dim] predicted
                  std, bounded below by ``min_scale``. Present only when the
                  predictor was built with ``predict_scale=True``.
        """
        B, T_video, num_state_tokens, state_token_dim = state_tokens.shape
        if state_token_dim != self.state_token_dim:
            raise ValueError(
                f'state_tokens last dim {state_token_dim} != expected {self.state_token_dim}'
            )

        state_tokens_proj = self.state_proj(state_tokens)  # [B, T_video, N_s, hidden_dim]
        state_tokens_flat = state_tokens_proj.reshape(
            B * T_video, num_state_tokens, self.hidden_dim)

        action_tokens = self.action_tokens.expand(B * T_video, -1, -1)
        if self.enable_latent_action_predictor_time_encoding:
            if prediction_dt is None:
                raise ValueError('prediction_dt is required when prediction dt encoding is enabled')
            pe = _sinusoidal_1d(prediction_dt.to(state_tokens.device), self.hidden_dim)
            dt_emb = self.prediction_dt_mlp(pe.to(dtype=state_tokens_proj.dtype))
            action_tokens = action_tokens + dt_emb.reshape(B * T_video, 1, self.hidden_dim)

        for layer in self.latent_action_predictor_layers:
            action_tokens = layer(
                action_tokens, state_tokens_flat,
            )

        action_tokens = self.final_norm(action_tokens)

        loc = self._head(
            action_tokens, self.fc1, self.norm, self.act, self.fc2, B, T_video,
        )
        out: Dict[str, torch.Tensor] = {'loc': loc}

        if self.predict_scale:
            scale_raw = self._head(
                action_tokens,
                self.scale_fc1, self.scale_norm, self.scale_act, self.scale_fc2,
                B, T_video,
            )
            out['scale'] = F.softplus(scale_raw) + self.min_scale

        return out

    def _head(
        self,
        tokens: torch.Tensor,
        fc1: nn.Linear,
        norm: nn.LayerNorm,
        act: nn.ReLU,
        fc2: nn.Linear,
        B: int,
        T_video: int,
    ) -> torch.Tensor:
        """Shared head body: Linear → LayerNorm → ReLU → Linear.
        Input ``tokens`` is ``[B*T_video, N_a, hidden_dim]``;
        returns ``[B, T_video, N_a, hidden_dim]``. Per-token LayerNorm acts on
        the last dim, so no reshape is needed."""
        x = fc1(tokens)
        x = norm(x)
        x = act(x)
        x = fc2(x)
        return x.view(B, T_video, self.num_action_tokens, self.hidden_dim)
