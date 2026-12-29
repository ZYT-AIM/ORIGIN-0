"""
ActionDecoder: decodes refined action tokens at native target-state times.

Each supplied query time is a delay in seconds from the interval source state.
Queries add a factorized target embedding and a sinusoidal time embedding,
then pass through a stack of ``ActionDecoderLayer`` blocks. K is the number
of supplied queries, including masked tail padding.

When ``use_decoder_pose_encoding`` is set, each query additionally carries an
embedding of its target's CURRENT absolute pose (the frame that the predicted
deltas are measured against), so the decoder knows the reference frame of the
deltas it is asked to produce instead of having to infer it from the latent
action tokens alone.

When ``num_action_targets > 1``, each target (e.g. base / left hand / right
hand) has an independent query sequence. Decoder layers run with queries
packed into independent target sequences so causal self-attn does not mix targets.
Cross-attention joins target queries within each frame and projects that
frame's action/state KV once, without repeating KV across targets.
Slot heads (``action_dim`` channels per target) are shared across targets.
"""
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..helpers.packing import ActionLayout, Segments
from ..layers.target_embedding import FactorizedTargetEmbedding
from ..helpers.time import _sinusoidal_1d
from ..encoders.pose9_encoder import Pose9Encoder
from ..layers.cross_attention import CrossAttention
from ..layers.rms_norm import RMSNorm
from ..layers.self_attention import SelfAttention
from ..layers.swiglu import SwiGLU


class ActionDecoderLayer(nn.Module):
    """
    Action decoder layer: cross-attn(query ← action_tokens) +
    [optional] state cross-attn(query ← state_tokens) +
    causal self-attn(across action steps) + FFN.

    Follows ``LatentActionPredictorLayer`` style: Pre-RMSNorm + residual +
    SwiGLU FFN + SDPA backend selection. Self-attn is causal across the
    query axis so step ``k`` cannot attend to ``k+1, ...``.

    The optional state cross-attn lets the decoder directly attend to the
    current frame's latent state tokens (bypassing the latent-action
    bottleneck). Disabled by default; enable via ``use_state_cross_attn``.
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
        use_state_cross_attn: bool = False,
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

        self.use_state_cross_attn = bool(use_state_cross_attn)
        if self.use_state_cross_attn:
            self.state_cross_attn = CrossAttention(
                dim=dim,
                num_heads=num_heads,
                head_dim=head_dim,
                qkv_bias=qkv_bias,
                proj_bias=proj_bias,
                dropout=dropout,
                qk_norm=qk_norm,
                eps=eps,
            )
            self.state_cross_attn_q_norm = RMSNorm(dim, eps=eps)
            self.state_cross_attn_kv_norm = RMSNorm(dim, eps=eps)
        else:
            self.state_cross_attn = None
            self.state_cross_attn_q_norm = None
            self.state_cross_attn_kv_norm = None

    def forward(self, query, action_tokens, state_tokens, layout, action_segments, state_segments, mod=None,
                mod_index=None):
        """``mod`` (flow-matching decoder only): AdaLN ``[*, 4, 3, dim]`` =
        (scale, shift, gate) for the 4 sub-layers (cross-attn, state cross-attn, self-attn, FFN).
        Applied to the normalized query only; output gated by ``1 + gate``. Zero ``mod`` is the
        exact regression layer, so a zero-initialized projection keeps the warm start.

        ``mod`` is per-query ``[N, 4, 3, dim]`` when ``mod_index`` is None; otherwise it is
        per-interval ``[I, 4, 3, dim]`` and ``mod_index`` ``[N]`` maps each query to its interval."""
        cache = {}

        def m(j):
            if j not in cache:
                cache[j] = mod[:, j] if mod_index is None else mod[:, j][mod_index]
            return cache[j]

        def pre(h, j):
            return h if mod is None else h * (1 + m(j)[:, 0]) + m(j)[:, 1]

        def post(o, j):
            return o if mod is None else o * (1 + m(j)[:, 2])

        query = query + post(self.cross_attn(
            pre(self.cross_attn_q_norm(query), 0),
            kv_flat=self.cross_attn_kv_norm(action_tokens.flatten(0, 1)),
            query_segments=layout.cross_segments, key_segments=action_segments,
        ), 0)
        if self.use_state_cross_attn and state_tokens is not None:
            query = query + post(self.state_cross_attn(
                pre(self.state_cross_attn_q_norm(query), 1),
                kv_flat=self.state_cross_attn_kv_norm(state_tokens.flatten(0, 1)),
                query_segments=layout.cross_segments, key_segments=state_segments,
            ), 1)
        query = query + post(self.self_attn(
            pre(self.self_attn_norm(query), 2), is_causal=True, segments=layout.self_segments,
        ), 2)
        return query + post(self.ffn(pre(self.ffn_norm(query), 3)), 3)


class ActionDecoder(nn.Module):
    """Decode interval action tokens into [B*T,K,targets,action_dim].

    K is supplied by action_step_timestamps. Each target has an independent
    causal query sequence with a shared per-dimension prediction head:

        query[g,k] = target_embedding[g] + time_mlp(sin_pe(target_time[k] - source_time))

    With decoder-pose conditioning, every query in the interval also receives
    the same current target-state embedding. Joint target identity is the sum
    of family and optional left/right vectors; EEF/base identity uses its own
    vector. Decoder layers keep causal self-attention within each target and
    share action/state context across targets.

    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        action_dim: int = 4,
        coord_dim: int = 2,
        num_action_decoder_layers: int = 6,
        predict_scale: bool = False,
        min_scale: float = 0.1,
        decouple_head: bool = True,
        num_action_targets: int = 1,
        num_target_embeddings: Optional[int] = None,
        target_action_dim: int = 10,
        theta_base: float = 10000.0,
        use_decoder_pose_encoding: bool = False,
        decoder_pose_dim: int = 9,
        use_state_cross_attn: bool = False,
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
        if min_scale < 0:
            raise ValueError(f'min_scale must be >= 0, got {min_scale}')
        num_action_targets = int(num_action_targets)
        target_action_dim = int(target_action_dim)
        if num_action_targets < 1:
            raise ValueError(
                f'num_action_targets must be >= 1, got {num_action_targets}'
            )
        self.dim = dim
        self.coord_dim = coord_dim
        self.action_dim = action_dim
        self.num_action_targets = num_action_targets
        self.target_action_dim = int(action_dim)
        self.num_target_embeddings = int(
            num_target_embeddings
            if num_target_embeddings is not None
            else (num_action_targets if num_action_targets == 1 else max(4, num_action_targets))
        )
        self.num_action_decoder_layers = num_action_decoder_layers
        self.predict_scale = predict_scale
        self.min_scale = float(min_scale)
        self.eps = float(eps)
        self.decouple_head = decouple_head
        self.theta_base = float(theta_base)
        self.use_decoder_pose_encoding = bool(use_decoder_pose_encoding)
        self.decoder_pose_dim = int(decoder_pose_dim)
        self.use_state_cross_attn = bool(use_state_cross_attn)

        self.target_emb = FactorizedTargetEmbedding(self.num_target_embeddings, dim)
        nn.init.trunc_normal_(self.target_emb.weight, std=0.02)

        # Same per-dim MLP as the encoder's encoder-pose path. Shared across
        # targets — per-target identity already comes from ``target_emb``.
        # Identity-frame slots still go through this encoder (constant I).
        if self.use_decoder_pose_encoding:
            if self.decoder_pose_dim <= 0:
                raise ValueError(
                    f'decoder_pose_dim must be > 0 when use_decoder_pose_encoding '
                    f'is set, got {self.decoder_pose_dim}'
                )
            self.decoder_pose_encoder = Pose9Encoder(
                self.decoder_pose_dim, dim, eps=eps,
            )
        else:
            self.decoder_pose_encoder = None

        self.time_mlp = nn.Sequential(
            nn.Linear(dim, dim),
            RMSNorm(dim, eps=eps),
            nn.ReLU(inplace=True),
            nn.Linear(dim, dim),
            RMSNorm(dim, eps=eps),
        )

        self.layers = nn.ModuleList([
            ActionDecoderLayer(
                dim=dim,
                num_heads=num_heads,
                head_dim=head_dim,
                ffn_ratio=ffn_ratio,
                qkv_bias=qkv_bias,
                proj_bias=proj_bias,
                ffn_bias=ffn_bias,
                dropout=dropout,
                eps=eps,
                qk_norm=qk_norm,
                use_state_cross_attn=self.use_state_cross_attn,
            )
            for _ in range(num_action_decoder_layers)
        ])
        self.final_norm = RMSNorm(dim, eps=eps)

        # Slot heads. For G=1 this is the full ``action_dim`` (legacy). For
        # G>1 the same ``target_action_dim`` heads are shared across targets.
        self.head_out_dim = int(action_dim)

        def _make_head(out_features: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Linear(dim, dim),
                RMSNorm(dim, eps=eps),
                nn.ReLU(inplace=True),
                nn.Linear(dim, out_features),
            )

        if decouple_head:
            self.loc_heads = nn.ModuleList([_make_head(1) for _ in range(self.head_out_dim)])
            self.loc_head = None
        else:
            self.loc_head = _make_head(self.head_out_dim)
            self.loc_heads = None

        if predict_scale:
            if decouple_head:
                self.scale_heads = nn.ModuleList(
                    [_make_head(1) for _ in range(self.head_out_dim)]
                )
                self.scale_head = None
            else:
                self.scale_head = _make_head(self.head_out_dim)
                self.scale_heads = None
        else:
            self.scale_head = None
            self.scale_heads = None

    def _project_slot(self, query: torch.Tensor, kind: str) -> torch.Tensor:
        if kind == 'loc':
            if self.decouple_head:
                return torch.cat([h(query) for h in self.loc_heads], dim=-1)
            return self.loc_head(query)
        if self.decouple_head:
            return torch.cat([h(query) for h in self.scale_heads], dim=-1)
        return self.scale_head(query)

    def _encode_decoder_pose(
        self,
        decoder_pose: torch.Tensor,
        decoder_pose_valid: Optional[torch.Tensor],
        num_targets: int,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Per-(frame, target) pose embedding ``[BT, G, C]`` added to the queries.

        Args:
            decoder_pose: ``[BT, G, decoder_pose_dim]`` current absolute pose of
                each target (identity 9d for a target that IS the reference
                frame, e.g. the robot base).
            decoder_pose_valid: ``[BT, G, decoder_pose_dim]`` bool; invalid scalar
                dimensions do not contribute. A fully invalid target contributes
                a zero embedding so its query falls back to
                target identity plus the time embedding.
            num_targets: expected ``G``.
        """
        if decoder_pose.ndim != 3 or decoder_pose.shape[1:] != (
            num_targets, self.decoder_pose_dim,
        ):
            raise ValueError(
                f'decoder_pose must be [BT, {num_targets}, '
                f'{self.decoder_pose_dim}], got {tuple(decoder_pose.shape)}'
            )
        BT = decoder_pose.shape[0]
        valid = (
            torch.ones_like(decoder_pose, dtype=torch.bool)
            if decoder_pose_valid is None
            else decoder_pose_valid.reshape(
                BT, num_targets, self.decoder_pose_dim,
            ).to(torch.bool)
        )
        pose_emb = self.decoder_pose_encoder(decoder_pose, valid).to(dtype=dtype)
        return torch.where(
            valid.any(dim=-1, keepdim=True), pose_emb, torch.zeros_like(pose_emb),
        )

    def _run_layers(self, ctx, query, mods=None):
        """Run the decoder stack on packed queries. ``mods(l)`` (optional) returns layer ``l``'s
        AdaLN as either a per-query tensor or a ``(per_interval, query_to_interval)`` pair."""
        for i, layer in enumerate(self.layers):
            mod, mod_index = None, None
            if mods is not None:
                mod = mods(i)
                if isinstance(mod, tuple):
                    mod, mod_index = mod
            query = layer(
                query, ctx['action_tokens'], ctx['state_tokens'], ctx['layout'],
                ctx['action_segments'], ctx['state_segments'], mod, mod_index,
            )
        return self.final_norm(query)

    def _prepare(self, action_tokens, action_step_timestamps, decoder_pose=None,
                 decoder_pose_valid=None, target_ids=None, state_tokens=None, query_valid=None,
                 layout=None):
        """Build packed queries and KV once (reused across flow-matching samples / ODE steps)."""
        intervals = action_tokens.shape[0]
        output_steps = action_step_timestamps.shape[-1]
        G = self.num_action_targets
        if output_steps == 0:
            action_step_timestamps = action_step_timestamps.new_zeros(intervals, 1)
            query_valid = torch.zeros(intervals, 1, 1, dtype=torch.bool)
        elif query_valid is None:
            query_valid = torch.ones(intervals, output_steps, 1, dtype=torch.bool)
        if layout is None:
            layout = ActionLayout(query_valid.expand(-1, -1, G), device=action_tokens.device)
        if target_ids is None:
            target_ids = self.target_emb.default_ids(G, action_tokens.device)[None].expand(intervals, -1, -1)
        target = self.target_emb(target_ids[layout.sequence_interval, layout.sequence_target])
        times = action_step_timestamps[layout.time_interval, layout.time_step]
        query = target[layout.sequence].to(action_tokens.dtype) + self.time_mlp(
            _sinusoidal_1d(times, dim=self.dim, theta_base=self.theta_base).to(action_tokens.dtype))[layout.query_time]
        if self.use_decoder_pose_encoding:
            pose = decoder_pose[layout.sequence_interval, layout.sequence_target, None]
            valid = None if decoder_pose_valid is None else decoder_pose_valid[
                layout.sequence_interval, layout.sequence_target, None]
            query = query + self._encode_decoder_pose(pose, valid, 1, query.dtype)[:, 0][layout.sequence]
        action_tokens = action_tokens[layout.intervals]
        state_tokens = None if state_tokens is None else state_tokens[layout.intervals]
        retained = len(layout.intervals)
        action_segments = Segments.uniform(retained, action_tokens.shape[1], action_tokens.device)
        state_segments = None if state_tokens is None else Segments.uniform(
            retained, state_tokens.shape[1], action_tokens.device)
        return dict(query=query, layout=layout, action_tokens=action_tokens, state_tokens=state_tokens,
                    action_segments=action_segments, state_segments=state_segments,
                    output_steps=output_steps, query_valid=query_valid, intervals=intervals)
