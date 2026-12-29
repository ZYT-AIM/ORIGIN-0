"""ORIGIN_0 observation tower. One shared 240x320 grid and a variable history."""
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

from ..layers import (
    CrossAttention,
    RMSNorm,
    RoPEND,
    SelfAttention,
    SinusoidalPEND,
    SwiGLU,
)
from ..helpers.packing import Rows, FrameLayout, Segments
from .proprio_encoder import ProprioEncoder
from .plucker_encoder import CameraPluckerEncoder
from .goal_point_encoder import GoalPointEncoder


class SpaceTimeEncoderLayer(nn.Module):
    """
    Spacetime Encoder Layer.

    Args:
        dim (int): Dimension of the input tensor.
        num_heads (int): Number of attention heads.
        head_dim (int): Dimension of each attention head. Defaults to 64.
        ffn_ratio (int): Ratio of FFN hidden dimension to input dimension. Defaults to 4.
        qkv_bias (bool): Whether to use bias in QKV projections. Defaults to True.
        proj_bias (bool): Whether to use bias in output projection. Defaults to True.
        ffn_bias (bool): Whether to use bias in FFN layers. Defaults to True.
        dropout (float): Dropout rate. Defaults to 0.0.
        eps (float): Epsilon value for numerical stability. Defaults to 1e-6.
        qk_norm (bool): Enable per-head RMSNorm on q/k inside every attention
            block of this module ("QK-norm"). Bounds the attention logits so a
            layer cannot sharpen its softmax indefinitely by growing
            ``||W_q|| ||W_k||``. Defaults to False, which is bit-identical to
            the un-normalised module (no extra parameters).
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
        self.temporal_attn = SelfAttention(
            dim=dim,
            num_heads=num_heads,
            head_dim=head_dim,
            qkv_bias=qkv_bias,
            proj_bias=proj_bias,
            dropout=dropout,
            qk_norm=qk_norm,
            eps=eps,
        )
        self.spatial_attn = SelfAttention(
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
        self.temporal_attn_norm = RMSNorm(dim, eps=eps)
        self.spatial_attn_norm = RMSNorm(dim, eps=eps)
        self.ffn_norm = RMSNorm(dim, eps=eps)

    def forward(self, state, kv, layout, kv_segments, rope, temporal_masks, frame_valid):
        cross = self.cross_attn(
            self.cross_attn_q_norm(state).flatten(0, 1),
            kv_flat=self.cross_attn_kv_norm(kv),
            query_segments=layout.query_segments, key_segments=kv_segments,
        ).reshape_as(state)
        state = state + cross * frame_valid[:, None, None]
        temporal = layout.temporal(state)
        temporal = temporal + self.temporal_attn(
            self.temporal_attn_norm(temporal), rope, is_causal=True,
            segments=layout.temporal_segments, segment_masks=temporal_masks,
        )
        state = layout.frames(temporal)
        state = state + self.spatial_attn(self.spatial_attn_norm(state))
        return state + self.ffn(self.ffn_norm(state))


class WorldTransformer(nn.Module):
    """Encode retained observations and restore their original frame positions."""
    def __init__(
        self,
        in_channels: int = 3,
        patch_size: Tuple[int, int] = (16, 16),
        num_state_tokens: int = 1024,
        hidden_dim: int = 1024,
        num_spacetime_encoder_layers: int = 6,
        num_heads: int = 16,
        head_dim: int = 64,
        ffn_ratio: int = 4,
        qkv_bias: bool = True,
        proj_bias: bool = True,
        ffn_bias: bool = True,
        dropout: float = 0.0,
        eps: float = 1e-6,
        qk_norm: bool = False,
        theta_base: float = 10000.0,
        max_time_positions: int = 1024,
        out_channels: int = 1024,
        proprio_encoder_config: Optional[Dict[str, Any]] = None,
        plucker_encoder_config: Optional[Dict[str, Any]] = None,
        goal_point_encoder_config: Optional[Dict[str, Any]] = None,
        text_dim: Optional[int] = None,
        use_temporal_attn_frame_mask: bool = False,
        num_view_embeddings: Optional[int] = None,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.num_state_tokens = num_state_tokens
        self.hidden_dim = hidden_dim
        self.out_channels = out_channels
        self.use_temporal_attn_frame_mask = bool(use_temporal_attn_frame_mask)

        self.patch_embed = nn.Conv2d(
            in_channels,
            hidden_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )
        # RoPE for attention (relative position encoding)
        self.rope_1d = RoPEND(
            dim=head_dim,
            max_shape=(max_time_positions,),
            theta_base=theta_base,
        )
        # Sinusoidal absolute position encoding for vision tokens (2D)
        self.sinusoidal_pe_2d = SinusoidalPEND(
            dim=hidden_dim,
            max_shape=(3840 // patch_size[0], 3840 // patch_size[1]),  # Max patches
            theta_base=theta_base,
            normalize=False,
        )
        self.vision_encoder_final_norm = RMSNorm(hidden_dim, eps=eps)
        self.state_tokens = nn.Parameter(torch.Tensor(1, num_state_tokens, hidden_dim))
        nn.init.orthogonal_(self.state_tokens[0])
        self.spacetime_encoder_layers = nn.ModuleList([
            SpaceTimeEncoderLayer(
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
            for _ in range(num_spacetime_encoder_layers)
        ])
        self.spacetime_encoder_final_norm = RMSNorm(hidden_dim, eps=eps)
        self.projector = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim, bias=False),
            nn.LayerNorm(hidden_dim, eps=eps),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim, bias=False),
            nn.LayerNorm(hidden_dim, eps=eps),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_channels, bias=False),
            nn.LayerNorm(out_channels, eps=eps),
        )

        self.vision_modality_emb = nn.Parameter(torch.empty(1, 1, hidden_dim))
        nn.init.trunc_normal_(self.vision_modality_emb, std=0.02)
        if num_view_embeddings:
            self.view_emb = nn.Embedding(int(num_view_embeddings), hidden_dim)
            nn.init.trunc_normal_(self.view_emb.weight, std=0.02)
        else:
            self.view_emb = None

        if proprio_encoder_config is not None:
            proprio_hidden = proprio_encoder_config.get('hidden_dim', hidden_dim)
            assert proprio_hidden == hidden_dim, (
                f'proprio_encoder hidden_dim ({proprio_hidden}) must equal '
                f'WorldTransformer hidden_dim ({hidden_dim}) so proprio tokens '
                f'can be concatenated with vision.'
            )
            self.proprio_encoder = ProprioEncoder(**proprio_encoder_config)
            # Modality embedding added before concat so the spacetime cross-attn
            # can tell vision / SD Map / proprio tokens apart.
            self.proprio_modality_emb = nn.Parameter(torch.empty(1, 1, hidden_dim))
            nn.init.trunc_normal_(self.proprio_modality_emb, std=0.02)
        else:
            self.proprio_encoder = None
            self.proprio_modality_emb = None
        if plucker_encoder_config is not None:
            plucker_hidden = plucker_encoder_config.get('hidden_dim', hidden_dim)
            assert plucker_hidden == hidden_dim, (
                f'plucker_encoder hidden_dim ({plucker_hidden}) must equal '
                f'WorldTransformer hidden_dim ({hidden_dim}) so the Plücker '
                f'embedding can be added to the vision tokens.'
            )
            # Default the patch grid to the vision patch_size so tokens align 1:1.
            plucker_encoder_config = {
                'patch_size': patch_size,
                **plucker_encoder_config,
            }
            self.plucker_encoder = CameraPluckerEncoder(**plucker_encoder_config)
        else:
            self.plucker_encoder = None
        if goal_point_encoder_config is not None:
            goal_hidden = int(goal_point_encoder_config.get(
                "hidden_dim", hidden_dim,
            ))
            if goal_hidden != hidden_dim:
                raise ValueError(
                    f"goal-point hidden_dim {goal_hidden} != {hidden_dim}"
                )
            self.goal_point_encoder = GoalPointEncoder(
                **goal_point_encoder_config,
            )
            self.goal_point_modality_emb = nn.Parameter(
                torch.empty(1, 1, hidden_dim)
            )
            nn.init.trunc_normal_(self.goal_point_modality_emb, std=0.02)
        else:
            self.goal_point_encoder = None
            self.goal_point_modality_emb = None
        if text_dim is not None:
            self.text_embedding = nn.Sequential(
                nn.Linear(int(text_dim), hidden_dim),
                nn.GELU(approximate="tanh"),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.text_modality_emb = nn.Parameter(
                torch.empty(1, 1, hidden_dim)
            )
            nn.init.trunc_normal_(self.text_modality_emb, std=0.02)
        else:
            self.text_embedding = None
            self.text_modality_emb = None
        # Populated per-forward with detached injection-magnitude stats for logging.
        self._plucker_inject_stats = None

    def _encode_vision_tokens(self, video, camera_intrinsics, camera_extrinsics,
                              camera_valid, view_valid, view_ids):
        B, T, V, C, H, W = video.shape
        rows = Rows(view_valid.bool(), device=video.device)
        pixels = rows.gather(video)
        patch_embed = self.patch_embed(pixels)
        patch_embed = patch_embed.reshape(len(rows.execute), self.hidden_dim, -1).transpose(1, 2)

        ph, pw = self.patch_size
        num_patches_h = H // ph
        num_patches_w = W // pw
        num_vision_tokens = num_patches_h * num_patches_w
        vision_tokens = self.vision_encoder_final_norm(patch_embed)
        pos_encoding_2d = self.sinusoidal_pe_2d(
            actual_shape=(num_patches_h, num_patches_w), device=video.device)
        pos_encoding_2d = pos_encoding_2d.reshape(1, num_vision_tokens, self.hidden_dim)
        vision_tokens = vision_tokens + pos_encoding_2d.to(dtype=vision_tokens.dtype)

        # ---- Always apply vision_modality_emb (even for video-only models) ----
        vision_tokens = vision_tokens + self.vision_modality_emb.to(dtype=vision_tokens.dtype)
        if self.view_emb is not None:
            if view_ids is None:
                view_ids = torch.arange(V, device=vision_tokens.device).expand(B, V)
            ids = view_ids.to(device=vision_tokens.device, dtype=torch.long)
            ids = ids[:, None, :].expand(B, T, V).reshape(B * T * V)
            vision_tokens = vision_tokens + self.view_emb(ids[rows.execute]).to(
                dtype=vision_tokens.dtype,
            )[:, None, :]

        # ---- Optional Plücker camera injection (per-patch, per-view, additive) ----
        if (self.plucker_encoder is not None and camera_intrinsics is not None
                and camera_extrinsics is not None):
            cam_valid_bt_v = (
                rows.gather(camera_valid)[:, None]
                if camera_valid is not None
                else torch.zeros(len(rows.execute), 1, dtype=torch.bool, device=video.device)
            )
            plucker_tokens = self.plucker_encoder(
                rows.gather(camera_intrinsics)[:, None],
                rows.gather(camera_extrinsics)[:, None],
                cam_valid_bt_v, H, W,
            ).to(dtype=vision_tokens.dtype)  # (B*T*V, N_v, hidden)
            vision_tokens = vision_tokens + plucker_tokens
        return vision_tokens, rows

    def _encode_text_tokens(
        self,
        text_context: Optional[torch.Tensor],
        text_context_mask: Optional[torch.Tensor],
        batch_size: int,
        num_frames: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        if self.text_embedding is None or text_context is None:
            return None
        if text_context_mask is None:
            raise ValueError("text_context_mask is required with text_context")
        if text_context.ndim != 4:
            raise ValueError(
                f"text_context must be [B,T,L,D], got {tuple(text_context.shape)}"
            )
        if text_context.shape[:2] != (batch_size, num_frames):
            raise ValueError(
                "text_context leading shape must match video: "
                f"expected {(batch_size, num_frames)}, got {tuple(text_context.shape[:2])}"
            )
        if text_context_mask.shape != text_context.shape[:3]:
            raise ValueError(
                "text_context_mask must be [B,T,L], got "
                f"{tuple(text_context_mask.shape)} for context {tuple(text_context.shape)}"
            )
        B, T, L, D = text_context.shape
        tokens = self.text_embedding(
            text_context.to(device=device, dtype=dtype).reshape(B * T, L, D)
        )
        tokens = tokens + self.text_modality_emb.to(dtype=tokens.dtype)
        valid = text_context_mask.to(device=device, dtype=torch.bool).reshape(B * T, L)
        return tokens, valid

    def forward(self, *, video, camera_intrinsics, camera_extrinsics,
                camera_valid, view_valid, view_ids, encoder_pose, encoder_pose_valid,
                encoder_pose_target_ids, video_timestamps, text_context, text_context_mask):
        B, T, V = video.shape[:3]
        device = self.state_tokens.device
        # Flatten only real images. Keep the original sample/frame order throughout.
        available = view_valid.cpu().any(-1)
        layout = FrameLayout(available, self.num_state_tokens, device=device)
        M = len(layout.execute)
        frame_valid = layout.gather(available.to(device))
        original_to_packed = torch.zeros(B * T, dtype=torch.long, device=device)
        original_to_packed[layout.execute] = torch.arange(M, device=device)
        tokens, views = self._encode_vision_tokens(
            video, camera_intrinsics, camera_extrinsics, camera_valid, view_valid, view_ids)
        retained = len(views.index)
        parts = [tokens[:retained].flatten(0, 1)]
        idx = original_to_packed[views.execute // V]
        owners = [idx[:retained, None].expand(-1, tokens.shape[1]).flatten()]
        graph_zero = self.state_tokens.sum() * 0

        def per_frame(x):
            return None if x is None else layout.gather(x)[:, None]
        def per_sample(x):
            return None if x is None else x[layout.owner]
        def append(tokens, valid=None):
            nonlocal graph_zero
            valid = frame_valid[:, None].expand(tokens.shape[:2]) if valid is None else valid & frame_valid[:, None]
            parts.append(tokens[valid])
            owners.append(torch.arange(M, device=device)[:, None].expand_as(valid)[valid])
            graph_zero = graph_zero + tokens.sum()*0

        # No navigation target is supplied. Its learned padding token still
        # participates in every frame's attention, before language and pose.
        point = self.state_tokens.new_zeros((M, self.goal_point_encoder.in_dim))
        goal = self.goal_point_encoder(point, is_pad=torch.ones_like(point, dtype=torch.bool))
        append(goal[:, None] + self.goal_point_modality_emb.to(dtype=goal.dtype))
        text = self._encode_text_tokens(per_frame(text_context), per_frame(text_context_mask),
            M, 1, device, self.state_tokens.dtype)
        if text is not None:
            append(*text)
        proprio, valid = self.proprio_encoder(layout.gather(encoder_pose),
            layout.gather(encoder_pose_valid), per_sample(encoder_pose_target_ids))
        append(proprio + self.proprio_modality_emb.to(dtype=proprio.dtype), valid)
        kv = torch.cat(parts)
        owner = torch.cat(owners)
        lengths = torch.bincount(owner, minlength=M)
        empty = (lengths == 0).nonzero().flatten()
        kv = torch.cat([kv, kv.new_zeros(len(empty), self.hidden_dim)]) + graph_zero
        owner = torch.cat([owner, empty])
        kv = kv[owner.argsort(stable=True)]
        kv_segments = Segments(lengths.clamp_min(1))
        if video_timestamps is None:
            rope = self.rope_1d.get_freqs_cis(actual_shape=(T,), device=device)[layout.time]
        else:
            times = video_timestamps.expand(B, T)
            rope = self.rope_1d.get_freqs_cis_from_positions(layout.gather(times), device=device)
        rope = layout.temporal(rope[:, None].expand(-1, self.num_state_tokens, -1))
        temporal_masks = None
        state = self.state_tokens.expand(M, -1, -1)
        for i, layer in enumerate(self.spacetime_encoder_layers):
            state = layer(
                state, kv, layout, kv_segments, rope, temporal_masks, frame_valid,
            )
        state = self.projector(self.spacetime_encoder_final_norm(state))
        return layout.restore(state)
