"""Flow matching with a zero initial state and Euler integration."""
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..helpers.time import _sinusoidal_1d
from .action_decoder import ActionDecoder


def _shift_sigma(u, shift):
    return shift * u / (1 + (shift - 1) * u)


class FlowMatchingActionDecoder(ActionDecoder):
    decoder_type = 'flow_matching'

    def __init__(
        self,
        *args,
        prediction_type: str = 'x0',
        x0_min_denom: float = 0.1,
        time_schedule: str = 'shift',
        time_shift: float = 5.0,
        num_inference_steps: int = 10,
        zero_init_action_input: bool = True,
        **kwargs,
    ):
        kwargs['predict_scale'] = False
        kwargs.pop('min_scale', None)
        super().__init__(*args, **kwargs)
        if prediction_type != 'x0':
            raise ValueError('ORIGIN_0 supports prediction_type="x0" only')
        if time_schedule not in ('shift', 'beta'):
            raise ValueError(f'time_schedule must be shift|beta, got {time_schedule}')
        self.prediction_type = prediction_type
        self.x0_min_denom = float(x0_min_denom)
        self.time_schedule = time_schedule
        self.time_shift = float(time_shift)
        self.num_inference_steps = int(num_inference_steps)
        dim, L = self.dim, self.num_action_decoder_layers
        self.action_input = nn.Linear(self.action_dim, dim)
        if zero_init_action_input:
            nn.init.zeros_(self.action_input.weight)
            nn.init.zeros_(self.action_input.bias)
        self.flow_time_mlp = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.flow_adaln_proj = nn.Linear(dim, L * 4 * 3 * dim)
        nn.init.zeros_(self.flow_adaln_proj.weight)
        nn.init.zeros_(self.flow_adaln_proj.bias)

    def _inference_grid(self, steps, device):
        i = torch.arange(steps + 1, device=device, dtype=torch.float32)
        if self.time_schedule == 'shift':
            u = 1.0 - i / steps
            t = 1.0 - _shift_sigma(u, self.time_shift)
        else:
            t = i / steps
        t[0], t[-1] = 0.0, 1.0
        return t

    def _modulations(self, flow_time, ctx):
        """Per-layer per-query AdaLN closure from per-interval tau ``[I]``."""
        layout = ctx['layout']
        dtype = ctx['query'].dtype
        t_raw = self.flow_time_mlp(
            _sinusoidal_1d(flow_time * 1000.0, dim=self.dim, theta_base=self.theta_base).to(dtype))
        raw = self.flow_adaln_proj(F.silu(t_raw)).view(-1, self.num_action_decoder_layers, 4, 3, self.dim)
        q_interval = layout.sequence_interval[layout.sequence]
        # Per-interval modulation + index; the per-query gather happens inside the decoder layer.
        return lambda i: (raw[:, i], q_interval)

    def _pack(self, x, ctx):
        """Dense ``[I, K, G, D]`` -> packed ``[N, D]`` in the layout's query order."""
        K = ctx['layout'].rows.shape[-1]
        if x.shape[1] < K:
            x = F.pad(x, (0, 0, 0, 0, 0, K - x.shape[1]))
        return ctx['layout'].rows.gather(x[:, :K].permute(0, 2, 1, 3))

    def _unpack(self, x, ctx, fill=0.0):
        return ctx['layout'].restore(x, fill)[:, :ctx['output_steps']]

    def _pass(self, x, flow_time, ctx):
        query = ctx['query'] + self.action_input(self._pack(x, ctx).to(ctx['query'].dtype))
        hidden = self._run_layers(ctx, query, self._modulations(flow_time, ctx))
        return self._unpack(self._project_slot(hidden, 'loc'), ctx)

    def _velocity(self, out, x, flow_time):
        denom = (1.0 - flow_time).clamp_min(self.x0_min_denom)[:, None, None, None]
        return (out.float() - x.float()) / denom

    @staticmethod
    def _initial_x(shape, device, cont, sample_noise=False):
        init = torch.randn if sample_noise else torch.zeros
        return torch.where(cont, init(shape, device=device, dtype=torch.float32), 0.0)

    def forward(self, action_tokens, action_step_timestamps, decoder_pose=None, decoder_pose_valid=None,
                target_ids=None, state_tokens=None, query_valid=None, layout=None,
                dim_valid=None, num_inference_steps=None, sample_noise=False) -> Dict[str, torch.Tensor]:
        ctx = self._prepare(action_tokens, action_step_timestamps, decoder_pose, decoder_pose_valid,
                            target_ids, state_tokens, query_valid, layout)
        I, K = ctx['intervals'], ctx['output_steps']
        G, D = self.num_action_targets, self.action_dim
        device = action_tokens.device
        cont = torch.ones(I, K, G, D, dtype=torch.bool, device=device) if dim_valid is None else \
            dim_valid.to(device=device, dtype=torch.bool).expand(I, K, G, D).clone()
        x = self._initial_x((I, K, G, D), device, cont, sample_noise)
        grid = self._inference_grid(num_inference_steps or self.num_inference_steps, device)
        for s in range(len(grid) - 1):
            ft = grid[s].expand(I)
            out = self._pass(x, ft, ctx)
            x = torch.where(cont, x + (grid[s + 1] - grid[s]) * self._velocity(out, x, ft), 0.0)
        return {'loc': x.to(action_tokens.dtype)}
