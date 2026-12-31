"""Original-index layouts shared by frame, interval and action computation."""

from contextlib import contextmanager
from contextvars import ContextVar

import torch
from torch.nn import functional as F


_varlen_kernel = ContextVar("varlen_kernel", default=None)


@contextmanager
def packed_flash_attention():
    try:
        from flash_attn import flash_attn_varlen_func
    except ImportError as exc:
        raise RuntimeError("LIBERO-Plus CUDA inference requires FlashAttention 2") from exc
    token = _varlen_kernel.set(flash_attn_varlen_func)
    try:
        yield
    finally:
        _varlen_kernel.reset(token)


class Segments:
    """Nonempty lengths with offsets on the attention device."""

    def __init__(self, lengths, device=None):
        self.lengths = tuple(lengths.tolist())
        self.maximum = max(self.lengths)
        self.cu = F.pad(lengths.cumsum(0, dtype=torch.int32), (1, 0)).to(
            device=device or lengths.device, non_blocking=True)

    @classmethod
    def uniform(cls, count, length, device):
        """Equal-length segments: the layout is known without a host transfer."""
        segments = cls.__new__(cls)
        segments.lengths = (length,) * count
        segments.maximum = length
        segments.cu = torch.arange(0, (count + 1) * length, length,
                                   device=device, dtype=torch.int32)
        return segments


def attention(q, k, v, query, keys, *, causal=False, dropout=0.0, masks=None):
    """Same projected tokens; dispatch only the attention kernel."""
    kernel = _varlen_kernel.get()
    if kernel is not None and masks is None and q.is_cuda and q.dtype in (torch.float16, torch.bfloat16):
        return kernel(q, k, v, query.cu, keys.cu, query.maximum, keys.maximum,
                      dropout_p=dropout, causal=causal, deterministic=False)
    result = []
    qi = ki = i = 0
    while i < len(query.lengths):
        nq, nk = query.lengths[i], keys.lengths[i]
        mask = None if masks is None else masks[i]
        j = i + 1
        # State slots of one sample share a mask: one batched SDPA call.
        while (j < len(query.lengths) and query.lengths[j] == nq
               and keys.lengths[j] == nk and (masks is None or masks[j] is mask)):
            j += 1
        batch = j-i
        out = F.scaled_dot_product_attention(
            q[qi:qi+batch*nq].reshape(batch, nq, *q.shape[1:]).transpose(1,2),
            k[ki:ki+batch*nk].reshape(batch, nk, *k.shape[1:]).transpose(1,2),
            v[ki:ki+batch*nk].reshape(batch, nk, *v.shape[1:]).transpose(1,2),
            attn_mask=mask, is_causal=causal and masks is None, dropout_p=dropout,
        )
        result.append(out.transpose(1,2).reshape(batch*nq, *q.shape[1:]))
        qi += batch*nq
        ki += batch*nk
        i = j
    return torch.cat(result)


class Rows:
    """Gather leading dimensions; one dummy row keeps empty-rank hooks alive."""

    def __init__(self, valid, device=None):
        self.shape = valid.shape
        device = device or valid.device
        self.host_index = valid.cpu().flatten().nonzero().flatten()
        self.host_execute = self.host_index if self.host_index.numel() else self.host_index.new_zeros(1)
        self.index = self.host_index.to(device=device, non_blocking=True)
        self.execute = self.index if self.host_index.numel() else self.host_execute.to(device=device, non_blocking=True)

    def gather(self, x):
        flat = x.flatten(0, len(self.shape)-1)
        if flat.shape[0] == 0:
            return x.new_zeros((1, *flat.shape[1:])) + x.sum()*0
        return flat[self.execute]

    def restore(self, x, fill=0):
        out = x.new_full((self.shape.numel(), *x.shape[1:]), fill)
        if self.index.numel():
            out = out.index_copy(0, self.index, x)
        else:
            out = out + x.sum() * 0
        return out.reshape(*self.shape, *x.shape[1:])

    def apply(self, module, *inputs, prediction_dt=None):
        """Run ``module`` on retained rows only, then restore dense outputs.

        The modules take a leading (rows, time) pair and return ``{'loc', 'scale'?}``.
        Scatter fillers keep ``scale`` positive so downstream math stays finite.
        """
        extra = {} if prediction_dt is None else {
            'prediction_dt': self.gather(prediction_dt)[:, None]}
        out = module(*[self.gather(x)[:, None] for x in inputs], **extra)
        return {key: self.restore(value[:, 0], fill=1 if key == 'scale' else 0)
                for key, value in out.items()}


class ActionLayout:
    """Causal target prefixes, with cross-attention sharing interval KV."""

    def __init__(self, needed, device=None):
        device = device or needed.device
        needed = needed.cpu()
        intervals, steps, targets = needed.shape
        positions = torch.arange(steps, device=needed.device)
        requested = torch.where(needed.permute(0, 2, 1), positions + 1, 0).amax(-1)
        self.rows = Rows(positions < requested[..., None], device=device)
        # Derive the executed lengths from the rows themselves, so an empty
        # rank's dummy row is counted like any other retained query.
        executed = self.rows.host_execute
        lengths = torch.bincount(executed // steps,
                                 minlength=intervals * targets).view(intervals, targets)
        interval = executed // (targets * steps)
        step = executed % steps
        self.sequence_index = (lengths.flatten() > 0).nonzero().flatten()
        self.sequence_interval = self.sequence_index // targets
        self.sequence_target = self.sequence_index % targets
        time_rows = Rows(positions < lengths.amax(-1, keepdim=True))
        self.time_interval = time_rows.execute // steps
        self.time_step = time_rows.execute % steps
        time_index = torch.zeros(intervals * steps, device=needed.device, dtype=torch.long)
        time_index[time_rows.execute] = torch.arange(len(time_rows.execute), device=needed.device)
        self.query_time = time_index[interval * steps + step]
        self.self_segments = Segments(lengths.flatten()[self.sequence_index], device=device)
        self.intervals = (lengths.sum(-1) > 0).nonzero().flatten()
        self.cross_segments = Segments(lengths.sum(-1)[self.intervals], device=device)
        self.sequence = torch.repeat_interleave(
            torch.arange(len(self.sequence_index), device=needed.device),
            lengths.flatten()[self.sequence_index], output_size=len(self.rows.execute),
        )
        for name in ('sequence_index', 'sequence_interval', 'sequence_target',
                     'time_interval', 'time_step', 'query_time', 'intervals', 'sequence'):
            setattr(self, name, getattr(self, name).to(device=device, non_blocking=True))

    def restore(self, x, fill=0):
        return self.rows.restore(x, fill).permute(0, 2, 1, 3)


class FrameLayout(Rows):
    """Cached frame-major / (sample,state-slot,time) permutations."""

    def __init__(self, valid, state_slots, device=None):
        device = device or valid.device
        super().__init__(valid, device=device)
        batch, time = valid.shape
        self.owner = self.host_execute // time
        self.time = self.host_execute % time
        slot = torch.arange(state_slots)
        order = self.owner[:, None] * (state_slots * time) + slot * time + self.time[:, None]
        self.temporal_order = order.flatten().argsort()
        self.frame_order = self.temporal_order.argsort()
        counts = torch.bincount(self.owner, minlength=batch)
        self.sample_lengths = tuple(counts.tolist())
        self.temporal_segments = Segments(counts[counts > 0].repeat_interleave(state_slots), device=device)
        self.query_segments = Segments.uniform(len(self.execute), state_slots, device)
        for name in ('owner', 'time', 'temporal_order', 'frame_order'):
            setattr(self, name, getattr(self, name).to(device=device, non_blocking=True))

    def temporal(self, x):
        return x.flatten(0, 1)[self.temporal_order]

    def frames(self, x):
        return x[self.frame_order].reshape(len(self.execute), -1, x.shape[-1])
