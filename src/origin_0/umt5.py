"""Inference-only Wan UMT5-XXL, with the original state keys and BF16 op order.

Adapted from the Wan text encoder used by ORIGIN_0 (ca97dcd45).
The released encoder has separate relative biases per block and unscaled QK.
"""

import math

import torch
from torch import nn


class T5Norm(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x):
        scale = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        return self.weight * (x * scale).to(self.weight.dtype)


class T5Attention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.q = nn.Linear(width, width, bias=False)
        self.k = nn.Linear(width, width, bias=False)
        self.v = nn.Linear(width, width, bias=False)
        self.o = nn.Linear(width, width, bias=False)

    def forward(self, x, bias):
        b, length, width = x.shape
        shape = (b, length, self.heads, width // self.heads)
        q, k, v = self.q(x).view(shape), self.k(x).view(shape), self.v(x).view(shape)
        score = torch.einsum("binc,bjnc->bnij", q, k) + bias
        weights = torch.softmax(score.float(), dim=-1).type_as(score)
        out = torch.einsum("bnij,bjnc->binc", weights, v)
        return self.o(out.reshape(b, length, width))


class T5FeedForward(nn.Module):
    def __init__(self, width, hidden):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(width, hidden, bias=False))
        self.fc1 = nn.Linear(width, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, width, bias=False)

    def forward(self, x):
        # Fused GELU changes rounding relative to the original BF16 expression.
        y = self.gate(x)
        gate = 0.5 * y * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) *
                                           (y + 0.044715 * y.pow(3.0))))
        return self.fc2(self.fc1(x) * gate)


def relative_buckets(length, device):
    pos = torch.arange(length, device=device)
    delta = pos.unsqueeze(0) - pos.unsqueeze(1)
    distance = delta.abs()
    # 16 buckets per direction, exact distances 0..7, logarithmic to 128.
    large = 8 + (torch.log(distance.float().clamp_min(8) / 8) / math.log(16) * 8).long()
    return (delta > 0).long() * 16 + torch.where(distance < 8, distance, large.clamp_max(15))


class T5Block(nn.Module):
    def __init__(self, width, heads, hidden):
        super().__init__()
        self.norm1 = T5Norm(width)
        self.attn = T5Attention(width, heads)
        self.norm2 = T5Norm(width)
        self.ffn = T5FeedForward(width, hidden)
        self.pos_embedding = nn.Module()
        self.pos_embedding.embedding = nn.Embedding(32, heads)

    def forward(self, x, mask, buckets):
        pos = self.pos_embedding.embedding(buckets).permute(2, 0, 1)
        bias = pos.unsqueeze(0).expand(x.shape[0], -1, -1, -1).contiguous()
        bias.masked_fill_(~mask[:, None, None, :], torch.finfo(x.dtype).min)
        x = x + self.attn(self.norm1(x), bias)
        return x + self.ffn(self.norm2(x))


class WanTextEncoder(nn.Module):
    def __init__(self, vocab=256384, width=4096, heads=64, hidden=10240, layers=24):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab, width)
        self.blocks = nn.ModuleList(T5Block(width, heads, hidden) for _ in range(layers))
        self.norm = T5Norm(width)

    def forward(self, ids, mask):
        x = self.token_embedding(ids)
        buckets = relative_buckets(ids.shape[1], ids.device)
        for block in self.blocks:
            x = block(x, mask, buckets)
        return self.norm(x)
