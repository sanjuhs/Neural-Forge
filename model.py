"""Byte-level causal delay network with a quantized forward pass."""
from dataclasses import dataclass
import math

import torch
from torch import nn
import torch.nn.functional as F

from budget import screen


@dataclass(frozen=True)
class Design:
    width: int
    depth: int
    bits: int
    dilated: bool

    def __post_init__(self):
        if self.width not in (32, 64, 128, 256, 512) or not 1 <= self.depth <= 8 or self.bits not in (2, 4):
            raise ValueError("unsupported design")

    @property
    def delays(self):
        return [2**i if self.dilated else 1 for i in range(self.depth)]

    def estimate(self):
        w = self.width
        # Signed int8 embedding with BOS, int8 head and densely packed mixer codes.
        body = 2 * w * w * self.depth
        rom = (257 + 256) * w + body * self.bits // 8
        # Delay rings, input and output rows, one int32 scratch row and logits.
        state = sum(self.delays) * w
        return dict(screen(rom, state + 6*w + 4*256),
                    delay_bytes=state, head_products=256*w, mixer_terms=body)


def quantize(x, bound, scale):
    """Symmetric rounding with a straight-through gradient in range."""
    z = (x * scale).clamp(-bound, bound)
    return (z.round().detach() + (z - z.detach())) / scale


class DelayNet(nn.Module):
    def __init__(self, design):
        super().__init__()
        self.design = design
        w = design.width
        self.embedding = nn.Parameter(torch.randn(257, w) * 0.45)
        self.layers = nn.ParameterList([
            nn.Parameter(torch.randn(w, 2*w) / math.sqrt(2*w)) for _ in design.delays
        ])
        self.head = nn.Parameter(torch.randn(256, w) / math.sqrt(w))
        self.limit = 2**(design.bits - 1) - 1
        self.scale = 2**(round(math.log2(math.sqrt(2*w))) + design.bits - 2)
        self.head_scale = 256

    def forward(self, tokens):
        x = F.embedding(tokens, quantize(self.embedding, 127, 32))
        for lag, layer in zip(self.design.delays, self.layers):
            prev = F.pad(x, (0, 0, lag, 0))[:, :x.size(1)]
            h = F.linear(torch.cat((x, prev), -1), quantize(layer, self.limit, self.scale))
            x = quantize(x + F.leaky_relu(h, negative_slope=0.25), 127, 32)
        return F.linear(x, quantize(self.head, 127, self.head_scale))
