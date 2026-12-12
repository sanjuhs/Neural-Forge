"""Byte-level causal delay network with a quantized forward pass."""
from dataclasses import asdict, dataclass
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
    legacy: bool = False
    tied: bool = False
    layer_shifts: tuple[int, ...] = ()

    def __post_init__(self):
        if self.width not in (32, 64, 128, 256, 512) or not 1 <= self.depth <= 8 or self.bits not in (2, 4):
            raise ValueError("unsupported design")
        if self.legacy and (self.tied or self.layer_shifts):
            raise ValueError("the original pilot has no tying or shift overrides")
        if self.layer_shifts and (len(self.layer_shifts) != self.depth or
                                  any(type(k) is not int or abs(k) > 2 for k in self.layer_shifts)):
            raise ValueError("supply one shift in [-2, 2] per layer")

    @classmethod
    def from_record(cls, record):
        """Original four-field checkpoints predate the projected mixer."""
        params = {"legacy": True, **record}
        if "layer_shifts" in params:
            params["layer_shifts"] = tuple(params["layer_shifts"])
        return cls(**params)

    def record(self):
        if self.legacy:
            return dict(width=self.width, depth=self.depth, bits=self.bits, dilated=self.dilated)
        return asdict(self)

    @property
    def delays(self):
        return [2**i if self.dilated else 1 for i in range(self.depth)]

    @property
    def scale(self):
        """Original fan-in power-of-two weight divisor for the input projection."""
        return 2 ** (round(math.log2(math.sqrt(2*self.width))) + self.bits - 2)

    @property
    def layer_scales(self):
        """One pair of input/output projection divisors per layer, fixed at export."""
        down = 2 ** (round(math.log2(math.sqrt(self.width))) + self.bits - 2)
        return [(self.scale, int(down * 2**k)) for k in self.layer_shifts or (0,)*self.depth]

    def estimate(self):
        w, n = self.width, self.depth
        body = (2 if self.legacy else 3) * w * w * n
        rom = (257 if self.tied else 513) * w + body * self.bits // 8
        state = sum(self.delays) * w
        # Ring storage, two int8 vectors, one int32 scratch row, 256 int32 logits.
        ram = state + 6*w + 4*256
        costs = dict(delay_bytes=state, head_products=256*w, mixer_terms=body)
        if self.legacy:
            return dict(screen(rom, ram), **costs)
        rom += 256  # Signed bias. Design shifts are hardwired.
        banks = screen(rom, ram)["rom_banks"]
        # Stripe x32 reads. Each bank needs ten clocks before reuse. Restart
        # the pipeline for embedding, each projection, readout and bias.
        stride = math.ceil(10 / banks)
        phases = 2*n + 3
        # One engine consumes 16 ternary, 8 int4 or 4 int8 weights per issue.
        # Read every input row again for each dot via one x32 SRAM port.
        # No ROM/SRAM overlap, residual reads and ring writes charged separately.
        parts = {
            "rom": stride * (w//4 + body*self.bits//32 + 256*w//4 + 256//4) + 9*phases,
            "sram": (body + 256*w)//4 + (1 + 4*n)*w//4 + 256,
            "retire": 2*n*w + 256,
            "control": 1024,
        }
        return dict(screen(rom, ram, sum(parts.values())), **costs, cycle_parts=parts)


def quantize(x, bound, scale, *, weight=False):
    """Clipped forward codes. Pass weight gradients through rounding AND clipping."""
    z = x * scale
    clipped = z.clamp(-bound, bound)
    grad = z if weight else clipped
    return (clipped.round().detach() + (grad - grad.detach())) / scale


class DelayNet(nn.Module):
    def __init__(self, design):
        super().__init__()
        self.design = design
        w = design.width
        self.embedding = nn.Parameter(torch.randn(257, w) * 0.45)
        self.layers = nn.ParameterList([
            nn.Parameter(torch.randn(w, 2*w) / math.sqrt(2*w)) for _ in design.delays
        ])
        self.head = None if design.tied else nn.Parameter(torch.randn(256, w) / math.sqrt(w))
        self.down = nn.ParameterList()
        self.bias = None
        if not design.legacy:
            self.down.extend(nn.Parameter(torch.randn(w, w) / math.sqrt(w)) for _ in design.delays)
            self.bias = nn.Parameter(torch.zeros(256))
        self.limit = 2**(design.bits - 1) - 1

    def forward(self, tokens):
        d = self.design

        def weight(p, bound, scale):
            return quantize(p, bound, scale, weight=not d.legacy)

        table = weight(self.embedding, 127, 32)
        x = F.embedding(tokens, table)
        for i, (lag, layer) in enumerate(zip(d.delays, self.layers)):
            up, down = d.layer_scales[i]
            prev = F.pad(x, (0, 0, lag, 0))[:, :x.size(1)]
            h = F.linear(torch.cat((x, prev), -1), weight(layer, self.limit, up))
            delta = F.leaky_relu(h, negative_slope=0.25)
            if not d.legacy:
                # A signed post-activation projection can correct either way.
                delta = F.linear(quantize(delta, 127, 32), weight(self.down[i], self.limit, down))
            x = quantize(x + delta, 127, 32)
        # Tied lookup bytes are interpreted as Q5 for input and Q8 for output.
        head = table[:256] / 8 if d.tied else weight(self.head, 127, 256)
        bias = None if d.legacy else weight(self.bias, 127, 32)
        return F.linear(x, head, bias)
