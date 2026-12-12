"""Causal byte-pair student, with compact multi-query attention for decoding."""
from dataclasses import dataclass
import math

import torch
from torch import nn
import torch.nn.functional as F


@dataclass(frozen=True)
class Config:
    vocab: int = 2048
    width: int = 256
    depth: int = 5
    heads: int = 8
    kv_dim: int = 16
    ff: int = 1024
    context: int = 128
    bits: int = 2
    embed_bits: int = 4
    attention_bits: int | None = None
    down_bits: int | None = None

    def __post_init__(self):
        if any(b not in (None, 2, 4) for b in (self.attention_bits, self.down_bits)):
            raise ValueError("Unsupported mixed precision")
        if self.bits not in (2, 4) or self.embed_bits not in (2, 4, 8):
            raise ValueError("Invalid weight precision")
        if min(self.vocab, self.width, self.depth, self.heads, self.kv_dim, self.ff, self.context) < 1:
            raise ValueError("Dimensions must be positive")
        if self.width % 4 or self.ff % 4 or self.kv_dim % 4:
            raise ValueError("Packed rows need widths divisible by four")

    def matrices(self):
        """Row-major matrices in deployment order, with the tied table stored once."""
        yield "table", self.vocab, self.width, self.embed_bits
        for i in range(self.depth):
            yield f"blocks.{i}.qkv", (self.heads+2)*self.kv_dim, self.width, self.attention_bits or self.bits
            yield f"blocks.{i}.out", self.width, self.heads*self.kv_dim, self.attention_bits or self.bits
            yield f"blocks.{i}.up", self.ff, self.width, self.bits
            yield f"blocks.{i}.down", self.width, self.ff, self.down_bits or self.bits

    def budget(self, tokenizer_bytes):
        if not isinstance(tokenizer_bytes, int) or tokenizer_bytes < 0:
            raise ValueError("tokenizer_bytes must include the full token decoder")
        weight = sum(r*c*b//8 for _, r, c, b in self.matrices())
        scales = sum(r*2 for _, r, _, _ in self.matrices())
        norms = 2*(2*self.depth+1)*self.width
        rotary = 2*self.context*self.kv_dim
        # K and V each store signed bytes + one binary16 scale per token.
        cache = self.depth*self.context*(2*self.kv_dim+4)
        # Scheduled scratch estimate, reusing storage across blocks. Includes
        # residual and normalized input, Q and attention output, FFN activation,
        # one head's scores and probabilities, plus 1 KiB for streamed top-k.
        scratch = 4*self.width + 4*self.heads*self.kv_dim + 2*self.ff + 4*self.context + 1024
        return dict(rom_bytes=weight+scales+norms+rotary+tokenizer_bytes,
                    sram_bytes=cache+scratch, weight_bytes=weight, scale_bytes=scales,
                    norm_bytes=norms, rotary_bytes=rotary, tokenizer_bytes=tokenizer_bytes,
                    cache_bytes=cache, scratch_bytes=scratch)


def encode(x, bits):
    """Per-row symmetric levels. Two bits give four evenly spaced signed levels."""
    with torch.no_grad():
        x = x.float()
        if bits == 2:
            scale = x.abs().mean(-1, keepdim=True) * 1.24
        else:
            scale = x.abs().amax(-1, keepdim=True) / (2**(bits-1)-1)
        scale = scale.clamp_min(2**-20).half()
        z = x / scale.float()
        if bits == 2:
            return z.floor().clamp_(-2, 1).add_(0.5), scale
        bound = 2**(bits-1)-1
        return z.round().clamp_(-bound, bound), scale


def quant(x, bits, q):
    if q == 0:
        return x
    codes, scales = encode(x, bits)
    hard = (codes * scales.float()).to(x.dtype)
    if q == 1:
        return hard + (x - x.detach()) if x.requires_grad else hard
    return x + q * (hard - x.detach())


def rope(x, phase):
    c, s = phase.unbind(-1)
    a, b = x.chunk(2, dim=-1)
    return torch.cat([a*c - b*s, a*s + b*c], -1)


class HalfRMSNorm(nn.RMSNorm):
    def forward(self, x):
        return F.rms_norm(x, self.normalized_shape, self.weight.half().to(x.dtype), self.eps)


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        w, d, h = cfg.width, cfg.kv_dim, cfg.heads
        self.pre = HalfRMSNorm(w, eps=1e-5)
        self.post = HalfRMSNorm(w, eps=1e-5)
        self.qkv = nn.Parameter(torch.randn((h+2)*d, w) / math.sqrt(w))
        self.out = nn.Parameter(torch.randn(w, h*d) / math.sqrt(2*cfg.depth*h*d))
        self.up = nn.Parameter(torch.randn(cfg.ff, w) / math.sqrt(w))
        self.down = nn.Parameter(torch.randn(w, cfg.ff) / math.sqrt(cfg.depth*cfg.ff))

    def forward(self, x, phase, q, wq):
        cfg = self.cfg
        b, t, _ = x.shape
        h, d = cfg.heads, cfg.kv_dim
        z = F.linear(self.pre(x), quant(self.qkv, cfg.attention_bits or cfg.bits, wq))
        z = z.view(b, t, h+2, d).transpose(1, 2)
        query, k, v = z.split((h, 1, 1), dim=1)
        phase = phase.to(z.dtype)
        query = rope(query, phase)
        k = quant(rope(k, phase), 8, q)
        v = quant(v, 8, q)
        y = F.scaled_dot_product_attention(query, k, v, is_causal=True, enable_gqa=True)
        x = x + F.linear(y.transpose(1, 2).reshape(b, t, h*d), quant(self.out, cfg.attention_bits or cfg.bits, wq))
        z = F.linear(self.post(x), quant(self.up, cfg.bits, wq))
        return x + F.linear(F.relu(z), quant(self.down, cfg.down_bits or cfg.bits, wq))


class Student(nn.Module):
    """Set q=0 for dense training, ramp toward 1 for full quantization."""
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.q = 1.
        self.decoded = False
        self.table = nn.Parameter(torch.randn(cfg.vocab, cfg.width)*0.02)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.depth)])
        self.norm = HalfRMSNorm(cfg.width, eps=1e-5)
        angles = torch.outer(torch.arange(cfg.context), 10000.**(-torch.arange(0, cfg.kv_dim, 2)/cfg.kv_dim))
        self.register_buffer("phase", torch.stack((angles.cos(), angles.sin()), -1).half())

    def forward(self, x):
        t = x.shape[1]
        if t > self.cfg.context:
            raise ValueError("Input exceeds configured context")
        wq = 0. if self.decoded else self.q
        table = quant(self.table, self.cfg.embed_bits, wq)
        h = F.embedding(x, table) * math.sqrt(self.cfg.width)
        phase = self.phase[:t]
        for block in self.blocks:
            h = block(h, phase, self.q, wq)
        return F.linear(self.norm(h), table)


@torch.no_grad()
def pack(model):
    """Export CPU model as headerless packed weights, scales, norms and RoPE.

    The external configuration and tokenizer are supplied separately.
    """
    if model.q != 1 or model.decoded:
        raise ValueError("Export a fully quantized training model")
    out = bytearray()

    def emit(t):
        out.extend(t.contiguous().view(torch.uint8).flatten().tolist())

    for name, _, _, bits in model.cfg.matrices():
        code, scale = encode(model.get_parameter(name).cpu(), bits)
        offset = 1.5 if bits == 2 else 2**(bits-1)
        fields = (code + offset).to(torch.int32).view(-1, 8//bits)
        packed = (fields << torch.arange(0, 8, bits)).sum(-1).to(torch.uint8)
        emit(packed)
        emit(scale)
    for layer in model.modules():
        if isinstance(layer, HalfRMSNorm):
            emit(layer.weight.cpu().half())
    emit(model.phase.cpu().half())
    if len(out) != model.cfg.budget(0)["rom_bytes"]:
        raise ValueError("Unexpected packed weight length")
    return bytes(out)


@torch.no_grad()
def unpack(cfg, image):
    """Decode once. Decoded matrices bypass weight re-quantization."""
    if len(image) != cfg.budget(0)["rom_bytes"]:
        raise ValueError("Unexpected packed weight length")
    data = torch.frombuffer(bytearray(image), dtype=torch.uint8)
    cursor = 0

    def read(count):
        nonlocal cursor
        start = cursor
        cursor += count
        return data[start:cursor].clone()

    model = Student(cfg).eval().requires_grad_(False)
    for name, rows, cols, bits in cfg.matrices():
        payload = read(rows*cols*bits//8).int().unsqueeze(1)
        codes = ((payload >> torch.arange(0, 8, bits)) & ((1 << bits)-1)).reshape(rows, cols)
        offset = 1.5 if bits == 2 else 2**(bits-1)
        scales = read(2*rows).view(torch.float16).float().view(-1, 1)
        model.get_parameter(name).copy_((codes - offset) * scales)
    for layer in model.modules():
        if isinstance(layer, HalfRMSNorm):
            layer.weight.copy_(read(2*cfg.width).view(torch.float16))
    model.phase.copy_(read(2*model.phase.numel()).view(torch.float16).view_as(model.phase))
    model.decoded = True
    return model
