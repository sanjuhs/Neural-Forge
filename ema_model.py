"""Quantized shift-EMA student. Parallel surrogate training, exact 16-bit state scoring."""
from dataclasses import dataclass
import math

import torch
from torch import nn
import torch.nn.functional as F

from night_model import Block as AttentionBlock, HalfRMSNorm, encode, quant


@dataclass(frozen=True)
class Config:
    vocab: int = 2048
    width: int = 256
    depth: int = 4
    ff: int = 448
    context: int = 128
    bits: int = 4
    embed_bits: int = 4
    attention: tuple = ()
    heads: int = 8
    kv_dim: int = 16
    attention_bits: int | None = None
    down_bits: int | None = None

    def __post_init__(self):
        object.__setattr__(self, "attention", tuple(self.attention))
        if not (1 <= self.vocab <= 65536 and self.vocab % 2 == 0 and self.depth > 0 and self.context > 0):
            raise ValueError("Invalid model dimensions")
        if any(b not in (None, 2, 4) for b in (self.attention_bits, self.down_bits)):
            raise ValueError("Invalid mixed precision")
        if self.bits not in (2, 4) or self.embed_bits not in (2, 4, 8):
            raise ValueError("Invalid quantization")
        if any(n <= 0 or n % 16 for n in (self.width, self.ff, self.kv_dim)) or self.heads < 1:
            raise ValueError("Projection widths must be multiples of 16")
        if len(set(self.attention)) != len(self.attention) or not set(self.attention) < set(range(self.depth)):
            raise ValueError("Require distinct attention indices and at least one EMA layer")

    def matrices(self):
        w = self.width
        yield "table", self.vocab, w, self.embed_bits
        for i in range(self.depth):
            prefix = f"blocks.{i}."
            if i in self.attention:
                yield prefix+"qkv", (self.heads+2)*self.kv_dim, w, self.attention_bits or self.bits
                yield prefix+"out", w, self.heads*self.kv_dim, self.attention_bits or self.bits
            else:
                yield prefix+"write_gate", 2*w, w, self.bits
                yield prefix+"out", w, w, self.bits
            yield prefix+"up", self.ff, w, self.bits
            yield prefix+"down", w, self.ff, self.down_bits or self.bits

    def budget(self, tokenizer_bytes):
        if type(tokenizer_bytes) is not int or tokenizer_bytes < 0:
            raise ValueError("Expected decoder table size in bytes")
        a = len(self.attention)
        weights = sum(r*c*b//8 for _, r, c, b in self.matrices())
        scales = sum(2*r for _, r, _, _ in self.matrices())
        norms = 2*self.width*(2*self.depth+1)
        rotary = 2*self.kv_dim*(self.context+32) if a else 0
        bias = 2*self.vocab
        # EMA memories and attention caches survive across decoding steps.
        state = 2*self.width*(self.depth-a)
        kv = a*self.context*(2*self.kv_dim+4)
        # Shared two-byte workspaces. The write/gate vector can be overwritten
        # by the mixer output while advancing the state for the next step.
        mix = max(4*self.width, 4*self.heads*self.kv_dim+4*self.context if a else 0)
        scratch = 4*self.width+mix+2*self.ff+1024
        return dict(rom_bytes=weights+scales+norms+rotary+bias+tokenizer_bytes,
                    sram_bytes=state+kv+scratch, weight_bytes=weights, scale_bytes=scales,
                    norm_bytes=norms, rotary_bytes=rotary, bias_bytes=bias,
                    tokenizer_bytes=tokenizer_bytes, state_bytes=state, cache_bytes=kv,
                    scratch_bytes=scratch)


def kernels(length, device=None):
    """Strict delay. Read s[t-1] before inserting the current write."""
    pos = torch.arange(length, device=device)
    lag = pos[:, None] - pos[None, :]
    k = torch.arange(8, device=device).view(8, 1, 1)
    keep = 1. - torch.exp2(-k.float())
    gain = torch.exp2(-((k+1)//2).float())
    return gain * keep.pow((lag-1).clamp_min(0)) * (lag > 0)


def writes(x):
    return (x * 32).round().clamp(-255, 255)


def surrogate(x, kernel, q):
    b, t, w = x.shape
    if q:
        hard = writes(x.detach()) / 32
        x = hard + (x - x.detach()) if q == 1 else x + q*(hard-x.detach())
    cols = x.reshape(b, t, 8, w//8).permute(2, 1, 0, 3).reshape(8, t, -1)
    y = torch.bmm(kernel.to(cols.dtype), cols)
    return y.view(8, t, b, w//8).permute(2, 1, 0, 3).reshape(b, t, w)


def shift_update(state, code, k):
    """One signed shift/subtract/add, using wide intermediates and symmetric rounding."""
    s = state.int()
    half = (1 << k) >> 1
    leak = s.sign() * ((s.abs() + half) >> k)
    return (s - leak + code.int()).to(torch.int16)


def shift_replay(x, *, snapshots=None):
    """Reference recurrence. A story starts at zero, independent of context length."""
    b, t, w = x.shape
    code = writes(x).to(torch.int16).transpose(0, 1).contiguous()
    k = torch.arange(8, dtype=torch.int32, device=x.device).repeat_interleave(w//8)
    state = torch.zeros(b, w, dtype=torch.int16, device=x.device)
    history = torch.empty_like(code)
    for i, sample in enumerate(code.unbind()):
        history[i] = state
        state = shift_update(state, sample, k)
    if snapshots is not None:
        snapshots.append((history, state))
    gain = torch.exp2(-((k+1)//2).float()-5)
    return (history.transpose(0, 1).to(x.dtype)*gain.to(x.dtype)).contiguous()


class EMA(nn.Module):
    def __init__(self, c):
        super().__init__()
        w = c.width
        self.bits = c.bits
        self.down_bits = c.down_bits or c.bits
        self.pre = HalfRMSNorm(w, eps=1e-5)
        self.post = HalfRMSNorm(w, eps=1e-5)
        self.write_gate = nn.Parameter(torch.randn(2*w, w)/math.sqrt(w))
        self.out = nn.Parameter(torch.randn(w, w)/math.sqrt(c.depth*w))
        self.up = nn.Parameter(torch.randn(c.ff, w)/math.sqrt(w))
        self.down = nn.Parameter(torch.randn(w, c.ff)/math.sqrt(c.depth*c.ff))

    def forward(self, x, kernel, q, wq):
        z = F.linear(self.pre(x), quant(self.write_gate, self.bits, wq))
        u, gate = z.chunk(2, dim=-1)
        history = shift_replay(u) if kernel is None else surrogate(u, kernel, q)
        selected = history * (1. + gate.clamp(-1, 1))
        x = x + F.linear(selected, quant(self.out, self.bits, wq))
        h = F.relu(F.linear(self.post(x), quant(self.up, self.bits, wq)))
        return x + F.linear(h, quant(self.down, self.down_bits, wq))


class Student(nn.Module):
    """Training defaults to the differentiable recurrence. Unpack defaults to exact replay."""
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.q = 1.
        self.decoded = False
        self.exact = False
        self.table = nn.Parameter(torch.randn(cfg.vocab, cfg.width)*.02)
        self.bias = nn.Parameter(torch.zeros(cfg.vocab))
        self.blocks = nn.ModuleList([AttentionBlock(cfg) if i in cfg.attention else EMA(cfg)
                                     for i in range(cfg.depth)])
        self.norm = HalfRMSNorm(cfg.width, eps=1e-5)
        self.register_buffer("kernel", kernels(cfg.context), persistent=False)
        if cfg.attention:
            angles = torch.outer(torch.arange(cfg.context), 10000.**(-torch.arange(0, cfg.kv_dim, 2)/cfg.kv_dim))
            self.register_buffer("phase", torch.stack((angles.cos(), angles.sin()), -1).half())
            pages = torch.outer(torch.arange(32)*cfg.context, 10000.**(-torch.arange(0, cfg.kv_dim, 2)/cfg.kv_dim))
            self.register_buffer("pages", torch.stack((pages.cos(), pages.sin()), -1).half())

    def forward(self, ids):
        t = ids.size(1)
        c = self.cfg
        if t > c.context and not self.decoded:
            raise ValueError("Training window exceeds configured context")
        if self.exact and not self.decoded:
            raise ValueError("Use unpack for exact inference")
        wq = 0. if self.decoded else self.q
        table = quant(self.table, c.embed_bits, wq)
        x = F.embedding(ids, table) * math.sqrt(c.width)
        kernel = None
        if not self.exact:
            kernel = self.kernel[:, :t, :t] if t <= c.context else kernels(t, x.device)
        if c.attention:
            if self.decoded:
                from night_eval import _phase, _project, _finish
                steps = torch.arange(t, device=x.device)
                phase = _phase(self, steps, self.pages).to(x.dtype)
                age = steps[:, None] - steps[None, :]
                visible = (age >= 0) & (age < c.context)
            else:
                phase = self.phase[:t]
        for layer in self.blocks:
            if isinstance(layer, EMA):
                x = layer(x, kernel, self.q, wq)
            elif not self.decoded:
                x = layer(x, phase, self.q, wq)
            else:
                query, codes, scales = _project(layer, x, phase)
                kv = codes.to(x.dtype) * scales.to(x.dtype)
                k, v = kv.transpose(1, 2).split(1, dim=1)
                y = F.scaled_dot_product_attention(query, k, v, attn_mask=visible, enable_gqa=True)
                x = _finish(layer, x, y)
        return F.linear(self.norm(x), table, self.bias.half().to(x.dtype))


def tail(model):
    for layer in model.modules():
        if isinstance(layer, HalfRMSNorm):
            yield layer.weight
    yield model.bias
    if model.cfg.attention:
        yield model.phase
        yield model.pages


@torch.no_grad()
def pack(model):
    """Row fields low bits first, then binary16 scales and auxiliary parameters."""
    if model.q != 1 or model.decoded:
        raise ValueError("Export fully quantized trained weights")
    out = bytearray()
    for name, _, _, bits in model.cfg.matrices():
        code, scale = encode(model.get_parameter(name).cpu(), bits)
        offset = 1.5 if bits == 2 else 2**(bits-1)
        fields = (code+offset).int().reshape(-1, 8//bits)
        payload = (fields << torch.arange(0, 8, bits)).sum(1).byte()
        out.extend(payload.numpy().tobytes())
        out.extend(scale.numpy().astype('<f2', copy=False).tobytes())
    for p in tail(model):
        out.extend(p.detach().cpu().half().numpy().astype('<f2', copy=False).tobytes())
    if len(out) != model.cfg.budget(0)["rom_bytes"]:
        raise ValueError("Incorrect ROM image size")
    return bytes(out)


@torch.no_grad()
def unpack(cfg, image):
    """Decode packed weights once, without re-quantizing them at execution time."""
    if len(image) != cfg.budget(0)["rom_bytes"]:
        raise ValueError("Image length disagrees with the architecture")
    model = Student(cfg).eval().requires_grad_(False)
    data = torch.frombuffer(bytearray(image), dtype=torch.uint8)
    offset = 0

    def take(size):
        nonlocal offset
        start = offset
        offset += size
        return data[start:offset].clone()

    for name, rows, cols, bits in cfg.matrices():
        fields = take(rows*cols*bits//8).int().view(-1, 1)
        codes = ((fields >> torch.arange(0, 8, bits)) & ((1 << bits)-1)).view(rows, cols)
        level = codes - (1.5 if bits == 2 else 2**(bits-1))
        scale = take(rows*2).view(torch.float16).float().view(-1, 1)
        model.get_parameter(name).copy_(level * scale)
    for p in tail(model):
        p.copy_(take(p.numel()*2).view(torch.float16).view_as(p))
    if offset != len(image):
        raise ValueError("Trailing data in ROM")
    model.decoded = model.exact = True
    return model
