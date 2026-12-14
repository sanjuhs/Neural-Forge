"""Adapt the D82 row coefficients directly, with optional low-bit code updates.

Learned coordinates exist only during training. pack() writes the existing
night_model layout with the coefficients the network actually used.
"""
import math

import torch
from torch import nn
import torch.nn.functional as F

from night_model import Student, HalfRMSNorm, encode, quant, rope
from night_eval import _phase, page_table


VARIANTS = ["rows", "recode4", "recode"]


def _ste(x, rounded, q):
    if q == 0:
        return x
    if q == 1:
        return rounded.detach() + (x - x.detach()) if x.requires_grad else rounded
    return x + q * (rounded.detach() - x.detach())


class _Rows(nn.Module):
    """One positive learned coefficient per row, independent of symbol choice."""
    def __init__(self, initial, bits, variant):
        super().__init__()
        self.bits = bits
        self.register_buffer("origin", torch.empty_like(initial))
        self.register_buffer("base", torch.empty_like(initial[:, :1]))
        self.gain = nn.Parameter(torch.zeros_like(self.base))
        change = variant == "recode" or (variant == "recode4" and bits == 4)
        self.delta = nn.Parameter(torch.zeros_like(initial)) if change else None
        self.initialize(initial)

    @torch.no_grad()
    def initialize(self, weight):
        if weight.shape != self.origin.shape:
            raise ValueError("Unexpected matrix shape")
        # Match the CPU reductions used for the original public image.
        latent = weight.detach().cpu().float()
        symbols, scales = encode(latent, self.bits)
        if not (torch.isfinite(scales).all() and (scales > 0).all()):
            raise ValueError("Nonfinite or nonpositive source scale")
        self.base.copy_(scales.float())
        self.gain.zero_()
        if self.delta is not None:
            # Keep the direction of the original quantization residual. Pull
            # near-threshold weights 1/8 of a code step inside their bins.
            self.delta.zero_()
            residual = (latent / scales.float() - symbols).clamp(-.375, .375)
            symbols = symbols + residual
        self.origin.copy_(symbols)

    def values(self, q):
        s = self.base * (1 + 8 * self.gain).clamp(.25, 2.)
        scale = _ste(s, s.detach().half().float(), q)
        if self.delta is None:
            return self.origin, scale
        latent = self.origin + 8 * self.delta
        z = latent.detach()
        if self.bits == 2:
            codes = z.floor().clamp_(-2, 1).add_(.5)
        else:
            codes = z.round().clamp_(-7, 7)
        return _ste(latent, codes, q), scale

    def forward(self, q):
        codes, scale = self.values(q)
        return codes * scale


class Branch(Student):
    """Rolling MQA with trainable packed symbols and scales, initialized from D82."""
    def __init__(self, cfg, kv, variant):
        if variant not in VARIANTS or kv not in (4, 6, 8):
            raise ValueError("Expected a supported scale variant and KV precision")
        super().__init__(cfg)
        self.kv = kv
        self.variant = variant
        for path, _, _, bits in cfg.matrices():
            if bits not in (2, 4):
                raise ValueError("Only D82 W2/W4 formats are supported")
            parent, _, field = path.rpartition(".")
            layer = self.get_submodule(parent)
            old = getattr(layer, field)
            delattr(layer, field)
            setattr(layer, field, _Rows(old, bits, variant))

    @torch.no_grad()
    def init_d82(self, state_dict):
        """Load the original latent D82 state, retaining the configured window."""
        tensors = dict(state_dict)
        phase = tensors.pop("phase")
        if phase.ndim != 3 or phase.shape[1:] != self.phase.shape[1:]:
            raise ValueError("Incompatible rotary table")
        if not torch.equal(phase[:len(self.phase)].cpu(), self.phase[:len(phase)].cpu()):
            raise ValueError("Unexpected source phases")
        for path, _, _, _ in self.cfg.matrices():
            self.get_submodule(path).initialize(tensors.pop(path))
        for path, module in self.named_modules():
            if isinstance(module, HalfRMSNorm):
                tensor = tensors.pop(path + ".weight")
                if tensor.shape != module.weight.shape:
                    raise ValueError("Unexpected norm shape")
                module.weight.copy_(tensor)
        if tensors:
            raise ValueError("Unexpected source tensors")

    def forward(self, ids):
        cfg, level = self.cfg, self.q
        b, t = ids.shape
        table = self.table(level)
        x = F.embedding(ids, table) * math.sqrt(cfg.width)
        mask = None
        phase = self.phase[:t]
        if t > cfg.context:
            pos = torch.arange(t, device=ids.device)
            phase = _phase(self, pos, page_table(cfg).to(ids.device))
            age = pos[:, None] - pos[None, :]
            mask = (age >= 0) & (age < cfg.context)
        for block in self.blocks:
            z = F.linear(block.pre(x), block.qkv(level))
            z = z.view(b, t, cfg.heads + 2, cfg.kv_dim).transpose(1, 2)
            q, k, v = z.split((cfg.heads, 1, 1), dim=1)
            q = rope(q, phase.to(z.dtype))
            k = quant(rope(k, phase.to(z.dtype)), self.kv, level)
            y = F.scaled_dot_product_attention(q, k, quant(v, self.kv, level),
                                               attn_mask=mask, is_causal=mask is None,
                                               enable_gqa=True)
            x = x + F.linear(y.transpose(1, 2).reshape(b, t, -1), block.out(level))
            x = x + F.linear(F.relu(F.linear(block.post(x), block.up(level))), block.down(level))
        return F.linear(self.norm(x), table)


@torch.no_grad()
def pack(model):
    """Serialize hard symbols without applying the original heuristic a second time."""
    if model.q != 1:
        raise ValueError("Only fully hardened models can be exported")
    out = bytearray()
    for path, rows, cols, bits in model.cfg.matrices():
        code, scale = model.get_submodule(path).values(1.)
        code = code.cpu()
        scale = scale.cpu().half()
        if not (torch.isfinite(code).all() and torch.isfinite(scale).all() and (scale > 0).all()):
            raise ValueError("Invalid matrix")
        fields = code + (1.5 if bits == 2 else 8)
        if (fields != fields.round()).any() or (fields < 0).any() or (fields >= 2**bits).any():
            raise ValueError("Invalid packed code")
        group = 8 // bits
        fields = fields.to(torch.int32).reshape(rows*cols//group, group)
        packed = (fields << (torch.arange(group) * bits)).sum(-1).to(torch.uint8)
        out.extend(packed.numpy().tobytes())
        out.extend(scale.numpy().astype("<f2", copy=False).tobytes())
    for module in model.modules():
        if isinstance(module, HalfRMSNorm):
            gains = module.weight.detach().cpu().half()
            if not torch.isfinite(gains).all():
                raise ValueError("Invalid norm")
            out.extend(gains.numpy().astype("<f2", copy=False).tobytes())
    out.extend(model.phase.detach().cpu().numpy().astype("<f2", copy=False).tobytes())
    if len(out) != model.cfg.budget(0)["rom_bytes"]:
        raise ValueError("Unexpected image length")
    return bytes(out)
