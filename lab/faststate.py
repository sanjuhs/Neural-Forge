"""Finite-state logit corrections for a compact multi-query backbone.

A four-bit state per candidate describes its strongest recent suffix evidence
or, alternatively, its recency and capped frequency. Only prior text enters
the states. GPU training expands them over time for parallel reductions.
"""
import struct

import torch
from torch import nn
from torch.nn import functional as F


VARIANTS = ["agecopy", "agecount"]
RING = 384
CLASSES = 32


def cost(cfg, variant):
    if variant not in VARIANTS or not 0 < cfg.vocab <= 2048 or cfg.vocab % CLASSES:
        raise ValueError("Unsupported fast state variant or vocabulary")
    if not 0 < cfg.context < RING - 2:
        raise ValueError("Expected a shorter attention context than recall history")
    v = cfg.vocab
    return dict(rom_bytes=16 + 2*v + CLASSES*16*2,
                sram_bytes=v//2 + RING*2 + 256,
                cycles=512 + 12*RING + 5*v + 80*CLASSES,
                assumptions="Four-bit evidence per token, 384 ID ring, 12 clocks per history slot, ten-clock ROM reads with paired candidate rows and staged group LUT. In-place Q9 logits. Excludes common token decoder and sampling.")


def _quantize(x, q, frac, bits=8):
    unit = 1 << frac
    half = 1 << (bits-1)
    hard = (x.detach()*unit).round().clamp(-half, half-1)/unit
    if q == 1:
        return hard + (x-x.detach()) if x.requires_grad else hard
    return x + q*(hard-x.detach())


@torch.no_grad()
def _events(ids, context, vocab, suffix):
    b,t = ids.shape
    positions = torch.arange(t, device=ids.device)
    lag = positions[:,None] - positions[None,:] + 1
    bucket = 1 + (lag<=context).short() + (lag<=48) + (lag<=12) + (lag<=2)
    segment = (ids==0).cumsum(1)
    valid = ((lag>0) & (lag<=RING-2) & (ids[:,None,:]!=0)
             & (segment[:,:,None] == segment[:,None,:]))
    index = ids[:,None,:].expand(b,t,t)
    if suffix:
        prior = F.pad(ids,(2,0))
        one, two = prior[:,1:-1], prior[:,:-2]
        first = (ids[:,:,None] == one[:,None,:]) & (ids[:,:,None]!=0)
        second = first & (one[:,:,None] == two[:,None,:]) & (one[:,:,None]!=0)
        bucket = bucket + 5*(first.short()+second)
    # Integer reductions have no gradients. Each valid row has at most 382 events.
    evidence = torch.zeros((b,t,vocab),device=ids.device,dtype=torch.int32)
    evidence.scatter_reduce_(2,index,(valid*bucket).int(),reduce="amax")
    if not suffix:
        counts = torch.zeros_like(evidence)
        counts.scatter_add_(2,index,valid.int())
        evidence += counts.sub_(1).clamp_(0,2).mul_(5)
    return evidence.long()


class Branch(nn.Module):
    def __init__(self, cfg, variant):
        super().__init__()
        cost(cfg,variant)
        self.vocab = cfg.vocab
        self.context = cfg.context
        self.variant = variant
        self.q = 1.
        self.token = nn.Parameter(torch.zeros(2, cfg.vocab))
        self.lookup = nn.Parameter(torch.zeros(16, CLASSES))

    def events(self, ids):
        return _events(ids, self.context, self.vocab, self.variant == "agecopy")

    def forward(self, ids):
        # Small [16,V] learned lookup. Gradient accumulation only on this table.
        bias = _quantize(self.token[0], self.q, 6)
        reuse = _quantize(self.token[1], self.q, 5)
        table = _quantize(self.lookup, self.q, 9, 16)
        values = table.repeat_interleave(self.vocab//CLASSES, dim=1) + bias
        values = torch.cat((values[:1], values[1:]+reuse), dim=0)
        index = self.events(ids)
        return torch.gather(values, 0, index.flatten(0,1)).reshape_as(index)

    def pack(self):
        return pack(self)


@torch.no_grad()
def pack(model):
    if model.q != 1 or not all(torch.isfinite(x).all() for x in model.parameters()):
        raise ValueError("Expected finite hardened fast state")
    out = bytearray(struct.pack("<4s6H", b"FST1", VARIANTS.index(model.variant),
                                model.vocab, RING, model.context, CLASSES, 9))
    scales = torch.tensor([[64.],[32.]])
    rows = (model.token.cpu().float()*scales).round().clamp(-128,127)
    out.extend(rows.T.contiguous().to(torch.int8).numpy().tobytes())
    lut = (model.lookup.cpu().float()*512).round().clamp(-32768,32767)
    out.extend(lut.T.contiguous().short().numpy().astype("<i2").tobytes())
    if len(out) != cost(model,model.variant)["rom_bytes"]:
        raise ValueError("Mismatched fast state ROM size")
    return bytes(out)
