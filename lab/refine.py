"""D82 adaptation with a small, explicit edit budget on each weight row.

Use transfer=True, hard=True and either the original D82 initialization or a
checkpoint trained with lab.scale 'rows'. The latter starts with zero edits.
"""
import math

import torch
from torch import nn

from lab import scale
from night_model import encode


VARIANTS = ['sparse', 'swap']


@torch.no_grad()
def _edit(symbols, proposal, bits, paired):
    """Select the highest-scoring admissible single edit or balanced pair per row."""
    limit = 1.5 if bits == 2 else 7.
    cols = symbols.shape[1]
    # A random coordinate walk can hit a fixed threshold just by running longer.
    # Scale the threshold by row dispersion and the number of comparisons.
    radius = (proposal.square().mean(1, keepdim=True) * (2.*math.log(cols))
              + .05**2).sqrt()
    if paired:
        hi, up = proposal.masked_fill(symbols >= limit, -torch.inf).max(1, keepdim=True)
        lo, down = proposal.masked_fill(symbols <= -limit, torch.inf).min(1, keepdim=True)
        # Both edits must help. One exceptionally strong coordinate cannot
        # force a counterproductive compensating edit.
        use = ((hi-lo > 2*radius) & (hi > .5*radius) & (lo < -.5*radius))
        step = use.to(symbols.dtype)
        out = symbols.scatter_add(1, up, step)
        return out.scatter_add_(1, down, -step)
    admissible = (symbols * proposal.sign() < limit)
    peak, index = proposal.abs().masked_fill(~admissible, -torch.inf).max(1, keepdim=True)
    step = proposal.gather(1, index).sign() * (peak > radius)
    return symbols.scatter_add(1, index, step)


class _Editable(nn.Module):
    def __init__(self, original, paired):
        super().__init__()
        self.paired = paired
        self.bits = original.bits
        self.register_buffer("origin", original.origin)
        self.register_buffer("base", original.base)
        self.gain = original.gain
        self.delta = nn.Parameter(torch.zeros_like(self.origin))

    @torch.no_grad()
    def initialize(self, weight):
        if weight.shape != self.origin.shape:
            raise ValueError("Unexpected source matrix")
        code, coeff = encode(weight.detach().cpu(), self.bits)
        if not torch.isfinite(coeff).all() or not (coeff > 0).all():
            raise ValueError("Invalid coefficient")
        self.origin.copy_(code)
        self.base.copy_(coeff)
        self.gain.zero_()
        self.delta.zero_()

    def proposal(self):
        # Strip out the direction already spanned by the learned row gain.
        # Center first in the paired case to remove common-mode changes.
        c = self.origin
        p = 8 * self.delta
        if self.paired:
            c = c - c.mean(1, keepdim=True)
            p = p - p.mean(1, keepdim=True)
        slope = (p*c).sum(1, keepdim=True) / c.square().sum(1, keepdim=True).clamp_min(1e-8)
        return p - slope*c

    def values(self, q):
        s = self.base * (1 + 8 * self.gain).clamp(.25, 2.)
        coeff = scale._ste(s, s.detach().half().float(), q)
        p = self.proposal()
        hard = _edit(self.origin, p, self.bits, self.paired)
        return scale._ste(self.origin + p, hard, q), coeff

    def forward(self, q):
        codes, coeff = self.values(q)
        return codes*coeff


class Branch(scale.Branch):
    """Use the same rolling attention, norms, KV and row gains as lab.scale."""
    def __init__(self, cfg, kv, variant):
        if variant not in VARIANTS:
            raise ValueError("Unknown edit variant")
        super().__init__(cfg, kv, "rows")
        self.variant = variant
        for path, _, _, _ in cfg.matrices():
            parent, _, field = path.rpartition(".")
            layer = self.get_submodule(parent)
            setattr(layer, field, _Editable(getattr(layer, field), variant == "swap"))

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        # This hook also runs under System.load_state_dict with prefix='net.'.
        # Only a whole rows parent may omit all displacement tensors. A
        # partially written refinement checkpoint still fails strict loading.
        paths = [path for path, *_ in self.cfg.matrices()]
        suffix = ".delta"
        if not any(prefix+p+suffix in state_dict for p in paths):
            for p in paths:
                if prefix+p+".origin" in state_dict:
                    state_dict[prefix+p+suffix] = torch.zeros_like(self.get_submodule(p).delta)
        for p, _, _, bits in self.cfg.matrices():
            origin = state_dict.get(prefix+p+".origin")
            if origin is None:
                continue
            limit = 1.5 if bits == 2 else 7.
            if not ((origin.abs() <= limit) & ((origin+limit).frac() == 0)).all():
                raise ValueError("Expected exact symbols from a rows or refinement checkpoint")
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)


@torch.no_grad()
def edits(model):
    """Count changed hard symbols relative to the transferred code table."""
    counts = {2: 0, 4: 0}
    for p, _, _, bits in model.cfg.matrices():
        layer = model.get_submodule(p)
        counts[bits] += int((layer.values(1.)[0] != layer.origin).sum())
    return counts


def pack(model):
    """The existing D82 matrix image has no edit metadata."""
    return scale.pack(model)
