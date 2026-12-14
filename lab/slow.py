"""Training-only write-rate budgets for the NFS1 finite-state machines."""
from pathlib import Path
import struct

import torch
from torch import nn
from torch.nn.utils import parametrize

from lab import fsm


# Each group gives the maximum non-BOS write mass, in reciprocal units of
# the training prior. Remaining lanes learn their write rates without a cap.
_PERIODS = (192, 96, 48, 24, 12, 6)
_PLANS = {
    "slow128": ("bank128", _PERIODS, 16),
    "mixed128": ("bank128", (128, 64, 32, 16), 8),
    "slow8": ("latch8", _PERIODS, 1),
    "slowpair8": ("pair8", _PERIODS, 1),
}
VARIANTS = list(_PLANS)


def _plan(variant):
    if variant not in _PLANS:
        raise ValueError(f"Unknown write-rate variant {variant}")
    return _PLANS[variant]


def cost(cfg, variant):
    return fsm.cost(cfg, _plan(variant)[0])


def prior_path():
    path = Path("prior.bin")
    return path if path.is_file() else Path("results/diversity/prior.bin")


class _WriteBudget(nn.Module):
    def __init__(self, vocab, periods, repeat, prior):
        super().__init__()
        if prior is None:
            data = prior_path().read_bytes()
            if len(data) != vocab * 2:
                raise ValueError("Expected one uint16 training frequency per token")
            prior = struct.unpack(f"<{vocab}H", data)
        p = torch.as_tensor(prior, device="cpu")
        if p.shape != (vocab,) or not torch.equal(p, p.int()) or not (p.int() > 0).all():
            raise ValueError("Expected positive integer training frequencies")
        mass = p[1:].long()  # exclude BOS, whose command is always unconstrained
        if mass.sum() > torch.iinfo(torch.int32).max:
            raise ValueError("Training frequency sum must fit int32")
        periods = torch.tensor(periods).repeat_interleave(repeat)[:, None]
        budget = (mass.sum() // periods).clamp_min(mass.min())
        # A single high-frequency token could exhaust a whole lane's budget.
        eligible = mass <= (budget // 4).clamp_min(mass.min())
        self.register_buffer("eligible", eligible, persistent=False)
        self.register_buffer("mass", mass.int(), persistent=False)
        self.register_buffer("budget", budget.int(), persistent=False)

    def forward(self, command):
        lanes = self.budget.size(0)
        gates = command[..., 0]
        scores = gates[1:, :lanes].T.contiguous()
        # Sort gates over the vocabulary only. Stable ties favor lower token IDs.
        # No dependency on the input sequence, labels, or batch composition.
        with torch.no_grad():
            order = torch.argsort(scores.masked_fill(~self.eligible, -torch.inf),
                                  dim=1, descending=True, stable=True)
            weights = self.mass.expand_as(order).gather(1, order)
            used = weights.cumsum(dim=1, dtype=torch.int32)
            fits = (used <= self.budget) & self.eligible.gather(1, order)
            allowed = torch.zeros_like(fits).scatter_(1, order, fits)
            last = fits.long().sum(1, keepdim=True) - 1
            cutoff = scores.gather(1, order.gather(1, last))
            # Preserve the exact selected set even when scores equal the cutoff.
            shifted = scores - cutoff
            margin = torch.where(allowed, shifted.clamp_min(1e-5), shifted.clamp_max(-1e-5))
        # Straight-through derivative for token scores. Doubling the slope
        # narrows the gap between soft gates and sparse binary commands.
        sparse = 2 * (margin + (scores - scores.detach()))
        sparse = sparse.masked_fill(~self.eligible, -2.)
        non_bos = torch.cat((sparse.T, gates[1:, lanes:]), dim=1)
        return torch.stack((torch.cat((gates[:1], non_bos)), command[..., 1]), dim=-1)


class Branch(fsm.Branch):
    """Same recurrence, Q9 output, packing and cost as the underlying FSM."""
    def __init__(self, cfg, variant, prior=None):
        base, periods, repeat = _plan(variant)
        super().__init__(cfg, base)
        self.slow_variant = variant
        constraint = _WriteBudget(cfg.vocab, periods, repeat, prior)
        parametrize.register_parametrization(self, "command", constraint)

    def pack(self):
        return fsm.pack(self)
