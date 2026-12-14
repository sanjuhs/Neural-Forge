"""P5. Learn reset/write commands on independent one-bit automata.

Training uses a parallel affine prefix scan. At q=1 each lane is exactly a
write-or-hold finite-state machine. No position table or KV cache is used.
"""
import struct

import torch
from torch import nn
from torch.nn import functional as F


VARIANTS = ["latch8", "pair8", "bank128"]


def cost(cfg, variant):
    """Additional bytes and serial clocks. The caller budgets sampling and token I/O."""
    if variant not in VARIANTS or cfg.vocab % 4 or not 0 < cfg.vocab < 65536:
        raise ValueError("Unsupported FSM shape")
    v = cfg.vocab
    if variant == "bank128":
        # 128x2-bit token commands. W4 matrices, int16 row scales and biases.
        rows = v + 128
        weights = 384*128 + 128*v
        return dict(rom_bytes=16 + 32*v + weights//2 + 4*rows,
                    sram_bytes=2048,
                    cycles=4096 + 2*(weights//8) + 20*rows,
                    assumptions="Striped x32 ROM, one W4 word per two clocks, 20 clocks per output row, streamed logits. Excludes common sampling and token decoder.")
    return dict(rom_bytes=32 + 4*v, sram_bytes=256,
                cycles=512 + 13*v,
                assumptions="A packed output row per token ID. Ten-clock ROM service plus three clocks per row for accumulation, in-place Q9 logit update and control. Excludes common sampling and token decoder.")


def _ste(x, hard, q):
    if q == 1:
        return hard + (x - x.detach()) if x.requires_grad else hard
    return x + q*(hard - x.detach())


def _fixed(x, unit, q):
    hard = (x.detach()*unit).round().clamp(-32768, 32767) / unit
    return _ste(x, hard, q)


def _scan(keep, add):
    """Inclusive composition of affine transitions from state zero."""
    # Identity on the left boundary, preserving the same tree for every prefix.
    stride = 1
    while stride < add.shape[1]:
        prev = F.pad(add[:, :-stride], (0, 0, stride, 0))
        add = add + keep * prev
        if 2*stride < add.shape[1]:
            keep = keep * F.pad(keep[:, :-stride], (0, 0, stride, 0), value=1.)
        stride *= 2
    return add


def _w4(w):
    scale = (w.abs().amax(1, keepdim=True) * (65536/7)).round().clamp(1, 32767) / 65536
    return (w/scale).round().clamp(-7, 7), scale


def _dense(x, layer, q):
    with torch.no_grad():
        code, scale = _w4(layer.weight)
    w = _ste(layer.weight, code * scale, q)
    return F.linear(x, w, _fixed(layer.bias, 512, q))


def _exact_bank(x, mix, head):
    # Integer-valued dots in FP32. Each 64-lane partial is below 2**24.
    # Scale in FP64 before the final nearest-even conversion to Q9.
    with torch.autocast(x.device.type, enabled=False):
        first, first_scale = _w4(mix.weight.float())
        bias = _fixed(mix.bias.float(), 512, 1.)
        y = F.linear(x.float(), first).double() * first_scale.double().T + bias
        y = _fixed(y.relu(), 256, 1.).float()
        last, last_scale = _w4(head.weight.float())
        bias = _fixed(head.bias.float(), 512, 1.)
        a = F.linear(y[..., :64], last[:, :64]).double()
        b = F.linear(y[..., 64:], last[:, 64:]).double()
        return _fixed((a+b)*last_scale.double().T + bias, 512, 1.).float()


class Branch(nn.Module):
    def __init__(self, cfg, variant: str):
        super().__init__()
        cost(cfg, variant)
        self.variant = variant
        self.q = 1.
        self.lanes = n = 128 if variant == "bank128" else 8
        self.vocab = v = cfg.vocab
        # Lanes span fast frequent writes and rare persistent events.
        bias = torch.linspace(-.145, .085, n)
        self.command = nn.Parameter(torch.stack((torch.randn(v,n)*.1 + bias, torch.randn(v,n)*.1), -1))
        if n == 8:
            self.coeff = nn.Parameter(torch.randn(v,n)*.06)
            self.scale = nn.Parameter(torch.full((n,), 1/64))
        else:
            self.mix = nn.Linear(3*n, n)
            self.head = nn.Linear(n, v)

    def features(self, ids):
        cmd = F.embedding(ids, self.command.flatten(1))
        gate, sign = cmd[..., ::2], cmd[..., 1::2]
        write = _ste(torch.sigmoid(12*gate), (gate >= 0).float(), self.q)
        value = _ste(torch.tanh(8*sign), (sign >= 0).float()*2 - 1, self.q)
        # BOS starts from zero. Reset also works for concatenated sequences.
        keep = (1-write) * (ids != 0).unsqueeze(-1)
        state = _scan(keep, write * value)
        if self.variant == "latch8":
            return state
        prev = F.pad(state[:, :-1], (0, 0, 1, 0)) * (ids != 0).unsqueeze(-1)
        if self.variant == "pair8":
            return prev * value
        return torch.cat((state, value, prev * value), dim=-1)

    def forward(self, ids):
        x = self.features(ids)
        if self.variant == "bank128":
            if self.q == 1 and not self.training:
                return _exact_bank(x, self.mix, self.head)
            y = F.relu(_dense(x, self.mix, self.q)).float()
            y = _fixed(y, 256, self.q)
            return _fixed(_dense(y, self.head, self.q).float(), 512, self.q)
        # Shared Q9 scale per lane and four signed levels per output weight.
        z = self.coeff * 24
        code = (z.detach()/2).floor().clamp(-2,1)*2 + 1
        w = _ste(z, code, self.q)
        with torch.autocast(ids.device.type, enabled=False):
            return F.linear(x.float() * _fixed(self.scale.float(), 512, self.q), w.float())


def _fields(values, bits):
    width = 8 // bits
    shifted = values.int().reshape(-1, width) << (bits*torch.arange(width))
    return shifted.sum(-1).byte().numpy().tobytes()


def _q9(x):
    return (512*x).round().clamp(-32768, 32767).short().numpy().astype("<i2").tobytes()


@torch.no_grad()
def pack(model):
    """NFS1 flash image. Each token has an independent command per lane."""
    if model.q != 1 or not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Expected finite, hardened FSM parameters")
    out = bytearray(struct.pack("<4s6H", b"NFS1", VARIANTS.index(model.variant),
                                model.vocab, model.lanes, 9, 0, 0))
    if model.lanes == 8:
        out.extend(_q9(model.scale.cpu().float()))
    cmd = (model.command.cpu() >= 0).byte()
    out.extend(_fields(2*cmd[..., 0] + cmd[..., 1], 2))
    if model.lanes == 8:
        w = model.coeff.cpu().float()
        out.extend(_fields((w*12).floor().clamp(-2,1)+2, 2))
    else:
        for layer in [model.mix, model.head]:
            code, scale = _w4(layer.weight.cpu().float())
            scale = (scale*65536).int().flatten().tolist()
            bias = _q9(layer.bias.cpu().float())
            for i, row in enumerate(code):
                out.extend(struct.pack("<H",scale[i]))
                out.extend(bias[2*i:2*i+2])
                out.extend(_fields(row+8, 4))
    if len(out) != cost(model,model.variant)["rom_bytes"]:
        raise ValueError("Mismatched FSM size")
    return bytes(out)


if __name__ == "__main__":
    from argparse import ArgumentParser
    from pathlib import Path
    from types import SimpleNamespace

    parser = ArgumentParser(description="Export a hardened FSM state dictionary")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prefix", default="", help="Optional state_dict key prefix")
    args = parser.parse_args()
    weights = torch.load(args.weights, map_location="cpu", weights_only=True)
    selected = {k[len(args.prefix):]: v for k,v in weights.items() if k.startswith(args.prefix)}
    branch = Branch(SimpleNamespace(vocab=selected["command"].shape[0]), args.variant)
    branch.load_state_dict(selected)
    with args.out.open("xb") as f:
        f.write(pack(branch))
