"""Evaluate packed W2/W4 projections on CPU with signed int16 activations.

Reference arithmetic outside the learned dot products stays in float32.
The SRAM variant additionally rounds stored intermediates to binary16.
"""
import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import night_adapt as adapt
from budget import CYCLE_LIMIT, screen
from night_cost import estimate
from night_data import docs
from night_eval import _phase, _summary, page_table, parallel
from night_model import Config, encode, rope, unpack


def activation(x):
    """One positive FP32 scale per input vector, shared across output rows."""
    peak = x.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(peak == 0, 1., peak.clamp_min(2.**-100)/32767)
    return (x / scale).round().clamp(-32767, 32767).to(torch.int16), scale


@dataclass
class Projection:
    weights: torch.Tensor
    scales: torch.Tensor

    def __call__(self, x, capture=None):
        # torch's int16 matrix multiplication returns int16. Widen first.
        codes, factor = activation(x)
        dot = F.linear(codes.int(), self.weights)
        if capture is not None:
            capture.update(x=codes[0, -1].clone(), dot=dot[0, -1].clone(),
                           scale=factor[0, -1].item())
        return dot.float() * self.scales * factor


def read_projections(cfg, image):
    """Decode the actual bit fields, with W2's factor of 1/2 in the epilogue."""
    if len(image) != cfg.budget(0)["rom_bytes"]:
        raise ValueError("Wrong model length")
    payload = torch.frombuffer(bytearray(image), dtype=torch.uint8)
    start = 0
    matrices = {}
    for name, r, c, b in cfg.matrices():
        if b not in (2, 4):
            raise ValueError(f"Unsupported projection precision W{b}")
        if c * 32768 * (3 if b == 2 else 8) >= 2**31:
            raise ValueError("Potential signed 32-bit partial sum overflow")
        end = start + r*c*b//8
        raw = payload[start:end].int().unsqueeze(1)
        fields = ((raw >> torch.arange(0, 8, b)) & ((1 << b)-1)).reshape(r, c)
        weights = fields*2 - 3 if b == 2 else fields - 8
        scales = payload[end:end+2*r].clone().view(torch.float16).float()
        if not torch.isfinite(scales).all() or scales.min() <= 0:
            raise ValueError("Corrupt row scale")
        matrices[name] = Projection(weights.int(), scales / (2 if b == 2 else 1))
        start = end + 2*r
    return matrices


class IntegerStudent:
    def __init__(self, cfg, image, *, anchor=False, paged=False):
        if anchor and cfg.context < 2:
            raise ValueError("BOS retention needs a second slot")
        self.matrices = read_projections(cfg, image)
        self.net = unpack(cfg, image)
        self.net.anchor = anchor
        self.net.paged = paged or anchor
        self.pages = page_table(cfg) if self.net.paged else None

    @torch.inference_mode()
    def __call__(self, ids, *, fp16_sram=False, capture=None):
        """Cold start. With capture, record the first row's last token per matrix."""
        def store(x):
            return x.half().float() if fp16_sram else x

        def multiply(name, x):
            record = None
            if capture is not None:
                record = capture[name] = {}
            return self.matrices[name](x, record)

        cfg = self.net.cfg
        b, t = ids.shape
        step = torch.arange(t)
        phase = _phase(self.net, step, self.pages).float()
        age = step[:, None] - step[None, :]
        visible = (age >= 0) & (age < cfg.context - int(self.net.anchor))
        if self.net.anchor:
            visible[:, 0] = True
        x = store(F.embedding(ids, self.net.table) * math.sqrt(cfg.width))
        for i, block in enumerate(self.net.blocks):
            prefix = f"blocks.{i}."
            z = multiply(prefix+"qkv", store(block.pre(x)))
            z = z.view(b, t, cfg.heads+2, cfg.kv_dim)
            q, k, v = z.split((cfg.heads, 1, 1), dim=2)
            q = store(rope(q.transpose(1, 2), phase))
            k = rope(k.transpose(1, 2), phase).transpose(1, 2)
            codes, scale = encode(torch.cat((k, v), dim=2), 8)
            kv = codes.to(torch.int8).float() * scale.float()
            k, v = kv.transpose(1, 2).split(1, dim=1)
            if fp16_sram:
                scores = store((q @ k.transpose(-1, -2))/math.sqrt(cfg.kv_dim))
                prob = store(scores.masked_fill(~visible, -math.inf).softmax(-1))
                y = store(prob @ v)
            else:
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=visible, enable_gqa=True)
            x = store(x + multiply(prefix+"out", y.transpose(1, 2).reshape(b, t, -1)))
            z = multiply(prefix+"up", store(block.post(x)))
            x = store(x + multiply(prefix+"down", store(F.relu(z))))
        return multiply("table", store(self.net.norm(x)))


def schedule(cfg, decoder_bytes, *, paged=False, copy=False):
    """Add explicit serial activation conversion work to night_cost's estimate."""
    specs = list(cfg.matrices())
    # Reuse the existing normalized input, attention output or FFN scratch
    # vector. Scan for amax, read again to requantize and overwrite in place.
    # One reciprocal per matrix and a second scaling cycle per retired row.
    conversion = sum(3*(c//2) + 2*c + 32 + r for _,r,c,_ in specs)
    pages = page_table(cfg).nbytes if paged else 0
    other = (cfg.kv_dim//2)*10 + cfg.kv_dim*4 + 16 if paged else 0
    extras = adapt.hardware()
    rom = decoder_bytes + pages + 4 + (extras["extra_rom_bytes"] if copy else 0)
    if copy:
        other += extras["extra_cycles_worst"]
    report = estimate(cfg, rom)
    gross = screen(report["rom_bytes"], report["sram_bytes"] +
                   (extras["extra_sram_bytes"] if copy else 0))
    times = []
    for row in report["schedules"]:
        ticks = row["scheduled_cycles"] + conversion + other
        times.append(dict(engines=row["engines"], scheduled_cycles=ticks,
                          target_met=ticks <= CYCLE_LIMIT, scheduled_tps=report["clock_hz"]/ticks))
    return dict(**gross, extra_conversion_cycles=conversion, page_and_sampler_cycles=other,
                schedules=times, assumptions=[
                    "Analytical night_cost schedule plus serial conversion. No measured throughput.",
                    "In-place int16 staging. Each input incurs two SRAM reads and one write per pair.",
                    "Two cycles per element, 32 clocks per reciprocal and one extra cycle per output.",
                    "One FP32 input scale register. Non-projection arithmetic is still floating point.",
                ])


@torch.inference_mode()
def compare(model, records, *, temperature=1., policy=None, batch_size=8):
    """Apply identical data and a frozen optional copy policy to all three variants."""
    if not records or batch_size < 1 or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Need records, positive temperature and positive batch size")
    if policy and policy["temperature"] != temperature:
        raise ValueError("Keep the calibrated sampler temperature fixed")
    lut = np.asarray(list(adapt.packed_coefficients(policy)))/256. if policy else None
    ordered = sorted(records, key=lambda r: len(r["ids"]))
    losses = {"baseline": [], "int16": [], "int16_fp16_sram": []}
    for i in range(0, len(records), batch_size):
        batch = ordered[i:i+batch_size]
        seqs = [torch.tensor(r["ids"], dtype=torch.long) for r in batch]
        if any(len(s) < 2 or s[0] != 0 or s[1:].min() < 1 for s in seqs):
            raise ValueError("Invalid cold-start sequence")
        tokens = torch.nn.utils.rnn.pad_sequence(seqs, batch_first=True)
        params = [adapt._probabilities(r["ids"]) for r in batch] if policy else None
        for mode, output in losses.items():
            ids = tokens[:, :-1]
            logits = (parallel(model.net, ids) if mode == "baseline"
                      else model(ids, fp16_sram=mode == "int16_fp16_sram"))
            nll = F.cross_entropy(logits.flatten(0, 1)/temperature, tokens[:, 1:].flatten(),
                                  ignore_index=0, reduction="none").view(len(batch), -1)
            for j, vec in enumerate(nll.double().numpy()):
                loss = vec[:len(seqs[j])-1]
                if policy:
                    bins, copy = params[j]
                    loss = adapt._mix(loss, copy, lut[bins])
                output.append(float(loss.sum()))
    chars, size = (sum(r[k] for r in ordered) for k in ("chars", "bytes"))
    scores = {k: _summary(temperature, v, chars, size) for k, v in losses.items()}
    for row in scores.values():
        row["delta_bpc"] = row["bpc"] - scores["baseline"]["bpc"]
    return dict(scores=scores, chars=chars, bytes=size, stories=len(records),
                targets=sum(len(r["ids"])-1 for r in ordered))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trial", type=Path)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split", choices=["dev", "canonical", "fresh"], default="dev")
    p.add_argument("--temperature", type=float)
    p.add_argument("--anchor", action="store_true")
    p.add_argument("--paged", action="store_true")
    p.add_argument("--selection", type=Path, help="Use a frozen selection.json or paged.json")
    p.add_argument("--vectors", type=Path, help="Save one dev token's int16+FP16 SRAM projections")
    args = p.parse_args()
    cfg = Config(**json.loads((args.trial/"plan.json").read_text())["config"])
    image = (args.trial/"model.bin").read_bytes()
    digest = hashlib.sha256(image).hexdigest()
    temperature, policy = args.temperature, None
    if args.selection:
        selection = json.loads(args.selection.read_text())
        if selection["image_sha256"] != digest or temperature is not None:
            p.error("selection must match model and sets its own temperature")
        mode = selection.get("mode", "anchor")
        if mode not in ("anchor", "paged") or (args.anchor and mode != "anchor"):
            p.error("Conflicting rotary mode and sampler selection")
        args.anchor = mode == "anchor"
        args.paged = True
        temperature = selection["policy"]["temperature"]
        if selection["selected"]["copy"]:
            policy = selection["policy"]
    model = IntegerStudent(cfg, image, anchor=args.anchor, paged=args.paged)
    records = docs(args.data, args.split)
    report = compare(model, records, temperature=1. if temperature is None else temperature, policy=policy)
    report.update(split=args.split, image_sha256=digest, anchor=args.anchor, paged=model.net.paged,
                  copy=bool(policy), cost=schedule(cfg, (args.data/"decoder.bin").stat().st_size,
                                                  paged=model.net.paged, copy=bool(policy)))
    if args.vectors:
        dev = docs(args.data, "dev")
        index = next((i for i,r in enumerate(dev) if len(r["ids"]) > cfg.context+1), 0)
        step = min(cfg.context, len(dev[index]["ids"])-2)
        capture = {}
        model(torch.tensor([dev[index]["ids"][:step+1]]), fp16_sram=True, capture=capture)
        trace = dict(image_sha256=digest, anchor=args.anchor, paged=model.net.paged,
                     dev_index=index, input_position=step)
        report["trace"] = trace
        torch.save(dict(trace=trace, matrices=capture), args.vectors)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(args.split, report["scores"])


if __name__ == "__main__":
    main()
