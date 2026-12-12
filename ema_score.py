"""Score a packed shift-EMA image on unbroken stories and screen the decode schedule."""
import argparse
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from budget import screen, CYCLE_LIMIT
from ema_model import Config, EMA, unpack
import night_adapt as copy
from night_cost import _matrix, BANK_PERIOD, CLOCK_HZ, MAX_PIECE, ceildiv, words
from night_data import docs
from night_eval import _phase, _project, _finish


def _schedule(cfg, banks, requested, extra):
    """Conservative serial phases under the Neural Forge four-engine assumptions."""
    engines = max(1, min(requested, banks // BANK_PERIOD))
    stride = 1 if banks >= BANK_PERIOD else BANK_PERIOD
    a = len(cfg.attention)
    e = cfg.depth - a
    w, d, h, t = cfg.width, cfg.kv_dim, cfg.heads, cfg.context
    stages = {}
    rom = ram = 0
    for name, rows, cols, bits in cfg.matrices():
        mat = _matrix(rows, cols, bits, engines, stride)
        rom += mat["rom_words"]
        kind = name.split(".")[-1]
        reads = mat["sram_reads"]
        if kind != "table":
            reads += words(2*(h*d if kind == "qkv" else rows))
        if kind in ("out", "down"):
            reads += words(2*w)
        stages[kind] = stages.get(kind, 0) + mat["rom_cycles"] + rows + reads
        ram += reads

    # Include one tied embedding lookup, readout bias, byte rendering and norms.
    token = ceildiv(w*cfg.embed_bits, 32) + 1 + 2 + words(MAX_PIECE+3)
    stages["lookup_emit"] = token*BANK_PERIOD + w + words(2*w)
    stages["readout_bias"] = words(2*cfg.vocab)*BANK_PERIOD + cfg.vocab
    norms = 2*cfg.depth+1
    v = words(2*w)
    stages["norms"] = norms*(BANK_PERIOD-1 + stride*ceildiv(v, engines) + 3*v + 2*w + 32)
    rom += token + words(2*cfg.vocab) + norms*v
    ram += v + norms*3*v

    # Read write/gate pair + prior state, write state and selected output.
    # Separate clocks per lane for input conversion, leakage, accumulation,
    # normalization shift, gate clamp and multiply. No overlap assumed.
    stages["ema_ports"] = e*5*v
    stages["ema_update"] = e*6*w
    ram += e*5*v
    # Per layer, service local and page rotations even though they can be shared.
    stages["phase_and_cache_conversion"] = a*(2*words(2*d)*BANK_PERIOD + 4*d + (h+1)*d + 4*d)
    rom += a*2*words(2*d)
    cache = a*(1 + words(2*d) + 2*h*t*(1+words(d)))
    stages["attention_ports"] = cache + a*(4*h*words(2*t) + 2*words(2*h*d))
    stages["attention_compute"] = a*h*(2*t*ceildiv(d, 8) + t + 32 + d)
    ram += stages["attention_ports"]
    # Match the serial input conversion allowance in night_integer.schedule.
    # This is a hardware cost model. Scoring still projects in floating point.
    conversion_io = sum(3*words(2*c) for _, _, c, _ in cfg.matrices())
    ram += conversion_io
    stages["projection_conversion"] = conversion_io + sum(2*c+32+r for _, r, c, _ in cfg.matrices())
    stages["sampler_control"] = 1024
    stages["optional_policy"] = extra
    total = sum(stages.values())
    return dict(engines=requested, usable_engines=engines, scheduled_cycles=total,
                target_met=total <= CYCLE_LIMIT, scheduled_tps=CLOCK_HZ/total,
                base_rom_words=rom, base_sram_words=ram, cycles_breakdown=stages)


def estimate(cfg, tokenizer_bytes, *, calibrated=False, suffix=False):
    payload = cfg.budget(tokenizer_bytes)
    add = copy.hardware()
    # Inverse-temperature coefficients occupy their own aligned word.
    rom = payload["rom_bytes"] + 4*int(calibrated) + suffix*add["extra_rom_bytes"]
    ram = payload["sram_bytes"] + suffix*add["extra_sram_bytes"]
    extra = (BANK_PERIOD+cfg.vocab)*int(calibrated) + suffix*add["extra_cycles_worst"]
    cost = screen(rom, ram)
    schedules = [_schedule(cfg, cost["rom_banks"], n, extra) for n in range(1, 5)]
    return dict(config=asdict(cfg), **cost, payload=payload, calibrated=calibrated, suffix=suffix,
                clock_hz=CLOCK_HZ, cycles_target=CYCLE_LIMIT, schedules=schedules,
                assumptions=["32-row slabs with activation broadcast and streamed top-k",
                             "one SRAM port and one x32 word per active ROM engine per clock",
                             "10-clock bank issue period, round-robin striping, serialized phases",
                             "six clocks per EMA channel plus state, input and output accesses",
                             "16-bit scratch, clocked normalization and eight-lane attention arithmetic",
                             "Serial input conversion and row rescaling as in night_integer.schedule",
                             "resident row accumulators and pipeline buffers outside SRAM",
                             "no physical mapping, timing, PDN or power signoff"])


@torch.inference_mode()
def _losses(model, rows, batch_size, temps, exact):
    """Sum every non-BOS target in the original order, retaining individual NLLs."""
    if not model.decoded or not rows or batch_size <= 0 or not temps:
        raise ValueError("Need a decoded model and nonempty evaluation")
    if any(not math.isfinite(t) or t <= 0 for t in temps):
        raise ValueError("Invalid temperatures")
    for r in rows:
        ids = r["ids"]
        if (len(ids) < 2 or ids[0] != 0 or min(ids[1:]) <= 0 or max(ids) >= model.cfg.vocab
                or not 0 < r["chars"] <= r["bytes"]):
            raise ValueError("Invalid scoring document")
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["ids"]))
    outputs = {temp: [None]*len(rows) for temp in temps}
    original = model.exact
    model.exact = exact
    try:
        for start in range(0, len(rows), batch_size):
            indices = order[start:start+batch_size]
            seqs = [torch.tensor(rows[i]["ids"], dtype=torch.long) for i in indices]
            ids = torch.nn.utils.rnn.pad_sequence(seqs, batch_first=True).to(model.table.device)
            logits = model(ids[:, :-1]).float().flatten(0, 1)
            labels = ids[:, 1:].flatten()
            for temp in temps:
                nll = F.cross_entropy(logits if temp == 1 else logits/temp, labels, reduction="none")
                values = nll.view(len(indices), -1).double().cpu().numpy()
                for i, seq, val in zip(indices, seqs, values):
                    outputs[temp][i] = val[:len(seq)-1].copy()
    finally:
        model.exact = original
    for values in outputs.values():
        if not np.isfinite(np.concatenate(values)).all():
            raise ValueError("Non-finite score")
    return outputs


def calibrate(model, records, batch_size=16):
    """Use only the independent calibration rows for temperature and copy mass."""
    rows = list(records)
    if [r.get("calibration_index") for r in rows] != list(range(copy.CAL_START, copy.CAL_END)):
        raise ValueError("Use independent calibration records")
    temperatures = [256/k for k in range(232, 281, 4)]
    scores = _losses(model, rows, batch_size, temperatures, True)
    temp = min(scores, key=lambda t: np.concatenate(scores[t]).sum())
    nll = np.concatenate(scores[temp])
    bins, probs = [np.concatenate(v) for v in zip(*(copy._probabilities(r["ids"]) for r in rows))]
    return dict(temperature=temp, q08=copy._coefficients(nll, bins, probs),
                calibration_range=[copy.CAL_START, copy.CAL_END], calibration_targets=len(nll),
                calibration_sha256=hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest())


def evaluate(model, records, batch_size=16, *, policy=None, compare=True, per_story=False):
    """Measure fixed-state BPC and the matched full-story differentiable surrogate."""
    rows = list(records)
    temps = [1.]
    if policy is not None and policy["temperature"] != 1.:
        temps.append(policy["temperature"])
    result = _losses(model, rows, batch_size, temps, True)
    size = sum(r["bytes"] for r in rows)
    chars = sum(r["chars"] for r in rows)
    original = [float(v.sum()) for v in result[1.]]
    bits = math.fsum(original)/math.log(2)
    out = dict(bpc=bits/chars, bpb=bits/size, stories=len(rows), bytes=size, chars=chars,
               targets=sum(len(r["ids"])-1 for r in rows))
    if per_story:
        out["story_nats"] = original
    if compare:
        surrogate = _losses(model, rows, batch_size, [1.], False)[1.]
        estimate_bpc = float(np.concatenate(surrogate).sum())/math.log(2)/chars
        out.update(surrogate_bpc=estimate_bpc, shift_delta_bpc=out["bpc"]-estimate_bpc)
    if policy is not None:
        lut = np.asarray(list(copy.packed_coefficients(policy)))/256.
        nll = result[policy["temperature"]]
        adapted = []
        for row, loss in zip(rows, nll):
            bins, probs = copy._probabilities(row["ids"])
            adapted.append(float(copy._mix(loss, probs, lut[bins]).sum()))
        adapted_bits = math.fsum(adapted)/math.log(2)
        out.update(calibrated_bpc=float(np.concatenate(nll).sum())/math.log(2)/chars,
                   copy_bpc=adapted_bits/chars, copy_bpb=adapted_bits/size)
        if per_story:
            out["copy_story_nats"] = adapted
    return out


@torch.inference_mode()
def verify_stream(model, token_ids):
    """Independent signed update in a one-token decoder, using wide FP for projections."""
    if not model.decoded or not model.exact:
        raise ValueError("Use an unpacked model with exact state enabled")
    net = deepcopy(model).cpu().double()
    cfg = net.cfg
    ids = torch.as_tensor(token_ids, device="cpu", dtype=torch.long).flatten()
    if not ids.numel():
        raise ValueError("Need a nonempty prefix")
    reference = net(ids.view(1, -1))[0]
    states = torch.zeros((cfg.depth-len(cfg.attention), cfg.width), dtype=torch.int16)
    layout = (len(cfg.attention), cfg.context, 2)
    entries = torch.empty(*layout, cfg.kv_dim, dtype=torch.int8)
    scales = torch.empty(*layout, 1, dtype=torch.float16)
    shifts = torch.arange(8).repeat_interleave(cfg.width//8)
    divisor = 2**shifts
    unit = torch.exp2(-((shifts+1)//2).double()-5)
    logits = []
    peak = 0
    for t, token in enumerate(ids):
        x = net.table[token].view(1, 1, -1)*math.sqrt(cfg.width)
        if cfg.attention:
            phase = _phase(net, torch.tensor([t]), net.pages).to(x.dtype)
            slots = torch.arange(max(0, t+1-cfg.context), t+1) % cfg.context
        a = e = 0
        for layer in net.blocks:
            if isinstance(layer, EMA):
                val, gate = F.linear(layer.pre(x), layer.write_gate).chunk(2, -1)
                last = states[e].long()
                memory = last * unit
                add = (val.flatten()*32).round().clamp(-255, 255).long()
                # A separate division-based reference for nearest signed shift.
                leak = last.sign()*((last.abs()+divisor//2)//divisor)
                current = last-leak+add
                peak = max(peak, int(current.abs().max()))
                if peak > 32640:
                    raise ArithmeticError("State invariant violated")
                states[e] = current.short()
                e += 1
                x = x + F.linear(memory*(1+gate.clamp(-1, 1)), layer.out)
                x = x + F.linear(F.relu(F.linear(layer.post(x), layer.up)), layer.down)
            else:
                query, code, scale = _project(layer, x, phase)
                entries[a, t % cfg.context] = code[0, 0]
                scales[a, t % cfg.context] = scale[0, 0]
                kv = entries[a, slots].double() * scales[a, slots].double()
                k, v = kv.transpose(0, 1).unsqueeze(0).split(1, dim=1)
                y = F.scaled_dot_product_attention(query, k, v, enable_gqa=True)
                x = _finish(layer, x, y)
                a += 1
        logits.append(F.linear(net.norm(x), net.table, net.bias)[0, 0])
    gap = float((torch.stack(logits)-reference).abs().max())
    return dict(inputs=len(ids), logits=reference.numel(), max_logit_error=gap, passed=gap <= 1e-9,
                state_bytes=states.nbytes, cache_bytes=entries.nbytes+scales.nbytes,
                peak_abs_state=peak, arithmetic="int16 EMA, int8 KV, fp16 KV scales, fp64 projection reference")


def score(trial, data, device="cpu", split="dev", batch_size=16, adapt=False, calibration=None, policy=None):
    trial, data = Path(trial), Path(data)
    cfg = Config(**json.loads((trial/"plan.json").read_text())["config"])
    image = (trial/"model.bin").read_bytes()
    model = unpack(cfg, image).to(device)
    decoder = (data/"decoder.bin").read_bytes()
    rows = docs(data, split)
    if adapt and (policy is not None or split != "dev"):
        raise ValueError("Calibrate separately on the dedicated slice once, then use --policy")
    if adapt:
        calibration_rows = (json.loads(Path(calibration).read_text()) if calibration else
                            copy.calibration_docs(data))
        frozen = calibrate(model, calibration_rows, batch_size)
        (trial/"ema_policy.json").write_text(json.dumps(frozen, indent=2)+"\n")
        (trial/"ema_policy.bin").write_bytes(copy.packed_coefficients(frozen))
    else:
        frozen = json.loads(Path(policy).read_text()) if policy else None
    stats = evaluate(model, rows, batch_size, policy=frozen, compare=split=="dev", per_story=True)
    stats.update(image_sha256=hashlib.sha256(image).hexdigest(),
                 decoder_sha256=hashlib.sha256(decoder).hexdigest(), split=split)
    costs = {"raw": estimate(cfg, len(decoder))}
    if frozen:
        costs["calibrated"] = estimate(cfg, len(decoder), calibrated=True)
        costs["copy"] = estimate(cfg, len(decoder), calibrated=True, suffix=True)
        stats["policy"] = frozen
    if split == "dev":
        stats["stream"] = verify_stream(model, rows[0]["ids"][:-1])
        if not stats["stream"]["passed"]:
            raise ArithmeticError("Streaming decoder disagrees with parallel evaluation")
    (trial/"ema_cost.json").write_text(json.dumps(costs, indent=2)+"\n")
    (trial/(split+".json")).write_text(json.dumps(stats, indent=2)+"\n")
    print(trial.name, split, {k: v for k, v in stats.items() if "bpc" in k or k=="bpb"}, flush=True)
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trial", type=Path)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--split", choices=["dev", "canonical", "fresh"], default="dev")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--adapt", action="store_true")
    p.add_argument("--calibration", type=Path, help="JSON array generated by night_adapt.calibration_docs")
    p.add_argument("--policy", type=Path, help="Use already frozen parameters")
    args = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    score(**vars(args))
