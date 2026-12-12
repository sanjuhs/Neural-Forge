"""Bounded adaptive suffix-copy for a deployed TinyStories decoder.

Match the longest suffix (up to eight tokens) of the visible history with
older occurrences in the same 128-token ring. The four most recent tied
matches supply a small copy distribution. A byte controls how often the
sampler selects that distribution instead of the neural model.
"""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import night_data
from night_eval import parallel

CAL_START, CAL_END = 6500, 6596
RING, MAX_ORDER, BINS = 128, 8, 30


def calibration_docs(data_dir):
    """Disjoint slice of the validation text reserved for calibration only."""
    from tokenizers import Tokenizer
    root = Path(data_dir)
    path = root / "valid.txt"
    if night_data.digest(path) != night_data.HASH["valid"]:
        raise ValueError("Calibration requires the original validation text")
    stories = [s for s in night_data.records(path) if s]
    sample = stories[CAL_START:CAL_END]
    for start, end, _ in night_data.SPLITS.values():
        if not set(sample).isdisjoint(stories[start:end]):
            raise ValueError("Calibration overlaps a scoring split")
    meta = json.loads((root / "metadata.json").read_text())
    tok_path = root / "tokenizer.json"
    if night_data.digest(tok_path) != meta["sha256"]["tokenizer.json"]:
        raise ValueError("Tokenizer differs from data manifest")
    tok = Tokenizer.from_file(str(tok_path))
    return [dict(ids=ids, chars=len(s), bytes=len(s.encode()), calibration_index=i)
            for i, (s, ids) in enumerate(zip(sample, night_data.encoded(tok, sample), strict=True),
                                         start=CAL_START)]


def hardware():
    """Incremental analytical schedule for a serial, single-SRAM-port search."""
    # Append via read-modify-write. Scan older positions newest first by
    # shifting one token per SRAM read into a 9-token window. Up to eight
    # serial compares, then two clocks to update the current best matches.
    # Reserve a full x32 lookup with nine idle clocks, RNG draw and mux.
    return dict(extra_rom_bytes=32, extra_sram_bytes=2*RING,
                extra_cycles_best=4, extra_cycles_worst=4 + (RING-1)*(2+MAX_ORDER+2) + 10 + 8,
                register_bits_estimate=512,
                assumptions=[
                    "30 unsigned Q0.8 mixing bytes padded to 8 x32 words. Base temperature supplied separately.",
                    "One 128-token uint16 ring, no inter-story carry. 4 clocks per append.",
                    "9-token scan window, 8-token query, four followers and counters in registers.",
                    "Worst case scans 127 older positions at 12 clocks each, without stalls.",
                    "Sampler branches with 8 uniform bits and selects a ticket with 2 more bits.",
                    "No cost assigned to a shared RNG or unmeasured logic area, placement and timing.",
                ])


def signals(inputs):
    """Return policy bin and four equiprobable tickets per input prefix.

    Row i sees inputs[:i+1] and predicts the token *after* position i.
    BOS is excluded. A sentinel bin of -1 means the copy path is disabled.
    """
    x = np.asarray(inputs, dtype=np.int32)
    if x.ndim != 1 or x.size < 1 or x[0] != 0 or np.any(x[1:] <= 0):
        raise ValueError("Expected one BOS followed by positive document tokens")
    n = x.size
    bins = np.full(n, -1, dtype=np.int16)
    tickets = np.zeros((n, 4), dtype=np.int32)
    # Each column is an older suffix endpoint, in recency order. The
    # follower of even the nearest endpoint is already in the ring.
    history = np.lib.stride_tricks.sliding_window_view(np.pad(x, (RING-1, 0)), RING)
    i, lag0 = np.nonzero(history[:, -2::-1] == x[:, None])
    valid = i > lag0 + 1
    i, lag = i[valid], lag0[valid]+1
    if not i.size:
        return bins, tickets
    order = np.ones(i.size, dtype=np.int16)
    active = np.arange(i.size)
    for k in range(1, MAX_ORDER):
        active = active[(i[active]-lag[active] > k) & (lag[active]+k < RING)]
        active = active[x[i[active]-k] == x[i[active]-lag[active]-k]]
        order[active] += 1
    best = np.zeros(n, dtype=np.int16)
    np.maximum.at(best, i, order)
    win = order == best[i]
    i, lag = i[win], lag[win]
    # At most four followers are retained. With three, give the nearest
    # follower the extra ticket. With two, give each two tickets.
    rows, first, count = np.unique(i, return_index=True, return_counts=True)
    slots = np.arange(4)[None, :] % np.minimum(count[:, None], 4)
    tickets[rows] = x[i-lag+1][first[:, None]+slots]
    agree = np.all(tickets[rows] == tickets[rows, :1], axis=1)
    category = np.where(count == 1, 0, np.where(agree, 1, 2))
    # Common BPE prefixes and later vocabulary entries can have different
    # copy rates. Only the nearest known follower determines this bit.
    high = tickets[rows, 0] >= 512
    bins[rows] = (np.minimum(best[rows], 5)-1)*6 + 2*category + high
    return bins, tickets


def _probabilities(ids):
    idx, tickets = signals(ids[:-1])
    # Labels enter only after all candidate choices are fixed.
    p = (tickets == np.asarray(ids[1:])[:, None]).mean(1)
    return idx, p


@torch.inference_mode()
def _base_losses(model, rows, batch_size, temperature):
    if not rows or batch_size < 1 or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Need documents, positive temperature and a positive batch size")
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["ids"]))
    losses = [None]*len(rows)
    for start in range(0, len(rows), batch_size):
        indices = order[start:start+batch_size]
        seqs = [torch.tensor(rows[i]["ids"], dtype=torch.long) for i in indices]
        ids = torch.nn.utils.rnn.pad_sequence(seqs, batch_first=True).to(model.table.device)
        logits = parallel(model, ids[:, :-1]).flatten(0, 1).float()
        nll = F.cross_entropy(logits/temperature, ids[:, 1:].flatten(), reduction="none")
        values = nll.view(len(indices), -1).cpu().double().numpy()
        for i, seq, val in zip(indices, seqs, values):
            losses[i] = val[:len(seq)-1]
    return losses


def _mix(nll, copy, alpha):
    # Use log space for arbitrary logits and exactly preserve zero copy mass.
    with np.errstate(divide="ignore"):
        return -np.logaddexp(np.log1p(-alpha)-nll, np.log(alpha*copy))


def _coefficients(nll, bins, copy):
    # A small conservative prior contributes 12 misses per bin. Fit on
    # discrete Q0.8 values, capping the copy probability at three quarters.
    grid = np.arange(193)/256.
    out = []
    for b in range(BINS):
        selected = bins == b
        losses = _mix(nll[selected, None], copy[selected, None], grid)
        out.append(int(np.argmin(losses.sum(0) - 12*np.log1p(-grid))))
    return out


def fit(model, records, *, batch_size=8, temperature=1.):
    """Fit on calibration_docs() only, freezing all table values before ranking."""
    rows = list(records)
    if [r.get("calibration_index") for r in rows] != list(range(CAL_START, CAL_END)):
        raise ValueError("Use calibration_docs() rather than scoring splits for fitting")
    nll = np.concatenate(_base_losses(model, rows, batch_size, temperature))
    bins, copy = [np.concatenate(v) for v in zip(*(_probabilities(r["ids"]) for r in rows))]
    coeff = _coefficients(nll, bins, copy)
    return dict(q08=coeff, temperature=temperature, calibration_range=[CAL_START, CAL_END],
                calibration_targets=len(nll),
                calibration_sha256=hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest())


def packed_coefficients(policy):
    coeff = policy["q08"]
    if len(coeff) != BINS or any(type(v) is not int or v < 0 or v > 192 for v in coeff):
        raise ValueError("Invalid unsigned calibration table")
    return bytes(coeff) + bytes(2)


def evaluate(model, records, policy, *, batch_size=8, per_story=False, temperature=None):
    """Return paired corpus scores and optional per-story NLLs on a frozen table."""
    rows = list(records)
    if temperature is None:
        temperature = policy["temperature"]
    if policy["temperature"] != temperature:
        raise ValueError("Temperature must be frozen with the calibration table")
    lut = np.asarray(list(packed_coefficients(policy)))/256.
    losses = _base_losses(model, rows, batch_size, temperature)
    adapted, base = [], []
    matched = used = 0
    for row, loss in zip(rows, losses):
        bins, copy = _probabilities(row["ids"])
        alpha = lut[bins]  # -1 selects the final zero padding byte
        matched += int(np.count_nonzero(bins >= 0))
        used += int(np.count_nonzero(alpha))
        adapted.append(float(_mix(loss, copy, alpha).sum()))
        base.append(float(loss.sum()))
    chars = sum(r["chars"] for r in rows)
    size = sum(r["bytes"] for r in rows)
    nats, base_nats = math.fsum(adapted), math.fsum(base)
    if not math.isfinite(nats):
        raise ValueError("Non-finite score")
    out = dict(temperature=temperature, bpc=nats/math.log(2)/chars, bpb=nats/math.log(2)/size,
               base_bpc=base_nats/math.log(2)/chars, base_bpb=base_nats/math.log(2)/size,
               nats=nats, base_nats=base_nats, bytes=size, chars=chars, stories=len(rows),
               targets=sum(map(len, losses)), matched=matched, active=used, overhead=hardware())
    if per_story:
        out.update(story_nats=adapted, base_story_nats=base)
    return out
