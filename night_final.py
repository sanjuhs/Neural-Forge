"""One CPU pass per story for a frozen, paged TinyStories MQA decision."""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

import night_adapt as adapt
import night_data as corpus
from night_integer import IntegerStudent, activation, schedule
from night_model import Config


class ExactDot:
    """Execute bounded int16 × W2/W4 dot products with binary64 CPU GEMM.

    The largest possible absolute sum of all products fits in int32. Every
    product and partial sum thus fits exactly in the 53-bit significand.
    Convert back to int32 before the reference floating-point epilogue.
    """
    def __init__(self, matrix):
        limit = int(matrix.weights.abs().sum(1).max()) * 32767
        if limit >= 2**31:
            raise ValueError("Projection can overflow int32")
        self.weights = matrix.weights.double()
        self.scales = matrix.scales

    def __call__(self, x, capture=None):
        codes, factor = activation(x)
        dot = F.linear(codes.double(), self.weights).int()
        if capture is not None:
            capture.update(x=codes[0, -1].clone(), dot=dot[0, -1].clone(),
                           scale=factor[0, -1].item())
        return dot.float() * self.scales * factor


@torch.inference_mode()
def checked_model(cfg, image, example, native=False):
    """Compare every example logit and final-position projection to native int32."""
    model = IntegerStudent(cfg, image, paged=True)
    ids = torch.tensor([example], dtype=torch.long)
    baseline, fast = {}, {}
    ref = model(ids, fp16_sram=True, capture=baseline)
    ordinary = model.matrices
    model.matrices = {k: ExactDot(m) for k, m in ordinary.items()}
    actual = model(ids, fp16_sram=True, capture=fast)
    torch.testing.assert_close(actual, ref, atol=0, rtol=0)
    if not torch.isfinite(ref).all():
        raise ValueError("Non-finite example logits")
    for key, row in baseline.items():
        for part in ("x", "dot", "scale"):
            torch.testing.assert_close(fast[key][part], row[part], atol=0, rtol=0)
    if native:
        model.matrices = ordinary
    return model, dict(exact=True, projection_rows=len(baseline), input_tokens=ids.numel(),
                       logits=ref.numel(), max_abs_error=float((actual-ref).abs().max()),
                       example_sha256=hashlib.sha256(ids.numpy().astype("<i8").tobytes()).hexdigest(),
                       backend="native_int32" if native else "binary64_exact_to_int32")


def decision(cfg, image, selection, decoder_bytes):
    """Validate the frozen choice. Recompute timing including activation conversion."""
    if selection.get("mode") != "paged" or selection.get("image_sha256") != hashlib.sha256(image).hexdigest():
        raise ValueError("Expected a matching paged model selection")
    if selection.get("decoder_bytes", decoder_bytes) != decoder_bytes:
        raise ValueError("Decoder length mismatch")
    use_copy = selection["selected"]["copy"]
    if not isinstance(use_copy, bool):
        raise ValueError("Expected an explicit boolean copy decision")
    policy = selection["policy"]
    temp = float(policy["temperature"])
    if not math.isfinite(temp) or temp <= 0:
        raise ValueError("Invalid temperature")
    q = 256/temp
    if not 1 <= q <= 65535 or not math.isclose(q, round(q), rel_tol=0, abs_tol=1e-9):
        raise ValueError("Inverse temperature must fit unsigned Q8.8")
    if use_copy:
        adapt.packed_coefficients(policy)
    cost = schedule(cfg, decoder_bytes, paged=True, copy=use_copy)
    feasible = [s for s in cost["schedules"] if s["target_met"]]
    if not cost["memory_ok"] or not feasible:
        raise ValueError("Selected model exceeds the integer deployment screen")
    cost["minimum_passing_engines"] = feasible[0]["engines"]
    return dict(copy=use_copy, temperature=temp, inverse_temperature_q88=round(q),
                policy=policy if use_copy else None, cost=cost)


def _validate(rows, vocab):
    if not rows:
        raise ValueError("No documents")
    for row in rows:
        ids = row["ids"]
        if (len(ids) < 2 or ids[0] != 0 or min(ids[1:]) <= 0 or max(ids) >= vocab or
                not 0 < row["chars"] <= row["bytes"]):
            raise ValueError("Invalid scoring document")


@torch.inference_mode()
def score_rows(model, rows, frozen, batch_size=8, *, progress=False):
    """Compute plain, temperature-only and selected losses from identical logits."""
    _validate(rows, model.net.cfg.vocab)
    if batch_size < 1:
        raise ValueError("Expected positive batch size")
    temp = frozen["temperature"]
    lut = (np.asarray(list(adapt.packed_coefficients(frozen["policy"])))/256.
           if frozen["copy"] else None)
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["ids"]))
    results = [None]*len(rows)
    start = time.monotonic()
    for first in range(0, len(rows), batch_size):
        indices = order[first:first+batch_size]
        seqs = [torch.tensor(rows[i]["ids"], dtype=torch.long) for i in indices]
        ids = torch.nn.utils.rnn.pad_sequence(seqs, batch_first=True)
        logits = model(ids[:, :-1], fp16_sram=True).flatten(0, 1)
        labels = ids[:, 1:].flatten()

        def loss(scores):
            nll = F.cross_entropy(scores, labels, ignore_index=0, reduction="none")
            return nll.view(len(indices), -1).double().numpy()

        plain = loss(logits)
        scaled = plain if temp == 1. else loss(logits/temp)
        for j, index in enumerate(indices):
            row = rows[index]
            n = len(row["ids"])-1
            values = scaled[j, :n]
            final = values
            if lut is not None:
                bins, probabilities = adapt._probabilities(row["ids"])
                final = adapt._mix(values, probabilities, lut[bins])
            results[index] = dict(chars=row["chars"], bytes=row["bytes"], targets=n,
                                  plain_nats=float(plain[j, :n].sum()),
                                  calibrated_nats=float(values.sum()), selected_nats=float(final.sum()))
        if progress and (first+batch_size)//250 != first//250:
            print(f"{min(first+batch_size, len(rows))}/{len(rows)} stories in "
                  f"{time.monotonic()-start:.1f} s", flush=True)
        del logits
    return results


def summarize(rows, *, draws=10000, seed=731):
    """Paired percentile bootstrap of corpus ratios. Resample whole stories."""
    if not rows or draws < 1:
        raise ValueError("Need positive sample and resample counts")
    arms = ("plain", "calibrated", "selected")
    lengths = np.asarray([[r["chars"], r["bytes"]] for r in rows], dtype=np.float64)
    nats = np.asarray([[r[k+"_nats"] for k in arms] for r in rows], dtype=np.float64)
    if (not np.isfinite(nats).all() or np.any(nats < 0) or not np.isfinite(lengths).all()
            or np.any(lengths <= 0)):
        raise ValueError("Invalid losses or denominators")
    n = len(rows)
    values = np.column_stack((nats/math.log(2), lengths))

    def ratios(totals):
        bits = totals[..., :3]
        paired = np.concatenate((bits, bits[..., 2:3]-bits[..., 0:1]), axis=-1)
        return paired[..., :, None]/totals[..., None, 3:]

    point = ratios(values.sum(0))
    rng = np.random.Generator(np.random.PCG64(seed))
    reps = np.empty((draws, 4, 2))
    for offset in range(0, draws, 128):
        batch = min(128, draws-offset)
        indices = rng.integers(0, n, size=(batch, n), dtype=np.int32)
        sums = np.stack([values[:, i][indices].sum(1) for i in range(5)], axis=1)
        reps[offset:offset+batch] = ratios(sums)
    bounds = np.quantile(reps, [.025, .975], axis=0, method="linear")
    scores = {}
    for i, arm in enumerate((*arms, "selected_minus_plain")):
        score = {}
        if i < 3:
            score["nats"] = float(nats[:, i].sum())
        for j, metric in enumerate(("bpc", "bpb")):
            score[metric] = float(point[i, j])
            score[metric+"_ci95"] = bounds[:, i, j].tolist()
        scores[arm] = score
    return dict(scores=scores, stories=n, chars=int(lengths[:, 0].sum()), bytes=int(lengths[:, 1].sum()),
                targets=sum(r["targets"] for r in rows),
                bootstrap=dict(seed=seed, draws=draws, rng="PCG64", unit="story", paired=True,
                               method="percentile, linear quantiles, ratio of corpus sums"))


def run(trial, data, selection, split, *, limit=None, batch_size=8, draws=10000, seed=731,
        native=False, progress=False):
    begin = time.monotonic()
    if draws < 1 or seed < 0 or batch_size < 1:
        raise ValueError("Need positive draws, batch size, and a nonnegative seed")
    if split not in corpus.SPLITS or (limit is not None and (split != "dev" or limit < 1)):
        raise ValueError("Only development can use --limit")
    cfg = Config(**json.loads((trial/"plan.json").read_text())["config"])
    image = (trial/"model.bin").read_bytes()
    decision_bytes = selection.read_bytes()
    selected = json.loads(decision_bytes)
    meta = json.loads((data/"metadata.json").read_text())
    if meta["vocab"] != cfg.vocab or meta["inputs"]["valid"] != corpus.HASH["valid"]:
        raise ValueError("Unexpected vocabulary or data revision")
    names = ["decoder.bin", split+".jsonl"]
    for name in names:
        if corpus.digest(data/name) != meta["sha256"][name]:
            raise ValueError(f"Manifest mismatch for {name}")
    frozen = decision(cfg, image, selected, (data/"decoder.bin").stat().st_size)
    docs = corpus.docs(data, split)
    expected = meta["splits"][split]
    actual = dict(stories=len(docs), chars=sum(r["chars"] for r in docs), bytes=sum(r["bytes"] for r in docs),
                  targets=sum(len(r["ids"])-1 for r in docs))
    start, end, size = corpus.SPLITS[split]
    if (actual != expected or actual["stories"] != end-start or actual["bytes"] != size
            or (limit is not None and limit > len(docs))):
        raise ValueError("Unexpected document counts")
    # Use a synthetic wraparound example so the score itself has just one pass.
    rng = np.random.default_rng(17)
    example = [0, *rng.integers(1, cfg.vocab, cfg.context+2).tolist()]
    net, verification = checked_model(cfg, image, example, native=native)
    scoring_start = time.monotonic()
    rows = score_rows(net, docs[:limit], frozen, batch_size=batch_size, progress=progress)
    elapsed = time.monotonic()-scoring_start
    result = summarize(rows, draws=draws, seed=seed)
    result.update(split=split, range_nonempty=[start, start+len(rows)], prefix=limit is not None,
                  config=asdict(cfg), image_sha256=selected["image_sha256"],
                  selection_sha256=hashlib.sha256(decision_bytes).hexdigest(), decoder_sha256=meta["sha256"]["decoder.bin"],
                  split_sha256=meta["sha256"][split+".jsonl"], paged=True, anchor=False,
                  fp16_sram=True, decision=frozen, parity=verification, per_story=rows,
                  source={n: corpus.digest(Path(__file__).with_name(n))
                          for n in ("night_final.py", "night_integer.py", "night_eval.py",
                                    "night_model.py", "night_adapt.py", "night_data.py",
                                    "night_cost.py", "budget.py")},
                  execution=dict(batch_size=batch_size, torch_version=str(torch.__version__),
                                 threads=torch.get_num_threads(), numpy_version=np.__version__,
                                 scoring_seconds=elapsed, total_seconds=time.monotonic()-begin))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trial", type=Path)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--selection", "--decision", type=Path, required=True)
    p.add_argument("--split", choices=tuple(corpus.SPLITS), required=True)
    p.add_argument("--out", type=Path)
    p.add_argument("--limit", type=int, help="First N development stories, before sorting")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--draws", type=int, default=10000)
    p.add_argument("--seed", type=int, default=731)
    p.add_argument("--native", action="store_true", help="Use direct int32 GEMM throughout")
    args = p.parse_args()
    out = vars(args).pop("out")
    if args.split != "dev" and out is None:
        p.error("Supply --out to save holdout scores")
    if out and out.exists():
        p.error("Choose a new output path to preserve any previous report")
    result = run(**vars(args), progress=True)
    if out:
        with out.open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
    print(json.dumps({k: result[k] for k in ("split", "stories", "targets", "scores", "parity", "execution")},
                     indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
