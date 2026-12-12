"""Bounded, score-driven architecture search on cold-start TinyStories."""
import argparse
from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path
import random
import time

import torch
import torch.nn.functional as F

from model import Design, DelayNet
from stories import load

BOS = 256
PAD = -100


def sequences(stories):
    return [torch.tensor([BOS, *s.encode("utf-8")], dtype=torch.long) for s in stories]


def minibatch(rows, rng, batch, length):
    pieces = []
    for row in rng.choices(rows, k=batch):
        start = rng.randrange(max(1, len(row) - length))
        pieces.append(row[start:start+length+1])
    return torch.nn.utils.rnn.pad_sequence(pieces, batch_first=True, padding_value=PAD)


def scores(nats, stories):
    bits = nats / math.log(2)
    if not math.isfinite(bits) or bits < 0:
        raise ValueError("invalid score")
    chars = sum(map(len, stories))
    size = sum(len(s.encode("utf-8")) for s in stories)
    return dict(bits=bits, chars=chars, bytes=size, bpc=bits/chars, bpb=bits/size)


@torch.inference_mode()
def evaluate(model, stories, device):
    """Score every byte once, including the first, with independent zero histories."""
    model.eval()
    total = 0.
    rows = sorted(sequences(stories), key=len)
    for i in range(0, len(rows), 8):
        batch = torch.nn.utils.rnn.pad_sequence(rows[i:i+8], batch_first=True, padding_value=PAD).to(device)
        logits = model(batch[:, :-1].clamp_min(0))
        loss = F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].flatten(), reduction="sum")
        total += loss.item()
    return scores(total, stories)


def trial(design, args, train, dev, path):
    torch.manual_seed(args.seed)
    stream = random.Random(args.seed)
    model = DelayNet(design).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    start = time.monotonic()
    count = 0
    for _ in range(args.steps):
        batch = minibatch(train, stream, args.batch, args.length)
        count += int((batch[:, 1:] != PAD).sum())
        batch = batch.to(args.device)
        logits = model(batch[:, :-1].clamp_min(0))
        loss = F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].flatten())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
    if args.device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.monotonic() - start
    metrics = evaluate(model, dev, args.device)
    torch.save(dict(design=asdict(design), weights=model.state_dict()), path)
    return dict(metrics, train_seconds=elapsed, train_bytes=count)


def neighbors(d):
    for width in (32, 64, 128, 256, 512):
        if width in (d.width//2, d.width*2):
            yield replace(d, width=width)
    for depth in (d.depth-1, d.depth+1):
        if 1 <= depth <= 8:
            yield replace(d, depth=depth)
    yield replace(d, bits=6-d.bits)
    yield replace(d, dilated=not d.dilated)


def frontier(rows):
    keys = ("bpc", "rom_bytes", "sram_bytes")
    def dominates(a, b):
        return all(a[k] <= b[k] for k in keys) and any(a[k] < b[k] for k in keys)
    return [b for b in rows if not any(dominates(a, b) for a in rows)]


def proposals(rows, seen, count, rng):
    """Expand a diverse frontier and give the lowest BPC parent first choice."""
    parents = sorted(frontier(rows), key=lambda x: x["bpc"])
    queues = []
    for parent in parents:
        options = list(neighbors(Design(**parent["design"])))
        rng.shuffle(options)
        queues.append((parent["id"], options))
    result = []
    while len(result) < count and any(q for _, q in queues):
        for pid, q in queues:
            while q:
                d = q.pop()
                if d not in seen and d.estimate()["memory_ok"]:
                    result.append((pid, d))
                    seen.add(d)
                    break
            if len(result) == count:
                break
    return result


def digest(items):
    return hashlib.sha256(json.dumps(items, ensure_ascii=False).encode()).hexdigest()


def run(args):
    train, dev = load(args.data, args.train_count, args.dev_count)
    args.out.mkdir(parents=True, exist_ok=False)
    meta = dict(vars(args), torch_version=torch.__version__, train_sha256=digest(train),
                dev_sha256=digest(dev), protocol="V2-GPT4-dev6200-byte-v1",
                device_name=torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
                source={p: hashlib.sha256(Path(__file__).with_name(p).read_bytes()).hexdigest()
                        for p in ("forge.py", "model.py", "stories.py", "budget.py")})
    (args.out / "manifest.json").write_text(json.dumps(meta, indent=2, default=str))
    train = sequences(train)
    rng = random.Random(args.seed)
    seen, rows = set(), []
    # Same width, depth, training samples and seed for the two precision controls.
    todo = [(None, Design(args.width, args.depth, b, True)) for b in (2, 4)]
    for generation in range(args.rounds):
        for parent, design in todo:
            estimate = design.estimate()
            if not estimate["memory_ok"]:
                raise ValueError(f"seed exceeds memory limit: {design}")
            seen.add(design)
            label = f"trial-{len(rows):03d}"
            metrics = trial(design, args, train, dev, args.out / (label + ".pt"))
            row = dict(id=label, generation=generation, parent=parent, design=asdict(design),
                       **estimate, **metrics)
            rows.append(row)
            with (args.out / "trials.jsonl").open("a") as f:
                print(json.dumps(row, allow_nan=False), file=f)
            print(label, design, f'{row["bpc"]:.5f} BPC, {row["bpb"]:.5f} BPB', flush=True)
        todo = proposals(rows, seen, args.children, rng)
        if not todo:
            break
    winners = sorted(frontier(rows), key=lambda r: r["bpc"])
    (args.out / "frontier.json").write_text(json.dumps(winners, indent=2))
    return winners


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--lr", type=float, default=0.004)
    p.add_argument("--seed", type=int, default=17)
    for key, default in dict(train_count=4096, dev_count=192, width=64, depth=4,
                             batch=16, length=128, steps=200, rounds=2, children=2).items():
        p.add_argument("--"+key.replace("_", "-"), type=int, default=default)
    args = p.parse_args()
    if any(v <= 0 for k, v in vars(args).items() if k != "seed" and type(v) in (int, float)):
        p.error("search sizes and learning rate must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA is unavailable")
    torch.backends.cuda.matmul.allow_tf32 = False
    run(args)


if __name__ == "__main__":
    main()
