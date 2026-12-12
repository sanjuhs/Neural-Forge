"""Train and integer-check an isolated hash-table ablation on the pilot split."""
import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
import random
import time

import torch
import torch.nn.functional as F

from budget import screen
from forge import BOS, PAD, digest, evaluate, learning_rate, minibatch, sequences
from model import DelayNet, Design, quantize
from replay import codes, pack, rounded_div, stream, unpack
from stories import load

BASE = Design(width=64, depth=4, bits=4, dilated=True)
SALTS = (0x2D3, 0x1B7, 0x3A5)  # Separate the 2-, 3-, and 4-byte hash domains.


def estimate(rows):
    """Hold the original bank scheduling fixed and serialize extra ROM accesses."""
    if type(rows) is not int or rows < 0 or rows & (rows - 1):
        raise ValueError("use zero for control or a power-of-two row count")
    base = BASE.estimate()
    size = rows * BASE.width // 2
    # Per suffix, 3 XOR steps, 1 salt/mask, 8 x32 reads (10 clocks each),
    # then 16 four-lane adds. Also charge one history update and final clip.
    extra = 1 + 3 * (4 + 8*10 + 16) + 16 if rows else 0
    return dict(screen(base["rom_bytes"] + size, base["sram_bytes"], base["cycles"] + extra),
                table_bytes=size, extra_cycles=extra, extra_adds=3*BASE.width if rows else 0,
                history_bits=35 if rows else 0, accumulator_bits=9*BASE.width if rows else 0)


def hash_inputs(tokens, table):
    """Sum available suffix vectors up to and including each current input byte."""
    buckets = table.size(0)
    word = torch.zeros_like(tokens)
    valid = torch.ones_like(tokens, dtype=torch.bool)
    result = 0
    for lag in range(4):
        prev = F.pad(tokens, (lag, 0), value=BOS)[:, :tokens.size(1)]
        valid = valid & (prev != BOS)
        word = word | ((prev & 255) << (8*lag))
        if lag:
            h = word ^ (word >> 11)
            h = h ^ (h >> 7)
            h = h ^ (h >> 9)
            index = (h ^ SALTS[lag-1]) & (buckets-1)
            result = result + F.embedding(index, table) * valid.unsqueeze(-1)
    return result


class HashPilot(DelayNet):
    def __init__(self, rows):
        budget = estimate(rows)
        if not budget["memory_ok"] or not budget["cycles_ok"]:
            raise ValueError("outside the pilot budget")
        super().__init__(BASE)
        self.rows = rows
        self.table = torch.nn.Parameter(torch.zeros(rows, BASE.width)) if rows else None

    def forward(self, tokens):
        if not self.rows:
            return super().forward(tokens)
        x = F.embedding(tokens, quantize(self.embedding, 127, 32, weight=True))
        added = hash_inputs(tokens, quantize(self.table, 7, 16, weight=True))
        x = quantize(x + added, 127, 32)
        # The projected pilot has no separate hidden-input API. Keep its original
        # forward intact and check zero-table identity against that implementation.
        for i, (lag, scales) in enumerate(zip(BASE.delays, BASE.layer_scales)):
            prev = F.pad(x, (0, 0, lag, 0))[:, :x.size(1)]
            up = quantize(self.layers[i], self.limit, scales[0], weight=True)
            down = quantize(self.down[i], self.limit, scales[1], weight=True)
            h = F.leaky_relu(F.linear(torch.cat((x, prev), -1), up), negative_slope=0.25)
            x = quantize(x + F.linear(quantize(h, 127, 32), down), 127, 32)
        return F.linear(x, quantize(self.head, 127, 256, weight=True),
                        quantize(self.bias, 127, 32, weight=True))


def packed(model):
    data = pack(model)
    if model.rows:
        pair = codes(model.table, 16, 7).reshape(-1, 2) & 15
        data += bytes((pair[:, 0] | (pair[:, 1] << 4)).tolist())
    if len(data) != estimate(model.rows)["rom_bytes"]:
        raise ValueError("packed size does not match the table budget")
    return data


def integer_stream(data, rows, tokens):
    """One story at a time. Decode low nibbles first and update a rolling word."""
    if len(data) != estimate(rows)["rom_bytes"]:
        raise ValueError("wrong image length")
    if not rows:
        yield from stream(data, BASE, tokens)
        return
    split = BASE.estimate()["rom_bytes"]
    embed, up, down, head, bias = unpack(data[:split], BASE)
    raw = torch.frombuffer(bytearray(data[split:]), dtype=torch.uint8).int()
    code = torch.stack((raw & 15, raw >> 4), dim=1).view(rows, BASE.width)
    if (code == 8).any():
        raise ValueError("reserved int4 code")
    table = torch.where(code < 8, code, code - 16)
    rings = [deque([torch.zeros(BASE.width, dtype=torch.int32)] * k) for k in BASE.delays]
    scales = BASE.layer_scales
    word = available = 0
    for token in tokens:
        x = embed[token]
        if token != BOS:
            word = ((word << 8) | token) & 0xFFFFFFFF
            available = min(4, available + 1)
        else:
            word = available = 0
        for n in range(2, available+1):
            h = word & ((1 << (8*n)) - 1)
            for shift in (11, 7, 9):
                h ^= h >> shift
            x = x + (table[(h ^ SALTS[n-2]) & (rows-1)] << 1)
        x = x.clamp(-127, 127)
        for i, ring in enumerate(rings):
            u, d = scales[i]
            dot = up[i] @ torch.cat((x, ring.popleft()))
            ring.append(x)
            h = rounded_div(torch.where(dot < 0, dot, 4*dot), 4*u).clamp(-127, 127)
            x = rounded_div(x*d + down[i] @ h, d).clamp(-127, 127)
        yield head @ x + (bias << 8)


@torch.inference_mode()
def check(model, data, story):
    tokens = [BOS, *story.encode("utf-8")[:-1]]
    predicted = model(torch.tensor([tokens]))[0] * 8192
    replayed = torch.stack(list(integer_stream(data, model.rows, tokens)))
    torch.testing.assert_close(predicted, replayed.float(), atol=0, rtol=0)
    return replayed.numel()


def trial(train, dev, seed, rows, steps, out):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = HashPilot(rows)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004)
    scored = 0
    started = time.monotonic()
    for step in range(steps):
        # Identical scored crops, real history and padding for all three arms.
        x, y = minibatch(train, rng, 16, 128, sum(BASE.delays) + 3)
        scored += int((y != PAD).sum())
        optimizer.param_groups[0]["lr"] = learning_rate(step, steps, 0.004)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
    elapsed = time.monotonic() - started
    data = packed(model)
    matched = check(model, data, dev[0])
    result = dict(seed=seed, rows=rows, steps=steps, scored_bytes=scored,
                  train_seconds=elapsed, replay_logits=matched,
                  image_sha256=hashlib.sha256(data).hexdigest(),
                  **estimate(rows), **evaluate(model, dev, "cpu"))
    (out / f"seed-{seed}-rows-{rows}.bin").write_bytes(data)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=400)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("steps must be positive")
    torch.set_num_threads(1)
    train, dev = load(args.data)
    args.out.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[1]
    files = ("byte_hash/pilot.py", "model.py", "forge.py", "budget.py", "replay.py", "stories.py")
    manifest = dict(source={f: hashlib.sha256((root/f).read_bytes()).hexdigest() for f in files},
                    torch_version=torch.__version__, cpu_threads=1, steps=args.steps,
                    design=BASE.record(), train_sha256=digest(train), dev_sha256=digest(dev),
                    seeds=[17, 23], table_rows=[0, 128, 1024], protocol="V2-GPT4-dev6200-byte-v1")
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    train = sequences(train)
    for seed in manifest["seeds"]:
        for rows in manifest["table_rows"]:
            record = trial(train, dev, seed, rows, args.steps, args.out)
            with (args.out / "trials.jsonl").open("a") as ledger:
                print(json.dumps(record, allow_nan=False), file=ledger)
            print(f'seed {seed}, {rows} rows, dev {record["bpc"]:.5f} BPC', flush=True)


if __name__ == "__main__":
    main()
