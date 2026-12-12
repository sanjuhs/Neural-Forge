"""CPU streaming sampler for a frozen packed MQA trial. No training data required."""
import argparse
from collections import deque
import hashlib
import json
import math
from pathlib import Path
import random
import struct
import sys
import time

import torch
import torch.nn.functional as F

import night_adapt as adapt
from night_data import packed_decoder, table
from night_eval import Decoder, _phase
from night_integer import IntegerStudent
from night_model import Config, encode, rope


def store(tensor):
    return tensor.half().float()


class StreamingInteger(Decoder):
    """One position per call, sharing IntegerStudent's int16 × integer projections."""

    def __init__(self, student):
        super().__init__(student.net)
        self.projections = student.matrices

    @torch.inference_mode()
    def step(self, token):
        cfg = self.model.cfg
        if not 0 <= token < cfg.vocab or (token == 0) != (self.position == 0):
            raise ValueError("Start with a single BOS, then feed positive token IDs")
        slot = self.write_slot()
        end = self.position + 1
        slots = torch.arange(max(int(self.anchor), end - self.span), end)
        if self.anchor:
            slots = F.pad(1 + (slots-1) % self.span, (1, 0))
        else:
            slots %= self.span
        phase = _phase(self.model, torch.tensor([self.position]), self.pages).float()
        x = store(self.model.table[token].view(1, 1, -1) * math.sqrt(cfg.width))
        mul = self.projections
        for i, block in enumerate(self.model.blocks):
            key = f"blocks.{i}."
            qkv = mul[key+"qkv"](store(block.pre(x)))
            q, k, v = qkv.view(1, 1, cfg.heads+2, cfg.kv_dim).split((cfg.heads, 1, 1), 2)
            q = store(rope(q.transpose(1, 2), phase))
            k = rope(k.transpose(1, 2), phase).transpose(1, 2)
            codes, scales = encode(torch.cat((k, v), 2), 8)
            self.codes[i, slot].copy_(codes[0, 0])
            self.scales[i, slot].copy_(scales[0, 0])
            kv = self.codes[i, slots].float() * self.scales[i, slots].float()
            k, v = kv.transpose(0, 1).unsqueeze(0).split(1, dim=1)
            # Arrange all queries as rows sharing the same KV matrix. Keep the
            # reduction width fixed before the first wrap and mask unused slots.
            count = len(slots)
            if count < cfg.context:
                k = F.pad(k, (0, 0, 0, cfg.context-count))
                v = F.pad(v, (0, 0, 0, cfg.context-count))
            logits = store((q.transpose(1, 2) @ k.transpose(-1, -2))/math.sqrt(cfg.kv_dim))
            logits[..., count:] = -math.inf
            y = store(store(logits.softmax(-1)) @ v)
            x = store(x + mul[key+"out"](y.reshape(1, 1, -1)))
            z = mul[key+"up"](store(block.post(x)))
            x = store(x + mul[key+"down"](store(F.relu(z))))
        self.position = end
        return mul["table"](store(self.model.norm(x)))[0, 0]


def copy_signal(history):
    """Compute only the most recent suffix match, with no access to targets."""
    best = 0
    followers = []
    for end in range(len(history)-2, -1, -1):
        length = 0
        while (length < min(adapt.MAX_ORDER, end+1) and
               history[end-length] == history[-1-length]):
            length += 1
        if length > best:
            best = length
            followers.clear()
        if length == best and best and len(followers) < 4:
            followers.append(history[end+1])
    if not followers:
        return -1, ()
    category = 0 if len(followers) == 1 else (1 if len(set(followers)) == 1 else 2)
    bucket = 6*(min(best, 5)-1) + 2*category + int(followers[0] >= 512)
    return bucket, tuple(followers[i % len(followers)] for i in range(4))


class Sampler:
    """Independent cold starts. Only matching tickets and temperature affect sampling."""

    def __init__(self, student, selection, seed):
        self.decoder = StreamingInteger(student)
        self.rng = random.Random(seed)
        self.temperature = selection["policy"]["temperature"]
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("Invalid calibrated temperature")
        use_copy = selection["selected"]["copy"]
        if not isinstance(use_copy, bool):
            raise ValueError("Need a Boolean copy decision")
        self.lut = adapt.packed_coefficients(selection["policy"]) if use_copy else None
        self.history = deque(maxlen=adapt.RING if self.lut else 0)
        self.copies = 0

    def step(self, token):
        logits = self.decoder.step(token)
        if token:
            self.history.append(token)
        return logits

    def sample(self, logits):
        if self.lut:
            index, tickets = copy_signal(self.history)
            if tickets and self.rng.getrandbits(8) < self.lut[index]:
                self.copies += 1
                return tickets[self.rng.getrandbits(2)]
        probs = (logits / self.temperature).softmax(-1)
        cumulative = probs.double().cumsum(0)
        if not math.isfinite(cumulative[-1].item()):
            raise ValueError("Nonfinite predictive distribution")
        value = self.rng.random() * cumulative[-1].item()
        return int(torch.searchsorted(cumulative, torch.tensor(value, dtype=torch.float64), right=True))


def decode_table(raw, vocab):
    start = 2 * (vocab+1)
    if start > len(raw):
        raise ValueError("Truncated decoder")
    offsets = struct.unpack_from(f"<{vocab+1}H", raw)
    if offsets[:2] != (0, 0) or offsets[-1] != len(raw)-start or any(
            a >= b for a, b in zip(offsets[1:], offsets[2:])):
        raise ValueError("Invalid decoder offsets")
    return [raw[start+a:start+b] for a, b in zip(offsets, offsets[1:])]


def load_trial(trial, data, selection_path=None):
    cfg = Config(**json.loads((trial/"plan.json").read_text())["config"])
    selection = json.loads((selection_path or trial/"paged.json").read_text())
    image = (trial/"model.bin").read_bytes()
    if hashlib.sha256(image).hexdigest() != selection["image_sha256"]:
        raise ValueError("Selection was calibrated on a different model")
    mode = selection.get("mode", "anchor")
    if mode not in ("anchor", "paged"):
        raise ValueError("Unknown rotary mode")
    raw = (data/"decoder.bin").read_bytes()
    if len(raw) != selection["decoder_bytes"]:
        raise ValueError("Decoder size differs from selected trial")
    meta = json.loads((data/"metadata.json").read_text())
    if hashlib.sha256(raw).hexdigest() != meta["sha256"]["decoder.bin"]:
        raise ValueError("Decoder checksum mismatch")
    pieces = decode_table(raw, cfg.vocab)
    student = IntegerStudent(cfg, image, anchor=mode=="anchor", paged=True)
    return student, selection, pieces


def prompt_tokens(prompt, data, pieces):
    if not prompt:
        return []
    from tokenizers import Tokenizer
    meta = json.loads((data/"metadata.json").read_text())
    raw = (data/"tokenizer.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != meta["sha256"]["tokenizer.json"]:
        raise ValueError("Tokenizer checksum mismatch")
    tok = Tokenizer.from_str(raw.decode())
    if packed_decoder(table(tok)) != (data/"decoder.bin").read_bytes():
        raise ValueError("Prompt tokenizer disagrees with decoder")
    ids = tok.encode(prompt, add_special_tokens=False).ids
    if 0 in ids or b"".join(pieces[i] for i in ids) != prompt.encode():
        raise ValueError("Prompt must round-trip and exclude the story separator")
    return ids


def generate(student, selection, pieces, prompt_ids, seed, max_new):
    if max_new < 1:
        raise ValueError("Need a positive generation limit")
    state = Sampler(student, selection, seed)
    begin = time.perf_counter()
    logits = state.step(0)
    for token in prompt_ids:
        logits = state.step(token)
    out = bytearray()
    emitted = 0
    for i in range(max_new):
        token = state.sample(logits)
        if not token:
            break
        emitted += 1
        out.extend(pieces[token])
        if i + 1 < max_new:
            logits = state.step(token)
    elapsed = time.perf_counter() - begin
    stats = dict(seed=seed, prompt_tokens=len(prompt_ids), generated_tokens=emitted,
                 stop="separator" if not token else "limit", copies=state.copies,
                 temperature=state.temperature, elapsed_seconds=elapsed,
                 forward_steps=state.decoder.position, steps_per_second=state.decoder.position/elapsed)
    return bytes(out), stats


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trial", type=Path)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--selection", type=Path, help="Defaults to the trial's paged.json")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--prompt", default="")
    p.add_argument("--max-new", type=int, default=160)
    p.add_argument("--stats", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    student, policy, pieces = load_trial(args.trial, args.data, args.selection)
    ids = prompt_tokens(args.prompt, args.data, pieces)
    suffix, stats = generate(student, policy, pieces, ids, args.seed, args.max_new)
    print(args.prompt + suffix.decode("utf-8", errors="replace"))
    if args.stats:
        print(json.dumps(stats), file=sys.stderr)
