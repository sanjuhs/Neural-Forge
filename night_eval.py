"""Cold-start BPE scoring with local attention and a fixed-size RoPE table.

Use unpack(cfg, image) as the model. Rotary phases repeat at the context
boundary by default. Set model.anchor=True to retain BOS and compose
32 rotary pages before phases repeat. Set only model.paged=True for paged
phases without retaining BOS. Prior tokens remain visible as on a
streaming decoder. Neither EOS targets nor padding contribute to the loss.
"""
from copy import deepcopy
import math

import torch
import torch.nn.functional as F

from night_model import encode, rope


def _check(model):
    if not model.decoded or model.q != 1:
        raise ValueError("Use unpack(cfg, image) to score deployed weights")


def page_table(cfg):
    """Additional binary16 phases for 32 whole-context rotations."""
    frequencies = 10000.**(-torch.arange(0, cfg.kv_dim, 2)/cfg.kv_dim)
    angles = torch.outer(torch.arange(32)*cfg.context, frequencies)
    return torch.stack((angles.cos(), angles.sin()), -1).half()


def _phase(model, steps, pages):
    t = model.cfg.context
    local = model.phase[steps % t]
    if pages is None:
        return local
    c, s = local.float().unbind(-1)
    u, v = pages[(steps // t) % 32].float().unbind(-1)
    return torch.stack((c*u - s*v, s*u + c*v), -1).half()


def _project(block, hidden, phase):
    cfg = block.cfg
    b, t, _ = hidden.shape
    z = F.linear(block.pre(hidden), block.qkv)
    z = z.view(b, t, cfg.heads+2, cfg.kv_dim)
    query, key, value = z.split((cfg.heads, 1, 1), dim=2)
    query = rope(query.transpose(1, 2), phase)
    key = rope(key.transpose(1, 2), phase).transpose(1, 2)
    codes, scales = encode(torch.cat([key, value], dim=2), 8)
    return query, codes.to(torch.int8), scales


def _finish(block, x, y):
    y = y.transpose(1, 2).reshape(*x.shape[:2], -1)
    x = x + F.linear(y, block.out)
    return x + F.linear(F.relu(F.linear(block.post(x), block.up)), block.down)


@torch.inference_mode()
def parallel(model, ids, *, snapshots=None):
    """Compute the complete matrix of logits for independent right-padded stories."""
    _check(model)
    cfg = model.cfg
    x = F.embedding(ids, model.table) * math.sqrt(cfg.width)
    t = ids.shape[1]
    steps = torch.arange(t, device=x.device)
    anchor = getattr(model, "anchor", False)
    if anchor and cfg.context < 2:
        raise ValueError("Anchoring requires at least two slots")
    paged = anchor or getattr(model, "paged", False)
    pages = page_table(cfg).to(x.device) if paged else None
    phase = _phase(model, steps, pages).to(x.dtype)
    age = steps[:, None] - steps[None, :]
    visible = (age >= 0) & (age < cfg.context - int(anchor))
    if anchor:
        visible[:, 0] = True
    for block in model.blocks:
        query, codes, scales = _project(block, x, phase)
        if snapshots is not None:
            snapshots.append((codes, scales))
        kv = codes.to(x.dtype) * scales.to(x.dtype)
        k, v = kv.transpose(1, 2).split(1, dim=1)
        y = F.scaled_dot_product_attention(query, k, v, attn_mask=visible, enable_gqa=True)
        x = _finish(block, x, y)
    return F.linear(model.norm(x), model.table)


def _summary(temp, losses, chars, size):
    nats = math.fsum(losses)
    if not math.isfinite(nats):
        raise ValueError("Non-finite loss")
    bits = nats/math.log(2)
    return dict(temperature=temp, nats=nats, bpc=bits/chars, bpb=bits/size)


@torch.inference_mode()
def evaluate(model, records, batch_size=8, *, temperature=1., per_story=False, temperatures=()):
    """Score every BPE target once and keep per-story losses in the input order.

    Optional temperatures produce a grid of loss summaries for calibration on
    a development set. Pass a single frozen temperature to score holdouts.
    """
    _check(model)
    records = list(records)
    if not records or batch_size < 1:
        raise ValueError("Need at least one document and a positive batch size")
    temperatures = list(dict.fromkeys([float(temperature), *map(float, temperatures)]))
    if any(not math.isfinite(t) or t <= 0 for t in temperatures):
        raise ValueError("Temperatures must be finite and positive")
    size = chars = targets = 0
    for row in records:
        ids = row["ids"]
        if len(ids) < 2 or ids[0] != 0 or min(ids[1:]) <= 0 or max(ids) >= model.cfg.vocab:
            raise ValueError("Expected a single leading BOS and nonempty BPE targets")
        if not 1 <= row["chars"] <= row["bytes"]:
            raise ValueError("Bad document counts")
        size += row["bytes"]
        chars += row["chars"]
        targets += len(ids)-1
    order = sorted(range(len(records)), key=lambda i: len(records[i]["ids"]))
    by_temp = {t: [0.]*len(records) for t in temperatures}
    for start in range(0, len(order), batch_size):
        indices = order[start:start+batch_size]
        rows = [torch.tensor(records[i]["ids"], dtype=torch.long) for i in indices]
        tokens = torch.nn.utils.rnn.pad_sequence(rows, batch_first=True).to(model.table.device)
        logits = parallel(model, tokens[:, :-1]).flatten(0, 1).float()
        labels = tokens[:, 1:]
        for temp in temperatures:
            losses = F.cross_entropy(logits if temp == 1 else logits/temp, labels.flatten(),
                                     ignore_index=0, reduction="none")
            values = losses.view_as(labels).sum(1, dtype=torch.float64).tolist()
            for i, value in zip(indices, values):
                by_temp[temp][i] = value
    summaries = [_summary(t, by_temp[t], chars, size) for t in temperatures]
    result = dict(summaries[0], chars=chars, bytes=size, targets=targets, stories=len(records))
    if per_story:
        result["story_nats"] = by_temp[temperatures[0]]
    if len(summaries) > 1:
        result["calibration"] = summaries
    return result


class Decoder:
    """One-token reference with a ring of signed int8 vectors and binary16 scales."""
    def __init__(self, model):
        _check(model)
        self.model = model
        self.position = 0
        cfg = model.cfg
        shape = (cfg.depth, cfg.context, 2)
        device = model.table.device
        self.anchor = getattr(model, "anchor", False)
        self.span = cfg.context - int(self.anchor)
        if self.span < 1:
            raise ValueError("Anchoring requires at least two slots")
        paged = self.anchor or getattr(model, "paged", False)
        self.pages = page_table(cfg).to(device) if paged else None
        self.codes = torch.empty(*shape, cfg.kv_dim, dtype=torch.int8, device=device)
        self.scales = torch.empty(*shape, 1, dtype=torch.float16, device=device)

    def write_slot(self):
        if self.anchor:
            return 0 if self.position == 0 else 1+(self.position-1) % self.span
        return self.position % self.span

    @torch.inference_mode()
    def step(self, token):
        model = self.model
        cfg = model.cfg
        slot = self.write_slot()
        x = model.table[token].view(1, 1, -1) * math.sqrt(cfg.width)
        step = torch.tensor([self.position], device=x.device)
        phase = _phase(model, step, self.pages).to(x.dtype)
        end = self.position+1
        start = max(int(self.anchor), end-self.span)
        slots = torch.arange(start, end, device=x.device)
        if self.anchor:
            slots = F.pad(1 + (slots-1) % self.span, (1, 0))
        else:
            slots = slots % self.span
        for i, block in enumerate(model.blocks):
            query, codes, scales = _project(block, x, phase)
            self.codes[i, slot].copy_(codes[0, 0])
            self.scales[i, slot].copy_(scales[0, 0])
            kv = self.codes[i, slots].to(x.dtype) * self.scales[i, slots].to(x.dtype)
            k, v = kv.transpose(0, 1).unsqueeze(0).split(1, dim=1)
            y = F.scaled_dot_product_attention(query, k, v, enable_gqa=True)
            x = _finish(block, x, y)
        self.position = end
        return F.linear(model.norm(x), model.table)[0, 0]


@torch.inference_mode()
def verify_cache(model, token_ids, *, high_precision=True):
    """Compare all cache writes and logits to parallel evaluation, including wrap.

    Double precision suppresses differences in accumulation order between
    batched GEMM and one-row GEMV. Weights, KV codes and scales remain packed
    at the same precision. This is a software parity test, not an RTL check.
    """
    _check(model)
    if high_precision:
        model = deepcopy(model).double()
    ids = torch.as_tensor(token_ids, device=model.table.device).reshape(1, -1)
    if not ids.numel():
        raise ValueError("Need tokens to replay")
    cache = Decoder(model)
    snapshots = []
    reference = parallel(model, ids, snapshots=snapshots)[0]
    writes = []
    scale_writes = []
    logits = []
    for token in ids[0]:
        slot = cache.write_slot()
        logits.append(cache.step(token))
        writes.append(cache.codes[:, slot].clone())
        scale_writes.append(cache.scales[:, slot].clone())
    actual = torch.stack(logits)
    expected_codes = torch.stack([codes[0] for codes, _ in snapshots])
    expected_scales = torch.stack([scales[0] for _, scales in snapshots])
    errors = (torch.stack(writes, dim=1) != expected_codes).sum().item()
    scale_errors = (torch.stack(scale_writes, dim=1) != expected_scales).sum().item()
    max_diff = (actual-reference).abs().max().item()
    return dict(arithmetic=str(reference.dtype), inputs=len(logits), wraps=max(0, len(logits)-1-int(cache.anchor))//cache.span,
                cache_bytes=cache.codes.nbytes+cache.scales.nbytes,
                kv_bytes_checked=expected_codes.nbytes+expected_scales.nbytes,
                code_mismatches=errors, scale_mismatches=scale_errors,
                logits=actual.numel(), max_logit_error=max_diff,
                passed=(errors == scale_errors == 0 and max_diff <= (1e-9 if high_precision else 1e-4)))
