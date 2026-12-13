"""Export paged W2/W4 MQA to fixed-point ROM and score a frozen split on CPU.

Run as python -m fixed.study from the repo root. Only the export, reference
floating-point comparison, and conversion of rational probabilities to BPC
use floating-point operations. The streaming decoder is integer-only.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import tempfile
import time

import numpy as np

from .cost import D, EXP_SIZE, POLICY, schedule
from .reference import parity
from night_adapt import packed_coefficients
from night_data import HASH, SPLITS, digest, docs
from night_final import summarize
from night_eval import page_table
from night_model import Config

DENOM = np.asarray([1 << 52, 1 << 52, 1 << 62], dtype=np.uint64)
STAGES = ("residual", "norm", "qkv", "rotation", "score", "attended", "relu", "logit")


def fixed16(x, fractional, signed=False):
    """Host export. Round to nearest, ties towards positive infinity."""
    x = np.floor(np.asarray(x, dtype=np.float64) * 2**fractional + 0.5)
    if not np.isfinite(x).all() or x.min() < (-32768 if signed else 0) or x.max() >= (32768 if signed else 65536):
        raise ValueError("Fixed-point coefficient outside supported range")
    return x.astype("<i2" if signed else "<u2").tobytes()


def export(cfg, image, decoder, policy, copy):
    """Export the complete little-endian ROM, including token decoder bytes."""
    if not (cfg.width <= 512 and cfg.ff <= 2048 and cfg.width%16 == cfg.ff%16 == 0
            and cfg.context <= 256 and cfg.heads <= 32 and cfg.depth <= 16
            and cfg.embed_bits == 4 and cfg.vocab in (1024,2048,4096) and cfg.kv_dim == D):
        raise ValueError("Unsupported dimensions for fixed decoder")
    if len(image) != cfg.budget(0)["rom_bytes"] or not 0 < len(decoder) < 65536:
        raise ValueError("Invalid model or decoder size")
    temp = policy["temperature"]
    if not isinstance(copy,bool) or not math.isfinite(temp) or temp <= 0:
        raise ValueError("Invalid policy or copy flag")
    k = round(256 / temp)
    if not (128 <= k <= 512 and temp == 256/k):
        raise ValueError("Inverse temperature must be exactly on Q8 grid")
    # A single power-of-two adjustment for the entire weight image. Leave
    # headroom for large learned scales without changing the ROM footprint.
    offset = adjustment = 0
    for _,rows,cols,bits in cfg.matrices():
        offset += rows*cols*bits//8
        scales = np.frombuffer(image,"<f2",rows,offset).astype(np.float64)
        if not np.isfinite(scales).all() or scales.min() <= 0:
            raise ValueError("Expected positive finite scales")
        maximum = scales.max() / (2 if bits == 2 else 1)
        while maximum * (1 << (18-adjustment)) >= 65535.5:
            adjustment += 1
            if adjustment > 6:
                raise ValueError("Weight coefficient range exceeds Q12")
        offset += 2*rows
    rom = bytearray(struct.pack("<16H", 0x3146, cfg.width, cfg.heads, cfg.ff,
                                cfg.depth, cfg.context, cfg.embed_bits,
                                cfg.attention_bits or cfg.bits, cfg.bits, cfg.down_bits or cfg.bits,
                                k, round(math.sqrt(cfg.width)*2048), int(copy), len(decoder), cfg.vocab, adjustment))
    offset = 0

    def take(n):
        nonlocal offset
        offset += n
        return image[offset-n:offset]

    for _, rows, cols, bits in cfg.matrices():
        rom += take(rows*cols*bits//8)
        scales = np.frombuffer(take(2*rows), "<f2")
        codes = fixed16(scales, 18-adjustment-int(bits == 2))
        if np.frombuffer(codes, "<u2").min() == 0:
            raise ValueError("Row scale underflow")
        rom += codes
    norm = np.frombuffer(take(2*(2*cfg.depth+1)*cfg.width), "<f2")
    rom += fixed16(norm, 14)
    rom += fixed16(np.frombuffer(take(2*cfg.context*D), "<f2"), 14, signed=True)
    assert offset == len(image)
    rom += fixed16(page_table(cfg).numpy(), 14, signed=True)
    rom += fixed16(np.exp2(-np.arange(EXP_SIZE)/EXP_SIZE), 15)
    rom += packed_coefficients(policy) if copy else bytes(POLICY)
    rom += decoder
    return bytes(rom)


def prepare(trial, data, selection_path, frozen=None):
    """Validate configuration, static data and policy before touching a scoring split."""
    cfg = Config(**json.loads((trial/"plan.json").read_text())["config"])
    image = (trial/"model.bin").read_bytes()
    selected = json.loads(selection_path.read_text())
    if selected.get("mode") != "paged" or selected["image_sha256"] != hashlib.sha256(image).hexdigest():
        raise ValueError("Expected a matching paged selection")
    meta = json.loads((data/"metadata.json").read_text())
    decoder = (data/"decoder.bin").read_bytes()
    if (meta["vocab"] != cfg.vocab or meta["inputs"]["valid"] != HASH["valid"]
            or len(decoder) != selected["decoder_bytes"]
            or hashlib.sha256(decoder).hexdigest() != meta["sha256"]["decoder.bin"]):
        raise ValueError("Incompatible decoder or corpus")
    copy = selected["selected"]["copy"]
    rom = export(cfg, image, decoder, selected["policy"], copy)
    if frozen is not None and rom != frozen.read_bytes():
        raise ValueError("Export changed after freeze")
    cost = schedule(cfg, len(decoder), copy)
    if cost["rom_bytes"] != len(rom) or cost["minimum_passing_engines"] is None:
        raise ValueError(f"Deployment screen failed: {cost}")
    return cfg, rom, selected, meta, cost


def load_split(data, split, meta):
    name = split + ".jsonl"
    if digest(data/name) != meta["sha256"][name]:
        raise ValueError(f"Data hash mismatch for {name}")
    records = docs(data, split)
    stats = dict(stories=len(records), targets=sum(len(r["ids"])-1 for r in records),
                 chars=sum(r["chars"] for r in records), bytes=sum(r["bytes"] for r in records))
    start, end, size = SPLITS[split]
    if (stats != meta["splits"][split] or len(records) != end-start or stats["bytes"] != size
            or any(not 1 <= r["chars"] <= r["bytes"] for r in records)):
        raise ValueError("Wrong document counts")
    return records


def execute(exe, tmp, rom, vocab, records, *, trace=False):
    """Use a fresh decoder process, one cold start per story in corpus order."""
    (tmp/"fixed.bin").write_bytes(rom)
    with (tmp/"tokens.bin").open("wb") as f:
        for row in records:
            ids = row["ids"]
            if len(ids)<2 or ids[0] != 0 or min(ids[1:]) <= 0 or max(ids) >= vocab:
                raise ValueError("Invalid token sequence")
            f.write(struct.pack("<I",len(ids)))
            f.write(np.asarray(ids,dtype="<u2").tobytes())
    cmd = [exe.resolve(), tmp/"fixed.bin", tmp/"tokens.bin", tmp/"masses.bin"]
    if trace:
        cmd.append(tmp/"trace.bin")
    result = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, text=True)
    counts = [int(s) for s in result.stdout.split()]
    if len(counts) != len(STAGES)+1:
        raise ValueError("Missing decoder diagnostics")
    diagnostics = dict(clipped=dict(zip(STAGES,counts[:-1])), zero_mass_targets_floored=counts[-1])
    masses = np.fromfile(tmp/"masses.bin", dtype="<u8").reshape(-1,3)
    if len(masses) != sum(len(row["ids"])-1 for row in records):
        raise ValueError("Truncated probabilities")
    if (masses > DENOM).any() or not masses.min():
        raise ValueError("Invalid probabilities")
    return diagnostics, masses


def execute_groups(exe, tmp, rom, vocab, records, workers=1):
    """Partition only at story boundaries. Merge in the original source order."""
    from concurrent.futures import ThreadPoolExecutor
    if not 1 <= workers <= 32 or not records:
        raise ValueError("Need one to 32 workers and at least one story")
    if workers == 1:
        return execute(exe, tmp, rom, vocab, records)
    def shard(chunk):
        with tempfile.TemporaryDirectory(dir=tmp) as folder:
            return execute(exe, Path(folder), rom, vocab, chunk)
    size = (len(records)+workers-1)//workers
    chunks = [records[i:i+size] for i in range(0,len(records),size)]
    with ThreadPoolExecutor(workers) as pool:
        batches = list(pool.map(shard, chunks))
    counts = {stage:sum(d["clipped"][stage] for d,_ in batches) for stage in STAGES}
    floors = sum(d["zero_mass_targets_floored"] for d,_ in batches)
    return dict(clipped=counts, zero_mass_targets_floored=floors), np.concatenate([m for _,m in batches])


def per_story(records, masses):
    """The host takes logs only after the integer probability path has returned."""
    loss = -np.log(masses.astype(np.float64)/DENOM.astype(np.float64))
    rows, offset = [], 0
    for r in records:
        n = len(r["ids"])-1
        plain, calibrated, selected = loss[offset:offset+n].sum(0)
        rows.append(dict(chars=r["chars"], bytes=r["bytes"], targets=n,
                         plain_nats=float(plain), calibrated_nats=float(calibrated),
                         selected_nats=float(selected)))
        offset += n
    if offset != len(masses):
        raise ValueError("Wrong number of predictions")
    return rows


def evaluate(trial, data, exe, workdir, *, split="dev", selection=None, frozen=None,
             draws=10000, seed=731, workers=1):
    if split not in SPLITS or (split != "dev" and frozen is None):
        raise ValueError("For a held-out split, pass the ROM frozen at development time")
    if draws < 1 or seed < 0:
        raise ValueError("Invalid bootstrap settings")
    started = time.monotonic()
    selection = selection or trial/"paged.json"
    cfg, rom, sel, meta, cost = prepare(trial, data, selection, frozen)
    # Use an artificial repeated pattern for preflight. It exercises copying
    # and at least two wraps, and leaves all holdout stories single-pass.
    rng = np.random.default_rng(17)
    xs = rng.integers(1,cfg.vocab,2*cfg.context+17).tolist()
    xs[7:15] = xs[:8]
    test_ids = [0,*xs]
    with tempfile.TemporaryDirectory(dir=workdir) as root:
        tmp = Path(root)
        _, probe = execute(exe,tmp,rom,cfg.vocab,[dict(ids=test_ids)],trace=True)
        check = parity(cfg,rom,test_ids,tmp/"trace.bin",probe)
        check["example"] = "synthetic"
        records = load_split(data,split,meta)
        start = time.monotonic()
        diag, masses = execute_groups(exe,tmp,rom,cfg.vocab,records,workers)
        elapsed = time.monotonic()-start
        if split == "dev":
            index = next(i for i,r in enumerate(records) if len(r["ids"]) > 2*cfg.context+1)
            row = records[index]
            _, evidence = execute(exe,tmp,rom,cfg.vocab,[row],trace=True)
            begin = sum(len(r["ids"])-1 for r in records[:index])
            np.testing.assert_array_equal(evidence,masses[begin:begin+len(evidence)])
            check["dev"] = dict(index=index, **parity(cfg,rom,row["ids"],tmp/"trace.bin",evidence))
    rows = per_story(records,masses)
    report = summarize(rows,draws=draws,seed=seed)
    source_dir = Path(__file__).resolve().parent
    source = {f: digest(source_dir/f) for f in ("decoder.cpp","reference.py","cost.py","study.py")}
    source.update({f: digest(source_dir.parent/f) for f in ("night_model.py","night_eval.py",
                   "night_final.py","night_adapt.py","night_data.py","night_cost.py","budget.py")})
    report.update(split=split, range_nonempty=list(SPLITS[split][:2]), config=asdict(cfg),
                  paged=True, anchor=False, image_sha256=sel["image_sha256"],
                  fixed_sha256=hashlib.sha256(rom).hexdigest(), selection_sha256=digest(selection),
                  decoder_sha256=meta["sha256"]["decoder.bin"], split_sha256=meta["sha256"][split+".jsonl"],
                  source=source, decision=dict(cost=cost, copy=sel["selected"]["copy"],
                      temperature=sel["policy"]["temperature"], policy=sel["policy"]),
                  execution=dict(workers=workers, executable_sha256=digest(exe), numpy_version=np.__version__,
                      scoring_seconds=elapsed, total_seconds=time.monotonic()-started),
                  arithmetic="integer through all three probability numerators",
                  scale_fraction_bits=18-rom[30],
                  denominators=DENOM.tolist(), diagnostics=diag, parity=check, per_story=rows)
    if split == "dev":
        # Read only the pinned floating-point development score. No fitting.
        report["regular_paged_dev_bpc"] = sel["selected"]["bpc"]
        report["fixed_minus_regular_bpc"] = report["scores"]["selected"]["bpc"] - sel["selected"]["bpc"]
    return report, rom


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trial", type=Path)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--exe", type=Path, required=True)
    p.add_argument("--selection", type=Path, help="Defaults to the trial's paged.json")
    p.add_argument("--split", choices=tuple(SPLITS), default="dev")
    p.add_argument("--out", type=Path, required=True, help="New report JSON path")
    p.add_argument("--rom", type=Path, help="New ROM output path on development")
    p.add_argument("--frozen", type=Path, help="Existing ROM to verify byte for byte")
    p.add_argument("--draws", type=int, default=10000)
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--seed", type=int, default=731)
    a = p.parse_args()
    if a.split != "dev" and (a.frozen is None or a.rom is not None):
        p.error("Held-out scoring requires --frozen and cannot export a new ROM")
    if a.out.exists() or (a.rom and (a.rom.exists() or a.rom.resolve() == a.out.resolve())):
        p.error("Choose new, separate outputs")
    for path in [a.out,a.rom]:
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
    report, rom = evaluate(a.trial,a.data,a.exe,a.out.parent,split=a.split,selection=a.selection,
                           frozen=a.frozen,draws=a.draws,seed=a.seed,workers=a.workers)
    if a.rom:
        with a.rom.open("xb") as f:
            f.write(rom)
    with a.out.open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write("\n")
    print(json.dumps({k:report[k] for k in ("split","fixed_sha256","scores","diagnostics","parity","execution")},
                     indent=2,allow_nan=False))


if __name__ == "__main__":
    main()
