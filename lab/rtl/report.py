"""Cross-check the cycle ledger, matched traces and SKY130 cell areas."""
from collections import Counter
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import sys

SRC = Path(__file__).resolve().parent
ALLOWANCE = 17920
FRAME_BYTES = 8196


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def ledger(frames):
    """Account from the input stream alone, without internal controller signals."""
    history = overwrites = latency = longest = reads = writes = 0
    require(len(frames) % FRAME_BYTES == 0, "Incomplete frames")
    for offset in range(0, len(frames), FRAME_BYTES):
        token, = struct.unpack_from(">I", frames, offset)
        require(token < 2048, "Illegal token")
        if token and history == 384:
            overwrites += 1
        history = min(384, history + 1) if token else 0
        n = min(history, 382)
        # Four headers, scratch clear, optional append + two priming reads,
        # n scan/update slots, 1,280 data words, final writeback.
        elapsed = 4*11 + 256 + 6*bool(token) + 6*n + 1280*10 + 9
        latency += elapsed
        longest = max(longest, elapsed)
        reads += 2048 + history + bool(token) + n
        writes += 1280 + bool(token) + n
    steps = len(frames) // FRAME_BYTES
    return dict(inputs=steps, logits=2048*steps, clocks=latency, max=longest,
                spacing=10, wraps=overwrites), dict(rom_reads=1284*steps,
                ram_reads=reads, ram_writes=writes, max_issue_interval=longest+1)


def check_case(case, mapped, *, require_wrap=True):
    folder = Path(case)
    meta = json.loads((folder/"vectors.json").read_text())
    require(sha(folder/"image.bin") == meta["rom_sha256"], "Image changed")
    require(sha(folder/"vectors.dat") == meta["vectors_sha256"], "Vectors changed")
    expected, traffic = ledger((folder/"vectors.dat").read_bytes())
    require(meta["steps"] == expected["inputs"] > 0, "Frame count mismatch")
    require(traffic["max_issue_interval"] <= ALLOWANCE, "Clock budget exceeded")
    passes = []
    for stage in (["rtl", "gate"] if mapped else ["rtl"]):
        log = (folder/f"{stage}.log").read_text()
        lines = re.findall(r"^PASS (.+)$", log, re.M)
        require(len(lines) == 1, f"Missing unique PASS in {case}/{stage}")
        fields = dict(word.split("=") for word in lines[0].split())
        require(all(int(fields[k]) == v for k, v in expected.items()),
                f"Cycle ledger mismatch in {case}/{stage}")
        passes.append(fields)
    require(passes[0] == passes[-1], f"RTL and mapped traces disagree for {case}")
    fields = passes[0]
    if meta["source"] == "synthetic":
        require(min(int(fields[k]) for k in ("high", "low")) > 0, "Missing saturation endpoint")
    elif require_wrap:
        require(expected["wraps"] > 0 and expected["max"] == 15407,
                "No full-length history scan")
    return dict(**meta, **traffic, compared_logits=expected["logits"],
                latency_sum=expected["clocks"], max_latency=expected["max"],
                min_rom_spacing=expected["spacing"], overwrites=expected["wraps"],
                code_mask=fields["codes"], outputs_at_high_limit=int(fields["high"]),
                outputs_at_low_limit=int(fields["low"]))


def mapping(lib):
    # Independently sum Liberty costs of actual mapped instances.
    areas = {}
    for cell in lib.read_text().split('    cell ("')[1:]:
        area = re.search(r"^        area : ([0-9.]+);", cell, re.M)
        if area:
            areas[cell.split('"', 1)[0]] = Decimal(area[1])
    netlist = Path("mapped.v")
    cells = Counter(re.findall(r"^  (sky130_fd_sc_hd__\w+) \S+ \($",
                               netlist.read_text(), re.M))
    area = sum(count*areas[name] for name, count in cells.items())
    log = Path("map.log").read_text()
    count = int(re.findall(r"Number of cells:\s*(\d+)", log)[-1])
    reported = Decimal(re.search(r"Chip area for module .*: ([0-9.]+)", log)[1])
    require(count == sum(cells.values()) > 0 and area == reported, "Area/count mismatch")
    require(all("lpflow" not in k for k in cells), "Unexpected isolation cell")
    sequential = Decimal(re.search(r"sequential elements: ([0-9.]+)", log)[1])
    ff = {k: v for k, v in cells.items() if re.search(r"__e?dfxtp_\d+$", k)}
    require(sum(n*areas[k] for k, n in ff.items()) == sequential, "Unexpected sequential cells")
    timing = Path("sta.log").read_text()
    setup, hold = map(float, re.findall(r"(-?[0-9.]+)\s+slack \(", timing))
    return dict(corner=lib.stem, lib_sha256=sha(lib), mapped_sha256=sha(netlist),
                cell_count=count, cell_area_um2=float(area),
                sequential_um2=float(sequential), flip_flops=sum(ff.values()),
                period_ns=25, setup_slack_ns=setup, hold_slack_ns=hold,
                conditions="Ideal clock, 2 ns port delays, 0.15 ns input transition, 10 fF load. No wires or memory macros.")


def main(names):
    require(names in (["agecopy", "agecount"], ["agecopy", "agecount", "d4", "d5"]),
            "Expected agecopy agecount [d4 d5]")
    lib = os.environ.get("LIB")
    runs = {name: check_case(name, bool(lib)) for name in names}
    sources = ["faststate.sv", "bench.sv", "oracle.cpp", "../faststate.hpp", "vectors.py"]
    if "d4" in runs:
        sources.append("../../fixed/decoder.cpp")
        for key in ("inputs_sha256", "backbone_sha256", "dev_sha256", "story"):
            require(runs["d4"][key] == runs["d5"][key], f"Controls disagree on {key}")
        for variant in ("agecopy", "agecount"):
            mask = 0
            for run in runs.values():
                if run["variant"] == variant:
                    mask |= int(run["code_mask"], 16)
            require(mask == 0xffff, f"Incomplete state coverage in {variant}")
    if lib:
        sources += ["map.sh", "timing.tcl", "../../rtl/helpers/fanout.py"]
    result = dict(
        scope="nf_faststate only. Each stage checks all output writes against the C++ oracle.",
        stages=["RTL", "zero-delay mapped gates"] if lib else ["RTL"],
        source_sha256={s: sha(SRC/s) for s in sources},
        compared_logits_per_stage=sum(r["compared_logits"] for r in runs.values()),
        latency_sum_per_stage=sum(r["latency_sum"] for r in runs.values()),
        max_issue_interval=max(r["max_issue_interval"] for r in runs.values()),
        allowance=ALLOWANCE, runs=runs)
    if lib:
        result["mapping"] = mapping(Path(lib))
    Path("evidence.json").write_text(json.dumps(result, indent=2)+"\n")
    print(f'Validated {result["compared_logits_per_stage"]:,} logits per stage. See evidence.json.')


if __name__ == "__main__":
    main(sys.argv[1:])
