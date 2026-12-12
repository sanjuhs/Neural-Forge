"""Verify the mapped-cell count and area independently, then save a compact receipt."""
from collections import Counter
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import re


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


lib = Path(os.environ['LIB'])
areas = {}
for cell in lib.read_text().split('    cell ("')[1:]:
    name = cell.split('"', 1)[0]
    a = re.search(r'^        area : ([0-9.]+);', cell, re.M)
    if a:
        areas[name] = Decimal(a[1])
instances = Counter(re.findall(r'^  (sky130_fd_sc_hd__\w+) \S+ \($',
                               Path("mapped.v").read_text(), re.M))
total = sum(n * areas[k] for k, n in instances.items())
log = Path("map.log").read_text()
count = int(re.findall(r'Number of cells:\s*(\d+)', log)[-1])
reported = Decimal(re.search(r"Chip area for module .*: ([0-9.]+)", log)[1])
if sum(instances.values()) != count or total != reported or not count:
    raise ValueError("Yosys and independent count/area results disagree")
if any("lpflow" in k for k in instances):
    raise ValueError("Special power cell mapped to regular logic")

passes = []
for source in ("rtl.log", "gates.log"):
    passed = re.search(r"^PASS (\d+) cycles and (\d+) row completions", Path(source).read_text())
    passes.append(tuple(map(int, passed.groups())))
if passes[0] != passes[1]:
    raise ValueError("Simulation receipts differ")
timing = Path("sta.log").read_text()
setup, hold = map(float, re.findall(r'(-?[0-9.]+)\s+slack \(', timing))
receipt = {
    "scope": "One x32 projection engine, isolated ideal clock, no wires",
    "corner": lib.stem, "lib_sha256": sha(lib),
    "rtl_sha256": sha(Path(__file__).with_name("projection.sv")),
    "vectors_sha256": sha(Path("vectors.txt")),
    "mapped_sha256": sha(Path("mapped.v")),
    "rtl_and_mapped_pass_cycles": passes[0][0],
    "verified_row_completions": passes[0][1],
    "cell_count": count,
    "cell_area_um2": float(total),
    "sequential_um2": float(re.search(r"sequential elements: ([0-9.]+)", log)[1]),
    "period_ns": 25, "setup_slack_ns": setup, "hold_slack_ns": hold,
}
Path("evidence.json").write_text(json.dumps(receipt, indent=2) + "\n")
