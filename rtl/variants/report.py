"""Recount each mapped cell and require matching RTL/gate-level simulations."""
from collections import Counter
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def block(top, library):
    net = Path(top+".v")
    count = Counter(re.findall(r'^  (sky130_fd_sc_hd__\w+) \S+ \($', net.read_text(), re.M))
    total = sum(v*library[k] for k,v in count.items())
    mapping = Path(top+".map").read_text()
    cells = int(re.findall(r'Number of cells:\s*(\d+)', mapping)[-1])
    area = Decimal(re.search(r"Chip area for module .*: ([0-9.]+)", mapping)[1])
    if not cells or cells != sum(count.values()) or area != total or any("lpflow" in k for k in count):
        raise ValueError(f"Unexpected mapping or area mismatch in {top}")
    sta = Path(top+".sta").read_text()
    setup, hold = map(float, re.findall(r'(-?[0-9.]+)\s+slack \(', sta))
    return dict(cell_count=cells, area_um2=float(area),
                sequential_um2=float(re.search(r"sequential elements: ([0-9.]+)", mapping)[1]),
                setup_slack_ns=setup, hold_slack_ns=hold, netlist_sha256=sha(net))


def main():
    lib = Path(os.environ["LIB"])
    area = {}
    for section in lib.read_text().split('    cell ("')[1:]:
        value = re.search(r'^        area : ([0-9.]+);', section, re.M)
        if value:
            area[section.split('"', 1)[0]] = Decimal(value[1])
    passes = [Path(k+".log").read_text().splitlines()[0] for k in ["rtl", "gates"]]
    if not passes[0].startswith("PASS ") or passes[0] != passes[1]:
        raise ValueError("RTL and gate receipts differ")
    proof = "SAT proof finished - no model found: SUCCESS!"
    if proof not in Path("shift_proof.log").read_text():
        raise ValueError("Missing shift proof")
    units = ["nf_trit_x32", "nf_shift_pair", "nf_serial_w2"]
    receipt = dict(scope="Isolated standard cells, ideal clocks, no extracted parasitics",
                   corner=lib.stem, period_ns=25, rtl_and_gates=passes[0],
                   shift_pair_sat=proof, proof_sha256=sha(HERE/"shift_proof.sv"),
                   liberty_sha256=sha(lib), rtl_sha256=sha(HERE/"variants.sv"),
                   vectors_sha256=sha("vectors.txt"),
                   units={top: block(top, area) for top in units})
    Path("evidence.json").write_text(json.dumps(receipt, indent=2)+"\n")


if __name__ == "__main__":
    main()
