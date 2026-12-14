"""Stress both GAT1 confidence modes at RTL and optionally on SKY130 HD gates."""
import argparse
from contextlib import chdir
import json
import os
from pathlib import Path
import struct
import subprocess

from lab.rtl import report, vectors
from .selected import ALLOWANCE, SRC, VARIANTS, compile_rtl, run


def synthetic(kind):
    """Exercise exact Q9 edges, a full 65535 gap, ties and both confidence banks."""
    original, _, _ = vectors.synthetic(0)
    tokens = [0, 2047, 2047, 2047, 2047, 9, 11, 9, 11, 0, 1, 2, 1, 2, 3, 4]
    header = struct.pack("<4s6H", b"GAT1", kind, 2048, 384, 158, 32, 9)
    rows = 12 if kind else 8
    gate = bytes((43*row + 71*i + 127) & 255 for row in range(rows) for i in range(128))
    gaps = (0, 1, 255, 256, 257, 511, 512, 513, 1023, 1024, 1025, 1791, 1792, 1793,
            2815, 2816, 2817, 4095, 4096, 4097, 65535)
    logits = []
    for i, lead in enumerate((0, 511, 512, 513, 0, 65535, 1, 512, 0, 511, 512, 0, 0, 257, 513, 1024)):
        peak = (-32768 if i == 11 else -1000 if i in (9, 10) else 32767)
        values = [max(-32768, peak-max(lead, gaps[1+(j+i)%20])) for j in range(2048)]
        # Same lane and opposite lane, with late peaks and runners.
        primary, runner = ((2047, 2045), (0, 1), (2046, 2044), (1023, 1024))[i%4]
        values[primary] = peak
        values[runner] = max(-32768, peak-lead)
        logits.append(struct.pack("<2048h", *values))
    return header+original[16:]+gate, tokens, logits


def simulate(out, lib):
    compile_rtl(out)
    runs = {}
    for kind, name in enumerate(VARIANTS):
        case = run(out/name, *synthetic(kind), out)
        report.require(case["bin_mask"] == "ff" and case["tied_peaks"] > 0, "Missing deficit or tie")
        if kind:
            report.require(0 < case["high_bank_selections"] < case["steps"], "Missing gate bank")
        report.require(min(case["outputs_at_high_limit"], case["outputs_at_low_limit"]) > 0,
                       "Missing saturation endpoint")
        runs[name] = case
    sources = ["synthetic.py", "selected.py", "gate.sv", "bench.sv", "oracle.cpp",
               "../gate.hpp", "../rtl/report.py", "../rtl/vectors.py"]
    result = dict(scope="Synthetic GAT1 checks, isolated controller and datapath.",
                  stages=["RTL"], allowance=ALLOWANCE,
                  compared_logits_per_stage=sum(x["compared_logits"] for x in runs.values()),
                  latency_sum_per_stage=sum(x["latency_sum"] for x in runs.values()), runs=runs)
    if lib:
        env = dict(os.environ, LIB=str(lib))
        subprocess.run(["bash", SRC/"map.sh"], env=env, cwd=out, check=True)
        with chdir(out):
            result["mapping"] = report.mapping(lib)
        for name, case in runs.items():
            stage = out/name
            sim = subprocess.run(["vvp", out/"gate", f'+n={case["steps"]}',
                                  f'+words={(stage/"image.bin").stat().st_size//4}'], cwd=stage,
                                 text=True, stdout=subprocess.PIPE)
            (stage/"gate.log").write_text(sim.stdout)
            report.require(sim.returncode == 0, sim.stdout[-500:])
            summary, = [line for line in sim.stdout.splitlines() if line.startswith("PASS ")]
            report.require(summary in (stage/"rtl.log").read_text().splitlines(),
                           "Gate replay differs from RTL")
        sources += ["map.sh", "timing.tcl", "../../rtl/helpers/fanout.py"]
        result["stages"].append("zero-delay mapped gates")
    result["source_sha256"] = {s: report.sha(SRC/s) for s in sources}
    (out/"evidence.json").write_text(json.dumps(result, indent=2)+"\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lib", type=Path, help="Pinned SKY130 HD Liberty file for mapping")
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        parser.error("Choose a new or empty directory")
    result = simulate(out, args.lib.resolve() if args.lib else None)
    print(f'{result["compared_logits_per_stage"]:,} logits matched per stage. See {out/"evidence.json"}.')


if __name__ == "__main__":
    main()
