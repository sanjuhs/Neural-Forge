"""Stress both MEM1 action modes at RTL and optionally on SKY130 HD gates."""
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
    # Begin with no BOS to force the optional cold action read. Later BOS
    # tokens clear the stream. Exercise every ID quarter and repeated suffixes.
    original, _, logits = vectors.synthetic(kind)
    tokens = [2047, 2047, 2047, 2047, 0, 1, 512, 1024, 1536, 2, 3, 4,
              0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 1, 2, 1, 2, 3, 4, 5, 6]
    header = struct.pack("<4s6H", b"MEM1", kind, 2048, 352, 160, 32, 9)
    if kind == 0:
        # First 16 predecessor rows select increments 0, 1, 2, 3.
        actions = bytes(0xe4 if i < 16 or i in (512, 1024) else (i*19+5) & 255 for i in range(2048))
    else:
        actions = bytearray((i*31+9) & 255 for i in range(2048))
        actions[0] = actions[2047] = 255  # four matching bits must saturate
        actions[1:5] = bytes([0x11, 0x31, 0x72, 0xff])
    lut = bytes(x & 255 for i in range(512) for x in (i*61-128, i*35+127))
    return header+original[16:4112]+actions+lut, tokens, logits


def simulate(out, lib):
    compile_rtl(out)
    runs = {}
    for kind, name in enumerate(VARIANTS):
        case = run(out/name, *synthetic(kind), out)
        report.require(case["count_mask"] == "f", "Missing counter value")
        report.require(min(case["outputs_at_high_limit"], case["outputs_at_low_limit"]) > 0,
                       "Missing saturation endpoint")
        runs[name] = case
    sources = ["synthetic.py", "selected.py", "memory.sv", "bench.sv", "oracle.cpp",
               "../memory.hpp", "../rtl/report.py", "../rtl/vectors.py"]
    result = dict(scope="Synthetic MEM1 checks, isolated controller and datapath.",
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
            sim = subprocess.run(["vvp", out/"gate", f'+n={case["steps"]}'], cwd=stage,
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
