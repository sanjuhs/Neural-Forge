"""Estimate placed gate switching on a small slice of a fixed decoder workload."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

if __package__:
    from .evidence import HERE, RTL, digest, trace_energy, write
    from .schedule import activity, row_major
else:
    from evidence import HERE, RTL, digest, trace_energy, write
    from schedule import activity, row_major


def replay(build, trial, vectors, out, *, consecutive):
    guide = json.loads((build / "guides.json").read_text())
    out.mkdir(parents=True)
    for name in ("placed.v", "grt.odb", "cells.v", "constraints.tcl"):
        if digest(build / name) != guide["sha256"][name]:
            raise ValueError(f"Changed guide input {name}")
        shutil.copyfile(build / name, out / name)
    (out / "pdk").symlink_to(build / "pdk", target_is_directory=True)
    subprocess.run([sys.executable, RTL / "image_check.py", trial, out, "--vectors", vectors], check=True)
    os.chdir(out)
    check = json.loads(Path("image_check.json").read_text())
    trace = check["trace"]
    if (check["all_rows"] or trace["fixed_sha256"] != digest(trial / "fixed.bin")
            or trace["image_sha256"] != digest(trial / "model.bin")
            or not trace["prefix_parity"]["passed"]):
        raise ValueError("Need a matching fixed model with a checked prefix")
    if consecutive:
        stimulus = Path("vectors.txt")
        rows = row_major(stimulus.read_text().splitlines())
        stimulus.write_text("\n".join(rows) + "\n")
        rerun = subprocess.check_output(["vvp", "image_sim"], text=True)
        if rerun.splitlines()[0] != check["result"]:
            raise ValueError("Reordered RTL result differs")
    subprocess.run(["iverilog", "-g2012", "-s", "projection_tb", "-s", "monitor", "-o", "gate_sim",
                    "cells.v", "placed.v", RTL / "projection_tb.sv", HERE / "monitor.sv"], check=True)
    run = subprocess.check_output(["vvp", "gate_sim"], text=True)
    Path("replay.log").write_text(run)
    passed = re.search(r"^PASS (\d+) cycles and (\d+) row completions$", run, re.M)
    if not passed or passed[0] != check["result"] or int(passed[2]) != check["rows"]:
        raise ValueError("Gate trace disagrees with RTL")
    with Path("power.log").open("w") as log:
        subprocess.run([os.getenv("OPENROAD", "openroad"), "-no_init", "-threads", "1", "-exit",
                        HERE / "guide_power.tcl"], stdout=log, stderr=subprocess.STDOUT, check=True)
    power = trace_energy("placed.v", stimulus="fixed-model")
    if power["annotated_pins"] != guide["trace_estimate"]["annotated_pins"]:
        raise ValueError("Annotation coverage changed")
    write("model_trace.json", {
        "schedule": "row_major" if consecutive else "broadcast_16",
        **activity(Path("vectors.txt").read_text().splitlines()),
        "scope": "First 16 rows per matrix at one input position. Nominal guide RC and isolated engine.",
        "model_sha256": check["model_sha256"], "fixed_sha256": trace["fixed_sha256"],
        "vectors_sha256": check["vectors_sha256"], "stimulus_sha256": digest("vectors.txt"),
        "placed_v_sha256": digest("placed.v"), "grt_odb_sha256": digest("grt.odb"),
        "dev_sha256": trace["dev_sha256"], "dev_index": trace["dev_index"],
        "input_position": trace["input_position"], "matrices": trace["matrices"],
        "gate_cycles": int(passed[1]), "gate_rows": int(passed[2]), "trace_estimate": power,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("build", "trial", "vectors", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--row-major", action="store_true", help="Issue consecutive words of one row at a time")
    args = parser.parse_args()
    replay(args.build.resolve(), args.trial.resolve(), args.vectors.resolve(), args.out.resolve(),
           consecutive=args.row_major)
