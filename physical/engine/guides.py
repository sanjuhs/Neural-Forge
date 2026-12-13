"""Reproducible physical measurements that do not require detailed wires."""
import json
import re
import sys
from pathlib import Path

if __package__:
    from .evidence import digest, last_integer, measure_layout, timing, trace_energy, verify_mapping, write
else:
    from evidence import digest, last_integer, measure_layout, timing, trace_energy, verify_mapping, write


def interrupted(text):
    """Use complete optimizer reports only. A progress percentage is provisional."""
    counts = list(re.finditer(r"^\[INFO DRT-0199\] +Number of violations = (\d+)\.", text, re.M))
    if not counts or "Routing completed" in text:
        raise ValueError("Expected an interrupted routing log with at least one complete report")
    table = text[counts[-1].end():].strip().split("[INFO", 1)[0].strip().splitlines()
    if not table or not table[0].startswith("Viol/Layer"):
        raise ValueError("Missing final violation breakdown")
    layers = table[0].split()[1:]
    bins = {}
    for row in table[1:]:
        kind = row.split()[:-len(layers)]
        values = list(map(int, row.split()[-len(layers):]))
        bins[" ".join(kind)] = dict(zip(layers, values, strict=True))
    if sum(sum(v.values()) for v in bins.values()) != int(counts[-1][1]):
        raise ValueError("Violation count disagrees with layer breakdown")
    return dict(status="Interrupted before convergence", completed_pass_counts=[int(m[1]) for m in counts],
                last_complete_pass=bins, wire_database_saved=False, signoff=False)


def route_progress(log, db_hash):
    return {
        "scope": "Only the original antenna-repaired baseline, interrupted during detailed routing",
        "grt_odb_sha256": db_hash, "log_sha256": digest(log), **interrupted(log.read_text()),
    }


def assess():
    mapping = verify_mapping()
    placed = Path("place.log").read_text()
    resized = Path("eco.log")
    routed = resized.read_text() if resized.exists() else placed
    repaired = Path("repair.log").read_text()
    analyzed = Path("timing.log").read_text()
    streamed = Path("stream.log").read_text()
    replay = Path("replay.log").read_text()
    physical = measure_layout("placed.def")
    passed = re.search(r"^PASS (\d+) cycles and (\d+) row completions", replay, re.M)
    if not passed or tuple(map(int, passed.groups())) != (
        mapping["rtl_and_mapped_pass_cycles"], mapping["verified_row_completions"]
    ):
        raise ValueError("Incomplete gate replay")
    if not all(f"All shapes on net {net} are connected." in analyzed for net in ("VDD", "VSS")):
        raise ValueError("Power grid connectivity failed")
    if "All LEF cells have matching GDS" not in streamed or "No orphan cells" not in streamed:
        raise ValueError("Incomplete GDS stream")
    if last_integer(r"Design area (\d+) u", analyzed) != round(physical["occupied_um2_including_taps_excluding_fillers"]):
        raise ValueError("DEF and OpenROAD area disagree")
    m = re.search(r"^Total +(\d+) +(\d+) +[.\d]+% +\d+ / +\d+ / +(\d+)", routed, re.M)
    capacity, demand, overflow = map(int, m.groups())
    result = {
        "scope": "One SKY130 HD projection block. Global guides and nominal RC estimates only.",
        "openroad": re.search(r"^OpenROAD (\S+)", analyzed)[1],
        "orfs_commit": Path("orfs.commit").read_text().strip(),
        "sha256": {f: digest(f) for f in ("mapped.v", "cells.v", "constraints.tcl", "vectors.txt", "before.odb", "grt.odb",
                                           "placed.def", "placed.v", "projection.lef", "repaired.guide")},
        "physical": physical,
        "clock_sinks": last_integer(r"Total number of Sinks: (\d+)", placed),
        "clock_buffers": last_integer(r"Total number of Buffers Inserted: (\d+)", placed),
        "global_route_before_antenna_repair": {
            "nets": last_integer(r"Routed nets: (\d+)", routed),
            "resource": capacity, "demand": demand, "overflow": overflow,
            "estimated_wirelength_um": last_integer(r"Total wirelength: (\d+) um", routed),
        },
        "guide_antenna_check": {
            "jumpers": sum(map(int, re.findall(r"Inserted (\d+) jumpers", repaired))),
            "diodes": sum(map(int, re.findall(r"Inserted (\d+) diodes", repaired))),
            "nets": last_integer(r"Found (\d+) net violations", repaired),
            "pins": last_integer(r"Found (\d+) pin violations", repaired),
        },
        "supply_connectivity_checked": True, "detailed_route_complete": False,
        "timing": {"period_ns": 25, "io_delay_ns": 2, "corner": mapping["corner"], **timing(guide=True)},
        "gate_cycles": int(passed[1]), "gate_rows": int(passed[2]),
        "trace_estimate": trace_energy("placed.v"),
        "top_geometry": json.loads(Path("top/geometry.json").read_text()),
    }
    if resized.exists():
        result["repair"] = {
            "optimization_corner": "ss_100C_1v60",
            "hold_target_ns": float(re.search(r"Hold target: ([.0-9]+) ns", routed)[1]),
            "min_data_arrival_ns": 0, "slew_margin_pct": 15, "cap_margin_pct": 15,
            "retimed_registers": 0,
            "hold_buffers": last_integer(r"Inserted (\d+) hold buffers", routed),
            "resized_instances": last_integer(r"Resized (\d+) instances", routed),
            "design_buffers": last_integer(r"Inserted (\d+) buffers in", routed),
        }
    return result


if __name__ == "__main__":
    if sys.argv[1:] == ["--interrupted"]:
        # Remove the version banner's trailing space for the text archive.
        log = Path("detailed-progress.txt")
        raw = Path("route.log").read_text().splitlines()
        log.write_text("\n".join(line.rstrip() for line in raw) + "\n")
        write("route_status.json", route_progress(log, digest("grt.odb")))
    elif sys.argv[1:]:
        raise SystemExit("Use guides.py [--interrupted]")
    else:
        write("guides.json", assess())
