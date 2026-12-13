"""Cross-check the routed block and record compact, reproducible measurements."""
import hashlib
import json
import re
import sys
from collections import Counter
from decimal import Decimal
from pathlib import Path


HERE = Path(__file__).resolve().parent
RTL = HERE.parents[1] / "rtl"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_mapping():
    mapped = json.loads(Path("mapping.json").read_text())
    for name, path in {
        "rtl": RTL / "projection.sv", "vectors": "vectors.txt",
        "mapped": "mapped.v", "lib": f"pdk/{mapped['corner']}.lib",
    }.items():
        if mapped[f"{name}_sha256"] != digest(path):
            raise ValueError(f"Input mismatch against rtl/check.sh for {name}")
    for line in (HERE / "sources.sha256").read_text().splitlines():
        checksum, path = line.split()
        if digest(Path("pdk") / Path(path).name) != checksum:
            raise ValueError(f"ORFS input mismatch for {path}")
    return mapped


def measure_layout(def_file="routed.def"):
    """Recompute occupied area from physical master dimensions and the DEF."""
    areas = {}
    for line in Path("pdk/sky130_fd_sc_hd_merged.lef").read_text().splitlines():
        if line.startswith("MACRO "):
            name = line.split()[1]
        if line.startswith("  SIZE "):
            width, height = map(Decimal, line.split()[1:4:2])
            areas[name] = width * height
    design = Path(def_file).read_text()
    components = design.split("\nCOMPONENTS ")[1].split("END COMPONENTS")[0]
    counts = Counter(line.split()[2] for line in components.splitlines() if line.startswith("    - "))
    if sum(counts.values()) != int(components.split()[0]):
        raise ValueError("DEF component count mismatch")
    total = sum(n * areas[k] for k, n in counts.items())
    filler_area = sum(n * areas[k] for k, n in counts.items() if "__fill_" in k)
    used = total - filler_area
    sites = re.findall(r"^ROW \S+ unithd .+ DO (\d+) BY 1 STEP 460 0 ;", design, re.M)
    if total != sum(map(int, sites)) * Decimal("0.46") * Decimal("2.72"):
        raise ValueError("Cell area including fillers does not match unithd row area")
    abstract = Path("projection.lef").read_text()
    directions = Counter(re.findall(r"^    DIRECTION (\w+) ;", abstract, re.M))
    if directions != {"INPUT": 298, "OUTPUT": 38, "INOUT": 2} or "SIZE 400 BY 400 ;" not in abstract:
        raise ValueError("Unexpected LEF interface or boundary")
    taps = counts["sky130_fd_sc_hd__tapvpwrvgnd_1"]
    fillers = sum(n for k, n in counts.items() if "__fill_" in k)
    return {
        "width_um": 400, "height_um": 400, "block_area_mm2": 0.16,
        "signal_pins_including_clock": 336, "supply_pins": 2,
        "rows": len(sites), "row_area_um2": float(total),
        "tap_count": taps, "filler_count": fillers,
        "cells_excluding_taps_and_fillers": sum(counts.values()) - taps - fillers,
        "occupied_um2_including_taps_excluding_fillers": float(used),
        "row_utilization_excluding_fillers": round(float(used / total), 6),
    }


def timing(folder=Path("."), *, guide=False):
    log = (folder / ("timing.log" if guide else "extract.log")).read_text()
    complete = "Guide analysis complete" if guide else "Extracted analysis complete"
    setup, hold = map(float, re.findall(r"^worst slack ([-.0-9]+)", log, re.M))
    if complete not in log or (folder / "constraints.rpt").read_text().strip():
        raise ValueError("Timing incomplete or missing constraints")
    for name, value in (("setup", setup), ("hold", hold)):
        path = (folder / f"sta-{name}.rpt").read_text()
        if float(re.search(r"([-.0-9]+) +slack \(", path)[1]) != value:
            raise ValueError(f"{name} path disagrees with slack report")
    annotations = (folder / "annotation.rpt").read_text()
    missing = int(re.search(r"Found (\d+) unannotated drivers", annotations)[1])
    partial = int(re.search(r"Found (\d+) partially unannotated drivers", annotations)[1])
    # CTS balancing loads drive no net. Check their empty outputs directly
    # against the post-route Verilog so missing functional SPEF can't hide.
    netlist = Path("placed.v" if guide else "routed.v").read_text()
    dummy = set(re.findall(r"\b(clkload\d+) \(\.A\(\w+\)\);", netlist))
    absent = set(re.findall(r"^ +(clkload\d+)/[XY]$", annotations, re.M))
    if len(absent) != missing or not absent <= dummy or partial:
        raise ValueError("Review incomplete parasitic annotation")
    electrical = (folder / "electrical.rpt").read_text()
    sections = re.split(r"^max (slew|capacitance|fanout) *$", electrical, flags=re.M)
    violations = {k: v.count("(VIOLATED)") for k, v in zip(sections[1::2], sections[2::2], strict=True)}
    if sum(violations.values()) != electrical.count("(VIOLATED)"):
        raise ValueError("Unrecognized electrical check")
    early = (folder / "input-zero.rpt").read_text()
    return {
        "setup_slack_ns": setup, "hold_slack_ns": hold,
        "input_hold_with_zero_min_arrival_ns": float(re.search(r"([-.0-9]+) +slack \(", early)[1]),
        "zero_min_input_startpoint": re.search(r"^Startpoint: (\S+)", early, re.M)[1],
        "unannotated_unconnected_clock_load_outputs": missing,
        "electrical_violations_reported": sum(violations.values()),
        "violations_by_check": violations,
        "warning_counts": dict(Counter(re.findall(r"\[WARNING ([\w-]+)\]", log))),
    }


def corners(guide=False):
    results = {}
    for name in ("tt_025C_1v80", "ss_100C_1v60", "ff_n40C_1v76", "ff_100C_1v95"):
        path = Path("corners") / name
        results[name] = {"lib_sha256": digest(path / "pvt.lib"), **timing(path, guide=guide)}
    if guide:
        return {
            "scope": "Cell library sweep with nominal global-route RC estimates",
            "placed_def_sha256": digest("placed.def"),
            "cell_corners": results,
        }
    return {
        "scope": "Additional cell corners with unchanged nominal wire RC",
        "routed_def_sha256": digest("routed.def"),
        "cell_corners": results,
    }


def write(path, receipt):
    output = json.dumps(receipt, indent=2) + "\n"
    Path(path).write_text(output)
    print(output, end="")


def last_integer(pattern, log):
    return int(re.findall(pattern, log, re.M)[-1])


def trace_energy(netlist_path="routed.v", *, stimulus="synthetic"):
    """Use every gate pin, not just activity propagated from the input ports."""
    netlist = Path(netlist_path).read_text()
    # Named gate pins, boundary ports and the open outputs of CTS loads.
    expected = len(re.findall(r"\.\w+\(", netlist)) + 336 + len(re.findall(r"\bclkload\d+ ", netlist))
    count = last_integer(r"Annotated (\d+) pin activities", Path("power.log").read_text())
    if count != expected:
        raise ValueError(f"VCD pin count {count} disagrees with simulated interface {expected}")
    flags = [int(line.split()[0], 16) for line in Path("vectors.txt").read_text().splitlines()]
    valid = [f for f in flags if f & 0x180 == 0x80]
    w4 = sum(bool(f & 0x40) for f in valid)
    report = Path("power.rpt").read_text()
    line = next(line for line in report.splitlines() if line.startswith("Total "))
    internal, switching, leakage, total = map(float, line.split()[1:5])
    if "(Watts)" not in report or not 0 < total or abs(internal + switching + leakage - total) > total * 1e-5:
        raise ValueError("Inconsistent power report")
    return {
        "scope": f"Estimated TT power from zero-delay {stimulus} gate activity at 40 MHz",
        "annotated_pins": count, "w2_words": len(valid) - w4, "w4_words": w4,
        "reset_or_idle_cycles": len(flags) - len(valid),
        "internal_w": internal, "switching_w": switching, "leakage_w": leakage,
        "total_w": total, "pj_per_clock": round(total * 25000, 3),
        "pj_per_issued_word_including_idle": round(total * 25000 * len(flags) / len(valid), 3),
    }


def receipt(mapping):
    from klayout.db import __version__ as klayout_version

    place = Path("place.log").read_text()
    repair = Path("repair.log").read_text()
    route = Path("route.log").read_text()
    gds = Path("stream.log").read_text()
    replay = Path("replay.log").read_text()
    layout = measure_layout()
    passed = re.search(r"^PASS (\d+) cycles and (\d+) row completions", replay, re.M)
    if not passed or tuple(map(int, passed.groups())) != (
        mapping["rtl_and_mapped_pass_cycles"], mapping["verified_row_completions"]
    ):
        raise ValueError("Incomplete gate replay")
    if ("All signal nets routed" not in route or "Routing completed" not in route
            or not all(f"All shapes on net {net} are connected." in route for net in ("VDD", "VSS"))):
        raise ValueError("Missing routing or supply connectivity check")
    if "All LEF cells have matching GDS" not in gds or "No orphan cells" not in gds:
        raise ValueError("Incomplete GDS stream")
    area = last_integer(r"Design area (\d+) u", route)
    if area != round(layout["occupied_um2_including_taps_excluding_fillers"]):
        raise ValueError("DEF and OpenROAD area disagree")
    return {
        "scope": "One isolated x32 projection block on SKY130 HD",
        "openroad": re.search(r"^OpenROAD (\S+)", route)[1],
        "klayout": klayout_version,
        "orfs_commit": Path("orfs.commit").read_text().strip(),
        "rtl_sha256": mapping["rtl_sha256"], "mapped_sha256": mapping["mapped_sha256"],
        "routed_def_sha256": digest("routed.def"), "routed_v_sha256": digest("routed.v"),
        "projection_lef_sha256": digest("projection.lef"),
        "vectors_sha256": digest("vectors.txt"),
        "postroute_gate_cycles": int(passed[1]), "postroute_gate_rows": int(passed[2]),
        "physical": layout,
        "clock_sinks": last_integer(r"Total number of Sinks: (\d+)", place),
        "clock_buffers": last_integer(r"Total number of Buffers Inserted: (\d+)", place),
        "antenna_diodes": sum(map(int, re.findall(r"Inserted (\d+) diodes", repair))),
        "all_signal_nets_routed": True,
        "vdd_vss_connectivity_checked": True,
        "wire_length_um": last_integer(r"Total wire length = (\d+) um", route),
        "vias": last_integer(r"Total number of vias = (\d+)", route),
        "openroad_drt_violations": last_integer(r"Number of violations = (\d+)", route),
        "antenna_nets": last_integer(r"Found (\d+) net violations", route),
        "antenna_pins": last_integer(r"Found (\d+) pin violations", route),
        "klayout_beol_grid_violations": last_integer(r"Total violations: (\d+)", Path("klayout.log").read_text()),
        "place_route_warning_counts": dict(Counter(re.findall(r"\[WARNING ([\w-]+)\]", place + repair + route))),
        "timing": {
            "corner": mapping["corner"], "period_ns": 25,
            "setup_uncertainty_ns": 0.25, "hold_uncertainty_ns": 0.05, **timing(),
        },
        "trace_estimate": trace_energy(),
        "top_geometry": json.loads(Path("top/geometry.json").read_text()),
    }


if __name__ == "__main__":
    mapping = verify_mapping()
    if sys.argv[1:] == ["--inputs-only"]:
        sys.exit()
    if sys.argv[1:] in (["--corners"], ["--guide-corners"]):
        write("corners.json", corners(sys.argv[1] == "--guide-corners"))
    else:
        write("evidence.json", receipt(mapping))
