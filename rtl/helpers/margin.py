"""Sensitivity of a fixed development report to pipeline stalls and utilization."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def analyze(report, receipt, projection):
    cfg, cost = report["config"], report["decision"]["cost"]
    if report["split"] != "dev" or cfg["kv_dim"] != 16 or cfg["heads"]%4:
        raise ValueError("Expected a KV16 development report with complete head tiles")
    model = receipt["stimulus"]["model"]
    if (model["rom_sha256"] != report["fixed_sha256"] or
            model["decoder_sha256"] != report["source"]["decoder.cpp"]):
        raise ValueError("Model trace and development report must match")
    if receipt["liberty_sha256"] != projection["lib_sha256"]:
        raise ValueError("Library mismatch")
    layers,w,h,ff,span = (cfg[k] for k in ("depth","width","heads","ff","context"))
    matrices = [cfg["vocab"]] + [(h+2)*16,w,ff,w]*layers
    if sum(matrices) != model["row_products"] or span != model["input_position"]:
        raise ValueError("Wrong traced shape")
    units = receipt["units"]
    # nf_helper already includes one nf_mul32x18.
    fixed = sum(units[k]["area_um2"] for k in ("nf_attention","nf_helper","nf_attention_post"))
    free = 10.0 - cost["macro_mm2"]
    slabs = sum((r+31)//32 for r in matrices)
    tiles = h//4 * layers
    rows = []
    for sched in cost["schedules"]:
        engines = sched["engines"]
        logic = (fixed + engines*projection["cell_area_um2"])/1e6
        # Illustrative sensitivity, deliberately no overlap credit. Charge
        # final projection + transfer + helper + final rounding per slab.
        drained = sched["scheduled_cycles"] + 9*slabs + tiles
        stalled = drained + tiles*span
        rows.append(dict(engines=engines, mapped_subset_mm2=round(logic,8),
                         residual_cell_mm2={str(p):round(free*p/100-logic,8)
                                            for p in (40,50,60)},
                         base=sched["scheduled_cycles"], with_drains=drained,
                         plus_one_stall_per_tile_position=stalled,
                         stressed_margin_cycles=cost["cycle_limit"]-stalled))
    return dict(scope="Illustrative sensitivity, not a full schedule or floorplan",
                rom_sha256=report["fixed_sha256"], clock_hz=cost["clock_hz"],
                cycle_limit=cost["cycle_limit"], macro_mm2=cost["macro_mm2"],
                non_macro_mm2=round(free,9), projection_slabs=slabs, head_tiles=tiles,
                tile_positions=tiles*span, schedules=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dev",type=Path)
    parser.add_argument("--receipt",type=Path,default=HERE/"evidence.json")
    args = parser.parse_args()
    projection = HERE.parent/"evidence.json"
    out = analyze(*(json.loads(p.read_text()) for p in (args.dev,args.receipt,projection)))
    out.update(margin_source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
               helper_receipt_sha256=sha256(args.receipt.read_bytes()).hexdigest(),
               projection_receipt_sha256=sha256(projection.read_bytes()).hexdigest())
    print(json.dumps(out,indent=2))
