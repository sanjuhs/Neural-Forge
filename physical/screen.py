"""Screen bank counts against a pinless four-quadrant floorplan."""
import argparse
import json
from pathlib import Path

from .layout import plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rom", type=int, required=True, help="16 KiB banks")
    parser.add_argument("--sram", type=int, required=True, help="4 KiB banks")
    parser.add_argument("--out", type=Path, help="generate a floorplan, abstract LEF, DEF and report")
    parser.add_argument("--openroad", action="store_true", help="check generated LEF/DEF with OpenROAD Python")
    parser.add_argument("--logic-mm2", type=float, help="mapped standard-cell area in mm²")
    parser.add_argument("--utilization", type=int, default=65, help="row utilization in percent")
    for name, default in (("halo-x", 8), ("halo-y", 10), ("edge", 20), ("channel", 40)):
        parser.add_argument("--" + name, type=int, default=default, help=f"µm (default {default})")
    args = vars(parser.parse_args())
    out, check = args.pop("out"), args.pop("openroad")
    if check and not out:
        parser.error("--openroad requires --out")
    try:
        report, zones, macros, rows = plan(**args)
        if out:
            from .export import draw, exchange, validate
            out.mkdir(parents=True, exist_ok=True)
            exchange(out, macros, rows)
            draw(out, report, zones, macros, rows)
            if check:
                validate(out, report, zones, macros, rows)
                report["openroad_checked"] = True
            (out / "screen.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
    except (ValueError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
