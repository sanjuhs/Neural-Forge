"""Place four copies of the projection LEF beside the pinless 72/8 plan."""
import json
import os
import re
from decimal import Decimal
from pathlib import Path
import subprocess
import sys

from physical.export import exchange
from physical.layout import Box, DIE, SHAPES, check_boxes, plan, row_segments


def geometry():
    _, zones, memory, _ = plan(72, 8)
    # One 400 x 400 um abstract in each inner quadrant corner. Keep the
    # same 8 um horizontal and 10 um vertical clearance as the memories.
    engines = {}
    for i, q in enumerate(zones):
        x = q.left + 8_000 if i % 2 else q.right - 408_000
        y = q.bottom + 10_000 if i >= 2 else q.top - 410_000
        # Snap away from the power cross. Common multiples of met2/met4
        # pitches in X, and met1/met3/met5 pitches plus row height in Y.
        x = (x + (919 if i % 2 else 0)) // 920 * 920
        y = (y + (13_599 if i >= 2 else 0)) // 13_600 * 13_600
        engines[f"ENGINE_{i}"] = Box(x, y, x + 400_000, y + 400_000)
    boxes = memory | engines
    check_boxes(boxes, zones, 8_000, 10_000, shapes=SHAPES | {"ENGINE": (400_000, 400_000)})
    rows = list(row_segments(zones, [b.expand(8_000, 10_000) for b in boxes.values()]))
    return memory, engines, rows


def check_signal_tracks(abstract, engines):
    counts = {"met2": 0, "met3": 0}
    for block in abstract.split("  PIN ")[1:]:
        if "USE SIGNAL" not in block:
            continue
        layer = re.search(r"LAYER (met[23])", block)[1]
        rect = re.search(r"RECT +([-.0-9 ]+) ;", block)[1].split()
        left, bottom, right, top = (int(Decimal(x) * 1000) for x in rect)
        for b in engines.values():
            # Doubled center coordinates keep half-grid errors visible.
            if layer == "met2":
                aligned = (left + right + 2 * b.left) % 920 == 460
            else:
                aligned = (bottom + top + 2 * b.bottom) % 1360 == 680
            if not aligned:
                raise ValueError(f"Off-track signal pin on {layer}")
        counts[layer] += 1
    if sum(counts.values()) != 336:
        raise ValueError("Incomplete signal pin geometry")
    return counts


def draw(path, memory, engines, rows):
    """North-up view of the exact OpenDB geometry and placement sites."""
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="768" viewBox="0 0 1000 768">',
        '<title>Four x32 projection engines in the 10 mm² SKY130 planning region</title>',
        '<rect width="1000" height="768" fill="#f4f7fb"/>',
        '<g font-family="Arial,sans-serif" fill="#162f4f">',
        '<g transform="translate(28 734) scale(0.000204 -0.000204)">',
    ]

    def rect(b, color):
        parts.append(f'<rect x="{b.left}" y="{b.bottom}" width="{b.right-b.left}" '
                     f'height="{b.top-b.bottom}" fill="{color}"/>')

    rect(DIE, "#193652")
    for q in plan(72, 8)[1]:
        rect(q, "#d8e1eb")
    # Coalesce consecutive standard-cell rows across equal site spans.
    strips = []
    for b in sorted(rows, key=lambda b:(b.left, b.right, b.bottom)):
        if strips and (strips[-1].left, strips[-1].right, strips[-1].top) == (b.left, b.right, b.bottom):
            b = Box(b.left, strips.pop().bottom, b.right, b.top)
        strips.append(b)
    palette = {"ROM": "#2f65a8", "SRAM": "#ea9a43", "ENGINE": "#874bb5"}
    for b in strips:
        rect(b, "#86d3bd")
    for name, b in (memory | engines).items():
        rect(b, palette[name.split("_")[0]])
    parts.append('</g>')
    for n, b in enumerate(engines.values()):
        x = 28 + (b.left + b.right)*0.000102
        y = 740 - (b.top + b.bottom)*0.000102
        parts.append(f'<text x="{x}" y="{y}" text-anchor="middle" fill="white" font-size="18">E{n}</text>')

    def label(y, text, size=16, color="#162f4f"):
        parts.append(f'<text x="660" y="{y}" font-size="{size}" fill="{color}">{text}</text>')

    label(57, "SKY130   /   10 mm²", 17, "#2f65a8")
    label(103, "Four projection engines", 26)
    label(132, "2,920 × 3,424.655 µm")
    for i, (color, name) in enumerate([
            (palette["ROM"], "72 ROM banks  ·  16 KiB each"),
            (palette["SRAM"], "8 SRAM banks  ·  4 KiB each"),
            (palette["ENGINE"], "4 engines  ·  400 × 400 µm each"),
            ("#86d3bd", "Available cell rows"),
            ("#d8e1eb", "Clearances and gaps"),
            ("#193652", "Edge and power corridors")]):
        y = 203 + i*38
        parts.append(f'<rect x="660" y="{y-15}" width="18" height="18" fill="{color}"/>'
                     f'<text x="692" y="{y}" font-size="17">{name}</text>')
    area = sum(b.area for b in rows) / 1e12
    label(473, "Available row area", 16)
    label(512, f"{area:.3f} mm²", 29)
    label(549, f"{area/2:.3f} mm² at 50% utilization")
    label(653, "OpenDB verified all 84 outlines.")
    label(680, "Memory blocks have no pins.")
    label(707, "Top-level wiring remains open.")
    path.write_text("\n".join(parts + ["</g></svg>", ""]))


def check(build):
    memory, engines, rows = geometry()
    out = build / "top"
    out.mkdir(exist_ok=True)
    exchange(out, memory, rows)
    # Keep the generated memory LEF intact. The engine uses its own abstract.
    path = out / "outline.def"
    text = path.read_text().replace("COMPONENTS 80 ;", "COMPONENTS 84 ;")
    additional = "".join(f"- {name} nf_projection + FIXED ( {b.left} {b.bottom} ) N ;\n"
                         for name, b in engines.items())
    path.write_text(text.replace("END COMPONENTS", additional + "END COMPONENTS"))
    script = Path(__file__).resolve().with_name("top.tcl")
    with (out / "readback.log").open("w") as log:
        subprocess.run([os.getenv("OPENROAD", "openroad"), "-no_init", "-threads", "1",
                        "-exit", str(script)], cwd=build, stdout=log, stderr=subprocess.STDOUT, check=True)
    actual = {}
    for line in (out / "bounds.txt").read_text().splitlines():
        name, n, *bounds = line.split()
        if int(n) != (338 if name in engines else 0):
            raise ValueError("Unexpected OpenDB pin count for " + name)
        actual[name] = Box(*map(int, bounds))
    if actual != memory | engines:
        raise ValueError("Unexpected OpenDB instance bounds")
    draw(out / "overview.svg", memory, engines, rows)
    row_area = sum(r.area for r in rows) / 1e12
    report = {
        "scope": "Geometry only, pinless memories and no inter-block nets",
        "rom": 72, "sram": 8, "projection_blocks": 4,
        "instance_bounds_verified": len(actual), "projection_pins_per_copy": 338,
        "on_track_signal_pins_per_copy": check_signal_tracks((build / "projection.lef").read_text(), engines),
        "available_rows_mm2": row_area, "cell_capacity_at_50pct_mm2": row_area * 0.50,
    }
    (out / "geometry.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    check(Path(sys.argv[1]))
