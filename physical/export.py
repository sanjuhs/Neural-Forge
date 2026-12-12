"""Generate original pinless exchange views and check OpenDB readback."""
from .layout import Box, DIE, SITE_H, SITE_W, SHAPES, check_boxes


def exchange(out, macros, rows):
    header = 'VERSION 5.8 ;\nDIVIDERCHAR "/" ;\nBUSBITCHARS "[]" ;\n'
    lef = [header, "UNITS", "  DATABASE MICRONS 1000 ;", "END UNITS",
           "MANUFACTURINGGRID 0.005 ;", "SITE NF_SITE", "  CLASS CORE ;",
           "  SYMMETRY Y ;", f"  SIZE {SITE_W/1000} BY {SITE_H/1000} ;", "END NF_SITE"]
    for master, (w, h) in SHAPES.items():
        lef.extend([f"MACRO NF_{master}", "  CLASS BLOCK ;", "  ORIGIN 0 0 ;",
                    f"  SIZE {w/1000} BY {h/1000} ;", f"END NF_{master}"])
    (out / "abstract.lef").write_text("\n".join(lef + ["END LIBRARY", ""]))

    lines = [header, "DESIGN forge_outline ;", "UNITS DISTANCE MICRONS 1000 ;",
             f"DIEAREA ( 0 0 ) ( {DIE.right} {DIE.top} ) ;"]
    for n, row in enumerate(rows):
        orient = "FS" if (row.bottom // SITE_H) % 2 else "N"
        count = (row.right - row.left) // SITE_W
        lines.append(f"ROW ROW_{n} NF_SITE {row.left} {row.bottom} {orient} "
                     f"DO {count} BY 1 STEP {SITE_W} 0 ;")
    lines.append(f"COMPONENTS {len(macros)} ;")
    for name, box in macros.items():
        master = name.split("_")[0]
        lines.append(f"- {name} NF_{master} + FIXED ( {box.left} {box.bottom} ) N ;")
    (out / "outline.def").write_text("\n".join(lines + ["END COMPONENTS", "END DESIGN", ""]))


def validate(out, report, zones, macros, rows):
    """Use the optional OpenROAD Python wheel to round-trip generated geometry."""
    import openroad

    def bounds(r):
        return Box(r.xMin(), r.yMin(), r.xMax(), r.yMax())

    tech = openroad.Tech()
    tech.readLef(str(out / "abstract.lef"))
    design = openroad.Design(tech)
    design.readDef(str(out / "outline.def"))
    block = design.getBlock()
    if block.getDbUnitsPerMicron() != 1000 or bounds(block.getDieArea()) != DIE:
        raise ValueError("unexpected OpenDB units or outline")
    placed = {}
    for inst in block.getInsts():
        name = inst.getName()
        if not inst.isFixed() or inst.getMaster().getName() != "NF_" + name.split("_")[0]:
            raise ValueError(f"wrong OpenDB master or placement status for {name}")
        placed[name] = bounds(inst.getBBox())
    if placed != macros:
        raise ValueError("OpenDB macro geometry differs from plan")
    check_boxes(placed, zones, report["halo_x_um"] * 1000, report["halo_y_um"] * 1000)
    actual = {r.getName(): bounds(r.getBBox()) for r in block.getRows()}
    if actual != {f"ROW_{n}": row for n, row in enumerate(rows)}:
        raise ValueError("OpenDB row geometry differs from plan")
    if design.evalTclString("catch {check_placement} problem") != "0":
        raise ValueError("OpenROAD check_placement failed: " + design.evalTclString("set problem"))


def draw(out, report, zones, macros, rows):
    """Render north-up in the same coordinate frame as OpenDB."""
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 810" width="1000" height="810">',
        '<title>Memory macro placement and potential standard-cell rows</title>',
        '<rect width="1000" height="810" fill="#f8faf9"/>',
        '<g font-family="sans-serif" fill="#172e3c">',
        '<text x="36" y="46" font-size="24" font-weight="bold">SKY130  /  Memory floorplan</text>',
        '<text x="36" y="71" font-size="15">2,920 × 3,424.655 µm   •   Abstract outlines only</text>',
    ]

    def rectangle(b, color):
        parts.append(f'<rect x="{b.left}" y="{b.bottom}" width="{b.right - b.left}" '
                     f'height="{b.top - b.bottom}" fill="{color}"/>')

    parts.append('<g transform="translate(36 776) scale(0.000196 -0.000196)">')
    rectangle(DIE, "#263e4d")
    for zone in zones:
        rectangle(zone, "#d4dde1")
    # Merge rows only for display. Preserve individual sites in the DEF.
    strips = []
    for row in sorted(rows, key=lambda b: (b.left, b.right, b.bottom)):
        if (strips and strips[-1].left == row.left and strips[-1].right == row.right
                and strips[-1].top == row.bottom):
            row = Box(row.left, strips.pop().bottom, row.right, row.top)
        strips.append(row)
    for strip in strips:
        rectangle(strip, "#b7e8d6")
    for name, box in macros.items():
        rectangle(box, "#235fa5" if name.startswith("ROM") else "#c27722")
    parts.append('</g>')
    labels = [
        ("ROM banks", report["rom_banks"], "#235fa5"),
        ("SRAM banks", report["sram_banks"], "#c27722"),
        ("Cell rows", f'{report["row_mm2"]:.3f} mm²', "#b7e8d6"),
        ("Halos and gaps", "", "#d4dde1"),
        ("Edge and power cross", "", "#263e4d"),
    ]
    for i, (label, value, color) in enumerate(labels):
        y = 138 + i * 40
        parts.append(f'<rect x="652" y="{y-15}" width="17" height="17" fill="{color}"/>'
                     f'<text x="682" y="{y}" font-size="17">{label}</text>'
                     f'<text x="964" y="{y}" text-anchor="end" font-size="17">{value}</text>')
    details = [
        f'Memory area   {report["macro_mm2"]:.3f} mm²',
        f'Halo per side   {report["halo_x_um"]} µm X, {report["halo_y_um"]} µm Y',
        f'Power cross   {report["power_cross_um"]} µm',
        f'Edge clearance   {report["edge_um"]} µm',
        f'Logic budget at {report["utilization_percent"]}% occupancy',
        f'{report["logic_capacity_mm2"]:.3f} mm²',
        "Pin access, routing, voltage drop",
        "and timing remain untested.",
    ]
    for i, (text, y) in enumerate(zip(details, (377, 411, 445, 479, 565, 610, 727, 751))):
        parts.append(f'<text x="652" y="{y}" font-size="{34 if i == 5 else 17}">{text}</text>')
    parts.append("</g></svg>")
    (out / "outline.svg").write_text("\n".join(parts), encoding="utf-8")
