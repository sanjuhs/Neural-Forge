"""Pack abstract memory macros into four quadrants and count unused row sites.

Geometry is in integer nm. This is a fixed-placement experiment, without
signal pins, real wiring, standard cells or electrical verification.
"""
from dataclasses import dataclass
from itertools import combinations

from budget import ROM_BANK_BYTES, SRAM_BANK_BYTES, screen


@dataclass(frozen=True)
class Box:
    left: int
    bottom: int
    right: int
    top: int

    @property
    def area(self):
        return (self.right - self.left) * (self.top - self.bottom)

    def expand(self, dx, dy):
        return Box(self.left - dx, self.bottom - dy, self.right + dx, self.top + dy)

    def contains(self, other):
        return (self.left <= other.left < other.right <= self.right
                and self.bottom <= other.bottom < other.top <= self.top)

    def overlaps(self, other):
        return (self.left < other.right and self.right > other.left
                and self.bottom < other.top and self.top > other.bottom)


DIE = Box(0, 0, 2_920_000, 3_424_655)
SHAPES = {"ROM": (220_000, 295_000), "SRAM": (387_870, 306_775)}
SITE_W, SITE_H = 460, 2720
MIN_SITES = 24  # Drop narrow gaps, including most leftover shelf slivers.


def quadrants(edge, channel):
    core = DIE.expand(-edge, -edge)
    # Center the power corridors to the nearest lower 5 nm grid point.
    x = (DIE.right - channel) // 10 * 5
    y = (DIE.top - channel) // 10 * 5
    areas = [
        Box(l, b, r, t)
        for b, t in ((core.bottom, y), (y + channel, core.top))
        for l, r in ((core.left, x), (x + channel, core.right))
    ]
    if not all(core.contains(q) for q in areas):
        raise ValueError("edge or power reservation too wide for this outline")
    return areas


def pack(rom, sram, quadrants, hx, hy, *, shapes=SHAPES):
    """Balance each type of bank across quadrants. No macro rotations."""
    macros = {}
    for qid, q in enumerate(quadrants):
        y = q.bottom
        for kind, count in (("ROM", rom), ("SRAM", sram)):
            width, height = shapes[kind]
            x = q.left
            for i in range(qid, count, 4):
                if x + width + 2*hx > q.right:
                    x, y = q.left, y + height + 2*hy
                box = Box(x + hx, y + hy, x + hx + width, y + hy + height)
                if not q.contains(box.expand(hx, hy)):
                    raise ValueError(f"{kind}_{i} exceeds quadrant {qid} under this shelf policy")
                if qid % 2:
                    box = Box(q.left + q.right - box.right, box.bottom,
                              q.left + q.right - box.left, box.top)
                if qid >= 2:
                    box = Box(box.left, q.bottom + q.top - box.top,
                              box.right, q.bottom + q.top - box.bottom)
                macros[f"{kind}_{i}"] = box
                x += width + 2*hx
            if qid < count:
                y += height + 2*hy
    return macros


def check_boxes(macros, quadrants, hx, hy, *, shapes=SHAPES):
    """Verify every outline, including its independent routing halo."""
    for name, box in macros.items():
        kind = name.split("_")[0]
        if (box.right - box.left, box.top - box.bottom) != shapes[kind]:
            raise ValueError(f"wrong size for {name}")
        if not any(q.contains(box.expand(hx, hy)) for q in quadrants):
            raise ValueError(f"{name} invades edge or power corridor")
    for (a, left), (b, right) in combinations(macros.items(), 2):
        if left.expand(hx, hy).overlaps(right.expand(hx, hy)):
            raise ValueError(f"halo collision between {a} and {b}")


def row_segments(quadrants, halos):
    """Clip horizontal HD-sized rows against all haloed macro obstructions."""
    for q in quadrants:
        blocks = sorted((m for m in halos if q.overlaps(m)), key=lambda m: m.left)
        first = (q.bottom + SITE_H - 1) // SITE_H
        for line in range(first, q.top // SITE_H):
            y = line * SITE_H
            spans = [(m.left, m.right) for m in blocks if m.bottom < y + SITE_H and y < m.top]
            start = q.left
            for stop, resume in spans + [(q.right, q.right)]:
                left = (start + SITE_W - 1) // SITE_W * SITE_W
                right = stop // SITE_W * SITE_W
                if right - left >= MIN_SITES * SITE_W:
                    yield Box(left, y, right, y + SITE_H)
                start = max(start, resume)


def plan(rom, sram, *, halo_x=8, halo_y=10, edge=20, channel=40,
         utilization=65, logic_mm2=None):
    """Distances are in whole µm. Utilization is a planning percentage."""
    if not all(type(n) is int and n >= 0 for n in (rom, sram, halo_x, halo_y, edge, channel)):
        raise ValueError("bank counts and clearances must be nonnegative integers")
    if not rom + sram or not 0 < utilization <= 100:
        raise ValueError("require at least one macro and 0 < utilization <= 100")
    if logic_mm2 is not None and not 0 <= logic_mm2 < float("inf"):
        raise ValueError("logic area must be finite and nonnegative")
    limits = screen(rom * ROM_BANK_BYTES, sram * SRAM_BANK_BYTES)
    zones = quadrants(edge * 1000, channel * 1000)
    hx, hy = halo_x * 1000, halo_y * 1000
    macros = pack(rom, sram, zones, hx, hy)
    check_boxes(macros, zones, hx, hy)
    halos = [m.expand(hx, hy) for m in macros.values()]
    rows = list(row_segments(zones, halos))
    area = sum(m.area for m in macros.values())
    sites = sum(r.area for r in rows) // (SITE_W * SITE_H)
    free = sites * SITE_W * SITE_H / 1e12
    capacity = free * utilization / 100
    report = dict(
        evidence="pinless abstract outlines and row capacity only",
        rom_banks=rom, sram_banks=sram, memory_ok=limits["memory_ok"],
        outline_mm2=DIE.area/1e12, macro_mm2=area/1e12,
        halo_x_um=halo_x, halo_y_um=halo_y, edge_um=edge, power_cross_um=channel,
        edge_and_power_mm2=(DIE.area - sum(q.area for q in zones))/1e12,
        halo_mm2=(sum(m.area for m in halos) - area)/1e12,
        usable_sites=sites, row_segments=len(rows), row_mm2=free,
        utilization_percent=utilization, logic_capacity_mm2=capacity,
        mapped_logic_mm2=logic_mm2,
        logic_capacity_ok=None if logic_mm2 is None else logic_mm2 <= capacity,
        openroad_checked=False,
    )
    return report, zones, macros, rows
