"""Compare ROM density, physical row space and idealized streaming bandwidth."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

from budget import MACRO_LIMIT_MM2, ROM_BANK_BYTES, ROM_BANK_LIMIT, SRAM_BANK_BYTES, SRAM_BANK_LIMIT
from physical.layout import pack, check_boxes, quadrants, row_segments
from .table import DEFAULT_TABLE, load

TARGET_HZ = 40_000_000
STEPS_PER_SECOND = 100


def ceildiv(a, b):
    return (a + b - 1) // b


def stream_floor(bank, count, nbytes, engines):
    """Optimistic cycles for a single contiguous burst, including first latency.

    A group shares issue ports. A bank accepts one request per issue interval.
    Outputs ultimately cross a bus with 'engines' 32-bit consumers per clock.
    """
    if (count <= 0 or count % bank.banks_per_group or engines < 1 or nbytes < 0):
        raise ValueError("invalid bank grouping, engine count or traffic")
    if not nbytes:
        return 0
    words = ceildiv(nbytes * 8, bank.word_bits)
    ports = count // bank.banks_per_group * bank.ports_per_group
    issue = ceildiv(words, ports)
    cooldown = (ceildiv(words, count) - 1) * bank.issue_cycles + 1
    bus = ceildiv(words * bank.word_bits, 32 * engines)
    return max(issue, cooldown, bus) + bank.latency_cycles - 1


def _largest(limit, fits):
    """Last satisfying integer for a monotone predicate over 1..limit."""
    lo, hi = 0, max(0, limit)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if fits(mid):
            lo = mid
        else:
            hi = mid - 1
    return lo


def compare(rom, sram, *, sram_bytes=SRAM_BANK_LIMIT * SRAM_BANK_BYTES,
            engines=1, reserve_cycles=100_000, sram_transfer_bytes=0):
    if rom.kind != "rom" or sram.kind != "sram":
        raise ValueError("pair one ROM with one SRAM")
    if any(type(x) is not int for x in (sram_bytes, engines, reserve_cycles, sram_transfer_bytes)):
        raise ValueError("counts must be integers")
    if min(sram_bytes, engines) < 1 or min(reserve_cycles, sram_transfer_bytes) < 0:
        raise ValueError("invalid memory, traffic or cycle count")
    ns = ceildiv(sram_bytes, sram.capacity * sram.banks_per_group) * sram.banks_per_group
    group = rom.banks_per_group
    available = round(MACRO_LIMIT_MM2 * 1e12) - ns * sram.area_nm2
    area_count = max(0, available // (rom.area_nm2 * group)) * group
    result = dict(rom=rom.id, sram=sram.id, sram_banks=ns, area_only_rom_banks=area_count)
    # A single clearance envelope conservatively covers both bank families.
    hx = max(rom.halo_x_nm, sram.halo_x_nm)
    hy = max(rom.halo_y_nm, sram.halo_y_nm)
    shapes = {"ROM": (rom.width_nm, rom.height_nm), "SRAM": (sram.width_nm, sram.height_nm)}
    zones = quadrants(20_000, 40_000)

    def fits(groups):
        try:
            pack(group * groups, ns, zones, hx, hy, shapes=shapes)
        except ValueError:
            return False
        return True

    nr = group * _largest(area_count // group, fits)
    if not nr:
        return dict(**result, error="No full ROM group fits this area and shelf policy")
    macros = pack(nr, ns, zones, hx, hy, shapes=shapes)
    check_boxes(macros, zones, hx, hy, shapes=shapes)
    rows = row_segments(zones, [m.expand(hx, hy) for m in macros.values()])
    row_area = sum(row.area for row in rows) / 1e12
    hz = min(TARGET_HZ, rom.fmax_hz, sram.fmax_hz)
    deadline = hz // STEPS_PER_SECOND
    capacity = nr * rom.capacity
    other = reserve_cycles + stream_floor(sram, ns, sram_transfer_bytes, 1)

    def cycles(nbytes):
        return other + stream_floor(rom, nr, nbytes, engines)

    streamable = _largest(capacity, lambda n: cycles(n) <= deadline)
    return dict(**result, rom_banks=nr, rom_capacity_bytes=capacity,
                extra_rom_bytes_vs_72=capacity - ROM_BANK_LIMIT * ROM_BANK_BYTES,
                macro_mm2=(nr*rom.area_nm2 + ns*sram.area_nm2) / 1e12,
                row_mm2=row_area, logic_at_65pct_mm2=row_area * 0.65,
                clock_hz=hz, cycle_budget=deadline, full_scan_min_cycles=cycles(capacity),
                streamable_bytes_upper_bound=streamable,
                full_scan_exceeds_budget=cycles(capacity) > deadline)


def run(table=DEFAULT_TABLE, **options):
    banks, digest = load(table)
    return dict(analysis_only=True, frontier_eligible=False, table_sha256=digest,
                options=options, banks=[asdict(b) for b in banks],
                scenarios=[compare(r, s, **options) for r in banks if r.kind == "rom"
                           for s in banks if s.kind == "sram"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--table", type=Path, default=DEFAULT_TABLE)
    p.add_argument("--engines", type=int, default=1, help="32-bit ROM consumers per clock")
    p.add_argument("--sram-bytes", type=int, default=SRAM_BANK_LIMIT * SRAM_BANK_BYTES)
    p.add_argument("--sram-transfer-bytes", type=int, default=0, help="serial SRAM traffic per step")
    p.add_argument("--reserve-cycles", type=int, default=100_000, help="other non-overlapping work per step")
    try:
        print(json.dumps(run(**vars(p.parse_args())), indent=2))
    except (OSError, ValueError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
