"""Optimistic SKY130 memory packing and throughput screen, without physical signoff."""

import argparse
import json

ROM_BANK_BYTES = 16_384
SRAM_BANK_BYTES = 4_096
ROM_BANK_LIMIT = 72
SRAM_BANK_LIMIT = 8
MACRO_LIMIT_MM2 = 5.65  # Within a 10 mm² user area.
CYCLE_LIMIT = 40_000_000 // 100  # 40 MHz at 100 tokens/s.


def screen(rom_bytes: int, sram_bytes: int, cycles: int | None = None) -> dict:
    """Assume perfect packing. Optional cycles cover the entire device per token."""
    for name, count in (("rom_bytes", rom_bytes), ("sram_bytes", sram_bytes)):
        if type(count) is not int or count < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    if cycles is not None and (type(cycles) is not int or cycles < 1):
        raise ValueError("cycles must be a positive integer when supplied")

    rom = (rom_bytes + ROM_BANK_BYTES - 1) // ROM_BANK_BYTES
    sram = (sram_bytes + SRAM_BANK_BYTES - 1) // SRAM_BANK_BYTES
    # Keep dimensions in nm until converting the footprint to mm².
    area = (rom * 220_000 * 295_000 + sram * 387_870 * 306_775) / 10**12
    return {
        "rom_bytes": rom_bytes,
        "sram_bytes": sram_bytes,
        "cycles": cycles,
        "rom_banks": rom,
        "sram_banks": sram,
        "macro_mm2": area,
        "memory_ok": rom <= ROM_BANK_LIMIT and sram <= SRAM_BANK_LIMIT and area <= MACRO_LIMIT_MM2,
        "cycles_ok": None if cycles is None else cycles <= CYCLE_LIMIT,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rom-bytes", type=int, required=True)
    parser.add_argument("--sram-bytes", type=int, required=True)
    parser.add_argument("--cycles", type=int, help="whole-device cycles per token")
    try:
        print(json.dumps(screen(**vars(parser.parse_args())), indent=2))
    except ValueError as exc:
        parser.error(str(exc))
