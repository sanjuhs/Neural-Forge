"""Verify a 72-bank ROM and shared SRAM allocation for a selected MEM1 deployment."""
import argparse
import json
from pathlib import Path

from lab.rtl.report import require
from lab.rtl.vectors import digest
from .selected import deployment


def physical(word):
    """Two power-of-two stripes fill 25 rows across all 72 banks."""
    if word < 1600:
        return word & 63, 4095-(word >> 6)
    return 64+(word & 7), 4095-((word-1600) >> 3)


def issues(action, cold):
    for i in range(4):
        yield 1 + 11*i, i
    if cold:
        yield 45, 1028
    yield 45 + 11*cold, 1028+action
    # The shortest possible stream is BOS. Nonzero inputs additionally
    # append, prime two entries and visit at least one record.
    start = 440 if not cold and action == 0 else 456+11*cold
    for group in range(32):
        for slot in range(40):
            word = 1540 + 8*group + slot if slot < 8 else 4 + 32*group + slot-8
            yield start + 10*(40*group+slot), word


def pack(banks, prefix, side):
    require(len(banks) == 72 and all(len(b) == 16384 for b in banks), "Wrong bank geometry")
    require(len(prefix) <= 4071*72*4, "Fewer than 25 complete rows available")
    require(len(side) == 7184, "Wrong side length")
    locations = set()
    for word in range(1796):
        bank, row = physical(word)
        require(0 <= bank < 72 and 4071 <= row < 4096, "Side word outside reservation")
        require((bank, row) not in locations, "Aliased MEM1 address")
        locations.add((bank, row))
        banks[bank][4*row:4*row+4] = side[4*word:4*word+4]
    visited = set()
    min_gap = 100000
    for cold in (False, True):
        for action in range(512):
            last = {}
            for cycle, word in issues(action, cold):
                bank, row = physical(word)
                if bank in last:
                    min_gap = min(min_gap, cycle-last[bank])
                last[bank] = cycle
                if word not in visited:
                    require(banks[bank][4*row:4*row+4] == side[4*word:4*word+4], "Read mismatch")
                    visited.add(word)
    require(min_gap >= 10 and visited == set(range(1796)), "Side read coverage or cooldown")
    return min_gap


def sram_layout(cfg, spec, assets):
    from fixed.cost import storage
    size = storage(cfg, len(assets["decoder"]))
    base = size["sram"]
    base["cache"] = (4*spec["kv"]+4)*cfg.depth*cfg.context
    budget = spec["budget"]
    capacity = budget["sram_banks"]*4096
    # The 448-byte D82 final vector starts the shared scratch allocation.
    # Its successor wraps to address zero, where the 4096-byte logits live.
    require(1 <= budget["sram_banks"] <= 8 and
            base["shared"] == size["scratch_alternatives"]["final"] == 2*cfg.width + 4096,
            "Expected the final pass to have the largest scratch allocation")
    pieces = dict(logits_or_scratch=4096, history=704, codes=1024, counts=512, staging=256,
                  exponent=base["exp_table"], copy_ring=base["copy_ring"], kv_cache=base["cache"])
    slots = {}
    at = 0
    for key, length in pieces.items():
        require(length % 4 == 0, "Unaligned SRAM entry")
        slots[key] = dict(byte_offset=at, size=length)
        at += length
    end = capacity-2*cfg.width
    slots["final_vector_or_scratch"] = dict(byte_offset=end, size=2*cfg.width)
    require(at <= end and at + 2*cfg.width == budget["sram_bytes"] == sum(base.values())+2496,
            "SRAM overflow or budget mismatch")
    return slots, end-at


def main():
    from fixed import banks
    from night_rom import interleave, stripe, check_reads
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("deployment", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    spec, side = deployment(args.deployment)
    model = (args.deployment/"fixed.bin").read_bytes()
    cfg, assets, _ = banks.parse(model)
    prefix, layout = interleave(cfg, assets)
    budget = spec["budget"]
    require(len(prefix) == len(model) and len(prefix)+len(side) == budget["rom_bytes"] and
            budget["rom_banks"] == 72, "Unexpected backbone size or bank count")
    images = [bytearray(bank) for bank in stripe(prefix, 72)]
    gap = pack(images, prefix, side)
    recovered = banks.recover(images)[:len(prefix)]
    offset, = [s["byte_offset"] for s in layout if s["name"] == "descriptor"]
    require(recovered == prefix and banks.reconstruct(recovered, offset) == model,
            "Backbone reconstruction mismatch")
    matrix = check_reads(cfg, recovered, images, budget["engines"])
    slots, remaining = sram_layout(cfg, spec, assets)
    pad = (-len(prefix)) % 4
    report = dict(scope="Static allocation. Exclusive access and drained ports between stages.",
                  deployment=spec["name"], kv=spec["kv"], context=cfg.context,
                  fixed_sha256=digest(model), side_sha256=digest(side),
                  banks_in_index_order_sha256=digest(b"".join(images)),
                  fixed_payload_bytes=len(prefix), descriptor_offset=offset, fixed_alignment=pad,
                  rom_banks=72, rom_bank_bytes=16384, side_bytes=len(side), side_reserved_bytes=7200,
                  free_after_reservation=72*16384-len(prefix)-pad-7200,
                  side_distinct_words=1796, min_same_bank_gap=gap,
                  matrix_words=matrix["matrix_words"],
                  min_matrix_same_bank_gap=matrix["minimum_reissue_cycles"],
                  sram_banks=budget["sram_banks"], sram_bank_bytes=4096,
                  sram_bytes=budget["sram_bytes"], sram_free=remaining, sram_slots=slots)
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error("Choose a fresh output directory")
    for bank, image in enumerate(images):
        (args.output/f"bank_{bank:02}.bin").write_bytes(image)
    (args.output/"placement.json").write_text(json.dumps(report, indent=2)+"\n")
    print(f'Verified {spec["name"]}. See {args.output/"placement.json"}.')


if __name__ == "__main__":
    main()
