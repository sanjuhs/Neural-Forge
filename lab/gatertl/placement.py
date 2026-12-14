"""Verify a 72-bank ROM and shared SRAM allocation for a selected GAT1 deployment."""
import argparse
import json
from pathlib import Path

from lab.rtl.report import require
from lab.rtl.vectors import digest
from .selected import LENGTH, deployment


def rows(variant):
    return (LENGTH[variant]+287)//288


def physical(word, variant):
    """Split each image into 64-bank and 8-bank stripes, descending by row."""
    pivot = 64*rows(variant)
    if word < pivot:
        return word & 63, 4095-(word >> 6)
    return 64+(word & 7), 4095-((word-pivot) >> 3)


def issues(variant, bank):
    for i in range(4):
        yield 1 + 11*i, i
    # The shortest stream starts after the BOS scratch clear and raw peak scan.
    cycle = 1328
    bands = (0, 1, 4, 8, 16, 24) if variant == "clearance" else (0, 1, 2, 4, 8, 12, 16, 24)
    for group in range(32):
        if group in bands:
            start = 1284+32*(bank*len(bands)+bands.index(group))
            for word in range(start, start+32):
                yield cycle, word
                cycle += 10
        for slot in range(40):
            word = 1028 + 8*group + slot if slot < 8 else 4 + 32*group + slot-8
            yield cycle, word
            cycle += 10


def pack(banks, prefix, side, variant):
    require(len(banks) == 72 and all(len(b) == 16384 for b in banks), "Wrong bank geometry")
    start = 4096-rows(variant)
    require(len(prefix) <= start*72*4, "Insufficient complete rows available")
    require(len(side) == LENGTH[variant], "Wrong side length")
    words = len(side)//4
    locations = set()
    for word in range(words):
        bank, row = physical(word, variant)
        require(0 <= bank < 72 and start <= row < 4096, "Side word outside reservation")
        require((bank, row) not in locations, "Aliased GAT1 address")
        locations.add((bank, row))
        banks[bank][4*row:4*row+4] = side[4*word:4*word+4]
    visited = set()
    min_gap = 100000
    for selected in range(2 if variant == "clearance" else 1):
        last = {}
        for cycle, word in issues(variant, selected):
            bank, row = physical(word, variant)
            if bank in last:
                min_gap = min(min_gap, cycle-last[bank])
            last[bank] = cycle
            require(banks[bank][4*row:4*row+4] == side[4*word:4*word+4], "Read mismatch")
            visited.add(word)
    require(min_gap >= 10 and visited == set(range(words)), "Side read coverage or cooldown")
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
    pieces = dict(logits_or_scratch=4096, history=768, codes=1024, staging=256,
                  exponent=base["exp_table"], copy_ring=base["copy_ring"], kv_cache=base["cache"])
    slots = {}
    at = 0
    for key, length in pieces.items():
        require(length % 4 == 0, "Unaligned SRAM entry")
        slots[key] = dict(byte_offset=at, size=length)
        at += length
    end = capacity-2*cfg.width
    slots["final_vector_or_scratch"] = dict(byte_offset=end, size=2*cfg.width)
    require(at <= end and at + 2*cfg.width == budget["sram_bytes"] == sum(base.values())+2048,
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
    variant = spec["variant"]
    reserved = 288*rows(variant)
    gap = pack(images, prefix, side, variant)
    recovered = banks.recover(images)[:len(prefix)]
    offset, = [s["byte_offset"] for s in layout if s["name"] == "descriptor"]
    require(recovered == prefix and banks.reconstruct(recovered, offset) == model,
            "Backbone reconstruction mismatch")
    matrix = check_reads(cfg, recovered, images, budget["engines"])
    slots, remaining = sram_layout(cfg, spec, assets)
    pad = (-len(prefix)) % 4
    report = dict(scope="Static allocation. Exclusive access and drained ports between stages.",
                  deployment=spec["name"], variant=variant, kv=spec["kv"], context=cfg.context,
                  fixed_sha256=digest(model), side_sha256=digest(side),
                  banks_in_index_order_sha256=digest(b"".join(images)),
                  fixed_payload_bytes=len(prefix), descriptor_offset=offset, fixed_alignment=pad,
                  rom_banks=72, rom_bank_bytes=16384, side_bytes=len(side), side_reserved_bytes=reserved,
                  free_after_reservation=72*16384-len(prefix)-pad-reserved,
                  side_distinct_words=len(side)//4, min_same_bank_gap=gap,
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
