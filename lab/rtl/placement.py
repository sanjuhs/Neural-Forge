"""Pack the FST1 controls into spare rows of the 72 D82 ROM banks."""
import argparse
import hashlib
import json
from pathlib import Path
import struct


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def physical(word):
    """The upper five address bits count *down* from the last row."""
    return word & 63, 4095 - (word >> 6)


def side_requests():
    """Earliest possible read sequence (BOS). Scans delay the payload further."""
    for i in range(4):
        yield 1 + 11*i, i
    for group in range(32):
        for slot in range(40):
            word = 1028 + 8*group + slot if slot < 8 else 4 + 32*group + slot-8
            yield 301 + 10*(40*group + slot), word


def pack(base, side, prefix, descriptor_at):
    from fixed import banks
    require(len(side) == 5136, "Wrong FST1 size")
    require(len(base) == 72 and all(len(x) == 16384 for x in base), "Wrong bank geometry")
    images = [bytearray(bank) for bank in base]
    locations = set()
    for word in range(1284):
        bank, row = physical(word)
        require((bank, row) not in locations, "Aliased FST1 word")
        locations.add((bank, row))
        # Check the logical offset independent of the actual value. A legal
        # backbone coefficient can also consist entirely of zero bits.
        require(4*(row*72 + bank) >= len(prefix), "Overwrote the backbone")
        images[bank][4*row:4*row+4] = side[4*word:4*word+4]
    gathered = banks.recover(images)
    require(gathered[:len(prefix)] == prefix, "Backbone changed")
    restored = banks.reconstruct(gathered[:len(prefix)], descriptor_at)
    remaining = set(range(1284))
    last = {}
    smallest_gap = None
    for cycle, word in side_requests():
        bank, row = physical(word)
        if bank in last:
            gap = cycle-last[bank]
            require(gap >= 10, "ROM bank cooldown violated")
            smallest_gap = gap if smallest_gap is None else min(gap, smallest_gap)
        last[bank] = cycle
        remaining.remove(word)
        require(images[bank][4*row:4*row+4] == side[4*word:4*word+4], "Read mismatch")
    require(not remaining, "Missing ROM requests")
    return images, restored, smallest_gap


def sram_layout(cfg, assets):
    from fixed.cost import storage
    size = storage(cfg, len(assets["decoder"]))
    sram, alt = size["sram"], size["scratch_alternatives"]
    # Start the contiguous shared allocation at the end of the SRAM space.
    # A 13-bit word pointer wraps from the normalized vector to logit zero.
    require(max(alt.values()) == sram["shared"] == alt["final"] == 4096+cfg.width*2, "Scratch does not fit")
    slots = dict(logits_or_scratch=4096, history=768, codes=1024, staging=256,
                 exponent=sram["exp_table"],
                 copy_ring=sram["copy_ring"], kv_cache=sram["cache"])
    at = 0
    layout = {}
    for key, n in slots.items():
        require(n % 4 == 0, "Misaligned SRAM allocation")
        layout[key] = dict(byte_offset=at, size=n)
        at += n
    start = 32768 - 2*cfg.width
    layout["final_vector_or_scratch"] = dict(byte_offset=start, size=2*cfg.width)
    require(at <= start and at + 2*cfg.width == size["sram_bytes"]+2048, "SRAM budget mismatch")
    require((start+sram["shared"]) % 32768 == 4096, "Shared slot overlaps history")
    return layout, at + 2*cfg.width


def main():
    from fixed import banks
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New or empty build directory")
    parser.add_argument("--controls", type=Path, default=Path("results/diversity/controls"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error("Use a new or empty output directory")
    model = (args.controls/"d4/fixed.bin").read_bytes()
    cfg, assets, _ = banks.parse(model)
    require(cfg.context == 140 and cfg.vocab == 2048, "Expected the D82 controls")
    doc, files = banks.build(model, engines=4)
    base = [files[f"bank_{i:02}.bin"] for i in range(doc["bank_count"])]
    prefix = banks.recover(base)[:len(model)]
    offset, = [s["byte_offset"] for s in doc["sections"] if s["name"] == "descriptor"]
    slots, sram = sram_layout(cfg, assets)
    reserved = 21*64*4
    free = 72*16384 - len(model) - doc["final_word_zero_bytes"]
    require(4*4075*72 >= len(model), "Insufficient tail rows")
    report = dict(
        scope="Static allocation and request replay. No concurrent backbone and FastState accesses.",
        fixed_sha256=sha(model), fixed_payload_bytes=len(model),
        fixed_alignment=doc["final_word_zero_bytes"], descriptor_offset=offset,
        matrix_words=doc["matrix_replay"]["matrix_words"],
        rom_banks=72, rom_bank_bytes=16384, side_bytes=5136,
        side_reserved_bytes=reserved, free_after_reservation=free-reserved,
        side_bank="word & 63", side_row="4095 - (word >> 6)",
        sram_banks=8, sram_bank_bytes=4096, sram_bytes=sram,
        sram_free=32768-sram, sram_slots=slots, controls={})
    for variant, name in enumerate(("d4", "d5")):
        folder = args.controls/name
        side = (folder/"side.bin").read_bytes()
        meta = json.loads((folder/"deployment.json").read_text())
        require(struct.unpack_from("<4s6H", side) == (b"FST1", variant, 2048, 384, 140, 32, 9),
                "Unexpected side image")
        require(meta["rom_sha256"] == sha(model) and meta["side_sha256"] == sha(side)
                and meta["budget"]["sram_bytes"] == sram, "Deployment mismatch")
        images, restored, gap = pack(base, side, prefix, offset)
        require(restored == model, "Backbone round trip failed")
        destination = args.output/name
        destination.mkdir()
        for bank, data in enumerate(images):
            (destination/f"bank_{bank:02}.bin").write_bytes(data)
        report["controls"][name] = dict(side_sha256=sha(side),
            banks_in_index_order_sha256=sha(b"".join(images)), side_reads=1284,
            min_same_bank_gap=gap)
    (args.output/"placement.json").write_text(json.dumps(report, indent=2)+"\n")
    print("Verified both ROM images. See placement.json.")


if __name__ == "__main__":
    main()
