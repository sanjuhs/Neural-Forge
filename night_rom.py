"""Export and verify striped x32 ROMs for a frozen paged MQA student."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import re
import struct

import numpy as np

from budget import ROM_BANK_BYTES, ROM_BANK_LIMIT
from night_adapt import packed_coefficients
from night_cost import BANK_PERIOD, MAX_PIECE, TILE, _matrix, ceildiv, words
from night_eval import page_table
from night_final import decision
from night_integer import schedule
from night_model import Config

DEPTH = ROM_BANK_BYTES // 4


def digest(buf):
    return sha256(buf).hexdigest()


def inputs(trial, data):
    """Only the binary model, frozen choice, plan and decoder inputs are read."""
    files = {name: (trial/name).read_bytes() for name in ("plan.json", "paged.json", "model.bin")}
    files.update({name: (data/name).read_bytes() for name in ("metadata.json", "decoder.bin")})
    plan, choice, meta = (json.loads(files[n]) for n in ("plan.json", "paged.json", "metadata.json"))
    if plan.get("family", "mqa") != "mqa":
        raise ValueError("Only paged MQA students are supported")
    cfg = Config(**plan["config"])
    model, decoder = files["model.bin"], files["decoder.bin"]
    if cfg.embed_bits not in (2, 4) or len(model) != cfg.budget(0)["rom_bytes"]:
        raise ValueError("Expected an exact W2/W4 model image")
    if "memory" in plan and plan["memory"] != cfg.budget(len(decoder)):
        raise ValueError("Training plan disagrees with model and decoder sizes")
    if (not re.fullmatch("[0-9a-f]{64}", plan["data_hash"])
            or plan["data_hash"] != meta["sha256"]["train.bin"]):
        raise ValueError("Use metadata from the training bundle named by this trial")
    if (meta["vocab"] != cfg.vocab or meta["tokenizer_bytes"] != len(decoder)
            or meta["sha256"]["decoder.bin"] != digest(decoder)):
        raise ValueError("Decoder or vocabulary does not match metadata")
    offsets = np.frombuffer(decoder, "<u2", cfg.vocab + 1).astype(int)
    widths = np.diff(offsets)
    if (offsets[0] or widths[0] or offsets[-1] + 2*len(offsets) != len(decoder)
            or np.any(widths[1:] <= 0) or widths.max() > MAX_PIECE):
        raise ValueError("Invalid decoder offsets or piece too long")
    frozen = decision(cfg, model, choice, len(decoder))
    cost = frozen["cost"]
    for key in ("rom_bytes", "sram_bytes", "rom_banks", "sram_banks"):
        if choice["selected"].get(key, cost[key]) != cost[key]:
            raise ValueError(f"Wrong {key} in selected candidate")
    pages = page_table(cfg).numpy().astype("<f2").tobytes()
    if choice.get("page_bytes", len(pages)) != len(pages):
        raise ValueError("Incorrect rotary page size")
    assets = {"model.bin": model, "pages.bin": pages,
              "temperature.bin": struct.pack("<Hxx", frozen["inverse_temperature_q88"])}
    if frozen["copy"]:
        assets["copy.bin"] = packed_coefficients(frozen["policy"])
    assets["decoder.bin"] = decoder
    return cfg, assets, cost, {name: digest(raw) for name, raw in files.items()}


def interleave(cfg, assets):
    """Transpose x32 weight words within slabs, preserving packed code bits."""
    model = assets["model.bin"]
    image, layout = bytearray(), []
    cursor = 0
    for name, rows, cols, bits in cfg.matrices():
        start = len(image)
        width = cols * bits // 8
        end = cursor + rows * width
        scales = model[end:end + 2*rows]
        codes = np.frombuffer(model, "u1", rows*width, cursor).reshape(rows, width)
        for i in range(0, rows, TILE):
            n = min(TILE, rows-i)
            image.extend(scales[2*i:2*(i+n)])
            image.extend(bytes(-len(image) % 4))
            slab = np.zeros((n, words(width)*4), dtype="u1")
            slab[:, :width] = codes[i:i+n]
            image.extend(slab.view("<u4").T.tobytes())
        layout.append(dict(name=name, byte_offset=start, size=len(image)-start,
                           rows=rows, cols=cols, bits=bits))
        cursor = end + 2*rows
    sizes = cfg.budget(0)
    tail = {"norms": model[cursor:cursor + sizes["norm_bytes"]],
            "phase": model[cursor + sizes["norm_bytes"]:],
            **{k: v for k, v in assets.items() if k != "model.bin"}}
    for name, raw in tail.items():
        if len(image) % 4:
            raise ValueError(f"Unaligned start for {name}")
        layout.append(dict(name=name, byte_offset=len(image), size=len(raw)))
        image.extend(raw)
    return bytes(image), layout


def stripe(image, count):
    if count != ceildiv(len(image), ROM_BANK_BYTES):
        raise ValueError("Bank count disagrees with payload")
    array = np.frombuffer(image.ljust(count * ROM_BANK_BYTES, b"\x00"), "<u4")
    return [bank.tobytes() for bank in array.reshape(DEPTH, count).T]


def recover(cfg, banks, decoder_size, copy):
    """Reverse the mapping by gathering each individual row from strided words."""
    if not banks or any(len(b) != ROM_BANK_BYTES for b in banks):
        raise ValueError("Incomplete x32 bank")
    data = bytearray(len(banks) * ROM_BANK_BYTES)
    for i, raw in enumerate(banks):
        memoryview(data).cast("I")[i::len(banks)] = memoryview(raw).cast("I")
    model = bytearray()
    at = 0
    for _, rows, cols, bits in cfg.matrices():
        scales = bytearray()
        size = cols * bits // 8
        for first in range(0, rows, TILE):
            n = min(TILE, rows-first)
            scales.extend(data[at:at+2*n])
            at += 4 * ceildiv(n, 2)
            for row in range(n):
                packed = b"".join(data[j:j+4] for j in
                                  range(at+4*row, at+4*n*words(size), 4*n))
                model.extend(packed[:size])
            at += 4*n*words(size)
        model.extend(scales)
    end = at + cfg.budget(0)["norm_bytes"] + cfg.budget(0)["rotary_bytes"]
    model.extend(data[at:end])
    result = {"model.bin": bytes(model)}
    sizes = {"pages.bin": 32*cfg.kv_dim*2, "temperature.bin": 4}
    if copy:
        sizes["copy.bin"] = 32
    sizes["decoder.bin"] = decoder_size
    for name, size in sizes.items():
        result[name] = bytes(data[end:end+size])
        end += size
    if end > len(data) or any(data[end:]):
        raise ValueError("Truncated payload or nonzero unused capacity")
    return result


def check_reads(cfg, image, banks, engines):
    """Replay the scale and weight issue slots against actual bank contents."""
    count = len(banks)
    lanes = max(1, min(engines, count // BANK_PERIOD))
    stride = BANK_PERIOD if count < BANK_PERIOD else 1
    previous = [None] * count
    at = tick = 0
    minimum = None
    stages = []
    for name, rows, cols, bits in cfg.matrices():
        first_word, first_tick = at, tick
        groups = ceildiv(cols*bits, 32)
        for base in range(0, rows, TILE):
            n = min(TILE, rows-base)
            for group in range(-1, groups):
                reads = ceildiv(n, 2) if group == -1 else n
                for index in range(reads):
                    slot = tick + index//lanes * stride
                    address, bank = divmod(at, count)
                    if (address >= DEPTH or
                            banks[bank][4*address:4*address+4] != image[4*at:4*at+4]):
                        raise ValueError(f"Bank mismatch at logical word {at}")
                    if previous[bank] is not None:
                        gap = slot - previous[bank]
                        if gap < BANK_PERIOD:
                            raise ValueError(f"Bank {bank} reissued after {gap} cycles")
                        minimum = gap if minimum is None else min(minimum, gap)
                    previous[bank] = slot
                    at += 1
                tick += ceildiv(reads, lanes)*stride
        tick += BANK_PERIOD - 1
        expected = _matrix(rows, cols, bits, lanes, stride)
        if (at - first_word, tick - first_tick) != (expected["rom_words"], expected["rom_cycles"]):
            raise ValueError(f"Matrix cost mismatch for {name}")
        stages.append(dict(name=name, start_word=first_word, words=at-first_word,
                           rom_cycles=tick-first_tick))
    return dict(engines=engines, usable_engines=lanes, matrix_words=at,
                matrix_rom_cycles=tick, minimum_reissue_cycles=minimum, matrices=stages)


def hex_image(raw):
    return "".join(f"{v:08x}\n" for v, in struct.iter_unpack("<I", raw)).encode("ascii")


def build(trial, data, hex_words=False):
    cfg, assets, cost, hashes = inputs(trial, data)
    image, layout = interleave(cfg, assets)
    if len(image) != cost["rom_bytes"]:
        raise ValueError("Actual payload exceeds or disagrees with the schedule")
    banks = stripe(image, cost["rom_banks"])
    engines = cost["minimum_passing_engines"]
    timing = next(r for r in cost["schedules"] if r["engines"] == engines)
    matrix_check = check_reads(cfg, image, banks, engines)
    if matrix_check["matrix_words"]*4 != layout[len(matrix_check["matrices"])]["byte_offset"]:
        raise ValueError("Matrix trace did not end at normalization data")
    files = {f"bank_{i:02}.bin": b for i, b in enumerate(banks)}
    if hex_words:
        files.update({f"bank_{i:02}.hex": hex_image(b) for i, b in enumerate(banks)})
    doc = dict(format="mqa-paged-striped-v1", config=asdict(cfg), copy="copy.bin" in assets,
               inputs_sha256=hashes, decoded_sha256={k: digest(v) for k,v in assets.items()},
               files_sha256={k: digest(v) for k,v in files.items()}, hex_words=hex_words,
               decoder_bytes=len(assets["decoder.bin"]), payload_sha256=digest(image),
               payload_bytes=len(image), bank_count=len(banks), words_per_bank=DEPTH,
               capacity_bytes=len(banks) * ROM_BANK_BYTES, word_bytes=4, slab_rows=TILE,
               final_word_zero_bytes=(-len(image)) % 4,
               sections=layout, matrix_replay=matrix_check, analytical_step=timing,
               bank_issue_interval=BANK_PERIOD)
    return doc, files, assets


def verify(folder, expected_hash=None):
    """Read binary banks from disk. Only fixed names are taken from this format."""
    raw = (folder/"manifest.json").read_bytes()
    if expected_hash is not None and digest(raw) != expected_hash:
        raise ValueError("Unexpected manifest hash")
    doc = json.loads(raw)
    if (doc["format"] != "mqa-paged-striped-v1" or doc["slab_rows"] != TILE
            or doc["word_bytes"] != 4 or doc["words_per_bank"] != DEPTH
            or doc["bank_issue_interval"] != BANK_PERIOD
            or not 1 <= doc["bank_count"] <= ROM_BANK_LIMIT
            or doc["capacity_bytes"] != doc["bank_count"] * ROM_BANK_BYTES
            or doc["final_word_zero_bytes"] != -doc["payload_bytes"] % 4
            or type(doc["copy"]) is not bool or type(doc["hex_words"]) is not bool):
        raise ValueError("Unsupported ROM format or inconsistent capacity")
    banks = []
    hashes = {}
    for i in range(doc["bank_count"]):
        name = f"bank_{i:02}.bin"
        bank = (folder/name).read_bytes()
        hashes[name] = digest(bank)
        banks.append(bank)
        if doc["hex_words"]:
            name = f"bank_{i:02}.hex"
            text = (folder/name).read_bytes()
            hashes[name] = digest(text)
            if text != hex_image(bank):
                raise ValueError(f"Wrong x32 word text in {name}")
    if hashes != doc["files_sha256"]:
        raise ValueError("Bank hash mismatch")
    cfg = Config(**doc["config"])
    if (cfg.budget(0)["rom_bytes"] > doc["capacity_bytes"]
            or not 0 < doc["decoder_bytes"] <= doc["capacity_bytes"]):
        raise ValueError("Inconsistent model or decoder size")
    assets = recover(cfg, banks, doc["decoder_bytes"], doc["copy"])
    if doc["decoded_sha256"] != {k: digest(v) for k,v in assets.items()}:
        raise ValueError("Recovered asset hash mismatch")
    image, layout = interleave(cfg, assets)
    if (layout != doc["sections"] or len(image) != doc["payload_bytes"]
            or digest(image) != doc["payload_sha256"] or stripe(image, len(banks)) != banks):
        raise ValueError("Incorrect layout or nonzero padding")
    for name in ("model.bin", "decoder.bin"):
        if doc["inputs_sha256"][name] != digest(assets[name]):
            raise ValueError(f"Recovered {name} disagrees with input digest")
    cost = schedule(cfg, len(assets["decoder.bin"]), paged=True, copy=doc["copy"])
    passing = [row for row in cost["schedules"] if row["target_met"]]
    if (not cost["memory_ok"] or cost["rom_bytes"] != len(image) or not passing
            or doc["analytical_step"] != passing[0]
            or doc["matrix_replay"] != check_reads(cfg, image, banks, passing[0]["engines"])):
        raise ValueError("Cost or word replay differs from manifest")
    return doc, assets


def export(trial, data, out, hex_words=False):
    doc, files, expected = build(trial, data, hex_words)
    raw = (json.dumps(doc, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("Use a new or empty bank output directory")
    for name, payload in files.items():
        (out/name).write_bytes(payload)
    (out/"manifest.json").write_bytes(raw)
    _, assets = verify(out, digest(raw))
    if assets != expected:
        raise ValueError("Readback differs from source binaries")
    return doc


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trial", nargs="?", type=Path)
    p.add_argument("--data", type=Path)
    p.add_argument("--out", required=True, type=Path, help="bank directory")
    p.add_argument("--hex", action="store_true", help="also emit Verilog readmemh words")
    p.add_argument("--verify", action="store_true", help="read back an existing export instead")
    p.add_argument("--manifest-sha256", help="trusted manifest digest for --verify")
    p.add_argument("--recover", type=Path, help="write recovered binary assets during --verify")
    a = p.parse_args()
    try:
        if a.verify:
            if a.trial or a.data or a.hex:
                p.error("--verify reads only the bank directory")
            doc, assets = verify(a.out, a.manifest_sha256)
            if a.recover:
                a.recover.mkdir(parents=True, exist_ok=True)
                if any(a.recover.iterdir()):
                    p.error("Use an empty recovery directory")
                for name, buf in assets.items():
                    (a.recover/name).write_bytes(buf)
        else:
            if not a.trial or not a.data or a.recover or a.manifest_sha256:
                p.error("export requires TRIAL and --data")
            doc = export(a.trial, a.data, a.out, a.hex)
        print(json.dumps(dict(manifest_sha256=digest((a.out/"manifest.json").read_bytes()),
                              payload_bytes=doc["payload_bytes"], banks=doc["bank_count"],
                              matrix_words=doc["matrix_replay"]["matrix_words"],
                              minimum_reissue_cycles=doc["matrix_replay"]["minimum_reissue_cycles"],
                              analytical_step=doc["analytical_step"]), indent=2))
    except (OSError, ValueError, TypeError, KeyError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
