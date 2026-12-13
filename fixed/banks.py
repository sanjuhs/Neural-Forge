"""Export and verify the all-integer ROM, preserving the decoder's exact bytes."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import struct

import numpy as np

from budget import ROM_BANK_BYTES, ROM_BANK_LIMIT
from night_cost import BANK_PERIOD, MAX_PIECE, TILE
from night_model import Config
from night_rom import DEPTH, check_reads, digest, hex_image, interleave, stripe

from .cost import D, EXP_SIZE, HEADER, POLICY, schedule


def parse(rom):
    """Validate a decoder image. Reconstruct geometry without a training plan."""
    if not HEADER <= len(rom) <= ROM_BANK_BYTES * ROM_BANK_LIMIT:
        raise ValueError("Input outside ROM capacity")
    tag,w,h,ff,l,t,embed,attn,up,down,temp,root,copy,size,vocab,adj = struct.unpack_from("<16H",rom)
    if (tag != 0x3146 or adj>6 or embed != 4 or vocab not in (1024,2048,4096)
            or w>512 or h>32 or ff>2048 or w%16 or ff%16 or l>16 or t>256
            or copy>1 or not 128 <= temp <= 512 or not root or size<=2*(vocab+1)):
        raise ValueError("Bad integer ROM descriptor")
    cfg = Config(vocab=vocab,width=w,depth=l,heads=h,kv_dim=D,ff=ff,context=t,
                 bits=up,embed_bits=embed,attention_bits=attn,down_bits=down)
    n = cfg.budget(0)["rom_bytes"]
    if len(rom) != HEADER+n+32*D*2+EXP_SIZE*2+POLICY+size:
        raise ValueError("Wrong integer ROM length")
    body = rom[HEADER:HEADER+n]
    pages = HEADER+n
    lut = pages+32*D*2
    policy = lut+EXP_SIZE*2
    decoder = policy+POLICY
    chunks = {"model.bin":body, "descriptor":rom[:HEADER], "pages_q14":rom[pages:lut],
              "exp_q15":rom[lut:policy], "copy_q08":rom[policy:decoder], "decoder":rom[decoder:]}
    offsets = np.frombuffer(chunks["decoder"],"<u2",vocab+1).astype(int)
    lengths = np.diff(offsets)
    if (offsets[0] or lengths[0] or offsets[-1]+2*len(offsets) != size
            or min(lengths[1:])<1 or max(lengths)>MAX_PIECE):
        raise ValueError("Bad byte decoder")
    values = np.frombuffer(chunks["exp_q15"],"<u2")
    if values[0] != 32768 or values.max()>32768 or max(chunks["copy_q08"])>192:
        raise ValueError("Invalid integer lookup table")
    return cfg, chunks, bool(copy)


def build(rom, hex_words=False, engines=None):
    cfg, assets, copy = parse(rom)
    cost = schedule(cfg,len(assets["decoder"]),copy)
    if engines is None:
        engines = cost["minimum_passing_engines"]
    usable = {s["engines"]: s for s in cost["schedules"] if s["target_met"]}
    if type(engines) is not int or engines not in usable:
        raise ValueError("Engine count fails memory or throughput screen")
    # Slabs come first. The descriptor follows the normalization and phase data
    # so the bank trace starts at logical word zero, as in night_rom.check_reads.
    image, layout = interleave(cfg,assets)
    if len(image) != len(rom) or len(rom) != cost["rom_bytes"]:
        raise ValueError("Payload differs from schedule")
    banks = stripe(image,cost["rom_banks"])
    trace = check_reads(cfg,image,banks,engines)
    if trace["matrix_words"]*4 != layout[len(trace["matrices"])]["byte_offset"]:
        raise ValueError("Matrix read trace length mismatch")
    files = {f"bank_{i:02}.bin": b for i,b in enumerate(banks)}
    if hex_words:
        files.update({f"bank_{i:02}.hex":hex_image(b) for i,b in enumerate(banks)})
    doc = dict(format="fixed-paged-striped-v1", config=asdict(cfg), copy=copy,
               fixed_sha256=digest(rom), files_sha256={k:digest(v) for k,v in files.items()},
               payload_sha256=digest(image), payload_bytes=len(image), bank_count=len(banks),
               hex_words=hex_words, bank_issue_interval=BANK_PERIOD, words_per_bank=DEPTH,
               capacity_bytes=len(banks)*ROM_BANK_BYTES, word_bytes=4, slab_rows=TILE,
               final_word_zero_bytes=(-len(rom))%4, sections=layout, matrix_replay=trace,
               analytical_step=usable[engines])
    return doc, files


def recover(banks):
    """De-stripe the words and invert every slab transpose.

    The descriptor location is obtained by the caller from the section map.
    """
    if not banks or any(len(bank)!=ROM_BANK_BYTES for bank in banks):
        raise ValueError("Incomplete ROM bank")
    return np.stack([np.frombuffer(b,"<u4") for b in banks],axis=1).tobytes()


def reconstruct(image, descriptor_at):
    if type(descriptor_at) is not int or descriptor_at<0 or descriptor_at+HEADER>len(image):
        raise ValueError("Invalid descriptor offset")
    header = image[descriptor_at:descriptor_at+HEADER]
    # Validate shapes before using any of them as array bounds. The matrix
    # portion remains transposed here. Only header and trailing tables are read.
    tail = image[descriptor_at+HEADER:]
    cfg,_,_ = parse(header + image[:descriptor_at] + tail)
    if cfg.budget(0)["rom_bytes"] != descriptor_at:
        raise ValueError("Misplaced descriptor")
    cursor = 0
    model = bytearray()
    for _,r,c,b in cfg.matrices():
        scales = bytearray()
        for start in range(0,r,TILE):
            n = min(TILE,r-start)
            scales += image[cursor:cursor+2*n]
            cursor += 2*n
            words = n*c*b//32
            slab = np.frombuffer(image,"<u4",words,cursor).reshape(-1,n)
            model += slab.T.tobytes()
            cursor += 4*words
        model += scales
    model += image[cursor:descriptor_at]
    return header + bytes(model) + tail


def verify(folder, expected_hash=None):
    raw = (folder/"manifest.json").read_bytes()
    if expected_hash and digest(raw) != expected_hash:
        raise ValueError("Manifest hash mismatch")
    doc = json.loads(raw)
    count = doc["bank_count"]
    if (doc["format"]!="fixed-paged-striped-v1" or type(count) is not int
            or not 1<=count<=ROM_BANK_LIMIT or type(doc["hex_words"]) is not bool):
        raise ValueError("Invalid bank manifest")
    banks = [(folder/f"bank_{i:02}.bin").read_bytes() for i in range(count)]
    image = recover(banks)
    n = doc["payload_bytes"]
    if type(n) is not int or not 0<n<=len(image) or any(image[n:]):
        raise ValueError("Bad payload length or nonzero padding")
    offsets = [s["byte_offset"] for s in doc["sections"] if s["name"]=="descriptor"]
    if len(offsets)!=1:
        raise ValueError("Missing or repeated descriptor")
    rom = reconstruct(image[:n],offsets[0])
    actual, expected = build(rom,doc["hex_words"],doc["analytical_step"]["engines"])
    if actual!=doc or any((folder/name).read_bytes()!=b for name,b in expected.items()):
        raise ValueError("Incorrect bank data or manifest")
    return doc, rom


def export(rom, folder, hex_words=False, engines=None):
    doc,files = build(rom,hex_words,engines)
    folder.mkdir(exist_ok=True,parents=True)
    if any(folder.iterdir()):
        raise ValueError("Use a new or empty bank directory")
    raw = (json.dumps(doc,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()
    for name,b in {**files,"manifest.json":raw}.items():
        with (folder/name).open("xb") as f:
            f.write(b)
    _, recovered = verify(folder,digest(raw))
    if recovered!=rom:
        raise ValueError("ROM did not round-trip")
    return doc


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rom",type=Path,nargs="?")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--hex",action="store_true")
    p.add_argument("--engines", type=int, help="Export for a specific passing projection engine count")
    p.add_argument("--verify",action="store_true")
    p.add_argument("--manifest-sha256")
    p.add_argument("--recover",type=Path,help="New decoder image from verified bank data")
    a = p.parse_args()
    try:
        if a.verify:
            if a.rom or a.hex or a.engines is not None:
                p.error("Verification reads the existing bank directory")
            doc,rom = verify(a.out,a.manifest_sha256)
            if a.recover:
                with a.recover.open("xb") as f:
                    f.write(rom)
        else:
            if not a.rom or a.recover or a.manifest_sha256:
                p.error("Export requires a logical ROM and --out")
            doc = export(a.rom.read_bytes(),a.out,a.hex,a.engines)
        print(json.dumps(dict(manifest_sha256=digest((a.out/"manifest.json").read_bytes()),
                              fixed_sha256=doc["fixed_sha256"], payload_bytes=doc["payload_bytes"],
                              banks=doc["bank_count"], matrix_words=doc["matrix_replay"]["matrix_words"],
                              minimum_reissue_cycles=doc["matrix_replay"]["minimum_reissue_cycles"],
                              analytical_step=doc["analytical_step"]),indent=2))
    except (ValueError,KeyError,TypeError,OSError) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
