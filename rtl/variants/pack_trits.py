"""Losslessly recode DelayNet's three-valued projection weights by row."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from budget import ROM_BANK_BYTES
from model import DelayNet, Design
from replay import pack


def to_trits(data, columns):
    """Convert signed two-bit fields to little-endian base 3. Pad rows to x32."""
    src = torch.frombuffer(bytearray(data), dtype=torch.uint8).int().reshape(-1, 1)
    raw = ((src >> torch.arange(0,8,2)) & 3).reshape(-1, columns)
    if (raw == 2).any():
        raise ValueError("Not a signed ternary matrix")
    digits = (raw + 1) % 4  # 3,0,1 stored codes -> 0,1,2 trits
    padded = torch.nn.functional.pad(digits, (0,-columns%20), value=1)
    values = (padded.view(-1,5) * torch.tensor([1,3,9,27,81])).sum(1)
    return bytes(values.tolist())


def from_trits(data, columns):
    src = torch.frombuffer(bytearray(data), dtype=torch.uint8).int().reshape(-1, 1)
    if (src >= 243).any():
        raise ValueError("Reserved trit code")
    digits = src // torch.tensor([1,3,9,27,81]) % 3
    signed = (digits - 1).reshape(-1, columns + (-columns%20))
    if signed[:,columns:].any():
        raise ValueError("Nonzero padding")
    stream = signed[:,:columns].reshape(-1,4)
    return bytes(((stream & 3) << torch.arange(0,8,2)).sum(1).tolist())


def transform(image, design, inverse=False):
    """Preserve the input table, optional separate head, and optional bias."""
    if design.bits != 2:
        raise ValueError("Only DelayNet ternary bodies can be recoded")
    w = design.width
    pos = 257*w
    out = bytearray(image[:pos])
    for _ in range(design.depth):
        for cols in ((2*w,) if design.legacy else (2*w, w)):
            n = w * (4*((cols+19)//20) if inverse else cols//4)
            section = image[pos:pos+n]
            out.extend((from_trits if inverse else to_trits)(section, cols))
            pos += n
    if len(image)-pos != (0 if design.tied else 256*w)+(0 if design.legacy else 256):
        raise ValueError("Image length inconsistent with model")
    out.extend(image[pos:])
    return bytes(out)


def compare(model):
    d = model.design
    original = pack(model)
    packed = transform(original, d)
    if transform(packed, d, inverse=True) != original:
        raise ValueError("Byte-for-byte replay mismatch")
    def info(image):
        return dict(size_bytes=len(image), banks=(len(image)+ROM_BANK_BYTES-1)//ROM_BANK_BYTES,
                    sha256=hashlib.sha256(image).hexdigest())
    return packed, dict(design=d.record(), original=info(original), trit5=info(packed),
                        unchanged_bytes=len(original)-d.estimate()["mixer_terms"]//4,
                        identical_after_unpack=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--write", type=Path)
    args = p.parse_args()
    rec = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    m = DelayNet(Design.from_record(rec["design"]))
    m.load_state_dict(rec["weights"])
    image, receipt = compare(m)
    if args.write:
        with args.write.open("xb") as sink:
            sink.write(image)
    print(json.dumps(receipt, indent=2))
