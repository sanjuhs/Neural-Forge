"""Replay projection rows from a trained model.bin, using the PyTorch decoder as oracle."""
import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import torch

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC.parent))
from night_model import Config, unpack


def make_vectors(trial, out, all_rows, vectors=None):
    cfg = Config(**json.loads((trial / "plan.json").read_text())["config"])
    image = (trial / "model.bin").read_bytes()
    sha = hashlib.sha256(image).hexdigest()
    captured = None
    if vectors is not None:
        captured = torch.load(vectors, weights_only=True, map_location="cpu")
        if captured["trace"]["image_sha256"] != sha:
            raise ValueError("Activation trace belongs to a different model")
    net = unpack(cfg, image)
    data = torch.frombuffer(bytearray(image), dtype=torch.uint8)
    rng = torch.Generator().manual_seed(317)
    pos = 0
    checked = 0
    pending = deque([0]*5)
    with (out / "vectors.txt").open("w") as f:
        def drive(flags=0, word=0, x=0, answer=0):
            pending.append(answer)
            print(f"{flags:03x} {word:08x} {x:064x} {pending.popleft():010x}", file=f)

        drive(1<<8)
        for name, rows, cols, bits in cfg.matrices():
            if bits not in (2, 4):
                raise ValueError(f"{name} W{bits} is unsupported by this tile")
            mode = int(bits == 4)
            stride = cols*bits // 8
            end = pos + rows*stride
            scales = data[end:end+2*rows].clone().view(torch.float16).double()
            # One fixed-point stimulus per matrix, shared by all its output rows.
            x = (torch.randint(-32768, 32768, (cols,), generator=rng) if captured is None
                 else captured["matrices"][name]["x"])
            if x.shape != (cols,) or x.min() < -32768 or x.max() > 32767:
                raise ValueError("Incorrect activation vector or range")
            y = net.get_parameter(name).double() @ x.double()
            expected = y * (1 if mode else 2) / scales
            torch.testing.assert_close(expected, expected.round(), rtol=0, atol=1e-5)
            if captured is not None:
                torch.testing.assert_close(expected.round().int(), captured["matrices"][name]["dot"],
                                           rtol=0, atol=0)
            if expected.abs().max() >= 2**31:
                raise ValueError("Row exceeds signed accumulator")
            nwords = (stride+3)//4
            lanes = 32//bits
            inputs = [sum((v & 65535) << (16*i) for i,v in enumerate(x[j:j+lanes].tolist()))
                      for j in range(0, cols, lanes)]
            for base in range(0, rows if all_rows else min(rows,16), 16):
                for word, value in enumerate(inputs):
                    last = word == nwords-1
                    for slot in range(min(rows-base,16)):
                        idx = base + slot
                        start = pos + idx*stride
                        raw = image[start+4*word:min(start+stride, start+4*word+4)]
                        flags = 128 | (mode<<6) | ((word == 0)<<5) | (last<<4) | slot
                        answer = 0
                        if last:
                            dot = int(expected[idx].round())
                            answer = (1<<37) | (mode<<36) | (slot<<32) | (dot & 0xffffffff)
                            checked += 1
                        drive(flags, int.from_bytes(raw, "little"), value, answer)
            pos = end + 2*rows
        for _ in range(6):
            drive()
    source = dict(seed=317) if captured is None else dict(
        trace=captured["trace"], vectors_sha256=hashlib.sha256(vectors.read_bytes()).hexdigest())
    return dict(model_sha256=sha, rows=checked, all_rows=all_rows, **source,
                scope="unscaled dot product, one vector per matrix")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trial", type=Path)
    p.add_argument("build", type=Path)
    p.add_argument("--all", action="store_true", help="All rows instead of the first 16 of each matrix")
    p.add_argument("--vectors", type=Path, help="Replay night_integer.py activation trace")
    args = p.parse_args()
    args.build.mkdir(parents=True, exist_ok=True)
    receipt = make_vectors(args.trial, args.build, args.all, args.vectors)
    subprocess.run(["iverilog", "-g2012", "-s", "projection_tb", "-o", "image_sim",
                    SRC/"projection.sv", SRC/"projection_tb.sv"], cwd=args.build, check=True)
    output = subprocess.check_output(["vvp", "image_sim"], cwd=args.build, text=True)
    if f"and {receipt['rows']} row completions" not in output:
        raise ValueError("Incomplete simulation")
    receipt["result"] = output.splitlines()[0]
    (args.build / "image_check.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt))
