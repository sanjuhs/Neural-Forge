"""Pack a DelayNet and check a streaming integer reference against its parallel logits."""
import argparse
from collections import deque
from pathlib import Path

import torch

from model import Design, DelayNet
from stories import load


def codes(tensor, scale, limit):
    return (tensor.detach().cpu() * scale).round().clamp(-limit, limit).to(torch.int32)


def pack(model):
    """Int8 embedding, signed little-endian mixer fields, int8 readout. No header."""
    b = model.design.bits
    shift = torch.arange(0, 8, b)
    parts = [codes(model.embedding, 32, 127).flatten()]
    for layer in model.layers:
        values = codes(layer, model.scale, model.limit).view(-1, 8//b)
        parts.append(((values & ((1 << b) - 1)) << shift).sum(dim=1))
    parts.append(codes(model.head, 256, 127).flatten())
    image = bytes(torch.cat(parts).to(torch.uint8).tolist())
    if len(image) != model.design.estimate()["rom_bytes"]:
        raise ValueError("packed size disagrees with budget")
    return image


def unpack(image, d):
    if len(image) != d.estimate()["rom_bytes"]:
        raise ValueError("image size mismatch")
    raw = torch.frombuffer(bytearray(image), dtype=torch.int8).int()
    w, b = d.width, d.bits
    embedding = raw[:257*w].view(257, w)
    head = raw[-256*w:].view(256, w)
    body = raw[257*w:-256*w].view(-1, 1)
    u = (body >> torch.arange(0, 8, b)) & ((1 << b) - 1)
    signed = torch.where(u >= 1 << (b-1), u - (1 << b), u)
    if signed.min() == -(1 << (b-1)):
        raise ValueError("reserved code")
    return embedding, signed.int().view(d.depth, w, 2*w), head


def rounded_div(n, d):
    """Integer round-to-nearest, ties to even, including negative inputs."""
    q, r = n // d, n % d
    return q + ((2*r > d) | ((2*r == d) & (q % 2 == 1))).int()


def stream(image, design, tokens):
    embedding, layers, head = unpack(image, design)
    history = [deque([torch.zeros(design.width, dtype=torch.int32)] * k) for k in design.delays]
    scale = 2 ** (round((2*design.width).bit_length()/2 - 0.5) + design.bits - 2)
    for token in tokens:
        x = embedding[token]
        for ring, matrix in zip(history, layers):
            dot = matrix @ torch.cat((x, ring.popleft()))
            ring.append(x)
            x = rounded_div(x*(4*scale) + torch.where(dot < 0, dot, 4*dot), 4*scale)
            x = x.clamp(-127, 127)
        yield head @ x


@torch.inference_mode()
def verify(model, image, text):
    tokens = [256, *text.encode()[:-1]]
    expected = model(torch.tensor([tokens]))[0] * (32*256)
    actual = torch.stack(list(stream(image, model.design, tokens)))
    torch.testing.assert_close(actual.float(), expected, atol=0, rtol=0)
    return actual.numel()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--write", type=Path)
    args = p.parse_args()
    record = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    net = DelayNet(Design(**record["design"]))
    net.load_state_dict(record["weights"])
    image = pack(net)
    _, dev = load(args.data, dev_count=1)
    count = verify(net, image, dev[0])
    print(f"{len(image)} packed bytes. Matched {count} integer logits on the first dev story.")
    if args.write:
        with args.write.open("xb") as f:
            f.write(image)
