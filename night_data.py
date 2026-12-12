"""Prepare a cold-start TinyStoriesV2-GPT4 benchmark and a compact BPE stream.

The training stream is little-endian uint16 with BOS=0 before every story.
Development and held-out documents have individual BOS markers but no EOS.
Only the decoder table is charged to device ROM for generation from BOS.
"""
import argparse
import array
import hashlib
import json
from pathlib import Path
import struct
import sys
from urllib.request import Request, urlopen

REV = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
ROOT = f"https://huggingface.co/datasets/roneneldan/TinyStories/resolve/{REV}"
LIMIT = 256_000_000
HASH = {
    "train": "82beef7f4b164046e64230556a258a21a41e0096f9636d7cd9108c7b32db2e2d",
    "valid": "6874bae9a4c1a4e7edcf0e53b86c17817e9cf881fc75ff2368da457b80c0585d",
}
SPLITS = {"dev": (6200, 6392, 149912), "canonical": (10000, 15000, 3952130),
          "fresh": (15000, 16000, 793580)}
DELIM = b"<|endoftext|>"
VOCAB = 2048
BOS = 0


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get_input(data, field):
    dest = data / ("train-prefix.txt" if field == "train" else "valid.txt")
    if dest.exists():
        if digest(dest) != HASH[field]:
            raise ValueError(f"Wrong checksum on {dest}")
        return dest
    req = Request(f"{ROOT}/TinyStoriesV2-GPT4-{field}.txt")
    if field == "train":
        req.add_header("Range", f"bytes=0-{LIMIT - 1}")
    temp = dest.with_suffix(".part")
    with urlopen(req, timeout=180) as source, temp.open("wb") as output:
        while output.tell() < LIMIT:
            block = source.read(min(1 << 20, LIMIT - output.tell()))
            if not block:
                break
            output.write(block)
    if digest(temp) != HASH[field]:
        raise ValueError(f"Bad {field} download")
    temp.replace(dest)
    return dest


def records(path):
    """Discard an incomplete final story before decoding the UTF-8 prefix."""
    for raw in path.read_bytes().split(DELIM)[:-1]:
        yield raw.decode("utf-8").strip()


def train_bpe(texts, vocab=VOCAB):
    if not 257 <= vocab <= 65536:
        raise ValueError("Vocabulary must cover BOS and 256 bytes and fit uint16 indices")
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab, special_tokens=["<|endoftext|>"],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                  show_progress=False)
    tok.train_from_iterator(texts, trainer=trainer, length=len(texts))
    if tok.get_vocab_size() != vocab or tok.token_to_id("<|endoftext|>") != BOS:
        raise ValueError("Unexpected vocabulary")
    return tok


def table(tok):
    # Invert ByteLevel's visible character mapping before UTF-8 decoding,
    # because a multibyte code point can span two or more token IDs.
    visible = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    inverse = {chr(b): b for b in visible}
    inverse.update({chr(256+i): b for i, b in enumerate(sorted(set(range(256)) - visible))})
    return [b""] + [bytes(inverse[ch] for ch in tok.id_to_token(i)) for i in range(1, tok.get_vocab_size())]


def packed_decoder(pieces):
    """V+1 little-endian uint16 offsets followed by concatenated UTF-8 fragments."""
    offsets = [0]
    for item in pieces:
        offsets.append(offsets[-1] + len(item))
    if offsets[-1] > 65535:
        raise ValueError("Token decoder exceeds uint16 byte offsets")
    return struct.pack(f"<{len(offsets)}H", *offsets) + b"".join(pieces)


def encoded(tok, texts):
    for start in range(0, len(texts), 1024):
        for item in tok.encode_batch_fast(texts[start:start+1024], add_special_tokens=False):
            yield [BOS, *item.ids]


def write_split(data, name, texts, tok, pieces):
    sizes = {"stories": len(texts), "bytes": 0, "chars": 0, "targets": 0}
    with (data / f"{name}.jsonl").open("w") as out:
        for text, ids in zip(texts, encoded(tok, texts), strict=True):
            raw = text.encode()
            if b"".join(pieces[i] for i in ids) != raw:
                raise ValueError(f"Lossy tokenization on {name}")
            doc = {"ids": ids, "bytes": len(raw), "chars": len(text)}
            out.write(json.dumps(doc, separators=(",", ":")) + "\n")
            sizes["bytes"] += len(raw)
            sizes["chars"] += len(text)
            sizes["targets"] += len(ids) - 1
    return sizes


def docs(data_dir, split="dev"):
    if split not in SPLITS:
        raise ValueError("Unknown split")
    with (Path(data_dir) / f"{split}.jsonl").open() as src:
        return [json.loads(line) for line in src]


def prepare(data, vocab=VOCAB):
    import tokenizers
    data.mkdir(parents=True, exist_ok=True)
    if (data / "metadata.json").exists():
        meta = json.loads((data / "metadata.json").read_text())
        if meta["vocab"] != vocab or meta["inputs"] != HASH or any(digest(data / p) != h for p, h in meta["sha256"].items()):
            raise ValueError("Data manifest mismatch")
        return meta
    # Split offsets count nonempty stories. Raw record 11403 is empty.
    valid = [text for text in records(get_input(data, "valid")) if text]
    selections = {}
    for name, (start, end, size) in SPLITS.items():
        rows = valid[start:end]
        if len(rows) != end - start or not all(rows) or sum(len(t.encode()) for t in rows) != size:
            raise ValueError(f"Unexpected {name} validation slice")
        selections[name] = rows
    excluded = set(valid)
    train, skipped = [], 0
    for text in records(get_input(data, "train")):
        if not text or text in excluded:
            skipped += 1
            continue
        train.append(text)
    print(f"Training BPE on 8192 of {len(train)} complete training stories", flush=True)
    tok = train_bpe(train[:8192], vocab)
    tok.save(str(data / "tokenizer.json"))
    pieces = table(tok)
    rom = packed_decoder(pieces)
    (data / "decoder.bin").write_bytes(rom)
    stats = {s: write_split(data, s, texts, tok, pieces) for s, texts in selections.items()}
    meta = dict(inputs=HASH, revision=REV, vocab=vocab, tokenizer_bytes=len(rom),
                tokenizers_version=tokenizers.__version__, train_stories=len(train),
                dropped_empty_or_validation_match=skipped, splits=stats)
    print(f"Encoding stream with {len(rom)} decoder bytes", flush=True)
    with (data / "train.bin").open("wb") as output:
        buffer = array.array("H")
        for ids in encoded(tok, train):
            buffer.extend(ids)
            if len(buffer) >= 2**20:
                if sys.byteorder == "big":
                    buffer.byteswap()
                buffer.tofile(output)
                buffer = array.array("H")
        if sys.byteorder == "big":
            buffer.byteswap()
        buffer.tofile(output)
        meta["train_tokens"] = output.tell() // 2
    files = ["train.bin", "decoder.bin", "tokenizer.json", *(s + ".jsonl" for s in SPLITS)]
    meta["sha256"] = {p: digest(data / p) for p in files}
    (data / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/night"))
    parser.add_argument("--vocab", type=int, default=VOCAB)
    args = parser.parse_args()
    print(json.dumps(prepare(args.data, args.vocab), indent=2))
