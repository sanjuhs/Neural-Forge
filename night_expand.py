"""Stream the pinned full V2-GPT4 training corpus into the existing Night BPE.

Run night_data.py first. The output directory contains a standalone training
bundle, while --cache stores the 2.23 GB source outside the bundle.
"""
import argparse
import array
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import sys
import time
from urllib.request import Request, urlopen

from night_data import (DELIM, HASH, LIMIT, REV, ROOT, SPLITS, digest, encoded,
                        get_input, packed_decoder, table)

# Hugging Face LFS object at REV, TinyStoriesV2-GPT4-train.txt
SIZE = 2_227_753_162
SOURCE_SHA = "6418d412de72888f52b5142c761ac21a582f7d1166f0bfbdb5f03ccfdec90443"
URL = f"{ROOT}/TinyStoriesV2-GPT4-train.txt"
PART = 32_000_000
BUFFER = 1 << 20


def fetch(cache, workers, prefix=None):
    """Range requests have independent file descriptors and bounded memory."""
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / "TinyStoriesV2-GPT4-train.txt"
    if target.exists():
        if target.stat().st_size != SIZE or digest(target) != SOURCE_SHA:
            raise ValueError(f"Invalid source file at {target}")
        return target
    temp = target.with_suffix(".partial")
    with temp.open("wb") as out:
        offset = 0
        if prefix is not None and prefix.is_file() and digest(prefix) == HASH["train"]:
            with prefix.open("rb") as source:
                shutil.copyfileobj(source, out, BUFFER)
            offset = LIMIT
        out.truncate(SIZE)

    def chunk(lo):
        hi = min(lo + PART, SIZE) - 1
        for attempt in range(5):
            try:
                request = Request(URL, headers={"Range": f"bytes={lo}-{hi}"})
                with urlopen(request, timeout=120) as src, temp.open("r+b") as out:
                    if src.status != 206 or src.headers.get("Content-Range") != f"bytes {lo}-{hi}/{SIZE}":
                        raise OSError("Expected a matching HTTP range")
                    out.seek(lo)
                    while out.tell() <= hi:
                        block = src.read(min(BUFFER, hi+1-out.tell()))
                        if not block:
                            raise OSError("Incomplete range")
                        out.write(block)
                return hi + 1
            except OSError:
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for idx, end in enumerate(pool.map(chunk, range(offset, SIZE, PART))):
            if idx % 8 == 0 or end == SIZE:
                print(f"Downloaded {end:,} of {SIZE:,} source bytes", flush=True)
    if digest(temp) != SOURCE_SHA:
        raise ValueError("Full source SHA-256 differs from the pinned Hugging Face LFS digest")
    temp.replace(target)
    return target


def stories(path):
    """Yield each delimited story and the offset just past its delimiter."""
    tail = b""
    offset = 0
    with path.open("rb") as src:
        for block in iter(lambda: src.read(BUFFER), b""):
            segments = (tail + block).split(DELIM)
            tail = segments.pop()
            for raw in segments:
                offset += len(raw) + len(DELIM)
                yield offset, raw.decode("utf-8").strip()
    # Full HF files can end without a final delimiter.
    if tail.strip():
        yield offset + len(tail), tail.decode("utf-8").strip()


def prefix_hash(path, limit):
    h = sha256()
    with path.open("rb") as src:
        while limit:
            block = src.read(min(BUFFER, limit))
            if not block:
                raise ValueError(f"Short prefix at {path}")
            limit -= len(block)
            h.update(block)
    return h.hexdigest()


def append_stream(output, tok, source, validation, prefix_count, target):
    # One compact 128-bit fingerprint per previously seen training story.
    def fingerprint(text):
        return sha256(text.encode()).digest()[:16]

    heldout = {fingerprint(t) for _, t in stories(validation) if t}
    seen = set()
    stats = dict(train_stories=0, validation_matches=0, empty=0, duplicates=0)
    pending = []

    def encode_pending():
        buffer = array.array("H")
        for ids in encoded(tok, pending):
            buffer.extend(ids)
        if sys.byteorder == "big":
            buffer.byteswap()
        buffer.tofile(output)
        pending.clear()

    checked = False
    for end, text in stories(source):
        if not checked and end > LIMIT:
            if stats["train_stories"] != prefix_count:
                raise ValueError("Input story count differs from prepared prefix")
            checked = True
        if not text:
            stats["empty"] += 1
            continue
        h = fingerprint(text)
        if h in heldout:
            stats["validation_matches"] += 1
            continue
        if h in seen:
            stats["duplicates"] += 1
            continue
        seen.add(h)
        stats["train_stories"] += 1
        if end <= LIMIT:
            continue
        pending.append(text)
        if len(pending) == 1024:
            encode_pending()
            if target and output.tell() // 2 >= target:
                break
            if (stats["train_stories"] - prefix_count) % 131072 == 0:
                print(f"Encoded {output.tell()//2:,} tokens", flush=True)
    if not checked:
        raise ValueError("No complete stories beyond the prepared prefix")
    encode_pending()
    stats["train_tokens"] = output.tell() // 2
    if stats["train_tokens"] < target:
        raise ValueError("Source exhausted before reaching requested token count")
    return stats


def expand(data, out, cache, workers=6, target=0):
    os.environ.setdefault("RAYON_NUM_THREADS", str(workers))
    from tokenizers import Tokenizer
    import tokenizers
    meta = json.loads((data / "metadata.json").read_text())
    files = ["decoder.bin", "tokenizer.json", *(s + ".jsonl" for s in SPLITS)]
    if meta["inputs"] != HASH or meta["revision"] != REV:
        raise ValueError("Expected the original night_data.py input manifest")
    for p in ["train.bin", *files]:
        if digest(data / p) != meta["sha256"][p]:
            raise ValueError(f"Corrupt prepared input {p}")
    tok = Tokenizer.from_file(str(data / "tokenizer.json"))
    if packed_decoder(table(tok)) != (data / "decoder.bin").read_bytes():
        raise ValueError("Decoder differs from BPE vocabulary")
    if data.resolve() == out.resolve():
        raise ValueError("Specify a new output directory")
    if (out / "metadata.json").exists():
        previous = json.loads((out / "metadata.json").read_text())
        if (previous.get("source_sha256") == SOURCE_SHA and
                previous.get("requested_tokens") == target and
                previous.get("prefix_sha256") == meta["sha256"]["train.bin"] and
                all(digest(out / f) == previous["sha256"][f] for f in ["train.bin", *files])):
            return previous
        raise ValueError("Existing output differs from this request")
    if (out / "train.bin").exists():
        raise FileExistsError(out / "train.bin")
    if target and target <= meta["train_tokens"]:
        raise ValueError("Requested length must exceed the prepared training prefix")
    out.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    validation = get_input(data if (data / "valid.txt").exists() else cache, "valid")
    source = fetch(cache, workers, data / "train-prefix.txt")
    if prefix_hash(source, LIMIT) != HASH["train"]:
        raise ValueError("Raw source prefix verification failed")
    print("Source and prefix verified. Reusing the original vocabulary and token prefix.", flush=True)
    path = out / "train.partial"
    with path.open("wb") as output, (data / "train.bin").open("rb") as initial:
        shutil.copyfileobj(initial, output, BUFFER)
        stats = append_stream(output, tok, source, validation, meta["train_stories"], target)
    if prefix_hash(path, meta["train_tokens"]*2) != meta["sha256"]["train.bin"]:
        raise ValueError("Output does not preserve the prepared token prefix")
    for name in files:
        shutil.copyfile(data / name, out / name)
    meta.update(stats, prefix_sha256=meta["sha256"]["train.bin"], source_sha256=SOURCE_SHA,
                requested_tokens=target, expansion_tokenizers_version=tokenizers.__version__)
    meta["dropped_empty_or_validation_match"] = stats["empty"] + stats["validation_matches"]
    meta["sha256"]["train.bin"] = digest(path)
    path.replace(out / "train.bin")
    (out / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True, help="Prepared night_data.py directory")
    p.add_argument("--out", type=Path, required=True, help="Expanded training bundle")
    p.add_argument("--cache", type=Path, help="Full Hugging Face raw source cache")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--tokens", type=int, default=0,
                   help="Minimum tokens, rounded up in 1,024-story batches. Zero uses all stories.")
    args = p.parse_args()
    if args.workers < 1 or args.tokens < 0:
        p.error("Workers must be positive and token count nonnegative")
    print(json.dumps(expand(args.data, args.out, args.cache or args.out.parent / "night-cache",
                            args.workers, args.tokens), indent=2))
