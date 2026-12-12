"""Reproducible, bounded TinyStoriesV2-GPT4 development data.

Run `python stories.py --data data` once. Training calls load() offline.
Story indices are zero based. No validation stories outside [6200, 6392)
are returned, even for tokenizer construction or calibration.
"""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

REVISION = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
BASE = f"https://huggingface.co/datasets/roneneldan/TinyStories/resolve/{REVISION}"
PREFIX_BYTES = 10_000_000
SHA256 = {
    "train": "bad53c0d2345d4303d017041af19e12504806a7220238339905497c8cb03e887",
    "valid": "3742b9dbe6577351ebb7fc34d30373dee38c967a5da708b1b1b552fe32d616c4",
}
DEV_START = 6200
DEV_SIZE = 192
DELIMITER = b"<|endoftext|>"


def _verify(data, split):
    if len(data) != PREFIX_BYTES or hashlib.sha256(data).hexdigest() != SHA256[split]:
        raise ValueError(f"{split}.txt does not match the pinned TinyStories prefix")


def download(data_dir):
    """Fetch only the first 10 MB of each file. Never replace existing files."""
    root = Path(data_dir)
    root.mkdir(parents=True, exist_ok=True)
    for split in SHA256:
        dest = root / f"{split}.txt"
        if dest.exists():
            continue  # load() verifies cached files too
        request = Request(
            f"{BASE}/TinyStoriesV2-GPT4-{split}.txt",
            headers={"Range": f"bytes=0-{PREFIX_BYTES - 1}"},
        )
        with urlopen(request, timeout=120) as response:
            data = response.read(PREFIX_BYTES)
        _verify(data, split)
        with dest.open("xb") as stream:
            stream.write(data)


def _stories(root, split, start, count):
    path = root / f"{split}.txt"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run python stories.py --data {root}")
    with path.open("rb") as stream:
        data = stream.read(PREFIX_BYTES)
    _verify(data, split)
    # Split before decoding so a prefix ending mid-codepoint cannot leak a
    # truncated final story. Preserve source indices before trimming whitespace.
    complete = data.split(DELIMITER)[:-1]
    if start + count > len(complete):
        raise ValueError(f"Only {len(complete)} complete records in {split}.txt")
    stories = [s.decode("utf-8").strip() for s in complete[start:start + count]]
    if not all(stories):
        raise ValueError(f"Empty story in selected {split} records")
    return stories


def load(data_dir, train_count=4096, dev_count=192) -> tuple[list[str], list[str]]:
    """Return the training prefix and a prefix of the fixed development slice."""
    if train_count < 1 or not 1 <= dev_count <= DEV_SIZE:
        raise ValueError(f"Require train_count > 0 and 1 <= dev_count <= {DEV_SIZE}")
    root = Path(data_dir)
    train = _stories(root, "train", 0, train_count)
    dev = _stories(root, "valid", DEV_START, dev_count)
    if not set(train).isdisjoint(dev):
        raise ValueError("Exact duplicate across training and development stories")
    return train, dev


def audit(train, dev):
    return {
        "revision": REVISION,
        "prefix_bytes": PREFIX_BYTES,
        "prefix_sha256": SHA256,
        "train_range": [0, len(train)],
        "dev_range": [DEV_START, DEV_START + len(dev)],
        "dev_utf8_bytes": sum(len(s.encode("utf-8")) for s in dev),
        "dev_characters": sum(map(len, dev)),
        "dev_sha256_lf_joined": hashlib.sha256("\n".join(dev).encode("utf-8")).hexdigest(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()
    download(args.data)
    print(json.dumps(audit(*load(args.data)), indent=2))
