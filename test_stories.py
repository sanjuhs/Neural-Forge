"""Offline split, integrity, and Unicode checks for stories.py."""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import stories


class StoryTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.files = {}
        self.pins = {}
        common = b"held out" + stories.DELIMITER
        for split, first in [("train", "train"), ("valid", "café")]:
            prefix = common * stories.DEV_START if split == "valid" else b""
            raw = prefix + f"\n {first} \n".encode() + stories.DELIMITER + b"truncated\xc3"
            self.files[split] = raw
        size = max(map(len, self.files.values()))
        for split, raw in self.files.items():
            raw = raw.ljust(size)
            (self.root / f"{split}.txt").write_bytes(raw)
            self.pins[split] = hashlib.sha256(raw).hexdigest()
        settings = patch.multiple(stories, PREFIX_BYTES=size, SHA256=self.pins)
        settings.start()
        self.addCleanup(settings.stop)

    def test_unicode_counts_and_exact_split(self):
        train, dev = stories.load(self.root, 1, 1)
        self.assertEqual((train, dev), (["train"], ["café"]))
        info = stories.audit(train, dev)
        self.assertEqual(info["dev_range"], [6200, 6201])
        self.assertEqual((info["dev_utf8_bytes"], info["dev_characters"]), (5, 4))

    def test_reject_bad_bounds_and_partial_story(self):
        for train, dev in [(0, 1), (1, 0), (1, 193), (2, 1), (1, 2)]:
            with self.subTest(train=train, dev=dev), self.assertRaises(ValueError):
                stories.load(self.root, train, dev)

    def test_checksum_failure(self):
        (self.root / "train.txt").write_bytes(b"wrong")
        with self.assertRaisesRegex(ValueError, "pinned"):
            stories.load(self.root, 1, 1)

    def test_duplicate_detection(self):
        path = self.root / "train.txt"
        raw = path.read_bytes().replace(b"train", "café".encode())
        path.write_bytes(raw)
        self.pins["train"] = hashlib.sha256(raw).hexdigest()
        with self.assertRaisesRegex(ValueError, "duplicate"):
            stories.load(self.root, 1, 1)


if __name__ == "__main__":
    unittest.main()
