"""Offline verification of the BPE and encoded stream contract."""
import importlib.util
from pathlib import Path
import struct
import tempfile
import unittest

import night_data as nd


class NightDataTests(unittest.TestCase):
    def test_stories_and_partial_utf8(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.txt"
            path.write_bytes(nd.DELIM.join([b" \nA", b"  ", b" B\n", b"\xc3"]))
            self.assertEqual(list(nd.records(path)), ["A", "", "B"])

    def test_sizes(self):
        for n in (256,65537):
            with self.assertRaises(ValueError):
                nd.train_bpe([], n)
        with self.assertRaises(ValueError):
            nd.packed_decoder([b"",b"x"*65536])
        pieces = nd.table(nd.train_bpe([f"a word {x}" for x in range(4000)],1024))
        self.assertEqual(len(pieces),1024)

    def test_table(self):
        table = [b"", b"hello", b"\xc3", b"\xa8"]
        packed = nd.packed_decoder(table)
        self.assertEqual(struct.unpack("<5H", packed[:10]), (0, 0, 5, 6, 7))
        self.assertEqual(packed[10:].decode(), "helloè")

    @unittest.skipUnless(importlib.util.find_spec("tokenizers"), "Install tokenizers for BPE tests")
    def test_cold_start_byte_lossless(self):
        train = [f"Story {s}. A new word {s*s}." for s in range(3000)]
        tok = nd.train_bpe(train)
        texts = ["No leading space.", "Café au lait.\nहै।", "🍇", "é" * 3]
        pieces = nd.table(tok)
        with tempfile.TemporaryDirectory() as tmp:
            stats = nd.write_split(Path(tmp), "dev", texts, tok, pieces)
            rows = nd.docs(tmp)
            self.assertEqual(stats["bytes"], len("".join(texts).encode()))
            self.assertEqual(stats["chars"], len("".join(texts)))
            for doc, text in zip(rows, texts, strict=True):
                ids = doc["ids"]
                self.assertEqual(ids[0], 0)
                self.assertNotIn(0, ids[1:])
                self.assertEqual(b"".join(pieces[i] for i in ids), text.encode())
                self.assertEqual(doc["bytes"], len(text.encode()))
                self.assertEqual(doc["chars"], len(text))


if __name__ == "__main__":
    unittest.main()
