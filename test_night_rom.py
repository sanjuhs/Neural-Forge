"""No corpus, GPU or trained weights required."""
from dataclasses import asdict
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest

from budget import ROM_BANK_BYTES
from night_data import packed_decoder
from night_eval import page_table
from night_model import Config, Student, pack
import night_rom as rom


class ROMTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        # Odd final scale pair, short last slab and non-word-sized W2/W4 rows.
        self.cfg = Config(vocab=35, width=20, ff=28, heads=2, kv_dim=8, depth=1,
                          context=8, bits=2, down_bits=4)
        self.model = pack(Student(self.cfg))
        self.decoder = packed_decoder([b""] + [bytes([i]) for i in range(1, 35)])
        self.plan = dict(config=asdict(self.cfg), data_hash=rom.digest(b"fixture"),
                         memory=self.cfg.budget(len(self.decoder)))
        self.choice = dict(mode="paged", image_sha256=rom.digest(self.model),
                           page_bytes=page_table(self.cfg).nbytes,
                           policy=dict(q08=list(range(30)), temperature=256/244),
                           selected=dict(copy=True), decoder_bytes=len(self.decoder))
        self.meta = dict(vocab=self.cfg.vocab, tokenizer_bytes=len(self.decoder),
                         sha256={"train.bin": self.plan["data_hash"],
                                 "decoder.bin": rom.digest(self.decoder)})
        self.write_inputs()

    def write_inputs(self):
        for name, doc in (("plan", self.plan), ("paged", self.choice), ("metadata", self.meta)):
            (self.root / (name + ".json")).write_text(json.dumps(doc))
        (self.root/"model.bin").write_bytes(self.model)
        (self.root/"decoder.bin").write_bytes(self.decoder)

    def test_known_matrix_words(self):
        image, _ = rom.interleave(self.cfg, {"model.bin": self.model})
        self.assertEqual(image[:64], self.model[350:414])
        self.assertEqual(image[64:68], self.model[:4])
        self.assertEqual(image[68:72], self.model[10:14])
        self.assertEqual(image[192:196], self.model[4:8])
        self.assertEqual(image[320:324], self.model[8:10] + b"\x00\x00")
        self.assertEqual(image[448:456], self.model[414:420] + b"\x00\x00")
        self.assertEqual(image[456:460], self.model[320:324])

    def test_stripe_and_word_order(self):
        buf = bytes(range(256))*130
        b = rom.stripe(buf, 3)
        self.assertEqual(b[1][:8], buf[4:8] + buf[16:20])
        self.assertEqual(rom.hex_image(b[1][:8]), b"07060504\n13121110\n")
        self.assertEqual(len(b[2]), ROM_BANK_BYTES)
        with self.assertRaises(ValueError):
            rom.stripe(buf, 2)

    def test_replay_many_banks(self):
        cfg = Config(depth=4, ff=672)
        model = bytes(range(256)) * (cfg.budget(0)["rom_bytes"] // 256 + 1)
        img, _ = rom.interleave(cfg, {"model.bin": model[:cfg.budget(0)["rom_bytes"]]})
        banks = rom.stripe(img, (len(img) + ROM_BANK_BYTES-1) // ROM_BANK_BYTES)
        check = rom.check_reads(cfg, img, banks, 3)
        self.assertEqual(check["usable_engines"], 3)
        self.assertGreaterEqual(check["minimum_reissue_cycles"], 10)
        banks[0] = bytes(ROM_BANK_BYTES)
        with self.assertRaisesRegex(ValueError, "Bank mismatch"):
            rom.check_reads(cfg, img, banks, 3)

    def test_roundtrip(self):
        for copy in (False, True):
            self.choice["selected"]["copy"] = copy
            self.write_inputs()
            out = self.root/str(copy)
            manifest = rom.export(self.root, self.root, out, hex_words=True)
            self.assertEqual(manifest["bank_count"], 1)
            self.assertEqual(manifest["matrix_replay"]["minimum_reissue_cycles"], 10)
            read, files = rom.verify(out)
            self.assertEqual(read, manifest)
            self.assertEqual(files["model.bin"], self.model)
            self.assertEqual(files["decoder.bin"], self.decoder)
            self.assertEqual(files["pages.bin"], page_table(self.cfg).numpy().tobytes())
            self.assertEqual(files["temperature.bin"], struct.pack("<I", 244))
            self.assertEqual("copy.bin" in files, copy)
            if copy:
                self.assertEqual(files["copy.bin"], bytes(range(30)) + bytes(2))
        with self.assertRaisesRegex(ValueError, "manifest hash"):
            rom.verify(out, "0"*64)
        (out/"bank_00.hex").write_text("bad\n")
        with self.assertRaisesRegex(ValueError, "word text"):
            rom.verify(out)

    def test_bad_sources(self):
        for obj, key, bad in [(self.choice, "mode", "anchor"), (self.plan, "family", "ema"),
                              (self.plan, "data_hash", "0"*64),
                              (self.choice, "image_sha256", "0"*64), (self.choice, "page_bytes", 4),
                              (self.choice["policy"], "temperature", .71),
                              (self.meta, "tokenizer_bytes", 8), (self.meta["sha256"], "decoder.bin", "0"*64)]:
            prior = obj.copy()
            with self.subTest(key=key), self.assertRaises(ValueError):
                obj[key] = bad
                self.write_inputs()
                rom.inputs(self.root, self.root)
            obj.clear()
            obj.update(prior)

    def test_damage(self):
        out = self.root/"out"
        rom.export(self.root, self.root, out)
        with self.assertRaisesRegex(ValueError, "empty"):
            rom.export(self.root, self.root, out)
        bank = out/"bank_00.bin"
        original = bank.read_bytes()
        bank.write_bytes(original[:-1])
        with self.assertRaisesRegex(ValueError, "Bank hash"):
            rom.verify(out)
        bank.write_bytes(original)
        manifest = out/"manifest.json"
        doc = json.loads(manifest.read_bytes())
        doc["matrix_replay"]["minimum_reissue_cycles"] = 1
        manifest.write_text(json.dumps(doc))
        with self.assertRaisesRegex(ValueError, "replay differs"):
            rom.verify(out)


if __name__ == "__main__":
    unittest.main()
