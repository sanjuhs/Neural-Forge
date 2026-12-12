"""The macro explorer cannot change the project's official resource limits."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from budget import screen
from macrogen.compare import compare, run, stream_floor
from macrogen.table import DEFAULT_TABLE, load


class MacroStudyTest(unittest.TestCase):
    def setUp(self):
        self.table = json.loads(DEFAULT_TABLE.read_bytes())
        self.rom = self.table["banks"][0]
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "macro_table.json"

    def save(self):
        self.path.write_text(json.dumps(self.table))
        return load(self.path)

    def test_density_buys_capacity_but_one_bus_lags(self):
        report = run()
        self.assertTrue(report["analysis_only"])
        self.assertFalse(report["frontier_eligible"])
        rows = report["scenarios"]
        self.assertEqual([r["rom_banks"] for r in rows], [72, 79, 86])
        self.assertEqual([r["extra_rom_bytes_vs_72"] // 1024 for r in rows], [0, 112, 224])
        self.assertEqual([r["full_scan_exceeds_budget"] for r in rows], [False, True, True])
        self.assertEqual(rows[-1]["streamable_bytes_upper_bound"], 1_199_964)
        fast = run(engines=2)["scenarios"][-1]
        self.assertEqual(fast["full_scan_min_cycles"], 276_137)
        self.assertFalse(screen(fast["rom_capacity_bytes"], 32768)["memory_ok"])

    def test_state_uses_whole_banks_and_port_time(self):
        r = run(sram_bytes=32769, sram_transfer_bytes=8192)["scenarios"][0]
        self.assertEqual((r["rom_banks"], r["sram_banks"]), (70, 9))
        self.assertEqual(r["full_scan_min_cycles"], 100_000 + 70*4096 + 9 + 2048)

    def test_group_ports_word_width_and_cooldown(self):
        banks, _ = load()
        grouped = replace(banks[0], banks_per_group=16)
        self.assertEqual(compare(grouped, banks[-1])["rom_banks"], 64)
        self.assertEqual(stream_floor(grouped, 16, 64, 16), 16 + 9)
        self.assertEqual(stream_floor(banks[0], 1, 8, 4), 10 + 10)
        wide = replace(banks[0], word_bits=128, depth=1024)
        self.assertEqual(stream_floor(wide, 72, 16, 1), 4 + 9)
        slower = replace(banks[0], fmax_hz=30_000_000)
        self.assertEqual(compare(slower, banks[-1])["cycle_budget"], 300_000)

    def test_macro_placement_blocks_excessive_halo(self):
        banks, _ = load()
        r = compare(replace(banks[0], halo_x_nm=1_000_000), banks[-1])
        self.assertIn("error", r)

    def test_bad_geometry_labels_and_types(self):
        for key, bad in (("depth", 128), ("word_bits", 16), ("width_nm", 599),
                         ("height_nm", 5), ("fmax_hz", True), ("latency_cycles", -5),
                         ("banks_per_group", 3.0), ("ports_per_group", 2),
                         ("source", ""), ("evidence", {"geometry": "measured"})):
            with self.subTest(key=key):
                old = self.rom[key]
                self.rom[key] = bad
                with self.assertRaises(ValueError):
                    self.save()
                self.rom[key] = old
        self.table["banks"][1]["id"] = self.rom["id"]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.save()

    def test_measured_fields_need_exact_receipt(self):
        self.rom["evidence"]["timing"] = "measured"
        with self.assertRaisesRegex(ValueError, "receipt"):
            self.save()
        doc = {"process": "sky130A",
               "bank": {k: v for k,v in self.rom.items() if k != "receipt_sha256"},
               "reports": {"timing": {"sha256": sha256(b"test fixture").hexdigest(),
                                      "conditions": "synthetic fixture only"}}}
        raw = json.dumps(doc).encode()
        digest = self.rom["receipt_sha256"] = sha256(raw).hexdigest()
        folder = self.path.parent / "receipts"
        folder.mkdir()
        proof = folder / (digest + ".json")
        proof.write_bytes(raw)
        self.save()
        self.assertFalse(run(self.path)["frontier_eligible"])
        self.rom["issue_cycles"] += 1
        with self.assertRaisesRegex(ValueError, "exact bank"):
            self.save()
        proof.write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "hash"):
            self.save()


if __name__ == "__main__":
    unittest.main()
