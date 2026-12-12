"""Accounting checks, independent of a GPU or remote account."""
from dataclasses import replace
import json
import unittest

from night_cost import estimate
from night_model import Config


class TimingScreenTests(unittest.TestCase):
    def setUp(self):
        self.cfg = Config()
        self.report = estimate(self.cfg, 12489)

    def test_full_cache_and_first_principles(self):
        r = self.report
        self.assertEqual(r["cache_bytes"], 5*128*(16+16+4))
        self.assertEqual(r["sram_bytes"], 28160)
        self.assertEqual(r["rom_bytes"], self.cfg.budget(12489)["rom_bytes"])
        self.assertEqual(r["word_padding_bytes"], 0)
        self.assertEqual((r["rom_banks"], r["sram_banks"]), (65, 7))
        self.assertTrue(r["memory_ok"])
        self.assertIsNone(r["cycles_ok"])
        self.assertEqual(json.loads(json.dumps(r)), r)
        for row in r["schedules"]:
            self.assertEqual(row["cache_words"], 5*(9 + 128*8*10))
            self.assertEqual(row["scheduled_cycles"], sum(row["cycles_breakdown"].values()))
            self.assertLessEqual(row["optimistic_cycles"], row["scheduled_cycles"])
            self.assertAlmostEqual(row["scheduled_cycles"]*row["scheduled_tps"], 40e6)
            self.assertEqual(row["target_met"], row["scheduled_cycles"] <= 400000)

    def test_staged_head(self):
        one, two, three, four = self.report["schedules"]
        # 2048x256 tied 4-bit table + scales. One replay per 32-row tile.
        rom = 2048*256//8 + 2048//2
        ram = 64*256//2
        self.assertEqual(one["readout_cycles"], 9 + rom + ram + 2048)
        self.assertEqual(four["readout_cycles"], 9 + rom//4 + ram + 2048)
        self.assertEqual(one["sram_words"], four["sram_words"])
        self.assertEqual(one["rom_words"], four["rom_words"])
        self.assertLess(three["scheduled_cycles"], two["scheduled_cycles"])
        self.assertLess(two["scheduled_cycles"], one["scheduled_cycles"])
        self.assertGreater(one["scheduled_cycles"], 400000)
        self.assertLess(two["scheduled_cycles"], 400000)

    def test_too_little_striping(self):
        cfg = Config(vocab=65, width=20, depth=1, heads=2, kv_dim=4,
                     ff=20, context=8, bits=2, embed_bits=4)
        r = estimate(cfg, 224)
        self.assertGreater(r["word_padding_bytes"], 0)
        self.assertEqual(r["rom_banks"], 1)
        self.assertEqual({s["usable_engines"] for s in r["schedules"]}, {1})
        self.assertEqual(len({s["scheduled_cycles"] for s in r["schedules"]}), 1)

    def test_context_is_charged(self):
        long = estimate(replace(self.cfg, context=256), 12489)
        self.assertFalse(long["memory_ok"])
        self.assertEqual(long["cache_bytes"], self.report["cache_bytes"] * 2)
        for a,b in zip(self.report["schedules"], long["schedules"]):
            self.assertGreater(b["cache_words"], a["cache_words"])
            self.assertGreater(b["scheduled_cycles"], a["scheduled_cycles"])

    def test_oversize_rom(self):
        self.assertFalse(estimate(replace(self.cfg, bits=4), 12489)["memory_ok"])
        with self.assertRaises(ValueError):
            estimate(self.cfg, -1)


if __name__ == "__main__":
    unittest.main()
