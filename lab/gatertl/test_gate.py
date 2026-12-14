"""Cycle, allocation, raw confidence and RTL regressions for GAT1."""
from pathlib import Path
import shutil
import struct
import tempfile
import unittest

from . import placement, selected, synthetic


class GateHardwareTests(unittest.TestCase):
    def test_cycle_bound(self):
        for variant, bos, limit, reads in (("margin", 16697, 18996, 1540),
                                           ("clearance", 16057, 18356, 1476)):
            tokens = [0] + [4]*385 + [0, 5]
            ledger, traffic = selected.ledger(tokens, variant)
            self.assertEqual(ledger["wraps"], 1)
            self.assertEqual(ledger["max"]+1, limit)
            self.assertEqual(traffic["max_issue_interval"], limit)
            self.assertEqual(traffic["rom_reads"], len(tokens)*reads)
            self.assertLessEqual(limit, selected.ALLOWANCE[variant])
            self.assertEqual(ledger["clocks"], bos*len(tokens)+12+
                             sum(6+6*min(age, 382) for age in range(1,386)))

    def test_bank_allocation(self):
        for name, n, reads in (("margin", 22, 1540), ("clearance", 24, 1476)):
            self.assertEqual(placement.rows(name), n)
            words = selected.LENGTH[name]//4
            addresses = {placement.physical(i, name) for i in range(words)}
            self.assertEqual(len(addresses), words)
            self.assertTrue(all(0 <= b < 72 and 4096-n <= r < 4096 for b, r in addresses))
            covered = set()
            for bank in range(1 if name == "margin" else 2):
                requests = list(placement.issues(name, bank))
                self.assertEqual(len(requests), reads)
                last = {}
                for cycle, word in requests:
                    covered.add(word)
                    loc, _ = placement.physical(word, name)
                    self.assertGreaterEqual(cycle-last.get(loc, -10), 10)
                    last[loc] = cycle
            self.assertEqual(covered, set(range(words)))

    def test_confidence(self):
        def pair(lead):
            return struct.pack("<2048h", 32767, 32767-lead, *([-32768]*2046))
        raw = [pair(i) for i in (511, 512, 513, 0, 65535)]
        self.assertEqual(selected.confidence(raw, "clearance")[:2], (1, 3))
        self.assertEqual(selected.confidence(raw, "margin")[:2], (1, 0))

    @unittest.skipUnless(all(shutil.which(t) for t in ("g++", "iverilog", "vvp")),
                         "Requires g++ with C++20 and Icarus Verilog")
    def test_synthetic_rtl(self):
        with tempfile.TemporaryDirectory() as tmp:
            evidence = synthetic.simulate(Path(tmp), None)
            self.assertEqual(evidence["compared_logits_per_stage"], 65536)
            for mode in selected.VARIANTS:
                self.assertEqual(evidence["runs"][mode]["bin_mask"], "ff")
            self.assertEqual(evidence["runs"]["clearance"]["high_bank_selections"], 7)


if __name__ == "__main__":
    unittest.main()
