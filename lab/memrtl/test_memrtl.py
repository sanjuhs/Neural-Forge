"""Independent cycle and allocation checks plus Icarus replay if installed."""
from pathlib import Path
import shutil
import tempfile
import unittest

from . import placement, selected, synthetic


class MemoryHardwareTests(unittest.TestCase):
    def test_cold_start_and_wrap(self):
        self.assertEqual(selected.ledger([0])[0]["clocks"], 13249)
        self.assertEqual(selected.ledger([1])[0]["clocks"], 13276)
        ledger, counts = selected.ledger([0] + [1]*353 + [0, 2])
        self.assertEqual(ledger["wraps"], 1)
        self.assertEqual(ledger["max"], 16755)
        self.assertEqual(counts["max_issue_interval"], 16756)
        self.assertLessEqual(counts["max_issue_interval"], selected.ALLOWANCE)
        self.assertEqual(counts["rom_reads"], 1285*356)
        self.assertEqual(selected.ledger([1, 2])[1]["rom_reads"], 2571)
        expected = 13249*2 + 13265 + sum(13255 + 10*min(age, 350) for age in range(1,354))
        self.assertEqual(ledger["clocks"], expected)
        with self.assertRaises(ValueError):
            selected.ledger([2048])

    def test_bank_addresses(self):
        addresses = {placement.physical(i) for i in range(1796)}
        self.assertEqual(len(addresses), 1796)
        self.assertTrue(all(0 <= b < 72 and 4071 <= r < 4096 for b, r in addresses))
        for cold in (True, False):
            for action in (0, 1, 63, 127, 511):
                last = {}
                requests = list(placement.issues(action, cold))
                self.assertEqual(len(requests), 1285 + cold)
                for cycle, word in requests:
                    bank, _ = placement.physical(word)
                    self.assertGreaterEqual(cycle - last.get(bank, -10), 10)
                    last[bank] = cycle

    @unittest.skipUnless(all(shutil.which(t) for t in ("g++", "iverilog", "vvp")),
                         "Requires g++ with C++20 and Icarus Verilog")
    def test_synthetic_rtl(self):
        with tempfile.TemporaryDirectory() as tmp:
            evidence = synthetic.simulate(Path(tmp), None)
            self.assertEqual(evidence["compared_logits_per_stage"], 131072)
            for mode in selected.VARIANTS:
                self.assertEqual(evidence["runs"][mode]["count_mask"], "f")


if __name__ == "__main__":
    unittest.main()
