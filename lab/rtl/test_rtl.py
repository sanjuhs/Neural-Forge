"""Tests for the independent cycle screen, physical addresses and RTL replay."""
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import unittest

from . import placement, report, selected


ROOT = Path(__file__).resolve().parent


class FastStateHardwareTests(unittest.TestCase):
    def test_cycle_bound_and_wrap(self):
        first = struct.pack(">I", 1) + bytes(report.FRAME_BYTES - 4)
        bos = bytes(report.FRAME_BYTES)
        ledger, counts = report.ledger(bos + first*385 + bos + first)
        self.assertEqual(ledger["inputs"], 388)
        self.assertEqual(ledger["wraps"], 1)
        self.assertEqual(ledger["max"], 15407)
        self.assertEqual(counts["max_issue_interval"], 15408)
        self.assertLessEqual(counts["max_issue_interval"], report.ALLOWANCE)
        self.assertEqual(report.ledger(bos)[0]["clocks"], 13109)
        self.assertEqual(report.ledger(first)[0]["clocks"], 13121)
        self.assertEqual(report.ledger(first*382)[0]["clocks"]+3*15407+13109*2+13121,
                         ledger["clocks"])
        with self.assertRaises(ValueError):
            report.ledger(first[:-1])

    def test_story_selection(self):
        def stories(*lengths):
            return b"\n".join(json.dumps({"ids": [0]+[1]*n}).encode() for n in lengths)
        # One target is withheld. Only 386 predictions overwrite a history slot.
        data = stories(5, 385, 386, 400)
        self.assertEqual(selected.select_story(data, None)[0], 2)
        self.assertEqual(selected.select_story(data, 0)[0], 0)
        self.assertEqual(selected.select_story(stories(8, 12, 10), None)[0], 1)
        with self.assertRaises(ValueError):
            selected.select_story(data, 4)
        with self.assertRaises(ValueError):
            selected.select_story(b'{"ids":[0, 1, 0, 4]}', None)

    def test_allocation(self):
        plan = json.loads((ROOT/"placement.json").read_text())
        locations = set()
        last = {}
        words = set()
        for cycle, word in placement.side_requests():
            bank, row = placement.physical(word)
            self.assertTrue(0 <= bank < 64 and 4075 <= row <= 4095)
            self.assertGreaterEqual(4*(72*row + bank), plan["fixed_payload_bytes"])
            self.assertGreaterEqual(cycle - last.get(bank, -10), 10)
            last[bank] = cycle
            words.add(word)
            locations.add((bank, row))
        self.assertEqual(words, set(range(1284)))
        self.assertEqual(len(locations), 1284)
        self.assertEqual(plan["free_after_reservation"], 2996)
        allocated = set()
        for slot in plan["sram_slots"].values():
            start, size = slot["byte_offset"], slot["size"]
            self.assertEqual((start | size) & 3, 0)
            self.assertTrue(0 <= start < start + size <= 32768)
            allocated.update(range(start, start+size))
        self.assertEqual(len(allocated), plan["sram_bytes"])
        slots = plan["sram_slots"]
        self.assertEqual(slots["history"]["byte_offset"], 4*1024)
        self.assertEqual(slots["codes"]["byte_offset"], 4*1216)
        self.assertEqual(slots["final_vector_or_scratch"]["byte_offset"] + 448, 32768)

    @unittest.skipUnless(all(shutil.which(tool) for tool in ("g++", "iverilog", "vvp", "bash")),
                         "requires C++20, Bash and Icarus Verilog")
    def test_synthetic_vectors(self):
        env = os.environ.copy()
        for key in ("LIB", "DEV", "CONTROLS"):
            env.pop(key, None)
        with tempfile.TemporaryDirectory() as folder:
            subprocess.run(["bash", ROOT/"check.sh", folder], check=True, env=env,
                           stdout=subprocess.DEVNULL)
            evidence = json.loads((Path(folder)/"evidence.json").read_text())
            self.assertEqual(evidence["compared_logits_per_stage"], 131072)
            self.assertEqual(evidence["latency_sum_per_stage"], 842516)


if __name__ == "__main__":
    unittest.main()
