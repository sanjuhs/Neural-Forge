"""Exercise KV4 and KV6 with synthetic inputs, retaining KV8 regression checks."""
from dataclasses import replace
from functools import partial
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np

from fixed.reference import parity as parity8
from fixed.study import execute
from fixed.test_fixed import sample_rom
from lab.kv_cost import parity, schedule
from night_model import Config


def d82(context):
    return Config(width=224, depth=5, vocab=2048, heads=12, kv_dim=16, ff=1184,
                  bits=2, down_bits=2, attention_bits=4, embed_bits=4, context=context)


class CostTests(unittest.TestCase):
    def test_schedule_thresholds(self):
        cfg = d82(180)
        cost = schedule(cfg, 12489)
        self.assertEqual(cost["sram"]["cache"], 25200)
        self.assertEqual(cost["scratch_alternatives"]["attention"], 3232)
        self.assertEqual(cost["sram_bytes"], 30256)
        self.assertEqual(cost["rom_bytes"], 1172553)
        self.assertEqual(cost["minimum_stress_engines"], 4)
        self.assertEqual(cost["schedules"][3]["stress_cycles"], 398149)
        slower = schedule(replace(cfg, context=184), 12489)
        self.assertEqual(slower["minimum_passing_engines"], 4)
        self.assertIsNone(slower["minimum_stress_engines"])
        self.assertFalse(schedule(replace(cfg, context=198),12489)["memory_ok"])

    def test_four_bit_thresholds(self):
        from lab.faststate import cost as fast_cost
        cfg = d82(187)
        plain = schedule(cfg, 12489, kv_bits=4)
        self.assertEqual(plain["slot_bytes"], 20)
        self.assertEqual(plain["sram"]["cache"], 18700)
        self.assertEqual(plain["sram_bytes"], 23756)
        self.assertEqual(plain["rom_bytes"], 1172777)
        self.assertEqual(plain["schedules"][3]["stress_cycles"], 399264)
        self.assertEqual(plain["minimum_stress_engines"], 4)
        edge = schedule(d82(188), 12489, kv_bits=4)
        self.assertEqual(edge["schedules"][3]["stress_cycles"], 400059)
        self.assertIsNone(edge["minimum_stress_engines"])
        for n, ticks in ((168,399679), (169,400714)):
            cfg = d82(n)
            state = fast_cost(cfg, "agecopy")
            sched = schedule(cfg, 12489, kv_bits=4)
            self.assertEqual(sched["schedules"][3]["stress_cycles"]+state["cycles"], ticks)
        with self.assertRaises(ValueError):
            schedule(cfg, 12489, kv_bits=5)


@unittest.skipUnless(shutil.which("g++"), "Needs a C++20 compiler")
class NativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.build = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.build.cleanup)
        cls.root = Path(cls.build.name)
        cpp = Path(__file__).resolve().parents[1]/"fixed/decoder.cpp"
        for bits in (4,6,8):
            flags = [f"-DNF_KV{bits}"] if bits!=8 else []
            subprocess.run(["g++", "-std=c++20", "-O3", "-Wall", "-Wextra", "-Werror",
                            *flags, str(cpp), "-o", str(cls.root/f"kv{bits}")], check=True)

    def test_precision_and_wrap(self):
        cfg = Config(width=160,depth=2,heads=5,ff=192,context=4,
                     bits=2,attention_bits=4,vocab=1024)
        rom, _ = sample_rom(cfg)
        ids = [0]+[1023,11,29,6,1,4,99]*19+[21]
        records = [dict(ids=ids),dict(ids=ids[:9])]
        seen = {}
        for bits, verify in [(8, parity8), (6, parity), (4, partial(parity, kv_bits=4))]:
            _, masses = execute(self.root/f"kv{bits}",self.root,rom,cfg.vocab,records,trace=True)
            trace = self.root/"trace.bin"
            report = verify(cfg,rom,ids,trace,masses)
            self.assertTrue(report["passed"])
            self.assertGreaterEqual(report["wraps"], 32)
            self.assertEqual(report["kv_bytes"], (len(ids)-1)*cfg.depth*(4+4*bits))
            np.testing.assert_array_equal(masses[:8],masses[-8:])
            seen[bits] = masses
        self.assertTrue(np.any(seen[6] != seen[8]))
        self.assertTrue(np.any(seen[4] != seen[6]))
        with self.assertRaisesRegex(ValueError, "Wrong 6-bit trace length"):
            parity(cfg,rom,ids,trace,masses)
        raw = bytearray(trace.read_bytes())
        raw[0] ^= 1
        trace.write_bytes(raw)
        with self.assertRaises(AssertionError):
            parity(cfg,rom,ids,trace,masses,kv_bits=4)

    def test_larger_context(self):
        cfg = d82(180)
        rom, _ = sample_rom(cfg)
        ids = [0]+list(range(1,185))
        _, masses = execute(self.root/"kv6",self.root,rom,2048,[dict(ids=ids)],trace=True)
        result = parity(cfg,rom,ids,self.root/"trace.bin",masses)
        self.assertEqual(result["wraps"], 1)
        blocked = subprocess.run([self.root/"kv8",self.root/"fixed.bin",
                                  self.root/"tokens.bin",self.root/"blocked.bin"],
                                 capture_output=True)
        self.assertNotEqual(blocked.returncode, 0)
        self.assertIn(b"on-chip SRAM exceeded", blocked.stderr)

    def test_four_bit_max_context(self):
        cfg = d82(187)
        rom, _ = sample_rom(cfg)
        ids = [0]+list(range(1,194))
        _, masses = execute(self.root/"kv4",self.root,rom,2048,[dict(ids=ids)],trace=True)
        result = parity(cfg,rom,ids,self.root/"trace.bin",masses,kv_bits=4)
        self.assertEqual(result["wraps"], 1)
        self.assertEqual(result["kv_bytes"], 19300)
