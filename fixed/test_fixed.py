"""Synthetic checks. No pretrained model, validation text or GPU needed."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np
import torch

from .cost import schedule, storage
from .reference import dense, parity
from .study import DENOM, execute, export, fixed16, per_story
from night_data import packed_decoder
from night_model import Config, Student, pack


def sample_rom(cfg, copy=True):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(15)
        image = pack(Student(cfg))
    pieces = [b""] + [i.to_bytes(2,"little") for i in range(1,cfg.vocab)]
    policy = dict(temperature=256/260,q08=[97]*30)
    raw = packed_decoder(pieces)
    return export(cfg,image,raw,policy,copy), len(raw)


class Cases(unittest.TestCase):
    def test_format_rejections(self):
        for v in (-1, 0.25, float("nan")):
            with self.assertRaises(ValueError):
                fixed16([v],18)
        with self.assertRaisesRegex(ValueError,"Unsupported dimensions"):
            export(Config(kv_dim=8), b"", b"", {}, False)

    def test_accounting(self):
        b = Config(bits=4,depth=4,ff=704)
        m = schedule(b,12489)
        self.assertEqual((m["rom_bytes"],m["sram_bytes"]),(1168137,23552))
        self.assertEqual(m["minimum_passing_engines"],2)
        self.assertTrue(m["memory_ok"])
        for row in m["schedules"]:
            n = row["base_cycles"]+sum(m["cycle_adjustments"].values())
            self.assertEqual(n,row["scheduled_cycles"])
            self.assertEqual(n<=400000,row["target_met"])
        large = Config(vocab=4096,context=256,depth=8,bits=4)
        blocked = schedule(large,25000)
        self.assertFalse(blocked["memory_ok"])
        self.assertIsNone(blocked["minimum_passing_engines"])

    def test_losses_by_story(self):
        rows = [dict(ids=[0,1,2],chars=2,bytes=3),dict(ids=[0,2],chars=1,bytes=1)]
        masses = np.stack([DENOM//2,DENOM//4,DENOM//8])
        for rec in per_story(rows,masses):
            self.assertAlmostEqual(rec["selected_nats"],3*np.log(2))
            self.assertEqual(rec["selected_nats"],rec["plain_nats"])


@unittest.skipUnless(shutil.which("g++"),"Needs a C++20 compiler")
class Native(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.build = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.build.cleanup)
        cls.root = Path(cls.build.name)
        cls.exe = cls.root/"decoder"
        cpp = Path(__file__).with_name("decoder.cpp")
        subprocess.run(["g++","-std=c++20","-O2","-Wall","-Wextra","-Werror",
                        str(cpp),"-o",str(cls.exe)],check=True)

    def test_word_sizes_vocabulary_restarts(self):
        for w,h,b,v,copy in [(160,5,2,1024,False),(192,8,4,2048,True),
                             (224,16,2,4096,True),(256,4,4,1024,False)]:
            with self.subTest(w=w,h=h,b=b,v=v):
                cfg=Config(width=w,heads=h,bits=b,vocab=v,depth=1,ff=192,context=4,
                           down_bits=4,attention_bits=4)
                rom,n = sample_rom(cfg,copy)
                self.assertEqual(len(rom),storage(cfg,n)["rom_bytes"])
                # Exercise suffix tickets, cache wrap and reuse of page zero.
                ids = [0]+[v-1,18,64,18,64,77,18]*19+[13]
                records = [dict(ids=ids),dict(ids=ids[:9])]
                from fixed.study import execute_groups
                diag,masses = execute(self.exe,self.root,rom,v,records,trace=True)
                check,parallel = execute_groups(self.exe,self.root,rom,v,records,2)
                np.testing.assert_array_equal(parallel,masses)
                self.assertEqual(diag,check)
                result = parity(cfg,rom,ids,self.root/"trace.bin",masses)
                self.assertGreaterEqual(result["wraps"],32)
                np.testing.assert_array_equal(masses[:8],masses[-8:])
                if not copy:
                    np.testing.assert_array_equal(masses[:,2],masses[:,1]*1024)
                else:
                    self.assertTrue(np.any(masses[:,2]!=masses[:,1]*1024))

    def test_uniform_cdf(self):
        cfg=Config(width=160,heads=4,depth=1,bits=4,ff=192,vocab=1024,context=8)
        rom,_ = sample_rom(cfg,False)
        # All-zero tied embeddings force a uniform output. Every interval in
        # the 52-bit CDF is then exactly 2^42 ticks wide.
        blob=bytearray(rom)
        size=cfg.width*cfg.vocab//2
        blob[32:32+size]=bytes([0x88])*size
        path=self.root/"uniform.bin"
        path.write_bytes(blob)
        out=subprocess.check_output([self.exe,"--sample",path,"17","64"])
        actual=np.frombuffer(out,dtype="<u2").tolist()
        mask=2**32-1
        def rotate(x,n):
            return ((x<<n)|(x>>(32-n)))&mask

        def words():
            a,b,c,d=17,0x6a09e667,0xbb67ae85,0x3c6ef372
            while True:
                yield (rotate((a+d)&mask,7)+a)&mask
                a,b,c,d=(a^d^b, b^c^a, c^a^((b<<9)&mask), rotate(d^b,11))

        stream=words()
        expected=[]
        for _ in range(16):
            next(stream)
        for _ in range(64):
            next(stream)
            token=next(stream)>>22
            next(stream)
            if token==0:
                break
            expected.append(token)
        self.assertEqual(actual,expected)

    def test_controlled_generation(self):
        cfg=Config(width=160,heads=4,depth=1,bits=4,ff=192,vocab=1024,context=8)
        rom,_ = sample_rom(cfg)
        output = self.root/"sample.bin"
        output.write_bytes(rom)
        cmd = [self.exe,"--sample",output,"17","16"]
        result = subprocess.check_output(cmd)
        self.assertEqual(result,subprocess.check_output(cmd))
        self.assertTrue(result)
        ids = np.frombuffer(result,dtype="<u2")
        self.assertTrue(np.all((ids>0)&(ids<cfg.vocab)))
        self.assertLessEqual(len(ids),16)
        # Check that each emitted token has nonzero mass in the dense oracle.
        _,observed = dense(rom,[0,*ids.tolist()])
        self.assertTrue(np.all(observed[:,2] > 0))
        output.write_bytes(rom[:-1])
        self.assertNotEqual(subprocess.run(cmd,capture_output=True).returncode,0)


class BankTests(unittest.TestCase):
    def test_mixed_bits_readback_and_corruption(self):
        from . import banks
        cfg=Config(width=160,heads=5,bits=2,attention_bits=4,depth=1,
                   ff=192,vocab=1024,context=8)
        rom,n=sample_rom(cfg)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            report=banks.export(rom,path,hex_words=True)
            self.assertEqual(report["payload_bytes"],storage(cfg,n)["rom_bytes"])
            self.assertGreaterEqual(report["matrix_replay"]["minimum_reissue_cycles"],10)
            doc,recovered=banks.verify(path)
            self.assertEqual(doc,report)
            self.assertEqual(recovered,rom)
            with self.assertRaisesRegex(ValueError,"Manifest hash"):
                banks.verify(path,"0"*64)
            bank=path/"bank_00.bin"
            raw=bytearray(bank.read_bytes())
            raw[40]^=1
            bank.write_bytes(raw)
            with self.assertRaises(ValueError):
                banks.verify(path)

    def test_replay_selected_engine_count(self):
        from . import banks
        cfg = Config(width=160, heads=4, bits=2, attention_bits=4, depth=1,
                     ff=192, vocab=1024, context=8)
        rom, _ = sample_rom(cfg)
        with tempfile.TemporaryDirectory() as tmp:
            doc = banks.export(rom, Path(tmp), engines=3)
            self.assertEqual(doc["matrix_replay"]["engines"], 3)
            self.assertEqual(doc["analytical_step"]["engines"], 3)
            self.assertEqual(banks.verify(Path(tmp))[1], rom)
        for count in [0, True, -1, 5]:
            with self.assertRaisesRegex(ValueError, "Engine count"):
                banks.build(rom, engines=count)

    def test_large_coefficient(self):
        cfg=Config(width=160,heads=5,bits=4,depth=1,ff=192,vocab=1024,context=8)
        with torch.random.fork_rng(devices=[]):
            model=Student(cfg)
            with torch.no_grad():
                model.table[0,0]=3.5
            image=pack(model)
        raw=packed_decoder([b""]+[b"t"]*(cfg.vocab-1))
        rom=export(cfg,image,raw,dict(temperature=1.0),False)
        self.assertEqual(rom[30],2)  # 0.5 exactly stored as 32768 with 16 fractional bits.
        start=32+cfg.width*cfg.vocab//2
        self.assertEqual(int.from_bytes(rom[start:start+2],"little"),32768)


class GateTests(unittest.TestCase):
    def test_time_screen(self):
        cfg=Config(width=256,depth=6,heads=16,ff=704,bits=2,context=120)
        scheduled=schedule(cfg,12489)
        self.assertTrue(scheduled["memory_ok"])
        self.assertIsNone(scheduled["minimum_passing_engines"])

    def test_exact_policy(self):
        cfg=Config(width=160,heads=5,bits=4,depth=1,ff=192,vocab=1024,context=8)
        image=bytes(cfg.budget(0)["rom_bytes"])
        with self.assertRaisesRegex(ValueError,"Q8 grid"):
            export(cfg,image,b"x",dict(temperature=0.99),False)
        with self.assertRaisesRegex(ValueError,"positive finite scales"):
            export(cfg,image,b"x",dict(temperature=1.),False)
