"""Tests and small controlled cue tasks for the GAT1 predictor."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from lab import faststate
from lab.gate import Branch, VARIANTS, cost
from night_model import Config


class GateTests(unittest.TestCase):
    def setUp(self):
        self.cfg = Config(vocab=64,context=140)
        self.rng = torch.Generator().manual_seed(307)
        self.models = [self.random_model(self.cfg,v) for v in VARIANTS]
        self.ids = torch.randint(1,64,(2,550),generator=self.rng)
        self.ids[:,0] = self.ids[:,427] = 0
        self.logits = torch.randn(*self.ids.shape,64,generator=self.rng)

    def random_model(self,cfg,v):
        model = Branch(cfg,v)
        with torch.no_grad():
            model.token.normal_(std=3,generator=self.rng)
            model.lookup.normal_(std=1,generator=self.rng)
            model.gate.normal_(std=2,generator=self.rng)
        return model

    def test_deficits_and_clearance(self):
        ids = torch.zeros((1,4),dtype=torch.long)
        raw = torch.full((1,4,64),-32768.)
        raw[0,:,0] = 32767
        raw[0,:,1] = 32767 - torch.tensor([0,511,512,513])
        gaps = torch.tensor([0,1,256,257,512,513,1024,1025,1792,1793,2816,2817,4096,4097,65535])
        raw[0,0,:gaps.numel()] = 32767-gaps
        raw[0,0,-1] = 32767  # Peak tie.
        for model in self.models:
            index = model.indices(ids,raw/512)
            self.assertEqual(index[0,0,:gaps.numel()].tolist(),
                             [0,1,1,2,2,3,3,4,4,5,5,6,6,7,7])
            self.assertEqual(index[0,:,0].tolist(),[0,0,128,128]
                             if model.variant=="clearance" else [0]*4)
            # Each raw input is rounded before subtracting the peak.
            half = torch.zeros_like(raw)
            half[...,0] = 256.5
            half[...,1] = -.5
            self.assertEqual(int(model.indices(ids,half/512)[0,0,1]),1)

    def test_static_equivalence_and_cost(self):
        for model,(size,cycles) in zip(self.models,[(6160,21504),(6672,20864)]):
            cfg = Config(context=140,vocab=2048)
            large = Branch(cfg,model.variant)
            info = cost(cfg,model.variant)
            self.assertEqual(info['rom_bytes'],size)
            self.assertEqual(info['sram_bytes'],2048)
            self.assertEqual(info['cycles'],cycles)
            self.assertEqual(len(large.pack()),size)
            base = faststate.Branch(self.cfg,"agecopy")
            target = Branch(self.cfg,model.variant)
            self.assertFalse(target(self.ids,self.logits).any())
            base.load_state_dict({"token":model.token,"lookup":model.lookup})
            target.load_state_dict(base.state_dict(),strict=False)
            self.assertTrue(torch.equal(base(self.ids),target(self.ids,self.logits)))
            self.assertEqual(target.pack()[16:len(base.pack())],base.pack()[16:])

    def test_prefix_reset_and_readonly_inputs(self):
        before = self.logits.clone()
        for model in self.models:
            full = model(self.ids,self.logits)
            for part in [slice(5),slice(141),slice(400),slice(427,None)]:
                actual = model(self.ids[:,part],self.logits[:,part])
                self.assertTrue(torch.equal(full[:,part],actual))
            self.assertTrue(torch.equal(before,self.logits))

    def test_training(self):
        for model in self.models:
            for q in [0.,.4,1.]:
                model.zero_grad()
                model.q = q
                raw = self.logits.clone().requires_grad_()
                y = raw + model(self.ids,raw)
                loss = F.cross_entropy(y[:,:-1].flatten(0,1),self.ids[:,1:].flatten())
                loss.backward()
                for grad in [raw.grad,model.gate.grad,model.lookup.grad,*model.token.grad]:
                    self.assertTrue(torch.isfinite(grad).all())
                    self.assertGreater(float(grad.abs().sum()),0.)
                if q!=1:
                    with self.assertRaises(ValueError):
                        model.pack()

    @unittest.skipUnless(shutil.which("g++"), "g++ required for decoder parity")
    def test_cpp_parity(self):
        with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
            path = Path(tmp)
            (path/"test.cpp").write_text(r'''
#include "gate.hpp"
#include <fstream>
#include <iostream>
#include <iterator>
int main(int, char** argv) {
    std::ifstream source(argv[1],std::ios::binary);
    std::vector<uint8_t> rom(std::istreambuf_iterator<char>(source),{});
    nf::Gate model(rom);
    std::vector<int16_t> logits(model.vocab());
    int16_t id;
    while (std::cin.read(reinterpret_cast<char*>(&id),2)) {
        if (id<0) { model.reset(); continue; }
        if (!std::cin.read(reinterpret_cast<char*>(logits.data()),2*model.vocab()))
            return 2;
        model.apply(id,logits.data());
        std::cout.write(reinterpret_cast<const char*>(logits.data()),2*model.vocab());
    }
    rom.pop_back();
    try { nf::Gate broken(rom); return 1; }
    catch (const std::invalid_argument&) {}
}
''')
            exe = path/"test"
            subprocess.run(["g++","-std=c++17","-O2","-Wall","-Wextra","-Werror",
                            "-I",Path(__file__).resolve().parent,path/"test.cpp",
                            "-o",exe],check=True)
            for vocab,length in [(64,550),(2048,790)]:
                cfg = Config(vocab=vocab,context=140)
                ids = torch.randint(1,vocab,(2,length),generator=self.rng)
                ids[0,0] = ids[1,427] = 0
                raw = torch.randint(-4000,4001,(2,length,vocab),generator=self.rng)
                raw[:,::3,0] = 32767
                raw[:,::3,1] = -32768
                raw[:,1::3,0] = 5000
                raw[:,1::3,1] = 4488  # Exactly one logit of clearance.
                raw[:,2::3,:2] = 5000  # Tie.
                rows = torch.cat((ids[...,None],raw),-1).numpy().astype("<i2")
                data = rows[0].tobytes()+b"\xff\xff"+rows[1].tobytes()
                for variant in VARIANTS:
                    model = self.random_model(cfg,variant)
                    rom = path/"image"
                    rom.write_bytes(model.pack())
                    result = subprocess.check_output([exe,rom],input=data)
                    actual = np.frombuffer(result,dtype="<i2").reshape(raw.shape)
                    expected = (raw+model(ids,raw/512)*512).clamp(-32768,32767)
                    np.testing.assert_array_equal(actual,expected.numpy())


def probe(variant,task,seed=997):
    """Predict a repeat or novel symbol when only the raw-score cue varies."""
    def batch(length):
        # Each possible pairing of visible symbol and requested decision
        # occurs four times. Neither the prefix nor the candidate logits
        # contain information about the requested decision.
        combo = torch.randperm(16)%4
        seen = combo%2
        flip = combo//2
        ids = torch.full((16,length),6,dtype=torch.long)
        ids[:,0] = 0
        ids[:,2] = 2+seen
        raw = torch.full((16,length,32),-8.)
        raw[:,-1,2:4] = 0.
        if task=="margin":
            raw[:,-1,4:6] = 2*flip[:,None].float()
        else:
            raw[:,-1,4] = 3.
            raw[:,-1,5] = 2.5-1.5*flip
        return ids,raw,seen^flip

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        cfg = Config(vocab=32,context=64)
        static = variant=="agecopy"
        model = faststate.Branch(cfg,variant) if static else Branch(cfg,variant)
        opt = torch.optim.AdamW(model.parameters(),lr=.02)
        def loss(length):
            ids,raw,labels = batch(length)
            delta = model(ids) if static else model(ids,raw)
            return F.cross_entropy((raw+delta)[:,-1,2:4],labels)
        for _ in range(100):
            opt.zero_grad()
            loss(96).backward()
            opt.step()
        with torch.no_grad():
            return float(loss(256)/np.log(2))


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--probe"]:
        torch.set_num_threads(1)
        for task in VARIANTS:
            for variant in ["agecopy"]+VARIANTS:
                print(task,variant,probe(variant,task))
    else:
        unittest.main()
