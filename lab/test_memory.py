"""Tests for causal hard transitions and exact signed-Q9 streaming parity."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from lab.memory import Branch, RING, VARIANTS, cost, pack
from night_model import Config


def probe(variant, conditional, learn, seed=811, steps=160):
    """Choose between two distant tokens with identical age and suffix codes."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = Branch(Config(vocab=32,context=48),variant)
        model.action.requires_grad_(learn)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.02)
        initial_actions = model.actions().detach().clone()

        def trial(length):
            ids = torch.randint(8,32,(16,length))
            # Cross both candidate assignments with both queries every batch.
            seq = torch.randperm(16)
            which = seq % 2
            query = (seq//2) % 2 if conditional else torch.zeros_like(seq)
            ids[:,0] = 0
            ids[:,1], ids[:,9] = 4, 5
            ids[:,2], ids[:,10] = 2+which, 3-which
            ids[:,-1] = 6+query
            pred = model(ids)[:,-1,2:4]
            return F.cross_entropy(pred, which ^ query)

        for _ in range(steps):
            opt.zero_grad()
            loss = trial(80)
            loss.backward()
            opt.step()
        with torch.no_grad():
            result = float(trial(256)/np.log(2))
            changes = int((model.actions()!=initial_actions).sum())
        return result, changes


class MemoryTests(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(811)
        self.models = [Branch(Config(vocab=64,context=140),name) for name in VARIANTS]
        self.ids = torch.randint(1,64,(2,460),generator=rng)
        self.ids[:,0] = 0
        self.ids[:,397] = 0
        with torch.no_grad():
            for model in self.models:
                for param in model.parameters():
                    param.normal_(generator=rng)

    @torch.no_grad()
    def test_transition(self):
        write, key = self.models
        write.action.fill_(-2.)
        write.action[4,0] = 0.  # Group 0 gets one, group 1 gets three.
        write.action[4,1] = 2.
        key.action.fill_(-2.)
        key.action[4,:3] = 2.
        key.action[6,4:6] = 2.  # Overlap is two.
        key.action[7,7] = 2.    # No overlap.
        ids = torch.tensor([[0,4,3,4,17,4,3,6,7,4,3,4,3,6]])
        base, written = write.events(ids)
        _, queried = key.events(ids)
        self.assertEqual(int(written[0,7,3]),2)
        self.assertEqual(int(written[0,7,17]),3)
        self.assertEqual(int(written[0,8,17]),3)
        self.assertEqual(int(queried[0,7,3]),3)
        self.assertEqual(int(queried[0,7,17]),2)
        self.assertEqual(int(queried[0,8,17]),0)
        self.assertEqual(int(written[0,-1,3]),3)
        self.assertTrue((base[...,0]==0).all())
        self.assertTrue((written[...,0]==0).all())

    @torch.no_grad()
    def test_ages_and_suffix(self):
        model = Branch(Config(vocab=32,context=140),"writecount")
        ids = torch.tensor([[0,1,2,3]+[4]*(RING-1)])
        evidence, count = model.events(ids)
        for age, level in [(1,5),(2,5),(3,4),(12,4),(13,3),(48,3),(49,2),
                           (140,2),(141,1),(350,1),(351,0)]:
            self.assertEqual(int(evidence[0,2+age,3]),level)
            self.assertEqual(int(count[0,2+age,3]),int(level>0))
        # Oldest retained event still has its two predecessors.
        ids = torch.tensor([[0,1,2,3]+[4]*347+[1,2]])
        self.assertEqual(int(model.events(ids)[0][0,-1,3]),11)

    @torch.no_grad()
    def test_prefix_and_cold_start(self):
        for model in self.models:
            y = model(self.ids)
            for n in [1,2,6,140,351,395,398]:
                self.assertTrue(torch.equal(model(self.ids[:,:n]),y[:,:n]))
            self.assertTrue(torch.equal(model(self.ids[:,397:]),y[:,397:]))

    def test_cost_and_train(self):
        ids = self.ids[:,:48]
        for variant in VARIANTS:
            full = Branch(Config(context=140),variant)
            c = cost(full,variant)
            self.assertEqual((len(full.pack()),c['rom_bytes'],c['sram_bytes'],c['cycles']),
                             (7184,7184,2496,18954))
            model = Branch(Config(vocab=64,context=140),variant)
            for q in (0.,.6,1.):
                model.zero_grad()
                model.q=q
                with torch.autocast('cpu',dtype=torch.bfloat16):
                    y = model(ids)
                    loss = F.cross_entropy(y[:,:-1].reshape(-1,64),ids[:,1:].reshape(-1))
                loss.backward()
                for param in model.parameters():
                    self.assertTrue(torch.isfinite(param.grad).all())
                    self.assertGreater(float(param.grad.abs().sum()),0.)
                if q != 1.:
                    with self.assertRaises(ValueError):
                        pack(model)

    @unittest.skipUnless(shutil.which("g++"), "g++ required")
    @torch.no_grad()
    def test_integer_parity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"run.cpp").write_text(r'''
#include "memory.hpp"
#include <fstream>
#include <iostream>
#include <iterator>
int main(int, char **argv) {
    std::ifstream stream(argv[1],std::ios::binary);
    std::vector<uint8_t> image(std::istreambuf_iterator<char>(stream),{});
    nf::Memory model(image);
    std::vector<int16_t> scores(model.vocab());
    int token;
    while (std::cin >> token) {
        if (token < 0) {model.reset(); continue;}
        for (int i=0; i<model.vocab(); ++i)
            scores[i] = int16_t(i%3==0 ? 32760 : i%3==1 ? -32760 : 0);
        model.apply(token,scores.data());
        std::cout.write(reinterpret_cast<const char*>(scores.data()),2*model.vocab());
    }
    image[4]=5;
    try { nf::Memory bad(image); return 1; }
    catch(const std::invalid_argument&) {}
    image.resize(2);
    try { nf::Memory bad(image); return 2; }
    catch(const std::invalid_argument&) {}
}
''')
            exe = root/"run"
            subprocess.run(["g++","-std=c++17","-Wall","-Wextra","-Werror","-O2","-I",
                            Path(__file__).resolve().parent,root/"run.cpp","-o",exe],check=True)
            rng = torch.Generator().manual_seed(302)
            full = [Branch(Config(context=160),v) for v in VARIANTS]
            for model in full:
                for p in model.parameters():
                    p.normal_(generator=rng)
            for model in self.models+full:
                rom = root/"memory.bin"
                rom.write_bytes(pack(model))
                ids = self.ids.clone()
                if model.vocab==2048:
                    ids = torch.randint(1,2048,(2,735),generator=rng)
                    ids[:,0] = 0
                    ids[:,7::17] = 2047
                    ids[:,8::17] = 1535
                    ids[:,9::17] = 1024
                ids[1,0] = 13
                inputs = " -1 ".join(" ".join(map(str,row)) for row in ids.tolist())
                raw = subprocess.check_output([exe,rom],input=inputs.encode())
                actual = np.frombuffer(raw,"<i2").reshape(*ids.shape,model.vocab)
                initial = np.array([32760,-32760,0])[np.arange(model.vocab)%3]
                expected = (model(ids)*512).numpy()+initial
                np.testing.assert_array_equal(expected.clip(-32768,32767),actual)


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["--probe"]:
        torch.set_num_threads(1)
        for variant in VARIANTS:
            for conditional in (False, True):
                for train in (False, True):
                    print(variant,conditional,train,probe(variant,conditional,train),flush=True)
    else:
        unittest.main()
