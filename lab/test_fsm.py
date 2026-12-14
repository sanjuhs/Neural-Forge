"""Causality, training, cost and C++ stream checks for the P5 automata."""
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from lab.fsm import VARIANTS, Branch, cost, pack
from night_model import Config


class FsmTests(unittest.TestCase):
    def setUp(self):
        self.cfg = Config(vocab=64)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(821)
            self.models = [Branch(self.cfg, variant) for variant in VARIANTS]
            self.ids = torch.randint(1, self.cfg.vocab, (2, 137))
            self.ids[:, 0] = 0

    def test_prefix_and_reset(self):
        with torch.no_grad():
            for model in self.models:
                model.eval()
                for q in (0., .41, 1.):
                    model.q = q
                    out = model(self.ids)
                    for length in (1, 39, 127):
                        torch.testing.assert_close(model(self.ids[:, :length]), out[:, :length],
                                                   atol=0. if q==1 else 1e-5, rtol=0.)
                    joined = torch.cat([self.ids, self.ids.flip(0)], dim=1)
                    torch.testing.assert_close(model(joined)[:, self.ids.shape[1]:], out.flip(0),
                                               atol=0. if q==1 else 1e-5, rtol=0.)

    def test_scan_matches_serial(self):
        with torch.no_grad():
            for model in self.models:
                ids = self.ids[0].repeat(15)[:2000]
                state = torch.zeros(model.lanes)
                result = []
                for token in ids:
                    if token == 0:
                        state = torch.zeros_like(state)
                    a, b = model.command[token].unbind(-1)
                    sign = (b >= 0).float()*2-1
                    product = state*sign
                    state = torch.where(a >= 0, sign, state)
                    values = dict(latch8=state, pair8=product, bank128=torch.cat((state,sign,product)))
                    result.append(values[model.variant])
                actual = model.features(ids.unsqueeze(0))[0]
                self.assertTrue(torch.equal(torch.stack(result), actual))

    def test_training(self):
        for model in self.models:
            for q in (0., .33, 1.):
                model.q = q
                model.zero_grad()
                logits = model(self.ids)
                loss = torch.nn.functional.cross_entropy(logits[:, :-1].flatten(0,1),
                                                         self.ids[:, 1:].flatten())
                loss.backward()
                for p in model.parameters():
                    self.assertTrue(torch.isfinite(p.grad).all())
                    self.assertGreater(p.grad.abs().sum(), 0.)
                for grad in model.command.grad.unbind(-1):
                    self.assertGreater(grad.abs().sum(), 0.)

    def test_image(self):
        for name in VARIANTS:
            model = Branch(Config(), name)
            size = cost(Config(), name)
            self.assertEqual(len(pack(model)), size["rom_bytes"])
            if name != "bank128":
                self.assertLessEqual(size["rom_bytes"], 9399)
                self.assertLessEqual(size["sram_bytes"], 8272)
                self.assertLessEqual(size["cycles"], 42702)
            model.q = .7
            with self.assertRaises(ValueError):
                pack(model)
        with self.assertRaises(ValueError):
            Branch(self.cfg, "typo")

    @unittest.skipUnless(shutil.which("g++"), "g++ is required for the packed decoder check")
    def test_integer_decoder(self):
        with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
            path = Path(tmp)
            (path/"check.cpp").write_text(r'''
#include "fsm.hpp"
#include <fstream>
#include <iterator>
#include <iostream>
int main(int, char** argv) {
    std::ifstream source(argv[1],std::ios::binary);
    std::vector<uint8_t> data(std::istreambuf_iterator<char>(source),{});
    nf::Fsm f(data);
    std::vector<int16_t> logits(f.vocab());
    int token;
    while (std::cin >> token) {
        if (token<0) { f.reset(); continue; }
        for(int i=0;i<f.vocab();++i)
            logits[i]=int16_t(i%3==0 ? -32767 : i%3==1 ? 32766 : 0);
        f.apply(token,logits.data());
        std::cout.write(reinterpret_cast<char*>(logits.data()),2*f.vocab());
    }
    data.resize(24);
    try { nf::Fsm truncated(data); return 1; }
    catch(const std::invalid_argument&) {}
}
''')
            exe = path/"check"
            subprocess.run(["g++","-std=c++17","-O2","-Wall","-Wextra","-Werror","-I",
                            Path(__file__).resolve().parent,path/"check.cpp","-o",exe],check=True)
            for model in self.models:
                model.eval()
                rom = path/"table"
                rom.write_bytes(pack(model))
                ids = self.ids.clone()
                ids[:, 78] = 0
                ids[1, 0] = 4
                seqs = [" ".join(map(str,s)) for s in ids.tolist()]
                raw = subprocess.check_output([exe,rom],input=" -1 ".join(seqs).encode())
                actual = np.frombuffer(raw, dtype="<i2").reshape(*ids.shape,self.cfg.vocab)
                base = np.array([-32767,32766,0])[np.arange(self.cfg.vocab)%3]
                predicted = (model(ids)*512).numpy()
                expected = (predicted + base).clip(-32768,32767)
                np.testing.assert_array_equal(actual, expected)


def delayed_probe(name, seed, xor):
    """Optional controlled memory experiment with no language data."""
    def examples(batch, length):
        inputs = torch.randint(5 if xor else 3, 16, (batch,length))
        inputs[:,0] = 0
        inputs[:,1] = torch.randint(1,3,(batch,))
        targets = inputs[:,1]-1
        if xor:
            inputs[:,-1] = torch.randint(3,5,(batch,))
            targets = targets ^ (inputs[:,-1]-3)
        return inputs, targets

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = Branch(Config(vocab=16),name)
        optimizer = torch.optim.AdamW(model.parameters(),lr=.005)
        torch.manual_seed(seed+1000)  # Matched task draws across models.
        for step in range(180):
            ids, targets = examples(16,32)
            model.q = max(0,min(1,(step-40)/70))
            logits = model(ids)[:,-1,:2]
            loss = torch.nn.functional.cross_entropy(logits,targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            torch.manual_seed(seed+2000)
            ids, targets = examples(128,128)
            prediction = model(ids)[:,-1,:2].argmax(-1)
            return int((prediction==targets).sum())


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["--probe"]:
        torch.set_num_threads(1)
        seeds = [23,47,76,91,123]
        for xor in [False,True]:
            for name in VARIANTS:
                correct = [delayed_probe(name,seed,xor) for seed in seeds]
                print("XOR" if xor else "recall",name,correct,sum(correct)/640,flush=True)
    else:
        unittest.main()
