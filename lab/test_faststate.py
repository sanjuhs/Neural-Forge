"""Training and integer parity checks for the compact per-symbol automata."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np
import torch

from lab.faststate import Branch, VARIANTS, cost, pack
from night_model import Config


class FastStateTests(unittest.TestCase):
    def setUp(self):
        self.cfg = Config(vocab=64,context=140)
        self.models = [Branch(self.cfg, name) for name in VARIANTS]
        rng = torch.Generator().manual_seed(103)
        self.ids = torch.randint(1,64,(2,550),generator=rng)
        self.ids[:,0] = 0
        self.ids[:,427] = 0
        for model in self.models:
            with torch.no_grad():
                model.token.normal_(generator=rng)
                model.lookup.normal_(generator=rng)

    def test_event_semantics(self):
        copy, count = self.models
        ids = torch.tensor([[0,1,2,3,4,1,2]])
        # At the final prefix, the earlier 3 has a two-token predecessor match.
        chosen = copy.events(ids)[0,-1]
        self.assertEqual(int(chosen[3]),14)
        self.assertEqual(int(chosen[4]),4)
        self.assertEqual(int(chosen[2]),5)
        self.assertEqual(int(chosen[0]),0)
        levels = count.events(ids)[0,-1]
        self.assertEqual(int(levels[1]),10)
        self.assertEqual(int(levels[3]),4)
        ids = torch.tensor([[0,2,2,2,2]])
        self.assertEqual(int(count.events(ids)[0,-1,2]),15)

    def test_boundaries(self):
        ids = torch.tensor([[0,1,2,3]+[4]*383])
        copy, count = self.models
        for model in [copy,count]:
            state = model.events(ids)[0,:,3]
            for age, level in [(1,5),(2,5),(3,4),(12,4),(13,3),(48,3),(49,2),
                               (140,2),(141,1),(382,1),(383,0)]:
                self.assertEqual(int(state[2+age]),level)
        ids = torch.tensor([[0,1,2,3]+[4]*379+[1,2]])
        self.assertEqual(int(copy.events(ids)[0,-1,3]),11)

    def test_causality_and_bos(self):
        with torch.no_grad():
            for model in self.models:
                y = model(self.ids)
                for length in [1,11,139,399]:
                    self.assertTrue(torch.equal(model(self.ids[:,:length]),y[:,:length]))
                self.assertTrue(torch.equal(model(self.ids[:,427:]),y[:,427:]))

    def test_sizing_and_training(self):
        for model in self.models:
            large = Branch(Config(context=140),model.variant)
            expected = cost(large,large.variant)
            self.assertEqual(len(large.pack()),expected["rom_bytes"])
            self.assertEqual(expected["rom_bytes"],5136)
            self.assertEqual(expected["sram_bytes"],2048)
            self.assertEqual(expected["cycles"],17920)
            self.assertEqual(large(torch.tensor([[0,1,2]])).abs().sum().item(),0.)
            for q in (0.,.4,1.):
                model.zero_grad()
                model.q = q
                y = model(self.ids)
                loss = torch.nn.functional.cross_entropy(y[:,:-1].flatten(0,1),self.ids[:,1:].flatten())
                loss.backward()
                for grad in [model.lookup.grad, *model.token.grad.unbind(0)]:
                    self.assertTrue(torch.isfinite(grad).all())
                    self.assertGreater(grad.abs().sum(),0.)
                if q!=1:
                    with self.assertRaises(ValueError):
                        pack(model)

    @unittest.skipUnless(shutil.which("g++"), "g++ required for the streaming decoder check")
    def test_integer_parity(self):
        with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
            path = Path(tmp)
            (path/"run.cpp").write_text(r'''
#include "faststate.hpp"
#include <fstream>
#include <iostream>
#include <iterator>
int main(int, char** argv) {
    std::ifstream source(argv[1],std::ios::binary);
    std::vector<uint8_t> rom(std::istreambuf_iterator<char>(source),{});
    nf::FastState model(rom);
    std::vector<int16_t> logits(model.vocab());
    int token;
    while (std::cin >> token) {
        if (token<0) { model.reset(); continue; }
        for (int i=0; i<model.vocab(); ++i)
            logits[i]=int16_t(i%3==0 ? 32766 : i%3==1 ? -32767 : 0);
        model.apply(token,logits.data());
        std::cout.write(reinterpret_cast<char*>(logits.data()),2*model.vocab());
    }
    rom.resize(20);
    try { nf::FastState broken(rom); return 1; }
    catch(const std::invalid_argument&) {}
}
''')
            exe = path/"run"
            subprocess.run(["g++","-std=c++17","-O2","-Wall","-Wextra","-Werror","-I",
                            Path(__file__).resolve().parent,path/"run.cpp","-o",exe],check=True)
            for model in self.models:
                rom = path/"image"
                rom.write_bytes(model.pack())
                ids = self.ids.clone()
                ids[1,0] = 6
                seq = " -1 ".join(" ".join(map(str,row)) for row in ids.tolist())
                raw = subprocess.check_output([exe,rom],input=seq.encode())
                result = np.frombuffer(raw,dtype="<i2").reshape(*ids.shape,model.vocab)
                base = np.array([32766,-32767,0])[np.arange(model.vocab)%3]
                expected = (model(ids)*512).numpy() + base
                np.testing.assert_array_equal(result, expected.clip(-32768,32767))


def probe(variant, task, seed):
    """Learn to choose between two symbols using one distant event."""
    def batch(length):
        ids = torch.randint(5,32,(16,length))
        ids[:,0]=0
        y = torch.randperm(16) % 2
        ids[:,2]=2+y
        ids[:,10]=3-y
        if task=="cue":
            ids[:,1]=ids[:,-1]=1
        else:
            ids[:,20]=2+y
            ids[:,-1]=4
        return ids,y

    with torch.random.fork_rng(devices=[]):
        model = Branch(Config(vocab=32,context=64),variant)
        opt = torch.optim.AdamW(model.parameters(),lr=.02)
        torch.manual_seed(seed)
        for _ in range(100):
            x,y = batch(96)
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(model(x)[:,-1,2:4],y)
            loss.backward()
            opt.step()
        with torch.no_grad():
            ids,targets = batch(256)
            return float(torch.nn.functional.cross_entropy(model(ids)[:,-1,2:4],targets)/np.log(2))


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["--probe"]:
        torch.set_num_threads(1)
        for task in ["cue","count"]:
            for name in VARIANTS:
                print(task,name,probe(name,task,409))
    else:
        unittest.main()
