"""Synthetic relationship probes, prefix causality and byte-level decoder checks."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np
import torch
import torch.nn.functional as F

from night_model import Config
from lab.role_net import Branch, VARIANTS, cost, pack

# D82 token IDs, each with its leading space except punctuation.
LILY,TOM,SUE,MIA,BEN = 402,413,501,634,545
AND,SAID,OPEN,CLOSE,HAD,A,RED,BALL,KEY,STOP = 267,327,317,394,366,259,684,472,1609,14


class RoleTests(unittest.TestCase):
    def setUp(self):
        self.cfg=Config(context=136)
        self.models=[Branch(self.cfg,v) for v in VARIANTS]

    def test_actor_and_role(self):
        cast,dialog=self.models
        ids=torch.tensor([[0,LILY,HAD,A,RED,BALL,STOP,TOM,HAD,A,KEY,STOP,LILY,HAD,A]])
        at_end=cast.events(ids)[0,-1] % 8
        self.assertEqual(int(at_end[BALL]),6)
        self.assertEqual(int(at_end[LILY]),5)
        self.assertEqual(int(at_end[KEY]),3)
        self.assertEqual(int(at_end[MIA]),0)
        partner=torch.tensor([[0,LILY,AND,TOM,STOP,MIA,STOP,LILY,AND]])
        self.assertEqual(int(cast.events(partner)[0,-1,TOM])%8,7)
        spoken=torch.tensor([[0,LILY,SAID,OPEN,TOM,BALL,CLOSE,MIA,SAID,OPEN,KEY,CLOSE,LILY,SAID,OPEN]])
        seen=dialog.events(spoken)[0,-1]
        self.assertEqual(int(seen[0])//8,15)
        self.assertEqual(int(seen[LILY])%8,6)
        self.assertEqual(int(seen[TOM])%8,7)
        self.assertEqual(int(seen[BALL])%8,5)
        self.assertEqual(int(seen[KEY])%8,4)

    def test_recall_boundary(self):
        ids=torch.tensor([[0,BALL]+[STOP]*322])
        for model in self.models:
            codes=model.events(ids)[0,:,BALL] % 8
            for age,k in [(1,3),(24,3),(25,2),(136,2),(137,1),(320,1),(321,0)]:
                self.assertEqual(int(codes[age]),k)

    def test_causal_and_bos(self):
        ids=torch.tensor([[0,LILY,HAD,A,BALL,OPEN,0,TOM,SAID,OPEN,SUE,KEY,CLOSE]])
        with torch.no_grad():
            for model in self.models:
                model.lookup.normal_()
                model.bias.normal_()
                y=model(ids)
                for k in [1,2,4,6,10]:
                    self.assertTrue(torch.equal(model(ids[:,:k]),y[:,:k]))
                self.assertTrue(torch.equal(model(ids[:,6:]),y[:,6:]))

    def test_sizes_gradients(self):
        ids=torch.tensor([[0,LILY,HAD,A,BALL,STOP,LILY,SAID,OPEN,TOM,CLOSE]])
        for model in self.models:
            hw=cost(self.cfg,model.variant)
            self.assertEqual((hw["rom_bytes"],hw["sram_bytes"],hw["cycles"]),(6160,2688,25664))
            self.assertEqual(len(pack(model)),hw["rom_bytes"])
            self.assertEqual(float(model(ids).detach().abs().sum()),0.)
            for q in [0.,.4,1.]:
                model.q=q
                model.zero_grad()
                y=model(ids)
                F.cross_entropy(y[:,:-1].flatten(0,1),ids[:,1:].flatten()).backward()
                for param in model.parameters():
                    self.assertTrue(torch.isfinite(param.grad).all())
                    self.assertGreater(float(param.grad.abs().sum()),0.)
                if q!=1:
                    with self.assertRaises(ValueError):
                        pack(model)

    @unittest.skipUnless(shutil.which("g++"),"streaming check needs g++")
    def test_q9_parity(self):
        with tempfile.TemporaryDirectory() as folder, torch.no_grad():
            path=Path(folder)
            (path/"check.cpp").write_text(r"""
#include "role_net.hpp"
#include <fstream>
#include <iostream>
#include <iterator>
int main(int, char **argv) {
    std::ifstream f(argv[1],std::ios::binary);
    std::vector<uint8_t> rom(std::istreambuf_iterator<char>(f),{});
    nf::RoleNet model(rom);
    std::vector<int16_t> logits(model.vocab());
    int token;
    while (std::cin >> token) {
        if (token<0) { model.reset(); continue; }
        for (int i=0; i<model.vocab(); ++i)
            logits[i]=int16_t(i%3==0 ? 32764 : i%3==1 ? -32760 : 0);
        model.apply(token,logits.data());
        std::cout.write(reinterpret_cast<char*>(logits.data()),2*model.vocab());
    }
    rom[16]=128;
    try { nf::RoleNet corrupt(rom); return 1; }
    catch (const std::invalid_argument&) {}
    rom.resize(16);
    try { nf::RoleNet corrupt(rom); return 2; }
    catch (const std::invalid_argument&) {}
}
""")
            exe=path/"check"
            subprocess.run(["g++","-std=c++17","-O2","-Wall","-Wextra","-Werror","-I",
                            Path(__file__).resolve().parent,path/"check.cpp","-o",exe],check=True)
            rng=torch.Generator().manual_seed(991)
            ids=torch.randint(1,2048,(2,815),generator=rng)
            ids[0,0]=0
            ids[:,698]=0
            ids[:,::31]=OPEN
            ids[0,0]=0
            ids[:,12:22]=torch.tensor([LILY,HAD,A,BALL,STOP,TOM,SAID,OPEN,SUE,CLOSE])
            for m in self.models:
                m.bias.normal_(std=2,generator=rng)
                m.lookup.normal_(std=3,generator=rng)
                (path/"side.bin").write_bytes(m.pack())
                seq=" -1 ".join(" ".join(map(str,row)) for row in ids.tolist())
                raw=subprocess.check_output([exe,path/"side.bin"],input=seq.encode())
                got=np.frombuffer(raw,dtype="<i2").reshape(*ids.shape,2048)
                base=np.array([32764,-32760,0])[np.arange(2048)%3]
                expected=(m(ids)*512).numpy()+base
                np.testing.assert_array_equal(got,expected.clip(-32768,32767))


def probe(variant,task):
    """Can a learned role response recover a distant actor's object or addressee?"""
    def batch(pad):
        rows=[]
        targets=[]
        for flip in (False,True):
            for who in (0,1):
                names=(LILY,TOM)
                values=(SUE,MIA) if task=="speaker" else (BALL,KEY)
                first,second=values[flip],values[1-flip]
                if task=="speaker":
                    prefix=[LILY,SAID,OPEN,BEN,AND,first,CLOSE,TOM,SAID,OPEN,BEN,AND,second,CLOSE]
                    query=[names[who],SAID,OPEN,BEN,AND]
                else:
                    prefix=[LILY,HAD,A,first,STOP,TOM,HAD,A,second,STOP]
                    query=[names[who],HAD,A]
                rows.append([0]+prefix+[STOP]*pad+query)
                targets.append(int(flip)^who)
        return torch.tensor(rows),torch.tensor(targets),list(values)
    model=Branch(Config(context=136),variant)
    opt=torch.optim.AdamW(model.parameters(),lr=.04)
    x,y,v=batch(144)
    for i in range(80):
        opt.zero_grad()
        F.cross_entropy(model(x)[:,-1,v],y).backward()
        opt.step()
    with torch.no_grad():
        x,y,v=batch(220)
        return float(F.cross_entropy(model(x)[:,-1,v],y)/np.log(2))


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--probe"]:
        torch.set_num_threads(1)
        for task in ("ownership","speaker"):
            for variant in VARIANTS:
                print(task,variant,probe(variant,task))
    else:
        unittest.main()
