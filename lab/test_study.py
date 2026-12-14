"""Study integrity, off-by-one checks and actual image readback."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from lab import mix
from lab.derive import derive
from lab.layout import verify
from lab.models import D82, System
from lab.replay import OLD, budget, read
from lab.study import choose, save


class TestStudy(unittest.TestCase):
    def test_select(self):
        def item(key,bpc,banks,ok=True):
            return dict(id=key,integer=dict(bpc=bpc),budget=dict(sram_banks=banks),eligible=ok)
        records = [item('A',.521,8),item('B',.521,8),item('C',.522,7),item('D',.523,6),
                   item('E',.527,5),item('too-large',.399,10,False),item('D82',.5449,8)]
        self.assertEqual(choose(list(reversed(records))),dict(control='D82',primary='A',economy='D'))
        self.assertEqual(choose(records[:2]+records[-1:]),dict(control='D82',primary='A'))

    def test_mixer_observes_only_peaks(self):
        a=np.array([[-1.,-.5],[-5.,-2.],[-2.,-2.]])
        b=np.array([[-3.,-1.],[-1.,-1.],[-1.,-1.]])
        gate=mix.fit(a,b)
        self.assertGreaterEqual(gate.min(),0)
        self.assertLessEqual(gate.max(),255)
        changed=a.copy()
        changed[:,0]-=10
        np.testing.assert_array_equal(mix.bin_id(a,b),mix.bin_id(changed,b))
        w=gate[mix.bin_id(a,b)]/255
        np.testing.assert_allclose(np.exp(mix.combine(a,b,gate)),
                                   (1-w)*np.exp(a[:,0])+w*np.exp(b[:,0]))

    def test_control_rom(self):
        src=Path('results/diversity/controls/d4')
        info=verify(src)
        self.assertEqual(info['logical_bytes'],1176409)
        self.assertEqual(info['alignment_bytes'],3)
        self.assertEqual(info['unused_rom_bytes'],3236)
        self.assertGreaterEqual(info['matrix_replay']['minimum_reissue_cycles'],10)

    def test_cache_ablation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            d=root/'archive/parent'
            save(d/'plan.json',dict(plan=dict(variant='agecopy',context=144,kv=8),
                                     config=read(OLD/'primary/plan.json')['config']))
            save(d/'complete',{})
            (d/'model.bin').write_bytes((OLD/'primary/model.bin').read_bytes())
            name=derive(root,'parent',124,6,True)
            spec=read(root/'archive'/name/'plan.json')
            self.assertEqual(spec['config']['context'],124)
            self.assertEqual(spec['plan']['variant'],'plain')
            self.assertTrue(name.startswith('parentbare'))

    def test_margin_boundary(self):
        from dataclasses import replace
        for context,valid in [(158,True),(160,False)]:
            b=budget(dict(variant='margin',kv=6),replace(D82,context=context))
            self.assertEqual(b['cycles_ok'],valid)

    def test_prefix(self):
        torch.manual_seed(193)
        for variant in ('counts','agecopy','writecount','cast','margin'):
            net=System(dict(variant=variant,context=32,kv=6,scale='rows')).eval()
            with torch.no_grad():
                for p in net.side.parameters():
                    p.add_(torch.randn_like(p)*.2)
                ids=torch.randint(1,2048,(2,48))
                ids[:,0]=0
                ids[1,:41]=ids[0,:41]
                logits=net(ids)
                torch.testing.assert_close(logits[0,:41],logits[1,:41])


if __name__=='__main__':
    unittest.main()
