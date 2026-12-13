from dataclasses import asdict
import unittest
import torch
from fixed.cost import schedule
from night_model import Config, Student
from night_reference import dense
from night_effect import paired
from night_branch import branch, shape


def record(n, c, v):
    return dict(id=n,family='mqa',relation='train',plan=dict(config=asdict(c),data_hash='identical',
                seed=47,stories=False,lr=.002,steps=10000,batch_tokens=16384),
                screen={'bpc':v},paged={'decoder_bytes':28453})


class CampaignTests(unittest.TestCase):
    def test_teacher_prefix(self):
        torch.manual_seed(14)
        cfg=Config(width=32,ff=64,depth=2,heads=2,kv_dim=8,vocab=128,context=20)
        teacher = Student(cfg).eval()
        teacher.paged=True
        teacher.q=0.
        inputs = torch.randint(cfg.vocab,(2,cfg.context))
        torch.testing.assert_close(teacher(inputs),dense(teacher,inputs),rtol=0,atol=0)

    def test_search(self):
        cfg = Config(width=192,vocab=4096,depth=6,heads=8,context=128,ff=480,bits=4)
        other = Config(width=224,vocab=4096,depth=5,heads=12,context=144,ff=384,bits=4)
        rows = [record('A40',cfg,.61),record('A41',other,.62)]
        job = branch(rows,'A4','A6')
        self.assertEqual(job['parent'],'A40')
        choices = [Config(**c) for c in job['configs'].values()]
        self.assertEqual(len(set(shape(c) for c in [cfg,other,*choices])),5)
        for c in choices:
            report = schedule(c,28453)
            self.assertTrue(report['memory_ok'])
            self.assertLessEqual(report['schedules'][-1]['scheduled_cycles'],390000)
        rows[0]['plan']['seed']+=1
        with self.assertRaises(ValueError):
            branch(rows,'A4','A6')

    def test_effect(self):
        r = dict(stories=2,chars=5,bytes=5,range_nonempty=[5,7],split='dev',fixed_sha256='example',
                 per_story=[dict(chars=3,selected_nats=6.),dict(chars=2,selected_nats=2.)])
        estimate = paired(r,r,draws=11)
        self.assertEqual(estimate['delta_ci95'],[0.,0.])
        with self.assertRaises(ValueError):
            paired(r,dict(r,per_story=r['per_story'][::-1]))
