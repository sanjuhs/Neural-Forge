import unittest
import torch
from night_train import sample_stories


class CropTest(unittest.TestCase):
    def test_mask_missing_history_and_ends(self):
        tokens = torch.tensor([0,1,2,3,0,*range(4,44)])
        starts = torch.tensor([0,4,len(tokens)])
        x, y = sample_stories(tokens, starts, 64, torch.arange(9),
                              torch.Generator().manual_seed(11), 2)
        self.assertTrue((x[:21,0] == 0).all())
        self.assertTrue((x[:,0] > 0).any())
        self.assertFalse((y == 0).any())
        self.assertTrue((y[x[:,0] > 0,:2] == -100).all())
        self.assertTrue((y[x[:,1] == 1,3:] == -100).all())
        self.assertTrue((y[x[:,0] == 0,0] > 0).all())
        keep = (x > 0) & (y > 0)
        self.assertTrue((x[keep]+1 == y[keep]).all())


class MixedPrecisionTest(unittest.TestCase):
    def test_mixed_replay(self):
        from night_model import Config, Student, pack, unpack
        cfg = Config(width=32, ff=48, depth=2, context=16, heads=2, bits=2, attention_bits=4, down_bits=4)
        self.assertEqual([b for _,_,_,b in cfg.matrices()], [4,4,4,2,4,4,4,2,4])
        model = Student(cfg)
        image = pack(model)
        self.assertEqual(len(image), cfg.budget(0)['rom_bytes'])
        x = torch.randint(2048,(2,16))
        torch.testing.assert_close(model(x),unpack(cfg,image)(x),atol=0,rtol=0)
