import unittest
from dataclasses import replace

import torch

from budget import screen
from night_model import Config, Student, pack, unpack


class StudentTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)
        self.cfg = Config(vocab=48, width=32, depth=2, heads=2, kv_dim=8, ff=64, context=10)
        self.x = torch.randint(0, self.cfg.vocab, (2, 10))

    def test_quantized_gradient(self):
        net = Student(self.cfg)
        for q in (0., .4, 1.):
            net.q = q
            net.zero_grad()
            net(self.x).square().mean().backward()
            for p in net.parameters():
                self.assertTrue(torch.isfinite(p.grad).all())
                self.assertGreater(float(p.grad.abs().sum()), 0.)

    def test_causal(self):
        model = Student(self.cfg)
        changed = self.x.clone()
        changed[:, 6:] = 0
        torch.testing.assert_close(model(changed)[:, :6], model(self.x)[:, :6])
        with self.assertRaises(ValueError):
            model(torch.cat((self.x, self.x), dim=1))

    def test_storage_roundtrip(self):
        for bits, embed in [(2, 4), (4, 8), (2, 2)]:
            cfg = replace(self.cfg, bits=bits, embed_bits=embed)
            net = Student(cfg)
            with torch.no_grad():
                net.norm.weight.uniform_(.5, 1.5)
            image = pack(net)
            self.assertEqual(len(image), cfg.budget(2934)["rom_bytes"] - 2934)
            other = unpack(cfg, image)
            torch.testing.assert_close(net(self.x), other(self.x), atol=0., rtol=0.)
            with self.assertRaises(ValueError):
                unpack(cfg, image[:-1])

    def test_budget(self):
        for cfg in [Config(), Config(depth=4, ff=640, bits=4), Config(depth=6, ff=768, context=112)]:
            b = cfg.budget(32768)
            self.assertTrue(screen(b['rom_bytes'], b['sram_bytes'])['memory_ok'])
            self.assertEqual(b['cache_bytes'], (2*cfg.kv_dim+4)*cfg.depth*cfg.context)
        with self.assertRaises(ValueError):
            Config().budget(-1)


if __name__ == '__main__':
    unittest.main()
