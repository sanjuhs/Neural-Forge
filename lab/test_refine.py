"""Verify symbol budgets, checkpoint transfer and original decoder compatibility."""
from pathlib import Path
import unittest

import torch
from torch import nn
import torch.nn.functional as F

from night_model import Config, Student, unpack
from lab import refine, scale
from lab.models import D82


class RefineTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(902)
        self.cfg = Config(width=32, depth=2, vocab=128, context=16, heads=2,
                          kv_dim=8, ff=64, bits=2, attention_bits=4, down_bits=2)
        self.source = Student(self.cfg).state_dict()

    @torch.no_grad()
    def test_d82(self):
        base = Path(__file__).resolve().parents[1] / "results/overnight/primary"
        state = torch.load(base / "weights.pt", map_location="cpu", weights_only=True)
        expected = (base / "model.bin").read_bytes()
        for variant in refine.VARIANTS:
            net = refine.Branch(D82, 8, variant)
            net.init_d82(state)
            self.assertEqual(refine.pack(net), expected)
            self.assertEqual(refine.edits(net), {2:0, 4:0})

    @torch.no_grad()
    def test_strict_transfer_with_nesting(self):
        src = nn.Module()
        src.net = scale.Branch(self.cfg, 6, "rows")
        src.net.init_d82(self.source)
        src.side = nn.Linear(8, 4)
        src.net.table.gain.normal_(0., .02)
        src.net.blocks[1].post.weight.mul_(.87)
        src.net.blocks[0].down.gain.normal_(0., .01)
        state = src.state_dict()
        expected = scale.pack(src.net)
        ids = torch.randint(0, 128, (2, 51))
        for variant in refine.VARIANTS:
            dst = nn.Module()
            dst.net = refine.Branch(self.cfg, 6, variant)
            dst.side = nn.Linear(8, 4)
            dst.load_state_dict(state)
            self.assertEqual(refine.pack(dst.net), expected)
            torch.testing.assert_close(src.net(ids), dst.net(ids), atol=0, rtol=0)
            torch.testing.assert_close(src.side.weight, dst.side.weight, atol=0, rtol=0)
            self.assertEqual(refine.edits(dst.net), {2:0, 4:0})
            self.assertNotIn('net.table.delta', state)
            incomplete = dst.state_dict()
            del incomplete["net.table.delta"]
            with self.assertRaises(RuntimeError):
                dst.load_state_dict(incomplete)
            fractional = dict(state)
            fractional["net.table.origin"] = fractional["net.table.origin"] + .03
            with self.assertRaises(ValueError):
                dst.load_state_dict(fractional)

    def test_admissibility(self):
        for bits, limit in [(2,1.5), (4,7.)]:
            symbols = torch.full((3, 64), .5 if bits==2 else 0.)
            symbols[0, 0] = limit
            symbols[0, 1] = -limit
            proposal = torch.zeros_like(symbols)
            proposal[0,:4] = torch.tensor([1., -1., .92, -.8])
            proposal[1,0] = 1.
            # Capped coordinates are inadmissible even if their score is higher.
            only = refine._edit(symbols, proposal, bits, False) - symbols
            pair = refine._edit(symbols, proposal, bits, True) - symbols
            self.assertEqual(only[0, 2], 1.)
            self.assertEqual(only[1, 0], 1.)
            self.assertEqual(torch.count_nonzero(only), 2)
            self.assertEqual(pair[0, 2], 1.)
            self.assertEqual(pair[0, 3], -1.)
            self.assertEqual(torch.count_nonzero(pair), 2)

    @torch.no_grad()
    def test_edits_and_decode(self):
        ids = torch.randint(0, 128, (2, 39))
        changed = ids.clone()
        changed[:, 20:] = 0
        for variant in refine.VARIANTS:
            net = refine.Branch(self.cfg, 8, variant)
            net.init_d82(self.source)
            counts = {2:0, 4:0}
            for key, _, _, bits in self.cfg.matrices():
                m = net.get_submodule(key)
                m.delta.normal_(0., .025)
                m.gain.normal_(0., .005)
                codes, _ = m.values(1.)
                move = codes - m.origin
                budget = 2 if variant == 'swap' else 1
                self.assertLessEqual(float(move.abs().max()), 1.)
                self.assertLessEqual(int(move.abs().sum(1).max()), budget)
                counts[bits] += int(torch.count_nonzero(move))
                if variant == "swap":
                    self.assertEqual(torch.count_nonzero(move.sum(1)), 0)
            self.assertEqual(counts, refine.edits(net))
            self.assertGreater(sum(counts.values()), 0)
            image = refine.pack(net)
            clone = refine.Branch(self.cfg, 8, variant)
            clone.load_state_dict(net.state_dict())
            self.assertEqual(refine.pack(clone), image)
            decoded = unpack(self.cfg, image)
            for key, _, _, _ in self.cfg.matrices():
                torch.testing.assert_close(net.get_submodule(key)(1.), decoded.get_parameter(key),
                                           atol=0, rtol=0)
            torch.testing.assert_close(net(ids[:, :13]), decoded(ids[:, :13]), atol=0, rtol=0)
            torch.testing.assert_close(net(ids)[:, :20], net(changed)[:, :20], atol=0, rtol=0)

    def test_backward(self):
        ids = torch.randint(0, 128, (2, 22))
        for variant in refine.VARIANTS:
            net = refine.Branch(self.cfg, 4, variant)
            net.init_d82(self.source)
            logits = net(ids[:, :-1])
            loss = F.cross_entropy(logits.flatten(0,1), ids[:, 1:].flatten())
            loss.backward()
            for name, p in net.named_parameters():
                self.assertTrue(p.grad.isfinite().all(), name)
                self.assertGreater(float(p.grad.norm()), 0., name)
            for key, _, _, _ in net.cfg.matrices():
                m = net.get_submodule(key)
                g = m.delta.grad
                self.assertLess(float((m.origin*g).sum(1).abs().max()), 1e-5)
                if variant == "swap":
                    self.assertLess(float(g.sum(1).abs().max()), 1e-5)
