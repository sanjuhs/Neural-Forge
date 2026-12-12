"""Regression checks for projected and legacy CPU pilot paths."""
from dataclasses import replace
import json
from pathlib import Path
import random
import unittest

import torch

from forge import BOS, PAD, feasible, frontier, learning_rate, minibatch, proposals
from model import DelayNet, Design, quantize
from replay import pack, verify


class DelayTests(unittest.TestCase):
    def test_weight_gradients_and_clipping(self):
        x = torch.tensor([-2., 0.6, 2.], requires_grad=True)
        q = quantize(x, 1, 1, weight=True)
        self.assertEqual(q.tolist(), [-1., 1., 1.])
        q.sum().backward()
        self.assertEqual(x.grad.tolist(), [1., 1., 1.])
        x.grad = None
        quantize(x, 1, 1).sum().backward()
        self.assertEqual(x.grad.tolist(), [0., 1., 0.])

    def test_learning_rate(self):
        rates = [learning_rate(step, 100, 0.01) for step in range(100)]
        self.assertLess(rates[0], rates[9])
        self.assertAlmostEqual(max(rates), 0.01)
        self.assertAlmostEqual(rates[-1], 0.001)
        self.assertEqual(rates[9:], sorted(rates[9:], reverse=True))
        self.assertEqual(learning_rate(0, 1, 0.01), 0.01)

    def test_burn_in_matches_full_history(self):
        torch.manual_seed(5)
        net = DelayNet(Design(32, 4, 4, True))
        row = torch.tensor([BOS, *range(100)])
        history = sum(net.design.delays)
        x, y = minibatch([row], random.Random(5), 32, 7, history)
        self.assertTrue((x[:, 0] == BOS).any())
        self.assertTrue((x[:, 0] != BOS).any())
        self.assertTrue(((y != PAD).sum(dim=1) == 7).all())
        with torch.no_grad():
            full = net(row[:-1].unsqueeze(0))[0]
            # Bytes 0...99 are their own target positions in this story.
            torch.testing.assert_close(net(x)[y != PAD], full[y[y != PAD]], atol=0, rtol=0)
        x, y = minibatch([row[:3]], random.Random(1), 1, 7, history)
        self.assertEqual(x.tolist(), [[BOS, 0]])
        self.assertEqual(y.tolist(), [[0, 1]])

    def test_bias_tying_shifts_and_replay(self):
        torch.manual_seed(12)
        for bits in (2, 4):
            for tied in (False, True):
                d = Design(64, 4, bits, True, tied=tied, layer_shifts=(0, -2, 1, 2))
                self.assertEqual(d, Design.from_record(json.loads(json.dumps(d.record()))))
                self.assertEqual(d.layer_scales[3][1], 4*d.layer_scales[0][1])
                model = DelayNet(d)
                with torch.no_grad():
                    model.bias.copy_(torch.linspace(-5., 5., 256))
                packed = pack(model)
                self.assertEqual(len(packed), d.estimate()["rom_bytes"])
                self.assertEqual(verify(model, packed, "A real café with delays."), 25 * 256)
            self.assertEqual(replace(d, tied=False).estimate()["rom_bytes"] - len(packed), 256*d.width)
        with self.assertRaises(ValueError):
            Design(32, 2, 2, True, layer_shifts=(0,))

    def test_bank_frontier_and_cycle_cutoff(self):
        small = Design(64, 4, 2, False)
        larger = replace(small, dilated=True)
        rows = [dict(small.estimate(), bpc=2.1), dict(larger.estimate(), bpc=2.)]
        self.assertEqual(frontier(rows), rows[1:])
        self.assertEqual(frontier(rows, legacy=True), rows)
        self.assertEqual(sum(rows[0]["cycle_parts"].values()), rows[0]["cycles"])
        expensive = Design(512, 4, 2, True)
        self.assertTrue(expensive.estimate()["memory_ok"])
        self.assertFalse(feasible(expensive))

    def test_pilot_metadata_lineage_and_rom(self):
        rng = random.Random(17)
        path = Path(__file__).with_name("results") / "cpu-pilot" / "trials.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        seen = set()
        for i, row in enumerate(rows):
            d = Design.from_record(row["design"])
            self.assertTrue(d.legacy)
            self.assertEqual(d.record(), row["design"])
            self.assertEqual(d.estimate(), {k: row[k] for k in d.estimate()})
            net = DelayNet(d)
            image = pack(net)
            self.assertEqual(verify(net, image, "legacy"), 6*256)
            seen.add(d)
            if i in (1, 3):
                children = proposals(rows[:i+1], seen, 2, rng, legacy=True)
                expected = [(r["parent"], r["design"]) for r in rows[i+1:i+3]]
                self.assertEqual([(pid, d.record()) for pid, d in children], expected)
