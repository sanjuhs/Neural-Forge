import math
import random
import unittest

import torch

from forge import evaluate, frontier, proposals, scores
from model import DelayNet, Design
from replay import pack, verify, rounded_div, unpack


class ForgeTests(unittest.TestCase):
    def test_unicode(self):
        result = scores(10 * math.log(2), ["a", "é"])
        self.assertAlmostEqual(result["bpc"], 5.)
        self.assertAlmostEqual(result["bpb"], 10/3)

    def test_padding_reset_and_first_byte(self):
        net = DelayNet(Design(32, 2, 2, True))
        with torch.no_grad():
            net.head.zero_()
        result = evaluate(net, ["A", "éab"], "cpu")
        self.assertAlmostEqual(result["bpb"], 8., places=5)
        self.assertAlmostEqual(result["bpc"], 10., places=5)

    def test_packing_and_causality(self):
        torch.manual_seed(17)
        for width, bits, dilated in [(32, 2, False), (64, 4, True), (128, 2, True)]:
            net = DelayNet(Design(width, 4, bits, dilated))
            packed = pack(net)
            self.assertEqual(len(packed), net.design.estimate()["rom_bytes"])
            self.assertEqual(verify(net, packed, "é with some extra lag"), 22*256)
            with self.assertRaises(ValueError):
                unpack(packed[:-1], net.design)

    def test_half_ties(self):
        a = torch.arange(-64, 65)
        self.assertTrue(torch.equal(rounded_div(a, 4), (a / 4).round().long()))

    def test_mutation_and_pruning(self):
        base = Design(256, 4, 2, True)
        rows = [dict(id="parent", design=vars(base), bpc=2., **base.estimate())]
        rows.append(dict(rows[0], id="worse", bpc=3.))
        self.assertEqual(frontier(rows), rows[:1])
        chosen = proposals(rows, {base}, 8, random.Random(22))
        self.assertGreater(len(chosen), 1)
        self.assertEqual(len(set(chosen)), len(chosen))
        for pid, d in chosen:
            self.assertEqual(pid, "parent")
            self.assertTrue(d.estimate()["memory_ok"])
            self.assertEqual(sum(a != b for a,b in zip(vars(d).values(), vars(base).values())), 1)


if __name__ == "__main__":
    unittest.main()
