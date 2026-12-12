"""CPU checks for the int16 deployment path."""
import math
import unittest
from unittest.mock import patch

import torch

import night_adapt as adapt
from night_eval import evaluate, parallel
from night_integer import IntegerStudent, activation, compare, schedule
from night_model import Config, Student, pack


class IntegerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(99)
        self.cfg = Config(vocab=32, width=32, depth=2, heads=2, kv_dim=8,
                          ff=64, context=4, bits=2, embed_bits=4)
        self.image = pack(Student(self.cfg))
        self.model = IntegerStudent(self.cfg, self.image, anchor=True)
        self.ids = torch.tensor([[0, 1, 5, 7, 6, 7, 8, 9, 10, 3, 2, 6, 8, 1, 1]])
        self.records = [dict(ids=self.ids[0].tolist(), bytes=26, chars=24),
                        dict(ids=[0, 2, 2, 2, 2, 2], bytes=7, chars=7)]

    def test_activation(self):
        x = torch.tensor([[0., 0., 0.], [-6., 0., 6.], [0., .1, 999.]])
        codes, scales = activation(x)
        self.assertEqual(codes.dtype, torch.int16)
        self.assertEqual(codes[:2].tolist(), [[0, 0, 0], [-32767, 0, 32767]])
        self.assertTrue((scales > 0).all())
        self.assertTrue(((x-codes*scales).abs() <= scales*.501).all())

    def test_packed_mixed_precision(self):
        captured = {}
        self.model(self.ids, fp16_sram=True, capture=captured)
        self.assertEqual(len(captured), self.cfg.depth*4+1)
        for key, mat in self.model.matrices.items():
            sample = captured[key]
            self.assertEqual(sample["x"].dtype, torch.int16)
            self.assertEqual(sample["dot"].dtype, torch.int32)
            self.assertEqual(mat.weights.dtype, torch.int32)
            self.assertLessEqual(mat.weights.abs().max(), 8 if key=="table" else 3)
            w = self.model.net.get_parameter(key).double()
            expected = w @ sample["x"].double()
            torch.testing.assert_close(expected, sample["dot"].double()*mat.scales, rtol=0, atol=0)

    def test_mask_and_phases(self):
        # Bypass the quantizer to verify the exact FP32 comparison path.
        for anchored, paged in ((False, False), (False, True), (True, True)):
            net = IntegerStudent(self.cfg, self.image, anchor=anchored, paged=paged)
            def fp32(obj, x, capture):
                return torch.nn.functional.linear(x, obj.weights.float()*obj.scales[:, None])
            with patch("night_integer.Projection.__call__", fp32):
                torch.testing.assert_close(net(self.ids), parallel(net.net, self.ids), rtol=0, atol=0)
            changed = self.ids.clone()
            changed[:, 8:] = 15
            for fp16 in (False, True):
                logits = net(self.ids, fp16_sram=fp16)
                torch.testing.assert_close(logits[:, :8], net(changed, fp16_sram=fp16)[:, :8],
                                           rtol=0, atol=0)

    def test_policy_and_metrics(self):
        plain = compare(self.model, self.records)
        oracle = evaluate(self.model.net, self.records)
        self.assertEqual(plain["targets"], 19)
        self.assertAlmostEqual(plain["scores"]["baseline"]["bpc"], oracle["bpc"])
        policy = dict(temperature=1., q08=[40]*30)
        report = compare(self.model, self.records, policy=policy)
        ref = adapt.evaluate(self.model.net, self.records, policy)
        self.assertAlmostEqual(report["scores"]["baseline"]["bpc"], ref["bpc"])
        for metrics in report["scores"].values():
            self.assertTrue(math.isfinite(metrics["delta_bpc"]))
            self.assertAlmostEqual(metrics["bpb"]*report["bytes"], metrics["bpc"]*report["chars"])

    def test_paging_cost(self):
        ordinary = schedule(Config(), 12489)
        paged = schedule(Config(), 12489, paged=True, copy=True)
        self.assertEqual(paged["rom_bytes"] - ordinary["rom_bytes"], 1024+32)
        self.assertEqual(paged["sram_bytes"] - ordinary["sram_bytes"], 256)
        self.assertGreater(paged["extra_conversion_cycles"], 0)
        self.assertGreater(paged["schedules"][0]["scheduled_cycles"],
                           ordinary["schedules"][0]["scheduled_cycles"])

    def test_corrupt_scale_and_short_image(self):
        with self.assertRaises(ValueError):
            IntegerStudent(self.cfg, self.image[:-1])
        data = bytearray(self.image)
        offset = self.cfg.vocab*self.cfg.width*self.cfg.embed_bits//8
        data[offset:offset+2] = bytes(2)
        with self.assertRaises(ValueError):
            IntegerStudent(self.cfg, data)


if __name__ == "__main__":
    unittest.main()
