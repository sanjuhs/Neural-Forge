"""Storage, causality, shift arithmetic and bounded-state decoder checks."""
from dataclasses import replace
import unittest

import torch

from ema_model import Config, Student, pack, unpack, shift_replay, shift_update, kernels, surrogate
from ema_score import estimate, evaluate, verify_stream


class ShiftTests(unittest.TestCase):
    def test_signed_shift_boundary(self):
        # Check all stored integers at all eight shifts against division.
        states = torch.arange(-32640, 32641, dtype=torch.int32).short()
        for k in range(8):
            shift = torch.tensor(k, dtype=torch.int32)
            leak = (states.double()/2**k).abs().add(.5).floor()*states.sign()
            for update in (-255, 255):
                actual = shift_update(states, torch.tensor(update), shift)
                expected = states.long()-leak.long()+update
                self.assertLessEqual(expected.abs().max().item(), 32640)
                torch.testing.assert_close(actual.long(), expected)

    def test_lag_and_geometric_kernel(self):
        torch.manual_seed(7)
        inputs = torch.randn(3, 13, 16)
        actual = surrogate(inputs, kernels(13), 0.)
        k = torch.arange(8).repeat_interleave(2).float()
        state = torch.zeros(3, 16)
        for i in range(inputs.shape[1]):
            torch.testing.assert_close(actual[:, i], state/2**((k+1)//2))
            state = state*(1.-2.**(-k))+inputs[:, i]
        exact = shift_replay(inputs)
        self.assertEqual(float(exact[:, 0].abs().max()), 0.)
        torch.testing.assert_close(exact[:, 1:, :2], (32*inputs[:, :-1, :2]).round()/32)

    def test_no_dc_drift(self):
        data = torch.randn(2, 300, 16)
        torch.testing.assert_close(shift_replay(data), -shift_replay(-data), atol=0, rtol=0)


class EMATests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.cfg = Config(vocab=32, width=32, ff=64, depth=3, context=12, heads=2)
        self.ids = torch.randint(1, self.cfg.vocab, (2, 37))
        self.ids[:, 0] = 0

    def test_packing_and_stream(self):
        for cfg in (self.cfg, replace(self.cfg, bits=2, attention=(1,), attention_bits=4, down_bits=4)):
            net = Student(cfg)
            with torch.no_grad():
                net.bias.normal_()
            image = pack(net)
            self.assertEqual(len(image), cfg.budget(0)["rom_bytes"])
            loaded = unpack(cfg, image)
            check = verify_stream(loaded, self.ids[0])
            self.assertTrue(check["passed"], check)
            self.assertEqual(check["state_bytes"], cfg.budget(0)["state_bytes"])
            self.assertEqual(check["cache_bytes"], cfg.budget(0)["cache_bytes"])
            original = loaded(self.ids)
            suffix = self.ids.clone()
            suffix[:, 17:] = 1
            torch.testing.assert_close(loaded(suffix)[:, :17], original[:, :17])
            loaded.exact = False
            inputs = self.ids[:, :cfg.context]
            torch.testing.assert_close(net(inputs), loaded(inputs), atol=1e-6, rtol=0)
            with self.assertRaises(ValueError):
                unpack(cfg, image[:-1])

    def test_gradient_and_bias(self):
        net = Student(replace(self.cfg, attention=(1,)))
        for q in (0., .35, 1.):
            net.q = q
            net.zero_grad()
            net(self.ids[:, :12]).square().mean().backward()
            for name, param in net.named_parameters():
                self.assertTrue(torch.isfinite(param.grad).all(), name)
                self.assertGreater(float(param.grad.abs().sum()), 0., name)

    def test_target_accounting(self):
        model = Student(self.cfg)
        with torch.no_grad():
            model.table.zero_()
        loaded = unpack(self.cfg, pack(model))
        rows = [dict(ids=self.ids[0].tolist(), bytes=108, chars=96),
                dict(ids=[0, 1, 2, 3, 4], bytes=12, chars=4)]
        result = evaluate(loaded, rows)
        self.assertEqual(result["targets"], 40)
        self.assertAlmostEqual(result["bpc"], 40*5/100, places=6)
        self.assertAlmostEqual(result["bpb"], 40*5/120, places=6)
        self.assertEqual(result["shift_delta_bpc"], 0.)
        rows[0]["ids"][0] = 1
        with self.assertRaises(ValueError):
            evaluate(loaded, rows)

    def test_profiles(self):
        for cfg in [Config(), Config(ff=576, attention=[1, 3]), Config(bits=2, depth=6, ff=672),
                    Config(bits=2, depth=6, ff=768, attention=(1, 3, 5))]:
            costs = estimate(cfg, 12489, calibrated=True, suffix=True)
            self.assertTrue(costs["memory_ok"], costs)
            self.assertTrue(any(s["target_met"] for s in costs["schedules"]))
            payload = cfg.budget(12489)
            self.assertEqual(costs["rom_bytes"], payload["rom_bytes"]+36)
            self.assertEqual(costs["sram_bytes"], payload["sram_bytes"]+256)
            for s in costs["schedules"]:
                self.assertEqual(s["scheduled_cycles"], sum(s["cycles_breakdown"].values()))
        with self.assertRaises(ValueError):
            Config(attention=[1, 1])


if __name__ == "__main__":
    unittest.main()
