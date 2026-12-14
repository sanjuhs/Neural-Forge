"""Training and frozen-image tests for frequency-constrained write gates."""
import copy
import struct
import unittest

import torch

from lab import fsm, slow
from night_model import Config


class SlowTests(unittest.TestCase):
    def setUp(self):
        rng = torch.random.fork_rng(devices=[])
        rng.__enter__()
        self.addCleanup(rng.__exit__, None, None, None)
        torch.manual_seed(1955)
        self.cfg = Config(vocab=64)
        self.prior = torch.ones(64, dtype=torch.int32)
        self.ids = torch.randint(1, self.cfg.vocab, (2, 57))
        self.ids[:, 0] = 0

    def test_training_prior_and_image_budgets(self):
        prior = torch.tensor(struct.unpack("<2048H", slow.prior_path().read_bytes()))[1:]
        periods = torch.tensor([192, 96, 48, 24, 12, 6])
        expected = {
            "slow128": periods.repeat_interleave(16),
            "mixed128": torch.tensor([128, 64, 32, 16]).repeat_interleave(8),
            "slow8": periods,
            "slowpair8": periods,
        }
        for name, group in expected.items():
            with self.subTest(name=name), torch.no_grad():
                model = slow.Branch(Config(), name)
                m = len(group)
                command = model.command
                original = model.parametrizations.command.original
                self.assertTrue(torch.equal(command[0], original[0]))
                self.assertTrue(torch.equal(command[..., 1], original[..., 1]))
                self.assertTrue(torch.equal(command[:, m:], original[:, m:]))
                # Verify the deployed bits after packing, independently of the
                # PyTorch mask and the budget buffers.
                blob = model.pack()
                self.assertEqual(len(blob), slow.cost(Config(), name)["rom_bytes"])
                begin = 16 if model.lanes == 128 else 32
                rows = torch.tensor(list(blob[begin:begin+2048*model.lanes//4]))
                write = (rows[:, None] >> torch.tensor([1, 3, 5, 7]) & 1).view(2048, -1)
                self.assertTrue(torch.equal(write, command[..., 0] >= 0))
                used = prior @ write[1:, :m]
                budget = prior.sum() // group
                self.assertTrue((used <= budget).all())
                self.assertTrue((4*used >= 3*budget).all())

    def test_ties_and_dominant_token(self):
        # The high-frequency token must be excluded even at the highest score.
        self.prior[3] = 1024
        model = slow.Branch(self.cfg, "slow8", self.prior)
        with torch.no_grad():
            gates = model.parametrizations.command.original[:, :, 0]
            gates.zero_()
            gates[3].fill_(8.)
            writes = model.command[..., 0] >= 0
            # Non-BOS mass = 1086, first lane budget = floor(1086/192) = 5.
            self.assertEqual(writes[1:, 0].nonzero().flatten().add(1).tolist(), [1, 2, 4, 5, 6])
            self.assertFalse(writes[3, :6].any())
            self.assertTrue(writes[3, 6:].all())
            # The first eligible gate can be displaced by a new higher-ranked one.
            gates[20, 0] = 2.
            writes = model.command[..., 0] >= 0
            self.assertEqual(writes[1:, 0].nonzero().flatten().add(1).tolist(), [1, 2, 4, 5, 20])

    def test_causality_and_packing(self):
        with torch.no_grad():
            for name in slow.VARIANTS:
                model = slow.Branch(self.cfg, name, self.prior).eval()
                plain = fsm.Branch(self.cfg, model.variant).eval()
                state = model.state_dict()
                del state["parametrizations.command.original"]
                plain.load_state_dict(dict(state, command=model.command))
                self.assertEqual(model.pack(), fsm.pack(plain))
                self.assertTrue(torch.equal(model(self.ids), plain(self.ids)))
                for q in (0., .37, 1.):
                    model.q = q
                    full = model(self.ids)
                    joined = torch.cat([self.ids.flip(0), self.ids], 1)
                    tol = 0. if q == 1. else 1e-5
                    torch.testing.assert_close(model(joined)[:, 57:], full, atol=tol, rtol=0.)
                    torch.testing.assert_close(model(self.ids[:, :29]), full[:, :29], atol=tol, rtol=0.)

    def test_training_ema_checkpoint(self):
        for name in slow.VARIANTS:
            model = slow.Branch(self.cfg, name, self.prior)
            avg = copy.deepcopy(model).requires_grad_(False)
            opt = torch.optim.AdamW(model.parameters(), lr=.003)
            for q in (0., .35, 1.):
                model.q = q
                opt.zero_grad()
                logits = model(self.ids)
                loss = torch.nn.functional.cross_entropy(logits[:, :-1].flatten(0, 1),
                                                          self.ids[:, 1:].flatten())
                loss.backward()
                for p in model.parameters():
                    self.assertTrue(torch.isfinite(p.grad).all())
                    self.assertGreater(p.grad.abs().sum().item(), 0.)
                grad = model.parametrizations.command.original.grad
                for g in (grad[1:, :6, 0], grad[1:, -2:, 0], grad[1:, :, 1]):
                    self.assertGreater(g.abs().sum().item(), 0.)
                opt.step()
                with torch.no_grad():
                    torch._foreach_lerp_(list(avg.parameters()), list(model.parameters()), .25)
            fresh = slow.Branch(self.cfg, name, self.prior)
            fresh.load_state_dict(avg.state_dict())
            self.assertEqual(avg.pack(), fresh.pack())

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            slow.Branch(self.cfg, "invalid", self.prior)
        for p in (self.prior[1:], self.prior-1, self.prior+.5):
            with self.assertRaises(ValueError):
                slow.Branch(self.cfg, "slow8", p)


if __name__ == "__main__":
    unittest.main()
