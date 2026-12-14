"""Causal and arithmetic tests for the P6 candidate family."""
from dataclasses import replace
import unittest
import torch
import torch.nn.functional as F

from budget import screen
from night_model import Config, Student
from lab.delta import Branch, LAYERS, VARIANTS, cost, delta_scan


def serial(q, k, v, beta, log_decay):
    """Explicit time-domain recurrence. No chunk algebra or attention mask."""
    b, h, t, d = q.shape
    state = q.new_zeros(b, h, d, v.shape[-1])
    ys = []
    for j in range(t):
        key = k[:, :, j:j+1]
        memory = state * log_decay[:, :, j:j+1].exp()
        error = v[:, :, j:j+1] - key @ memory
        state = memory + key.transpose(-2, -1) @ (beta[:, :, j:j+1] * error)
        ys.append(q[:, :, j:j+1] @ state)
    return torch.cat(ys, 2)


class DeltaTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(173)
        self.cfg = Config(width=224, depth=5, heads=12, kv_dim=16, ff=1184,
                          bits=2, context=144, attention_bits=4, down_bits=2)

    def test_values_and_gradients_at_odd_lengths(self):
        def rand(d):
            return torch.randn(2, 3, 71, d)

        tensors = [F.normalize(rand(8), dim=-1), F.normalize(rand(8), dim=-1),
                   rand(16), rand(1).sigmoid(), F.logsigmoid(rand(1) + 3)]
        for x in tensors:
            x.requires_grad_()
        expected = serial(*tensors)
        seed = torch.randn_like(expected)
        gradients = torch.autograd.grad(expected, tensors, seed)
        for chunk in (1, 8, 32, 128):
            observed = delta_scan(*tensors, chunk=chunk)
            torch.testing.assert_close(observed, expected, atol=1e-5, rtol=1e-5)
            for a, b in zip(torch.autograd.grad(observed, tensors, seed), gradients, strict=True):
                torch.testing.assert_close(a, b, atol=3e-5, rtol=3e-5)
        with self.assertRaises(ValueError):
            delta_scan(*tensors, chunk=10)

    @torch.no_grad()
    def test_causal_across_page_and_chunk_boundaries(self):
        x = torch.randint(1, self.cfg.vocab, (1, 192))
        x[:, 0] = 0
        y = x.clone()
        y[:, 151:] = torch.randint(1, self.cfg.vocab, (1, 41))
        for variant in VARIANTS:
            net = Branch(self.cfg, variant).eval()
            a = net(x)
            b = net(y)
            self.assertEqual(a.shape, (1, 192, self.cfg.vocab))
            torch.testing.assert_close(a[:, :151], b[:, :151], atol=0, rtol=0)
            self.assertFalse(torch.equal(a[:, 151:], b[:, 151:]))
            torch.testing.assert_close(a, net(x), atol=0, rtol=0)

    def test_train(self):
        model = Branch(self.cfg, "hybrid")
        model.q = .45
        ids = torch.randint(0, self.cfg.vocab, (2, 65))
        pred = model(ids[:, :-1])
        F.cross_entropy(pred.flatten(0, 1), ids[:, 1:].flatten()).backward()
        for param in model.parameters():
            self.assertTrue(param.grad.isfinite().all())

    def test_transfer(self):
        state = Student(self.cfg).state_dict()
        model = Branch(replace(self.cfg, context=108), "splice")
        model.init_d82(state)
        torch.testing.assert_close(model.table, state["table"])
        torch.testing.assert_close(model.phase, state["phase"][:108])
        torch.testing.assert_close(model.blocks[2].up, state["blocks.2.up"])
        torch.testing.assert_close(model.blocks[0].qkv, state["blocks.0.qkv"])
        with self.assertRaises(ValueError):
            model.init_d82({**state, "blocks.2.out": torch.zeros(2, 2)})
        with self.assertRaises(RuntimeError):
            model.init_d82({**state, "blocks.0.up": torch.zeros(2, 2)})

    def test_budget_matches_matrix_shapes(self):
        for variant in VARIANTS:
            net = Branch(self.cfg, variant)
            weight = 0
            for name, p in net.named_parameters():
                if p.ndim == 1:
                    weight += p.numel()*2
                else:
                    bits = 2 if name.endswith((".up", ".down")) else 4
                    weight += p.numel()*bits//8 + p.shape[0]*2
            static = 12489 + 32 + 32 + 256 + 1024 + self.cfg.context * 32 + 1024
            report = cost(self.cfg, variant)
            self.assertEqual(weight + static, report["rom_bytes"])
            allowance = screen(report["rom_bytes"], report["sram_bytes"], report["cycles"])
            self.assertTrue(allowance["memory_ok"] and allowance["cycles_ok"])
            n = len(LAYERS[variant])
            self.assertEqual(report["sram_bytes"], (5-n)*36*144 + n*(4096+448) + 6144+512)
