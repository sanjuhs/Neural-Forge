"""Deployment compatibility and gradient tests for the row adaptation variants."""
from dataclasses import replace
from pathlib import Path
import unittest

import torch
import torch.nn.functional as F

from night_model import Config, Student, unpack
from lab.models import D82, Rolling
from lab.scale import Branch, VARIANTS, pack

BASE = Path(__file__).resolve().parents[1] / "results/overnight/primary"


class ScaleTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(803)
        self.cfg = Config(width=32, depth=2, vocab=128, context=16, heads=2,
                          kv_dim=8, ff=64, bits=2, attention_bits=4, down_bits=2)

    @torch.no_grad()
    def test_public_checkpoint_byte_identity(self):
        state = torch.load(BASE / "weights.pt", map_location="cpu", weights_only=True)
        image = (BASE / "model.bin").read_bytes()
        ids = torch.randint(0, 2048, (1, 149))
        reference = Rolling(D82, 8)
        reference.load_state_dict(state)
        logits = reference(ids)
        for variant in VARIANTS:
            model = Branch(D82, 8, variant)
            model.init_d82(state)
            self.assertEqual(pack(model), image)
            torch.testing.assert_close(model(ids), logits, atol=0, rtol=0)

    def test_training_and_packed_values(self):
        state = Student(self.cfg).state_dict()
        ids = torch.randint(0, self.cfg.vocab, (2, 38))
        for variant in VARIANTS:
            model = Branch(self.cfg, 8, variant)
            model.init_d82(state)
            original = pack(model)
            optimizer = torch.optim.AdamW(model.parameters(), lr=.0003)
            logits = model(ids[:, :-1])
            F.cross_entropy(logits.flatten(0, 1), ids[:, 1:].flatten()).backward()
            for name, param in model.named_parameters():
                self.assertTrue(torch.isfinite(param.grad).all(), name)
                self.assertTrue(param.grad.abs().sum() > 0, name)
            optimizer.step()
            with torch.no_grad():
                # Deliberately cross quantizer boundaries and saturation limits.
                for path, _, _, bits in self.cfg.matrices():
                    layer = model.get_submodule(path)
                    eligible = variant == "recode" or (variant == "recode4" and bits == 4)
                    self.assertEqual(layer.delta is not None, eligible)
                    if eligible:
                        layer.delta[0, :3] = torch.tensor([-2., .25, 2.])
            updated = pack(model)
            self.assertNotEqual(original, updated)
            self.assertEqual(len(original), len(updated))
            recovered = unpack(self.cfg, updated)
            for path, _, _, _ in self.cfg.matrices():
                torch.testing.assert_close(model.get_submodule(path)(1.),
                                           recovered.get_parameter(path), atol=0, rtol=0)
            short = ids[:, :15]
            torch.testing.assert_close(model(short), recovered(short), atol=0, rtol=0)
            clone = Branch(self.cfg, 8, variant)
            clone.load_state_dict(model.state_dict())
            self.assertEqual(pack(clone), updated)

    @torch.no_grad()
    def test_prefix_and_cache_precision(self):
        cfg = replace(self.cfg, context=12)
        state = Student(self.cfg).state_dict()
        ids = torch.randint(0, cfg.vocab, (2, 45))
        changed = ids.clone()
        changed[:, 21:] = 0
        for bits in (4, 6, 8):
            net = Branch(cfg, bits, "recode")
            net.init_d82(state)
            ref = Rolling(cfg, bits)
            ref.load_state_dict({**state, "phase":ref.phase})
            expected = ref(ids)
            torch.testing.assert_close(net(ids), expected, atol=0, rtol=0)
            torch.testing.assert_close(net(changed)[:, :21], expected[:, :21], atol=0, rtol=0)

    def test_validate_export(self):
        with self.assertRaises(ValueError):
            Branch(self.cfg, 7, "rows")
        net = Branch(self.cfg, 8, "rows")
        net.q = .5
        with self.assertRaises(ValueError):
            pack(net)
        net.q = 1.
        with torch.no_grad():
            net.table.gain[0] = float("nan")
        with self.assertRaises(ValueError):
            pack(net)
