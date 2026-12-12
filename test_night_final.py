"""Offline final-scoring tests on synthetic stories only."""
import hashlib
import math
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

from night_final import ExactDot, checked_model, decision, run, score_rows, summarize
from night_integer import Projection, compare
from night_model import Config, Student, pack


class FrozenTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)
        self.cfg = Config(vocab=32, width=32, depth=2, ff=64, context=4,
                          heads=2, kv_dim=8, bits=2, attention_bits=4)
        self.image = pack(Student(self.cfg))
        self.selection = dict(mode="paged", image_sha256=hashlib.sha256(self.image).hexdigest(),
                              decoder_bytes=12489, selected={"copy": True},
                              policy=dict(temperature=256/248, q08=[31]*30))
        self.rows = [dict(ids=[0, 3, 1, 3, 1, 5, 3, 1, 5], chars=16, bytes=18),
                     dict(ids=[0, 2, 8], chars=3, bytes=4)]
        self.example = [0, 1, 3, 1, 3, 1, 5, 8, 2]

    def test_integer_extremes(self):
        for cols in (192, 672, 1024):
            weights = torch.randint(-8, 8, (8, cols), dtype=torch.int32)
            weights[0].fill_(-8)
            values = torch.randn(2, 4, cols)
            values[0, -1].fill_(10.)
            baseline = Projection(weights, torch.ones(8))
            old, new = {}, {}
            expected = baseline(values, old)
            actual = ExactDot(baseline)(values, new)
            self.assertTrue(torch.equal(actual, expected))
            self.assertEqual(int(new["dot"][0]), -8*32767*cols)
            self.assertTrue(torch.equal(new["dot"], old["dot"]))
        bad = Projection(torch.full((1, 10000), 8, dtype=torch.int32), torch.ones(1))
        with self.assertRaises(ValueError):
            ExactDot(bad)

    def test_single_pass_matches_integer_reference(self):
        settings = decision(self.cfg, self.image, self.selection, 12489)
        fast, parity = checked_model(self.cfg, self.image, self.example)
        reference, _ = checked_model(self.cfg, self.image, self.example, native=True)
        self.assertTrue(parity["exact"])
        self.assertEqual(parity["logits"], len(self.example)*self.cfg.vocab)
        with patch.object(type(fast), "__call__", autospec=True,
                          side_effect=type(fast).__call__) as calls:
            losses = score_rows(fast, self.rows, settings)
            self.assertEqual(calls.call_count, 1)
        self.assertEqual([r["targets"] for r in losses], [8, 2])
        self.assertEqual(losses, score_rows(reference, self.rows, settings))
        result = summarize(losses, draws=51)
        policy = settings["policy"]
        for arm, temp, table in (("plain", 1., None), ("calibrated", policy["temperature"], None),
                                 ("selected", policy["temperature"], policy)):
            ref = compare(reference, self.rows, temperature=temp, policy=table)
            for metric in ("nats", "bpc", "bpb"):
                self.assertAlmostEqual(result["scores"][arm][metric],
                                       ref["scores"]["int16_fp16_sram"][metric])

    def test_no_copy(self):
        self.selection["selected"]["copy"] = False
        settings = decision(self.cfg, self.image, self.selection, 12489)
        self.assertIsNone(settings["policy"])
        model, _ = checked_model(self.cfg, self.image, self.example)
        for row in score_rows(model, self.rows, settings, batch_size=1):
            self.assertEqual(row["calibrated_nats"], row["selected_nats"])

    def test_paired_resampling_uses_corpus_ratios(self):
        rows = [dict(bytes=2*c, chars=c, targets=1, plain_nats=a, calibrated_nats=a,
                     selected_nats=a+c*.1*math.log(2)) for c, a in [(1, 10), (100, 30), (10, 2)]]
        report = summarize(rows, draws=300)
        self.assertEqual(report, summarize(rows, draws=300))
        plain = report["scores"]["plain"]
        self.assertAlmostEqual(plain["bpc"], 42/math.log(2)/111)
        self.assertAlmostEqual(plain["bpb"], plain["bpc"]/2)
        diff = report["scores"]["selected_minus_plain"]
        np.testing.assert_allclose(diff["bpc_ci95"], [.1, .1])
        np.testing.assert_allclose(diff["bpb_ci95"], [.05, .05])

    def test_invalid_metadata_and_decisions(self):
        for changed in (dict(mode="anchor"), dict(image_sha256="wrong"), dict(decoder_bytes=0),
                        dict(selected={"copy": 1}), dict(policy={"temperature": .71})):
            with self.assertRaises(ValueError):
                decision(self.cfg, self.image, {**self.selection, **changed}, 12489)
        with self.assertRaises(ValueError):
            run(Path("."), Path("."), Path("."), "fresh", limit=5)
        with self.assertRaises(ValueError):
            summarize([], draws=10)
        with self.assertRaises(ValueError):
            summarize([dict(chars=1, bytes=1, targets=1, plain_nats=1, calibrated_nats=1,
                            selected_nats=float("nan"))])


if __name__ == "__main__":
    unittest.main()
