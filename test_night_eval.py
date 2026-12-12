import math
import unittest
from unittest.mock import patch

import torch

from night_model import Config, Student, pack, unpack
from night_eval import Decoder, _phase, evaluate, page_table, parallel, verify_cache


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9)
        self.cfg = Config(vocab=16, width=32, depth=2, heads=2, kv_dim=8, ff=64, context=8)
        self.model = unpack(self.cfg, pack(Student(self.cfg)))
        self.input = torch.tensor([[0, 1, 4, 8, 5, 3, 7, 9, 11, 8, 2, 6, 1, 8, 3, 5, 4, 7, 15]])
        self.docs = [dict(ids=self.input.tolist()[0], chars=30, bytes=36),
                     dict(ids=[0, 1, 3], chars=2, bytes=2)]

    def test_first_window_and_causality(self):
        prefix = self.input[:, :self.cfg.context]
        expected = self.model(prefix)
        actual = parallel(self.model, self.input)
        torch.testing.assert_close(actual[:, :self.cfg.context], expected)
        other = self.input.clone()
        other[:, 13:] = 9
        torch.testing.assert_close(actual[:, :13], parallel(self.model, other)[:, :13])

    def test_cache_wrap(self):
        result = verify_cache(self.model, self.input[0])
        self.assertTrue(result["passed"], result)
        self.assertEqual(result["wraps"], 2)
        self.assertEqual(result["cache_bytes"], self.cfg.budget(0)["cache_bytes"])
        self.assertEqual(result["kv_bytes_checked"], 19*2*(2*8+4))
        self.assertEqual(result["logits"], 19*16)

    def test_anchor(self):
        legacy = parallel(self.model, self.input)
        self.model.anchor = True
        anchored = parallel(self.model, self.input)
        torch.testing.assert_close(anchored[:, :8], legacy[:, :8], atol=0., rtol=0.)
        self.assertFalse(torch.equal(anchored[:, 8:], legacy[:, 8:]))
        cache = Decoder(self.model)
        cache.step(0)
        bos = cache.codes[:, 0].clone()
        for token in self.input[0, 1:]:
            cache.step(token)
        self.assertTrue(torch.equal(bos, cache.codes[:, 0]))
        result = verify_cache(self.model, self.input[0])
        self.assertTrue(result["passed"], result)
        self.assertEqual(result["wraps"], 2)
        self.assertEqual(result["cache_bytes"], self.cfg.budget(0)["cache_bytes"])

    def test_paging_without_bos_pin(self):
        legacy = parallel(self.model, self.input)
        self.model.paged = True
        paged = parallel(self.model, self.input)
        torch.testing.assert_close(paged[:, :8], legacy[:, :8], atol=0., rtol=0.)
        self.assertFalse(torch.equal(paged[:, 8:], legacy[:, 8:]))
        cache = Decoder(self.model)
        for token in self.input[0, :8]:
            cache.step(token)
        self.assertEqual(cache.write_slot(), 0)
        result = verify_cache(self.model, self.input[0])
        self.assertTrue(result["passed"], result)
        self.assertEqual(result["cache_bytes"], self.cfg.budget(0)["cache_bytes"])

    def test_paging_mask_is_still_local(self):
        self.model.paged = True
        attention = torch.nn.functional.scaled_dot_product_attention
        with patch("night_eval.F.scaled_dot_product_attention", wraps=attention) as inspect:
            parallel(self.model, self.input)
        for call in inspect.call_args_list:
            mask = call.kwargs["attn_mask"]
            for t, row in enumerate(mask):
                self.assertEqual(torch.where(row)[0].tolist(),
                                 list(range(max(0, t+1-self.cfg.context), t+1)))

    def test_full_page_period_cache_parity(self):
        self.model.paged = True
        ids = torch.randint(1, self.cfg.vocab, (32*self.cfg.context+3,))
        ids[0] = 0
        result = verify_cache(self.model, ids)
        self.assertTrue(result["passed"], result)
        self.assertEqual(result["wraps"], 32)

    def test_phases(self):
        pages = page_table(self.cfg)
        self.assertEqual(pages.shape, (32, self.cfg.kv_dim//2, 2))
        self.assertEqual(pages.nbytes, 32*self.cfg.kv_dim*2)
        pos = torch.arange(33*self.cfg.context)
        phases = _phase(self.model, pos, pages)
        torch.testing.assert_close(phases[:8], self.model.phase, atol=0., rtol=0.)
        torch.testing.assert_close(phases[-8:], self.model.phase, atol=0., rtol=0.)
        torch.testing.assert_close(phases[:-8, 0, 0].float(), pos[:-8].float().cos(),
                                   atol=0.001, rtol=0.)

    def test_scores(self):
        result = evaluate(self.model, self.docs, per_story=True, temperatures=[.9, 1.1])
        self.assertAlmostEqual(result["nats"], sum(result["story_nats"]))
        self.assertEqual(result["targets"], 20)
        for row, nats in zip(self.docs, result["story_nats"]):
            self.assertAlmostEqual(nats, evaluate(self.model, [row])["nats"], places=5)
        self.assertAlmostEqual(result["calibration"][2]["nats"],
                               evaluate(self.model, self.docs, temperature=1.1)["nats"])
        self.model.table.zero_()
        score = evaluate(self.model, self.docs)
        self.assertAlmostEqual(score["nats"], 20*math.log(16.), places=5)
        self.assertAlmostEqual(score["bpc"], 80/32, places=5)
        self.assertAlmostEqual(score["bpb"], 80/38, places=5)

    def test_guardrails(self):
        with self.assertRaises(ValueError):
            evaluate(self.model, self.docs, temperature=0)
        with self.assertRaises(ValueError):
            evaluate(Student(self.cfg), self.docs)
        self.docs[0]["ids"][0] = 1
        with self.assertRaises(ValueError):
            evaluate(self.model, self.docs)


if __name__ == "__main__":
    unittest.main()
