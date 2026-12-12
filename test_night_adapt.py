import math
import unittest

import numpy as np

import night_adapt as cache
import night_eval
from night_model import Config, Student, pack, unpack


def scalar(prefix):
    seq = prefix[1:][-128:]
    best = []
    order = 0
    for j in range(len(seq)-2, -1, -1):
        k = 0
        while k < min(8, j+1) and seq[j-k] == seq[-1-k]:
            k += 1
        if k > order:
            order, best = k, []
        if k == order and k and len(best) < 4:
            best.append(seq[j+1])
    if not best:
        return -1, [0]*4
    category = 0 if len(best) == 1 else (1 if len(set(best)) == 1 else 2)
    b = 6*(min(5, order)-1) + 2*category + int(best[0] >= 512)
    return b, (best*4)[:4]


class AdaptTests(unittest.TestCase):
    def test_reference_including_rollover(self):
        rng = np.random.default_rng(6)
        inputs = [0, *rng.choice([1, 2, 3, 5, 550], 330).tolist(), *([8]*20)]
        bins, entries = cache.signals(inputs)
        for i in range(len(inputs)):
            slot, reference = scalar(inputs[:i+1])
            self.assertEqual(bins[i], slot)
            self.assertEqual(entries[i].tolist(), reference)

    def test_future_and_missing_history(self):
        a = [0, 2, 3, 4, 2, 3, 7, 8]
        b = [0, 2, 3, 4, 2, 3, 9, 2, 3, 4]
        for first, second in zip(cache.signals(a), cache.signals(b)):
            np.testing.assert_array_equal(first[:6], second[:6])
        self.assertEqual(cache.signals(a)[1][5].tolist(), [4]*4)
        self.assertEqual(cache.signals([0, 2, 3, 4])[0].tolist(), [-1]*4)
        self.assertEqual(cache.signals([0, 2]+[3]*127+[2])[0][-1], -1)

    def test_fitting_and_disabled_path(self):
        model = unpack(Config(vocab=16, width=32, depth=1, heads=2, kv_dim=8, ff=64, context=8),
                       pack(Student(Config(vocab=16, width=32, depth=1, heads=2, kv_dim=8, ff=64, context=8))))
        model.table.zero_()
        sample = dict(ids=[0, 1, 2, 1, 2, 1, 2], chars=6, bytes=6)
        rows = [dict(sample, calibration_index=i) for i in range(6500, 6596)]
        with self.assertRaises(ValueError):
            cache.fit(model, [sample]*96)
        policy = cache.fit(model, rows)
        self.assertEqual(len(cache.packed_coefficients(policy)), cache.hardware()["extra_rom_bytes"])
        result = cache.evaluate(model, [sample], policy, per_story=True)
        self.assertLess(result["bpc"], result["base_bpc"])
        self.assertAlmostEqual(result["base_bpc"], 4.)
        self.assertEqual(result["nats"], result["story_nats"][0])
        policy["q08"] = [0]*30
        disabled = cache.evaluate(model, [sample], policy)
        self.assertEqual(disabled["bpc"], night_eval.evaluate(model, [sample])["bpc"])

    def test_probability_mass(self):
        neural = np.array([.2, .2, .3, .3])
        copy = np.array([.5, .25, 0., .25])
        nll = cache._mix(-np.log(neural), copy, 0.25)
        self.assertAlmostEqual(math.fsum(np.exp(-nll)), 1.)
        np.testing.assert_allclose(np.exp(-nll), .75*neural+.25*copy)


if __name__ == '__main__':
    unittest.main()
