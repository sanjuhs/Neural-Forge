"""Cross-check formats against the training code and hardware stimuli."""
from itertools import islice
import unittest

import torch

if __package__:
    from . import pack_trits
    from .vectors import ema, ema_step, fields, unpack, vectors
else:
    import pack_trits
    from vectors import ema, ema_step, fields, unpack, vectors
from ema_model import shift_update
from model import DelayNet, Design
from night_model import encode
from replay import pack


class VariantTests(unittest.TestCase):
    def test_every_code_on_every_lane(self):
        seen = [set() for _ in range(4)]
        for row in vectors():
            trits, result, *_, flags, _, _, _ = row
            if flags & 16:
                for lane, value in enumerate(trits.to_bytes(4, "little")):
                    seen[lane].add(value)
                    self.assertEqual((result >> (40+lane)) & 1, int(value >= 243))
        self.assertEqual([len(v) for v in seen], [256]*4)

    def test_trit_field_order(self):
        values = [-1, 0, 1, 0, -1, 0, -1, 1] * 2
        raw = fields(values, 2).to_bytes(4, "little")
        word = int.from_bytes(pack_trits.to_trits(raw, 16), "little")
        self.assertEqual(unpack(word), fields(values, 2))
        with self.assertRaises(ValueError):
            pack_trits.to_trits(bytes([2]), 4)
        with self.assertRaises(ValueError):
            pack_trits.from_trits(bytes([243, 0, 0, 0]), 4)
        with self.assertRaises(ValueError):
            pack_trits.from_trits(bytes(4), 16)  # padding must decode to zero

    def test_backend_roundtrip(self):
        torch.manual_seed(33)
        for legacy, tied in ((True, False), (False, False), (False, True)):
            net = DelayNet(Design(64, 3, 2, True, legacy=legacy, tied=tied))
            image, receipt = pack_trits.compare(net)
            self.assertEqual(pack_trits.transform(image, net.design, True), pack(net))
            self.assertLess(receipt["trit5"]["size_bytes"], receipt["original"]["size_bytes"])
        with self.assertRaises(ValueError):
            pack_trits.compare(DelayNet(Design(64, 3, 4, True)))

    def test_ema_oracle(self):
        records = list(islice(ema(), 4096))
        k = torch.tensor([k for k,_,_ in records], dtype=torch.int32)[:, None]
        state = torch.tensor([s for _,s,_ in records], dtype=torch.int16)
        writes = torch.tensor([x for _,_,x in records], dtype=torch.int16)
        golden = torch.tensor([[ema_step(a,b,j) for a,b in zip(s,x)] for j,s,x in records],
                              dtype=torch.int16)
        self.assertTrue(torch.equal(shift_update(state, writes, k), golden))

    def test_serial_w2_codebook(self):
        # Four distinct levels, including both inner values. Ternary
        # packing would change at least one of these learned weights.
        values, scale = encode(torch.tensor([[-3., -1., 1., 3.]]), 2)
        self.assertEqual((2*values).int().tolist(), [[-3, -1, 1, 3]])
        self.assertGreater(scale.item(), 0)


if __name__ == "__main__":
    unittest.main()
