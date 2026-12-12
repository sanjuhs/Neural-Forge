"""Synthetic prefix tests for the fixed-point projection trace."""
import unittest

import numpy as np
import torch

from night_model import Config
from .reference import dense
from .test_fixed import sample_rom
from .vectors import projections


class VectorTests(unittest.TestCase):
    def setUp(self):
        self.cfg = Config(vocab=1024,width=160,heads=5,depth=2,ff=192,bits=2,
                          attention_bits=4,down_bits=4,context=4)
        self.rom,_ = sample_rom(self.cfg)
        self.ids = [0,221,5,50,220,15]
        self.trace,_ = dense(self.rom,self.ids)

    def test_all_matrices_and_codes(self):
        values = projections(self.cfg,self.rom,self.ids[:-1],self.trace)
        self.assertEqual(len(values),1+4*self.cfg.depth)
        position = 32
        for name,r,c,b in self.cfg.matrices():
            x = values[name]["x"]
            dot = values[name]["dot"]
            self.assertEqual((x.dtype,tuple(x.shape)),(torch.int16,(c,)))
            self.assertEqual((dot.dtype,tuple(dot.shape)),(torch.int32,(r,)))
            # Decode each byte using a scalar lookup independent of the utility.
            levels = [-3,-1,1,3] if b==2 else list(range(-8,8))
            packed = self.rom[position:position+r*c*b//8]
            decoded = [levels[(v>>s) & ((1<<b)-1)] for v in packed for s in range(0,8,b)]
            expected = np.asarray(decoded,dtype=np.int64).reshape(r,c) @ x.numpy()
            np.testing.assert_array_equal(dot.numpy(),expected)
            position += len(packed)+2*r

    def test_reject_short_history_or_altered_trace(self):
        with self.assertRaisesRegex(ValueError,"cache wrap"):
            projections(self.cfg,self.rom,self.ids[:-2],self.trace[:-1])
        self.trace["logits"][-1,0] ^= 1
        with self.assertRaises(AssertionError):
            projections(self.cfg,self.rom,self.ids[:-1],self.trace)
        self.trace["kv"]["codes"][-1,0,0,0] ^= 1
        self.trace["logits"][-1,0] ^= 1
        with self.assertRaises(AssertionError):
            projections(self.cfg,self.rom,self.ids[:-1],self.trace)
