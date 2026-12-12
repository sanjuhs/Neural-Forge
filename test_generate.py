"""Offline tests for streaming C0-family generation. No trial files needed."""
import hashlib
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest

import torch

import night_adapt as adapt
from night_data import packed_decoder
from night_generate import (Sampler, StreamingInteger, copy_signal, decode_table,
                            generate, load_trial, prompt_tokens)
from night_integer import IntegerStudent
from night_model import Config, Student, pack


class GenerationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(372)
        cls.cfg = Config(vocab=32, width=32, depth=2, heads=2, kv_dim=8,
                         ff=64, context=8, bits=2, embed_bits=4)
        cls.image = pack(Student(cls.cfg))
        cls.net = IntegerStudent(cls.cfg, cls.image, paged=True)
        cls.pieces = [b""] + [bytes([i+64]) for i in range(1, 32)]
        cls.selection = dict(mode="paged", selected=dict(copy=True),
                             image_sha256=hashlib.sha256(cls.image).hexdigest(),
                             decoder_bytes=len(packed_decoder(cls.pieces)),
                             policy=dict(q08=[128]*adapt.BINS, temperature=1.125))

    def test_streaming_and_wrap(self):
        ids = [0, 1, 3, 2, 4, 2, 7, 22, 2, 9, 4, 4, 5, 3, 15, 18, 19, 1, 3, 4]
        for anchored in (False, True):
            model = IntegerStudent(self.cfg, self.image, anchor=anchored, paged=True)
            decoder = StreamingInteger(model)
            predicted = torch.stack([decoder.step(i) for i in ids])
            reference = model(torch.tensor([ids]), fp16_sram=True)[0]
            # Different float attention reduction widths can cross FP16 ties.
            torch.testing.assert_close(predicted, reference, rtol=0, atol=0.005)
            self.assertEqual(decoder.codes.nbytes + decoder.scales.nbytes,
                             self.cfg.budget(0)["cache_bytes"])
            with self.assertRaises(ValueError):
                decoder.step(0)

    def test_suffix_matches_calibration(self):
        rng = random.Random(192)
        ids = [0] + [rng.choice([1, 2, 3, 512, 617]) for _ in range(390)] + [1]*20
        classes, tickets = adapt.signals(ids)
        for pos in range(len(ids)):
            history = ids[max(1, pos+1-adapt.RING):pos+1]
            index, values = copy_signal(history)
            self.assertEqual(index, classes[pos])
            if index != -1:
                self.assertEqual(list(values), tickets[pos].tolist())

    def test_sampling_with_and_without_copy(self):
        # Feeding A,B,A makes B the only eligible copy ticket. The neural
        # distribution has all mass on C, allowing the two paths to be counted.
        logits = torch.full((32,), -torch.inf)
        logits[3] = 0
        state = Sampler(self.net, self.selection, 3)
        for token in (0, 1, 2, 1):
            state.step(token)
        samples = [state.sample(logits) for _ in range(1000)]
        self.assertEqual(set(samples), {2, 3})
        self.assertAlmostEqual(samples.count(2)/1000, .5, delta=.05)
        plain = Sampler(self.net, dict(self.selection, selected=dict(copy=False)), 3)
        self.assertEqual(plain.temperature, 1.125)
        self.assertEqual(plain.history.maxlen, 0)
        self.assertEqual(plain.sample(logits), 3)

    def test_cold_start_and_prompt(self):
        def run(prompt):
            return generate(self.net, self.selection, self.pieces, prompt, 7, 24)[0]
        before = run([5, 6, 7])
        run([])
        self.assertEqual(before, run([5, 6, 7]))
        with self.assertRaises(ValueError):
            run([1, 0, 3])

    def test_payload_binding(self):
        raw = packed_decoder(self.pieces)
        self.assertEqual(self.pieces, decode_table(raw, self.cfg.vocab))
        with self.assertRaises(ValueError):
            decode_table(raw[:-1], self.cfg.vocab)
        with TemporaryDirectory() as root:
            path = Path(root)
            (path/"plan.json").write_text(json.dumps(dict(config=vars(self.cfg))))
            (path/"paged.json").write_text(json.dumps(self.selection))
            (path/"model.bin").write_bytes(self.image)
            (path/"decoder.bin").write_bytes(raw)
            hashes = {"decoder.bin": hashlib.sha256(raw).hexdigest()}
            (path/"metadata.json").write_text(json.dumps(dict(sha256=hashes)))
            _, selection, pieces = load_trial(path, path)
            self.assertEqual(selection, self.selection)
            self.assertEqual([], prompt_tokens("", path, pieces))
            (path/"decoder.bin").write_bytes(raw[:-1]+b"?")
            with self.assertRaisesRegex(ValueError, "Decoder checksum"):
                load_trial(path, path)
            (path/"model.bin").write_bytes(self.image[:-1])
            with self.assertRaisesRegex(ValueError, "different model"):
                load_trial(path, path)


if __name__ == "__main__":
    unittest.main()
