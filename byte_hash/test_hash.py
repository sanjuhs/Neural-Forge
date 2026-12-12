import unittest

import torch

from byte_hash.pilot import BASE, BOS, HashPilot, check, estimate, hash_inputs, integer_stream, packed
from model import DelayNet


class HashPilotTests(unittest.TestCase):
    def test_zero_table_matches_original_network(self):
        torch.manual_seed(17)
        control = DelayNet(BASE)
        torch.manual_seed(17)
        candidate = HashPilot(128)
        x = torch.tensor([[BOS, 65, 66, 0, 255, 16]])
        torch.testing.assert_close(control(x), candidate(x), atol=0, rtol=0)

    def test_no_prefix_lookahead_or_history_leak(self):
        x = torch.tensor([[BOS, 65, 66, 67, 68, 255, BOS, 0, 1]])
        counts = hash_inputs(x, torch.ones(128, 1)).flatten().tolist()
        self.assertEqual(counts, [0, 0, 1, 2, 3, 3, 0, 0, 1])
        torch.manual_seed(7)
        net = HashPilot(128)
        with torch.no_grad():
            net.table.uniform_(-0.5, 0.5)
            story = torch.tensor([[BOS] + list(range(72))])
            full = net(story)
            torch.testing.assert_close(net(story[:, :30]), full[:, :30], atol=0, rtol=0)
            burn = sum(BASE.delays) + 3
            cropped = net(story[:, 30-burn:])[:, burn:]
            torch.testing.assert_close(cropped, full[:, 30:], atol=0, rtol=0)

    def test_packed_replay(self):
        torch.manual_seed(23)
        text = "Words é🦜 and a repeat, Words é🦜."
        for rows in (0, 128, 1024):
            net = HashPilot(rows)
            with torch.no_grad():
                if rows:
                    net.table.uniform_(-1., 1.)
                    net.table[0, :2] = torch.tensor([-7., 6.]) / 16
                net.embedding.uniform_(-4., 4.)
                net.bias.uniform_(-4., 4.)
            data = packed(net)
            if rows:
                self.assertEqual(data[BASE.estimate()["rom_bytes"]], 0x69)
            self.assertEqual(check(net, data, text), len(text.encode())*256)
            with self.assertRaises(ValueError):
                list(integer_stream(data[:-1], rows, [BOS]))
        with self.assertRaises(ValueError):
            list(integer_stream(data[:-1] + b"\x80", 1024, [BOS]))

    def test_budget(self):
        base = estimate(0)
        self.assertEqual(base["rom_bytes"], BASE.estimate()["rom_bytes"])
        for rows, size, banks in ((128, 4096, 4), (1024, 32768, 6), (4096, 131072, 12)):
            candidate = estimate(rows)
            self.assertEqual(candidate["rom_bytes"] - base["rom_bytes"], size)
            self.assertEqual(candidate["rom_banks"], banks)
            self.assertEqual(candidate["sram_bytes"], base["sram_bytes"])
            self.assertEqual(candidate["cycles"] - base["cycles"], 317)
            self.assertEqual(candidate["extra_adds"], 192)
        for bad in (1.5, True, -1, 129):
            with self.assertRaises(ValueError):
                estimate(bad)
