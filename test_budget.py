import unittest

from budget import screen


class BudgetTests(unittest.TestCase):
    def test_empty_and_unknown_timing(self):
        report = screen(0, 0)
        self.assertEqual(report["macro_mm2"], 0)
        self.assertTrue(report["memory_ok"])
        self.assertIsNone(report["cycles_ok"])

    def test_partial_banks(self):
        report = screen(16_385, 1)
        self.assertEqual((report["rom_banks"], report["sram_banks"]), (2, 1))
        self.assertAlmostEqual(report["macro_mm2"], 2 * 0.220 * 0.295 + 0.387870 * 0.306775)

    def test_limits(self):
        report = screen(72 * 16_384, 8 * 4_096, 400_000)
        self.assertTrue(report["memory_ok"])
        self.assertAlmostEqual(report["macro_mm2"], 5.624710554)
        self.assertTrue(report["cycles_ok"])
        self.assertFalse(screen(72 * 16_384 + 1, 0)["memory_ok"])
        self.assertFalse(screen(0, 8 * 4_096 + 1)["memory_ok"])
        self.assertFalse(screen(0, 0, 400_001)["cycles_ok"])

    def test_invalid_inputs(self):
        for args in ((-1, 0), (0, -1), (True, 0), (0, 1.5), (0, 0, 0), (0, 0, False)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                screen(*args)
