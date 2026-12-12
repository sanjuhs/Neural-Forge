"""Check the synthetic geometry without requiring a PDK or a GPU."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree

from budget import ROM_BANK_BYTES, SRAM_BANK_BYTES, screen
from physical.export import draw, exchange, validate
from physical.layout import SITE_H, SITE_W, check_boxes, plan


class LayoutTest(unittest.TestCase):
    def test_ledger(self):
        for rom, sram in ((72, 8), (70, 7), (0, 1), (73, 5)):
            with self.subTest(rom=rom, sram=sram):
                info, _, macros, rows = plan(rom, sram)
                expected = screen(ROM_BANK_BYTES * rom, SRAM_BANK_BYTES * sram)
                self.assertEqual(len(macros), rom + sram)
                self.assertEqual(info["macro_mm2"], expected["macro_mm2"])
                self.assertEqual(info["memory_ok"], expected["memory_ok"])
                self.assertEqual(info["row_segments"], len(rows))
                self.assertLessEqual(sum(info[k] for k in
                    ("macro_mm2", "halo_mm2", "edge_and_power_mm2", "row_mm2")),
                    info["outline_mm2"])

    def test_rows_are_clear(self):
        info, zones, macros, rows = plan(72, 8)
        halos = [m.expand(8000, 10000) for m in macros.values()]
        self.assertEqual(info["usable_sites"], 2_452_968)
        prev = {}
        for row in rows:
            self.assertEqual(row.bottom % SITE_H, 0)
            self.assertEqual(row.top - row.bottom, SITE_H)
            self.assertEqual((row.left % SITE_W, row.right % SITE_W), (0, 0))
            self.assertTrue(any(q.contains(row) for q in zones))
            self.assertFalse(any(h.overlaps(row) for h in halos))
            self.assertGreaterEqual(row.left, prev.get(row.bottom, 0))
            prev[row.bottom] = row.right

    def test_capacity_is_independent_of_memory_gate(self):
        cap, *_ = plan(72, 8, logic_mm2=2.0)
        self.assertTrue(cap["memory_ok"])
        self.assertFalse(cap["logic_capacity_ok"])
        smaller, *_ = plan(70, 7, logic_mm2=2.0)
        self.assertTrue(smaller["logic_capacity_ok"])
        wider, *_ = plan(72, 8, halo_x=12, halo_y=16)
        self.assertLess(wider["row_mm2"], cap["row_mm2"])
        self.assertIsNone(wider["logic_capacity_ok"])

    def test_rejected_geometry(self):
        _, zones, boxes, _ = plan(72, 8)
        boxes["ROM_0"] = boxes["ROM_1"]
        with self.assertRaisesRegex(ValueError, "collision"):
            check_boxes(boxes, zones, 8000, 10000)
        with self.assertRaisesRegex(ValueError, "exceeds quadrant"):
            plan(72, 8, halo_x=20, halo_y=25)
        for bad in (dict(edge=-1), dict(channel=5000), dict(utilization=110)):
            with self.assertRaises(ValueError):
                plan(70, 7, **bad)

    def test_exports(self):
        with TemporaryDirectory() as path:
            out = Path(path)
            info, zones, macros, rows = plan(70, 7)
            exchange(out, macros, rows)
            draw(out, info, zones, macros, rows)
            ElementTree.parse(out / "outline.svg")
            self.assertIn("COMPONENTS 77 ;", (out / "outline.def").read_text())
            self.assertIn("SIZE 387.87 BY 306.775 ;", (out / "abstract.lef").read_text())

    @unittest.skipUnless(find_spec("openroad"), "optional OpenROAD Python bindings")
    def test_opendb(self):
        with TemporaryDirectory() as path:
            out = Path(path)
            info, zones, macros, rows = plan(72, 8)
            exchange(out, macros, rows)
            validate(out, info, zones, macros, rows)


if __name__ == "__main__":
    unittest.main()
