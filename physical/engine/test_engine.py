"""Small checks of the geometry and evidence guards, without the EDA tools."""
import json
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path

from .evidence import timing, trace_energy
from .guides import interrupted, route_progress
from .schedule import activity, row_major
from .top import geometry


HERE = Path(__file__).resolve().parent


class EngineChecks(unittest.TestCase):
    def test_memory_and_engine_halos(self):
        memory, engines, rows = geometry()
        self.assertEqual((len(memory), len(engines)), (80, 4))
        self.assertAlmostEqual(sum(row.area for row in rows) / 1e12, 2.3667173696)
        for b in engines.values():
            self.assertEqual((b.left % 920, b.bottom % 13_600), (0, 0))
            self.assertFalse(any(b.expand(8000, 10000).overlaps(row) for row in rows))

    def test_detailed_status_tracks_complete_iterations(self):
        progress = json.loads((HERE / "route_status.json").read_text())
        guide_hash = json.loads((HERE / "guides.json").read_text())["sha256"]["grt.odb"]
        raw = HERE / "detailed-progress.txt"
        self.assertEqual(route_progress(raw, guide_hash), progress)
        self.assertEqual(progress["completed_pass_counts"][-1], 303)
        with self.assertRaisesRegex(ValueError, "disagrees"):
            interrupted(raw.read_text().replace("violations = 303.", "violations = 1."))
        for partial in ["", "[INFO DRT-0199]  Number of violations = 3.", raw.read_text() + "Routing completed"]:
            with self.assertRaises(ValueError):
                interrupted(partial)

    def test_receipts_use_same_baseline_and_cell_corners(self):
        baseline = json.loads((HERE / "guides.json").read_text())
        for prefix in ("", "eco_"):
            guide = json.loads((HERE / (prefix + "guides.json")).read_text())
            corners = json.loads((HERE / (prefix + "corners.json")).read_text())
            self.assertEqual(guide["sha256"]["placed.def"], corners["placed_def_sha256"])
            for item in ["before.odb", "vectors.txt", "mapped.v"]:
                self.assertEqual(guide["sha256"][item], baseline["sha256"][item])
            self.assertFalse(guide["detailed_route_complete"])
            self.assertEqual(guide["gate_cycles"], 7519)
            self.assertEqual(guide["gate_rows"], 802)
            self.assertEqual(guide["top_geometry"], baseline["top_geometry"])
            self.assertEqual(guide["global_route_before_antenna_repair"]["overflow"], 0)
            self.assertEqual(guide["guide_antenna_check"]["pins"], 0)
            checks = corners["cell_corners"]
            self.assertEqual(len(checks), 4)
            if not prefix:
                initial = checks
                self.assertEqual(checks["ss_100C_1v60"]["violations_by_check"], {"slew": 30, "capacitance": 4})
            else:
                for key, check in checks.items():
                    self.assertEqual(check["lib_sha256"], initial[key]["lib_sha256"])
                    self.assertEqual(check["electrical_violations_reported"], 0)
                    for metric in ["setup_slack_ns", "hold_slack_ns", "input_hold_with_zero_min_arrival_ns"]:
                        self.assertGreater(check[metric], 0)

    def test_reorder_preserves_results_at_five_cycle_latency(self):
        lines = ["100 0 0 0"]
        for i in range(38):
            flags = 0xA0 + i if i < 16 else 0x90 + i - 16 if i < 32 else 0
            expected = 0x20 + i - 21 if 21 <= i < 37 else 0
            lines.append(f"{flags:03x} {i:x} {int(i >= 16)} {expected:x}")
        reordered = row_major(lines)
        self.assertEqual(reordered[2], "090 10 1 0")
        self.assertEqual(reordered[7].split()[3], "20")
        self.assertEqual(activity(lines)["word_result_sha256"], activity(reordered)["word_result_sha256"])
        with self.assertRaises(ValueError):
            row_major(lines[:3] + lines[4:])

    def test_paired_fixed_model_trace(self):
        public = json.loads((HERE.parents[1] / "results/overnight/B2s/image_check.json").read_text())
        word_sets, inputs = set(), {}
        for design, prefix in (("baseline", ""), ("eco", "eco_")):
            guide = json.loads((HERE / (prefix + "guides.json")).read_text())
            for schedule in ("broadcast_16", "row_major"):
                report = json.loads((HERE / "traces" / f"{design}_{schedule}.json").read_text())
                self.assertEqual(report["schedule"], schedule)
                self.assertEqual(report["model_sha256"], public["model_sha256"])
                self.assertEqual(report["fixed_sha256"], public["trace"]["fixed_sha256"])
                self.assertEqual(report["vectors_sha256"], public["vectors_sha256"])
                self.assertEqual(report["dev_sha256"], public["trace"]["dev_sha256"])
                self.assertEqual(report["grt_odb_sha256"], guide["sha256"]["grt.odb"])
                self.assertEqual(report["placed_v_sha256"], guide["sha256"]["placed.v"])
                self.assertEqual(report["gate_rows"], 16 * public["trace"]["matrices"])
                self.assertEqual(report["gate_cycles"], 11271)
                estimate = report["trace_estimate"]
                self.assertEqual(estimate["w4_words"], 11264)
                self.assertEqual(estimate["annotated_pins"], guide["trace_estimate"]["annotated_pins"])
                energy = estimate["total_w"] * 25000 * report["gate_cycles"] / estimate["w4_words"]
                self.assertEqual(estimate["pj_per_issued_word_including_idle"], round(energy, 3))
                word_sets.add(report["word_result_sha256"])
                inputs.setdefault(schedule, set()).add(report["stimulus_sha256"])
        self.assertEqual(len(word_sets), 1)
        self.assertEqual([len(v) for v in inputs.values()], [1, 1])
        self.assertNotEqual(inputs["broadcast_16"], inputs["row_major"])

    def test_mixed_precision_finalist(self):
        primary = HERE.parents[1] / "results/overnight/primary"
        proof = json.loads((primary / "image_check.json").read_text())
        guide = json.loads((HERE / "eco_guides.json").read_text())
        reports = []
        for schedule in ("row_major", "broadcast_16"):
            report = json.loads((HERE / "traces" / f"d82_{schedule}.json").read_text())
            self.assertEqual(report["schedule"], schedule)
            self.assertEqual(report["fixed_sha256"], proof["trace"]["fixed_sha256"])
            self.assertEqual(report["vectors_sha256"], proof["vectors_sha256"])
            self.assertEqual(report["input_position"], 144)
            self.assertEqual(report["grt_odb_sha256"], guide["sha256"]["grt.odb"])
            self.assertEqual(report["placed_v_sha256"], guide["sha256"]["placed.v"])
            self.assertEqual(report["gate_rows"], 16 * proof["trace"]["matrices"])
            estimate = report["trace_estimate"]
            self.assertEqual(estimate["annotated_pins"], guide["trace_estimate"]["annotated_pins"])
            self.assertEqual((estimate["w2_words"], estimate["w4_words"]), (7040, 4608))
            issued = estimate["w2_words"] + estimate["w4_words"]
            self.assertEqual(report["gate_cycles"], issued + 7)
            energy = estimate["total_w"] * 25000 * report["gate_cycles"] / issued
            self.assertEqual(estimate["pj_per_issued_word_including_idle"], round(energy, 3))
            reports.append(report)
        self.assertEqual(reports[0]["word_result_sha256"], reports[1]["word_result_sha256"])
        self.assertNotEqual(reports[0]["stimulus_sha256"], reports[1]["stimulus_sha256"])

    def test_input_only_waveforms_fail(self):
        with tempfile.TemporaryDirectory() as folder, chdir(folder):
            Path("routed.v").write_text(" cell g (.A(a), .B(b));\n")
            Path("power.log").write_text("Annotated 336 pin activities.\n")
            with self.assertRaisesRegex(ValueError, "VCD pin count"):
                trace_energy()
            Path("power.log").write_text("Annotated 338 pin activities.\n")
            Path("vectors.txt").write_text("080\n0c0\n000\n100\n")
            Path("power.rpt").write_text("(Watts)\nTotal 0.001 0.001 0 0.002\n")
            self.assertEqual(trace_energy()["pj_per_issued_word_including_idle"], 100)

    def test_only_open_clock_loads_may_lack_parasitics(self):
        with tempfile.TemporaryDirectory() as folder, chdir(folder):
            Path("constraints.rpt").touch()
            Path("electrical.rpt").touch()
            Path("extract.log").write_text(
                "worst slack 4.0\nworst slack 0.3\nExtracted analysis complete\n"
            )
            Path("sta-setup.rpt").write_text("4.0 slack (MET)\n")
            Path("sta-hold.rpt").write_text("0.3 slack (MET)\n")
            Path("input-zero.rpt").write_text("Startpoint: w4\n-0.5 slack (VIOLATED)\n")
            Path("annotation.rpt").write_text(
                "Found 1 unannotated drivers.\n clkload1/Y\nFound 0 partially unannotated drivers.\n"
            )
            Path("routed.v").write_text(" inv clkload1 (.A(net));\n")
            self.assertEqual(timing()["hold_slack_ns"], 0.3)
            Path("routed.v").write_text(" inv clkload1 (.A(net), .Y(used));\n")
            with self.assertRaisesRegex(ValueError, "incomplete parasitic"):
                timing()


if __name__ == "__main__":
    unittest.main()
