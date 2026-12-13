"""Offline checks using the committed development evidence only."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import night_report as nr


class ReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.example = nr.ROOT / "B2s" / "fixed_dev.json"
        cls.data = nr.campaign(nr.ROOT)
        cls.records = [json.loads(line) for line in (nr.ROOT / "ledger.jsonl").read_text().splitlines()]
        cls.b2s = next(x for x in cls.records if x["id"] == "B2s")
        with (nr.ROOT / "dev.csv").open() as f:
            cls.csv_row = next(r for r in csv.DictReader(f) if r["id"] == "B2s")

    def test_development_only(self):
        rows = self.data["rows"]
        self.assertEqual([r["bpc"] for r in rows], sorted(r["bpc"] for r in rows))
        self.assertEqual({r["id"] for r in rows}, {r["id"] for r in self.records if r.get("fixed")})
        self.assertFalse(self.data["final"])
        self.assertTrue(all(r["stories"] == 192 for r in rows))
        lock = nr.ROOT / 'freeze.json'
        winner = json.loads(lock.read_text())['primary']['id'] if lock.exists() else 'B2s'
        chosen = nr.campaign(nr.ROOT, winner=winner)
        self.assertEqual(rows, chosen["rows"])
        self.assertEqual(chosen["winner"], winner)
        if lock.exists():
            with self.assertRaisesRegex(ValueError, 'frozen ranking'):
                nr.campaign(nr.ROOT, winner=next(r['id'] for r in rows if r['id'] != winner))

    def test_holdout_identities(self):
        decision = dict(holdout_sha256={'fresh': 'a'*64}, executable_sha256='b'*64)
        report = dict(split_sha256='a'*64, execution={'executable_sha256': 'b'*64})
        nr.check_frozen_report(report, decision, 'fresh')
        with self.assertRaisesRegex(ValueError, 'corpus'):
            nr.check_frozen_report(dict(report, split_sha256='c'*64), decision, 'fresh')
        with self.assertRaisesRegex(ValueError, 'executable'):
            nr.check_frozen_report(report, dict(decision, executable_sha256='c'*64), 'fresh')

    def test_cost_and_scores(self):
        fixed = json.loads(self.example.read_text())
        result = nr.candidate(self.b2s, self.csv_row)
        self.assertEqual(result["sha"], fixed["fixed_sha256"])
        self.assertEqual(result["bpc"], fixed["scores"]["selected"]["bpc"])
        self.assertEqual(result["schedule"][result["min"]], int(self.csv_row["fixed_cycles"]))
        self.assertEqual(result["ram"], int(self.csv_row["fixed_sram"]))
        self.assertEqual(result["rom"], int(self.csv_row["fixed_rom"]))
        # The CSV's first group uses a different arithmetic path.
        self.assertNotEqual(result["schedule"][result["min"]], int(self.csv_row["cycles"]))

    def test_schedules_reordered_and_inconsistent(self):
        cost = json.loads(self.example.read_text())["decision"]["cost"]
        count, times = nr.schedules(cost)
        self.assertGreater(count, 1)
        self.assertLessEqual(times[count], nr.CYCLES)
        self.assertGreater(times[count-1], nr.CYCLES)
        cost["schedules"].reverse()
        self.assertEqual((count, times), nr.schedules(cost))
        cost["schedules"][0]["target_met"] = not cost["schedules"][0]["target_met"]
        with self.assertRaisesRegex(ValueError, "pass flag"):
            nr.schedules(cost)

    def test_stall_schedule_matches_independent_selection(self):
        from night_freeze import make_choice
        scored = {row["id"]: row for row in self.data["rows"]}
        for record in self.records:
            choice = make_choice(record)
            if choice is None:
                continue
            schedule = scored[choice["id"]]["stressed"]
            engines = min(n for n,c in schedule.items() if c <= nr.CYCLES)
            self.assertEqual(engines, choice["engines"])
            self.assertEqual(schedule[engines], choice["stress_cycles"])

    def test_evidence_required(self):
        with self.assertRaisesRegex(ValueError, "CSV and ledger"):
            nr.candidate(self.b2s, dict(self.csv_row, fixed_bpc=self.csv_row["dev_bpc"]))
        broken = dict(self.b2s["fixed"], parity={"passed": False})
        with self.assertRaisesRegex(ValueError, "parity"):
            nr.candidate(dict(self.b2s, fixed=broken), self.csv_row)
        with self.assertRaisesRegex(ValueError, "different integer trials"):
            with TemporaryDirectory() as root:
                p = Path(root)
                (p/"ledger.jsonl").write_text(json.dumps(self.b2s))
                (p/"dev.csv").write_text("id,fixed_bpc\n")
                nr.campaign(p)

    def test_prevent_accidental_holdout_labels(self):
        # Deliberately pass development evidence under the wrong CLI argument.
        with self.assertRaisesRegex(ValueError, "winner"):
            nr.campaign(nr.ROOT, canonical=self.example)
        for key in ("canonical", "fresh"):
            with self.assertRaisesRegex(ValueError, "Unexpected " + key):
                nr.campaign(nr.ROOT, winner="B2s", **{key: self.example})
        with self.assertRaises(ValueError):
            nr.campaign(nr.ROOT, spend=float("nan"))

    def test_single_file_and_narrow_payload(self):
        html = nr.render(self.data)
        self.assertNotIn("src=", html)
        self.assertNotIn("https://", html)
        self.assertNotIn("fetch(", html)
        self.assertNotIn("per_story", html)
        self.assertNotIn("data_hash", html)
        self.assertNotIn("__PAYLOAD__", html)
        self.assertIn(self.data["rows"][0]["sha"], html)
        self.assertNotIn("</script><img", nr.render({"test": "</script><img>"}))


if __name__ == "__main__":
    unittest.main()
