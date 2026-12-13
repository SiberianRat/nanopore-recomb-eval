"""Synthetic paired recovery evaluation and frozen-baseline checks."""

import copy
import csv
import gzip
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bp_recovery_eval as recovery


def truth_event(left, right, cut, kind, hidden=False):
    return dict(left=left, right=right, cut=cut, clean_cut=cut, generating_type=kind,
                hidden=hidden, native=[cut, cut], slot=1, equivalent_clean=[cut, cut],
                equivalent_oriented=[[cut, cut]])


def base_event(left, right, cut=None):
    e = dict(left=left, right=right, point=cut, ranges=[] if cut is None else [[cut, cut]],
             cut_sets_95=None)
    if cut is not None:
        e["junction_review"] = {"neutral": dict(
            point=cut, ranges=[[cut, cut]], native=[cut, cut], call="J", raw_call="J",
            j_mass=1.0, map_j=True, junctions=[0]), "prior": {"unused": True}}
    return e


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.truth = [dict(id="pos", template_id="a", length=20, strand="+", error="low", loss="del",
                           events=[truth_event(1, 2, 4, "I"),
                                   truth_event(2, 3, 10, "J"),
                                   truth_event(3, 4, 14, "I", True)]),
                      dict(id="neg", template_id="b", length=20, strand="+", error="low", loss="none",
                           events=[])]
        self.base = [dict(id="pos", state="D", strand="+",
                          events=[base_event(1, 2, 4), base_event(2, 3),
                                  base_event(3, 4)]),
                     dict(id="neg", state="D", strand="+", events=[base_event(5, 6)])]
        fixed = dict(left=1, right=2, point=4, ranges=[[4, 4]], native=[4, 4],
                     call="J", source="baseline", reason="neutral")
        rec = dict(left=2, right=3, point=9, ranges=[[8, 9], [11, 12]], native=None,
                   call="U", source="recovered", reason="recovery")
        self.f = [dict(id="pos", state="D", strand="+",
                       events=[fixed, rec, dict(rec, left=3, right=4)], extra_candidates=[dict(point=10)]),
                  dict(id="neg", state="D", strand="+",
                       events=[dict(rec, left=5, right=6)], extra_candidates=[])]
        self.r = copy.deepcopy(self.f)
        self.r[0]["events"][1]["ranges"] = [[8, 12]]

    def write(self, name, rows):
        path = self.root / name
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "wt", encoding="utf-8") as stream:
            stream.writelines(json.dumps(row) + "\n" for row in rows)
        return str(path)

    def run_eval(self, calibrated=True):
        args = ["--truth", self.write("truth", reversed(self.truth)),
                "--base", self.write("base.gz", self.base),
                "--candidate", self.write("f", reversed(self.f)), "--out", str(self.root / "out")]
        if calibrated:
            args.extend(["--calibrated", self.write("r", self.r)])
        recovery.main(args)

    def rows(self, name):
        with (self.root / "out" / (name + ".tsv")).open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream, delimiter="\t"))

    def test_scores(self):
        self.run_eval()
        rows = self.rows("details")
        self.assertEqual(len(rows), 9)
        scored = {(r["stage"], r["truth_index"]): r for r in rows}
        self.assertEqual([scored[s, "2"]["interval_hit"] for s in "EFR"], ["", "0", "1"])
        self.assertEqual([scored["F", "2"][k] for k in ("pred_index", "stable", "raw_call", "correct_j")],
                         ["2", "1", "U", ""])
        sums = {(r["stage"], r["stratum"]): r
                for r in self.rows("summary") if r["quality"] == "ALL"}
        f, r = sums["F", "all"], sums["R", "all"]
        self.assertEqual([f[k] for k in ("n", "issued", "interval_hit", "native_exact", "i_to_j")],
                         ["2", "2", "1", "1", "1"])
        self.assertEqual((r["interval_hit"], float(r["width_p90"])), ("2", 4.6))
        audit = next(r for r in self.rows("audit")
                     if r["quality"] == "low" and r["stage"] == "F")
        self.assertEqual([audit[k] for k in ("false_positive", "unmatched_predictions_issued",
                                             "hidden_issued", "stable_i_to_j", "newly_issued", "extra_candidates")],
                         ["1", "1", "1", "1", "3", "1"])

    def test_without_r(self):
        self.run_eval(False)
        self.assertEqual({r["stage"] for r in self.rows("details")}, {"E", "F"})

    def test_reject_changes(self):
        for stage, index, patch in (
            ("F", 0, {"native": [4, 5]}), ("F", 0, {"ranges": [[3, 4]]}),
            ("F", 0, {"call": "B"}), ("F", 0, {"point": 5}),
            ("F", 1, {"source": "baseline"}), ("F", 1, {"call": "I"}),
            ("F", 1, {"point": True}), ("F", 1, {"ranges": [[0, 21]]}),
            ("F", 1, {"left": 3, "right": 2}), ("R", 1, {"point": 8}),
            ("R", 1, {"ranges": [[8, 8], [10, 12]]}), ("R", 1, {"call": "J"}),
            ("R", 1, {"native": [9, 9]}), ("R", 1, {"source": "none"}),
            ("R", 1, {"ranges": [[8, 10], [10, 12]]}),
        ):
            with self.subTest(stage=stage, index=index, patch=patch):
                reads = copy.deepcopy(dict(E=self.base[0], F=self.f[0], R=self.r[0]))
                reads[stage]["events"][index].update(patch)
                with self.assertRaises(ValueError):
                    recovery.stage_calls(reads, 20)

    def test_calibration_output(self):
        for read in (self.truth[0], self.base[0], self.f[0], self.r[0]):
            read["strand"] = "-"
        f = self.f[0]["events"][1]
        r = self.r[0]["events"][1]
        f["raw_ranges"] = [[8, 9], [11, 12]]
        r.update(original_ranges=copy.deepcopy(f["ranges"]), margin=1,
                 ranges=[[7, 10], [11, 13]], raw_ranges=[[7, 9], [10, 13]])
        self.run_eval()
        row = next(row for row in self.rows("details")
                   if row["stage"] == "R" and row["truth_index"] == "2")
        self.assertEqual((row["width"], row["interval_hit"]), ("7", "1"))
        r["raw_ranges"] = copy.deepcopy(r["ranges"])
        with self.assertRaisesRegex(ValueError, "raw_ranges"):
            recovery.stage_calls(dict(E=self.base[0], F=self.f[0], R=self.r[0]), 20)

    def test_invalid_calibration_metadata(self):
        for patch in (
            {"original_ranges": [[8, 12]]},
            {"original_ranges": [[8, True]]},
            {"raw_ranges": [[7, 12]]},
            {"margin": -1}, {"margin": True}, {"margin": 1.5},
            {"calibration_method": "other"}, {"range_note": "other"}, {"calibration": {}},
        ):
            with self.subTest(patch=patch):
                r = copy.deepcopy(self.r[0])
                r["events"][1].update(patch)
                with self.assertRaises(ValueError):
                    recovery.stage_calls(dict(E=self.base[0], F=self.f[0], R=r), 20)

    def test_extra_candidates(self):
        for f_extras, r_extras in (
            ([dict(point=10, call="J")], [dict(point=10, call="J")]),
            ([dict(point=10, call="U")], []),
            ([dict(point=10, call="U")], [dict(point=11, call="U")]),
        ):
            with self.subTest(f=f_extras, r=r_extras):
                reads = copy.deepcopy(dict(E=self.base[0], F=self.f[0], R=self.r[0]))
                reads["F"]["extra_candidates"] = f_extras
                reads["R"]["extra_candidates"] = r_extras
                with self.assertRaises(ValueError):
                    recovery.stage_calls(reads, 20)

    def test_hidden_i_to_j_audit(self):
        self.truth[0]["events"][0]["hidden"] = True
        self.run_eval(False)
        audit = next(row for row in self.rows("audit")
                     if row["quality"] == "ALL" and row["stage"] == "F")
        self.assertEqual((audit["hidden_issued"], audit["stable_i_to_j"]), ("2", "0"))

    def test_bad_ids(self):
        for rows in (self.f[:1], self.f + self.f[:1], self.f + [dict(self.f[0], id="other")]):
            with self.subTest(ids=[row["id"] for row in rows]):
                with self.assertRaises(ValueError):
                    recovery.evaluate(self.write("truth", self.truth),
                                      self.write("base", self.base),
                                      self.write("f", rows), self.root / "out")
                self.assertFalse((self.root / "out").exists())

    def test_ambiguous_pair(self):
        self.truth[0]["events"].insert(0, copy.deepcopy(self.truth[0]["events"][0]))
        self.run_eval(False)
        interior = [r for r in self.rows("details") if r["stage"] == "F"
                    and r["truth_type"] == "I" and r["hidden"] == "0"]
        self.assertEqual(len(interior), 2)
        self.assertEqual([r["stable"] for r in interior], ["0", "0"])
        self.assertEqual(sum(int(r["issued"]) for r in interior), 1)
        audit = next(r for r in self.rows("audit")
                     if r["quality"] == "ALL" and r["stage"] == "F")
        self.assertEqual(audit["stable_i_to_j"], "0")


if __name__ == "__main__":
    unittest.main()
