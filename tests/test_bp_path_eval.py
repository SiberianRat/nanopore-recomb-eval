import csv
import json
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import bp_path_eval as evaluator


def prediction(left, right, cut=None, call="U"):
    return dict(left=left, right=right, point=cut, call=call,
                ranges=[] if cut is None else [[cut, cut]],
                native=None if cut is None else [cut, cut], source="fixture")


def truth_event(left, right, cut, kind, hidden=False):
    return dict(left=left, right=right, cut=cut, clean_cut=cut, generating_type=kind,
                equivalent_clean=[cut, cut], equivalent_oriented=[[cut, cut]],
                native=[cut, cut], hidden=hidden)


class PathEvaluationTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.truth = dict(id="read1", template_id="t", error="low", loss="none", length=100,
                          strand="-", events=[truth_event("A", "B", 10, "J"),
                                              truth_event("B", "A", 20, "I", hidden=True),
                                              truth_event("A", "B", 30, "J")])
        self.old = prediction("A", "B", 10, "J")
        self.base = dict(id="read1", strand="-", state="D", events=[self.old])

    def run_eval(self, base, path, local, name="out"):
        for filename, row in (("truth", self.truth), ("R", base), ("A", path), ("B", local)):
            (self.root / filename).write_text(json.dumps(row) + "\n", encoding="utf-8")
        out = self.root / name
        evaluator.evaluate(self.root / "truth", self.root / "R",
                           self.root / "A", self.root / "B",
                           out)
        return out

    def rows(self, out, table):
        with (out / (table + ".tsv")).open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream, delimiter="\t"))

    def test_inserted_repeated_path(self):
        path = deepcopy(self.base)
        path["events"] += [prediction("B", "A"), prediction("A", "B", 30)]
        local = deepcopy(path)
        local["events"][1] = prediction("B", "A", 20)
        out = self.run_eval(self.base, path, local)
        rows = self.rows(out, "details")
        base = [r for r in rows if r["stage"] == "R" and r["matched"] == "1"]
        self.assertEqual([r["stable"] for r in base], ["0"])
        b = [r for r in rows if r["stage"] == "B"]
        self.assertEqual([r["pred_index"] for r in b], ["1", "2", "3"])
        self.assertEqual([r["stable"] for r in b], ["1", "1", "1"])
        summary = {(r["stage"], r["stratum"]): r for r in self.rows(out, "summary")
                   if r["quality"] == "low"}
        self.assertEqual(summary["B", "all"]["n"], "2")
        self.assertEqual(summary["B", "triple"]["exact_rate"], "1.0")
        self.assertEqual(summary["A", "hidden"]["issued"], "0")
        self.assertEqual(summary["B", "hidden"]["native_exact"], "1")
        audit = {r["stage"]: r for r in self.rows(out, "audit")
                 if r["quality"] == "ALL"}
        self.assertEqual([audit[s]["multi_exact"] for s in evaluator.STAGES], ["0", "1", "1"])
        self.assertEqual(audit["B"]["hidden_issued"], "1")

    def test_widening_and_new_points(self):
        for name, field, value in (("widen", "ranges", [[9, 10]]),
                                   ("wide", "ranges", [[17, 19], [21, 23]]),
                                   ("overlap", "ranges", [[19, 20], [20, 21]]),
                                   ("classified", "call", "I")):
            with self.subTest(name=name):
                path = deepcopy(self.base)
                if name != "widen":
                    path["events"].append(prediction("B", "A", 20))
                path["events"][-1][field] = value
                with self.assertRaises(ValueError):
                    self.run_eval(self.base, path, path, name)
                self.assertTrue((self.root / "R").exists())
                self.assertFalse((self.root / name).exists())

    def test_i_to_j_remapping_is_rejected_at_each_stage(self):
        for event in self.truth["events"]:
            event["generating_type"] = "I"
        original = evaluator.match(self.base, self.truth)[0]
        path = deepcopy(self.base)
        other = prediction("A", "B", 30)
        middle = prediction("B", "A", 20)
        path["events"] = ([other, middle, self.old] if original == 0
                          else [self.old, middle, other])
        for name, a in (("path", path), ("local", self.base)):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "visible I->J"):
                self.run_eval(self.base, a, path, name)
            self.assertFalse((self.root / name).exists())


if __name__ == "__main__":
    unittest.main()
