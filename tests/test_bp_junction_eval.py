import csv
import gzip
import json
import tempfile
import unittest
from pathlib import Path

from scripts import bp_junction_eval as bp


def truth(key):
    event = dict(left="A", right="B", generating_type="J", slot=2, cut=4, hidden=False,
                 clean_cut=50, equivalent_clean=[49, 51], native=[30, 70],
                 equivalent_oriented=[[2, 2], [4, 5]], signed_offset=0)
    return dict(id=key, template_id="τ", strand="+", error="low", length=8,
                loss="none", kind="switch", events=[event])


def prediction(key):
    branch = dict(point=4, ranges=[[4, 4]], native=[30, 70], call="J", raw_call="J",
                  map_j=True, junctions=[1], j_mass=0.8, equiv=[30, 30], delta=0)
    prior = dict(branch, native=[31, 71], point=5, ranges=[[5, 5]])
    event = dict(left="A", right="B", point=2, ranges=[[0, 2], [6, 8]],
                 cut_sets_95=[[0, 3], [4, 8]], details={"classification": "both"},
                 junction_review=dict(neutral=branch, prior=prior, guarded=branch.copy(), reverted=True))
    return dict(id=key, state="D", strand="+", events=[event])


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def run_eval(self, targets, calls, compressed=False):
        for name, rows in (("t", targets), ("p", calls)):
            (self.root / name).write_text("".join(json.dumps(r) + "\n" for r in rows),
                                          encoding="utf-8")
        out = self.root / "out"
        pred_path = self.root / "p"
        if compressed:
            packed = self.root / "p.jsonl.gz"
            packed.write_bytes(gzip.compress(pred_path.read_bytes()))
            pred_path = packed
        bp.main(["--truth", str(self.root / "t"), "--pred", str(pred_path),
                 "--out", str(out)])
        def read(name):
            with (out / name).open(encoding="utf-8", newline="") as stream:
                return list(csv.DictReader(stream, delimiter="\t"))
        return tuple(read(n) for n in ("details.tsv", "summary.tsv", "audit.tsv"))

    def test_sparse_sets_native_and_guard(self):
        t = truth("x")
        p = prediction("x")
        rows, summary, _ = self.run_eval([t], [p])
        rows = {r["model"]: r for r in rows}
        raw = rows["D_raw"]
        self.assertEqual((raw["width"], raw["interval_hit"], raw["eq_covered"], raw["call"]),
                         ("6", "0", "0", "B"))
        self.assertEqual((raw["within5"], raw["exact_read"], raw["map_j"]), ("1", "0", ""))
        self.assertEqual((rows["D_cal"]["width"], rows["D_cal"]["eq_covered"]), ("9", "1"))
        self.assertEqual(rows["E"]["correct_j"], "1")
        self.assertEqual(rows["P"]["correct_j"], "0")
        self.assertEqual((rows["P"]["native_exact"], rows["P"]["native_equivalent"]), ("0", "1"))
        self.assertEqual(rows["G"]["reverted"], "1")
        self.assertEqual(rows["G"]["template_id"], "τ")
        self.assertEqual(rows["G"]["unique"], "0")
        g = next(r for r in summary if r["stratum"] == "ambiguous_J"
                 and r["quality"] == "low" and r["model"] == "G")
        self.assertEqual((g["call_J"], g["raw_J"], g["map_J"], g["correct_j"]), ("1",) * 4)
        self.assertEqual((g["width_median"], g["width_p90"]), ("1.0", "1.0"))

    def test_strand_hidden_empty_predictions_and_negative(self):
        targets = [truth(i) for i in ("reverse", "hidden", "miss", "negative")]
        targets[1]["events"][0]["hidden"] = True
        targets[-1].update(events=[], kind="deletion")
        calls = [prediction(t["id"]) for t in targets]
        calls[0]["strand"] = "-"
        calls[2].update(events=[], state="U", strand=None)
        rows, summary, audit = self.run_eval(targets, reversed(calls))
        def summary_for(stratum):
            return next(r for r in summary if r["quality"] == "ALL"
                        and r["model"] == "G" and r["stratum"] == stratum)
        visible = summary_for("all")
        self.assertEqual((visible["n"], visible["matched"], visible["issued"], visible["coverage"]),
                         ("2", "0", "0", ""))
        self.assertEqual(visible["localization"], "0.0")
        self.assertEqual(len(rows), 15)
        self.assertTrue(all(r["width"] == "" for r in rows if r["matched"] == "0"))
        hidden = summary_for("hidden")
        self.assertEqual((hidden["n"], hidden["issued"], hidden["hit"]), ("1", "1", "1"))
        a = next(r for r in audit if r["quality"] == "low")
        self.assertEqual((a["reads"], a["truth_positive"], a["detected_positive"], a["negative"]),
                         ("4", "3", "3", "1"))
        self.assertEqual(a["true_positive"], "2")
        self.assertEqual((a["events_issued"], a["unmatched_predictions_issued"], a["hidden_issued"],
                          a["false_positive"]), ("3", "2", "1", "1"))

    def test_missing_review_calibration_and_wrong_slot(self):
        t, p = truth("x"), prediction("x")
        p["events"][0].update(cut_sets_95=None)
        p["events"][0]["junction_review"].update(neutral={"unavailable": "tie"})
        p["events"][0]["junction_review"]["guarded"]["junctions"] = [2]
        rows, _, audit = self.run_eval([t], [p])
        rows = {r["model"]: r for r in rows}
        self.assertEqual(rows["E"]["review_unavailable"], "tie")
        self.assertEqual((rows["E"]["matched"], rows["E"]["issued"], rows["E"]["call"]), ("1", "0", "U"))
        self.assertEqual((rows["E"]["pred_point"], rows["E"]["correct_j"]), ("", ""))
        self.assertEqual((rows["D_cal"]["pred_point"], rows["D_cal"]["width"]), ("2", ""))
        self.assertEqual(rows["G"]["correct_j"], "0")
        self.assertEqual(audit[0]["missing_reviews"], "1")

    def test_declared_reversion_and_gzip(self):
        same, different = prediction("same"), prediction("different")
        review = same["events"][0]["junction_review"]
        review["guarded"] = review["prior"].copy()
        different["events"][0]["junction_review"]["reverted"] = False
        rows, _, _ = self.run_eval([truth("same"), truth("different")], [different, same], compressed=True)
        reverted = {r["id"]: r["reverted"] for r in rows if r["model"] == "G"}
        self.assertEqual(reverted, {"same": "1", "different": "0"})

    def test_unlocated_review(self):
        t, p = truth("x"), prediction("x")
        event = p["events"][0]
        event.update(point=None, ranges=[], cut_sets_95=[])
        with self.assertRaises(SystemExit):
            self.run_eval([t], [p])
        del event["junction_review"]
        rows, _, audit = self.run_eval([t], [p])
        self.assertEqual(audit[0]["missing_reviews"], "0")
        for row in rows:
            self.assertEqual((row["matched"], row["issued"]), ("1", "0"))
            self.assertEqual(row["review_unavailable"], "")

    def test_invalid_state_and_review_fields(self):
        t = truth("x")
        for field, value in (("state", "?"), ("call", "U"), ("raw_call", 1), ("reverted", 1)):
            p = prediction("x")
            if field == "state":
                p[field] = value
            elif field == "reverted":
                p["events"][0]["junction_review"][field] = value
            else:
                p["events"][0]["junction_review"]["prior"][field] = value
            with self.subTest(field=field), self.assertRaises(SystemExit):
                self.run_eval([t], [p])

    def test_visible_paired_effects(self):
        keys = ("up", "down", "hidden", "missing", "interior")
        targets = [truth(k) for k in keys]
        up, down, hidden, missing, interior = map(prediction, keys)
        targets[2]["events"][0]["hidden"] = True
        targets[4]["error"] = "high"
        targets[4]["events"][0]["generating_type"] = "I"
        review = up["events"][0]["junction_review"]
        review["neutral"], review["prior"] = review["prior"], review["neutral"]
        review["neutral"].update(call="B", map_j=False)
        down["events"][0]["junction_review"]["prior"].update(call="B", raw_call="I")
        missing["events"][0]["junction_review"]["guarded"] = {"unavailable": "tie"}
        self.run_eval(targets, [up, down, hidden, missing, interior])
        path = self.root / "out" / "prior_effects.tsv"
        with path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream, delimiter="\t"))
        def transitions(model, metric, quality="low", kind="J"):
            row = next(r for r in rows if r["model"] == model and r["metric"] == metric
                       and r["quality"] == quality and r["truth_type"] == kind)
            return tuple(int(row[k]) for k in
                         ("paired", "added", "lost", "unchanged0", "unchanged1"))
        for metric in ("exact_read", "interval_hit", "native_exact", "correct_j", "call_J"):
            self.assertEqual(transitions("P", metric), (2, 1, 1, 0, 0))
            self.assertEqual(transitions("G", metric, "ALL"), (2, 1, 0, 0, 1))
        self.assertEqual(transitions("P", "map_j"), (2, 1, 0, 0, 1))
        self.assertEqual(transitions("P", "raw_J"), (2, 0, 1, 0, 1))
        self.assertEqual(transitions("G", "correct_j", "high", "I"), (1, 0, 0, 1, 0))
        self.assertEqual(transitions("G", "correct_j", "low", "I"), (0, 0, 0, 0, 0))

    def test_pairing_across_optimal_alignments(self):
        repeated = truth("repeat")
        first = repeated["events"][0]
        back = dict(first, left="B", right="A")
        last = dict(first, native=[31, 71], generating_type="I", hidden=True)
        repeated["events"] = [first, back, last]
        single = prediction("repeat")
        review = single["events"][0]["junction_review"]
        review["prior"]["call"] = "B"
        review["guarded"]["call"] = "I"

        duplicate = prediction("duplicate")
        duplicate["events"].append(dict(duplicate["events"][0], point=None, ranges=[],
                                        cut_sets_95=[]))
        del duplicate["events"][1]["junction_review"]
        wrong = prediction("wrong")
        wrong["strand"] = "-"
        forced = prediction("forced")
        ab = forced["events"][0]
        forced["events"] = [dict(ab, left="B", right="A"), ab]
        calls = [single, duplicate, wrong, forced]
        targets = [repeated, truth("duplicate"), truth("wrong"), dict(repeated, id="forced")]
        self.run_eval(targets, calls)
        with (self.root / "out" / "pairing.tsv").open(encoding="utf-8", newline="") as stream:
            table = list(csv.DictReader(stream, delimiter="\t"))
        rows = {(r["id"], int(r["pred_index"])): r for r in table}
        self.assertEqual(len(table), 6)

        def check(key, index, chosen, possible, skip, stable):
            row = rows[key, index]
            self.assertEqual(row["matched_index"], chosen)
            self.assertEqual(json.loads(row["possible_indices"]), possible)
            self.assertEqual((int(row["can_skip"]), int(row["stable"]), row["quality"]),
                             (skip, stable, "low"))
            return row

        row = check("repeat", 1, "1", [1, 3], 0, 0)
        self.assertEqual(json.loads(row["truth_types"]), ["J", "I"])
        self.assertEqual(json.loads(row["hidden_flags"]), [False, True])
        self.assertEqual(json.loads(row["prior_exact_candidates"]), [3])
        self.assertEqual((row["located"], row["neutral_call"], row["prior_call"], row["guarded_call"]),
                         ("1", "J", "B", "I"))
        check("duplicate", 1, "1", [1], 1, 0)
        unlocated = check("duplicate", 2, "", [1], 1, 0)
        self.assertEqual(tuple(unlocated[k] for k in ("located", "neutral_call", "prior_call", "guarded_call")),
                         ("0", "U", "U", "U"))
        self.assertEqual(json.loads(unlocated["prior_exact_candidates"]), [])
        wrong_row = check("wrong", 1, "", [], 1, 0)
        self.assertEqual(json.loads(wrong_row["truth_types"]), [])
        check("forced", 1, "2", [2], 0, 1)
        check("forced", 2, "3", [3], 0, 1)

    def test_bad_ids_and_intervals(self):
        t, p = truth("x"), prediction("x")
        for targets, calls in (([t, t], [p]), ([t], [p, p]), ([t], []), ([], [p])):
            with self.subTest(targets=len(targets), calls=len(calls)), self.assertRaises(SystemExit):
                self.run_eval(targets, calls)
            self.assertFalse((self.root / "out").exists())
        for ranges in ([[1, 3], [3, 4]], [[0, 9]], [[3, 1]]):
            p["events"][0]["ranges"] = ranges
            with self.subTest(ranges=ranges), self.assertRaises(SystemExit):
                self.run_eval([t], [p])
            self.assertFalse((self.root / "out").exists())
