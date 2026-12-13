"""Tests for blind, stage-wise scoring of order holdouts."""

import csv
import io
import json
import sys
import unittest
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.score_walk_low import STAGES, score_stage, tables, truth_kinds


def event(kind, point, ranges, right="a"):
    return dict(left="a", right=right, kind=kind, point=point, ranges=ranges)


class WalkScoreTests(unittest.TestCase):
    def setUp(self):
        self.coords = {"a": [(i, i + 10) for i in range(0, 150, 10)]}
        self.truth = dict(id="r", kind="reorder", quality="low", strand="-", length=40,
                          blocks=[dict(donor="a", lo=x, hi=y) for x, y in [(10, 20), (25, 45), (40, 50)]],
                          events=[dict(left="a", right="a", native=[20, 25], cut=10),
                                  dict(left="a", right="a", native=[45, 40], cut=30)])
        self.kinds = truth_kinds(self.truth, self.coords)
        self.stage = dict(id="r", strand="-", selection=dict(
            source="walk_candidate", donors=["a"] * 3,
            events=[event("skip", 10, [[8, 9], [11, 12]]),
                    event("return", None, [[30, 30]])]))

    def test_repeated_pairs_and_disjoint_widths(self):
        self.assertEqual(self.kinds, ["skip", "return"])
        counts, widths = score_stage(self.stage, self.truth, self.kinds)
        self.assertEqual(widths, {4: 1, 1: 1})
        for key in ("n_names", "n_path", "n_localized", "n_exact", "n_covered", "n_covered_with_kind"):
            self.assertEqual(counts[key], 1, key)
        self.assertEqual(counts["n_complete"], 0)
        self.stage["selection"]["events"][0]["ranges"] = [[10, 10]]
        counts, _ = score_stage(self.stage, self.truth, self.kinds)
        self.assertEqual(counts["n_complete"], 1)

    def test_match_uses_pair_order_without_cut_distance(self):
        first = self.stage["selection"]["events"][0]
        first.update(point=30, ranges=[[30, 30]])
        self.stage["selection"]["events"] = [first, event("ordered", 10, [], right="b")]
        counts, _ = score_stage(self.stage, self.truth, self.kinds)
        self.assertEqual((counts["n_truth"], counts["n_matched"], counts["n_extra"]), (2, 1, 1))
        self.assertEqual(counts["n_covered"], 0)
        self.assertEqual(counts["n_exact"], 0)

    def test_wrong_or_unknown_strand(self):
        for strand in ("+", None):
            self.stage["strand"] = strand
            counts, widths = score_stage(self.stage, self.truth, self.kinds)
            self.assertEqual([counts[k] for k in ("n_names", "n_path", "n_matched", "n_complete")], [0] * 4)
            self.assertEqual((counts["n_truth"], counts["n_extra"], sum(widths.values())), (2, 2, 2))

    def formatted(self, truths, predictions):
        reads, metrics = io.StringIO(), io.StringIO()
        tables(self.coords, map(json.dumps, truths), map(json.dumps, predictions), reads, metrics)
        reads.seek(0)
        metrics.seek(0)
        return list(csv.DictReader(reads, delimiter="\t")), list(csv.DictReader(metrics, delimiter="\t"))

    def prediction(self):
        return dict(id="r", reason="globally_poor_core", **{s: deepcopy(self.stage) for s in STAGES})

    def test_base_strand_applies_only_to_inherited_calls(self):
        cases = (
            ({"base_strand": "-"}, None, True, False),
            ({"base_strand": "-"}, "+", True, False),
            ({"base_strand": "+"}, "-", False, True),
            ({"base_strand": None}, "-", False, True),
            ({}, "-", True, True),
        )
        for base, stage_strand, inherited_correct, walk_correct in cases:
            with self.subTest(base=base, stage_strand=stage_strand):
                pred = self.prediction()
                pred.update(base)
                for name in STAGES:
                    pred[name]["strand"] = stage_strand
                pred["structural"]["selection"]["source"] = "baseline"
                reads, _ = self.formatted([self.truth], [pred])
                for row in reads:
                    correct = inherited_correct if row["stage"] == "structural" else walk_correct
                    self.assertEqual(int(row["n_matched"]), 2 * correct, row["stage"])
                    self.assertEqual(int(row["n_path"]), int(correct), row["stage"])

    def test_strata_include_abstentions_and_all_emissions(self):
        pred = self.prediction()
        abstain = pred["baseline"]
        abstain.pop("strand")
        abstain["selection"].update(source="baseline", events=[], donors=[])
        reads, metrics = self.formatted([self.truth], [pred])
        self.assertEqual(len(reads), len(STAGES))
        by_key = {(r["stage"], r["kind"], r["quality"]): r for r in metrics}
        for group in ("reorder", "complex", "globally_poor_core", "all"):
            for q in ("low", "all"):
                row = by_key["baseline", group, q]
                self.assertEqual([row[k] for k in ("n_reads", "n_truth", "n_path", "n_all_emitted")],
                                 ["1", "2", "0", "0"])
        row = by_key["extended", "all", "all"]
        self.assertEqual([row[k] for k in ("n_all_emitted", "width_mean", "width_median")],
                         ["2", "2.5", "2.5"])

    def test_fail_closed_on_ids_or_lengths(self):
        pred = self.prediction()
        for truths, preds in (([self.truth] * 2, [pred] * 2), ([self.truth], []), ([], [pred])):
            with self.assertRaises(ValueError):
                self.formatted(truths, preds)
        for patch in ({"id": "s"}, {"length": 41}):
            rows = deepcopy(pred)
            rows["local"].update(patch)
            with self.assertRaises(ValueError):
                self.formatted([self.truth], [rows])

    def test_invalid_ranges_even_when_unmatched(self):
        self.stage["strand"] = "+"
        for ranges in ([[9, 7]], [[0, 5], [5, 8]], [[0, 41]], [[True, 4]], [[3.0, 4]]):
            self.stage["selection"]["events"][0]["ranges"] = ranges
            with self.assertRaises(ValueError):
                score_stage(self.stage, self.truth, self.kinds)

    def test_missing_kind_defaults_to_ordered(self):
        self.truth["events"][0]["native"] = [20, 20]
        del self.stage["selection"]["events"][0]["kind"]
        counts, _ = score_stage(self.stage, self.truth,
                                truth_kinds(self.truth, self.coords))
        self.assertEqual(counts["n_path"], 1)
        self.stage["selection"]["events"][1]["kind"] = "unknown"
        counts, _ = score_stage(self.stage, self.truth, truth_kinds(self.truth, self.coords))
        self.assertEqual(counts["n_names"], 1)
        self.assertEqual(counts["n_path"], 0)
        self.assertEqual(counts["n_covered"], 1)
        self.assertEqual(counts["n_covered_with_kind"], 0)


if __name__ == "__main__":
    unittest.main()
