"""Regression tests for bridge path matching, localization and transition audits."""

import copy
import csv
import gzip
import json
import sys
import tempfile
import unittest
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import Mock


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import bp_bridge_eval as bridge


def truth_event(left, right, clean, cut, hidden=False):
    return dict(left=left, right=right, generating_type="J", clean_cut=clean, cut=cut,
                native=[clean, clean], equivalent_clean=[clean, clean],
                equivalent_oriented=[[cut, cut]], hidden=hidden)


def prediction(left, right, point=None, call="U"):
    return dict(left=left, right=right, point=point, native=None,
                ranges=[] if point is None else [[point, point]], call=call, source="test")


def read(events):
    return dict(id="r", state="D", strand="+", events=events)


class BridgeTests(unittest.TestCase):
    def test_short_cutoffs(self):
        for gap in (20, 21, 40, 41, 60, 61):
            events = [truth_event("A", "B", 10, 10),
                      truth_event("B", "A", 10 + gap, 11)]
            for hidden in (False, True):
                events[1]["hidden"] = hidden
                groups, minimum, any_hidden = bridge.read_groups(dict(events=events, loss="deletion"))
                self.assertEqual(minimum, gap)
                self.assertEqual(any_hidden, hidden)
                for cutoff in (20, 40, 60):
                    self.assertEqual(f"short{cutoff}" in groups, gap <= cutoff)
                self.assertEqual("middle41_60" in groups, 41 <= gap <= 60)
                self.assertEqual("short60_visible" in groups, gap <= 60 and not hidden)
                self.assertEqual("short60_hidden" in groups, gap <= 60 and hidden)
                self.assertEqual("return_short60" in groups, gap <= 60)

    def test_repeated_direction_and_reports(self):
        events = [truth_event("A", "B", 10, 10), truth_event("B", "A", 30, 20, True),
                  truth_event("A", "B", 70, 40)]
        truth = dict(id="r", template_id="t", error="high", loss="deletion",
                     strand="+", length=100, events=events)
        negative = dict(truth, id="negative", events=[])
        first = prediction("A", "B", 10, "J")
        base = read([first])
        joint = read([first, prediction("B", "A"), prediction("A", "B")])
        local = read([first, prediction("B", "A", 20), prediction("A", "B", 40)])
        empty = dict(read([]), id="negative", state="N")
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            def write(name, rows):
                path = folder / name
                opener = gzip.open if name.endswith(".gz") else open
                with opener(path, "wt", encoding="utf-8") as stream:
                    for row in rows:
                        stream.write(json.dumps(row) + "\n")
                return path

            out = folder / "out"
            bridge.evaluate(write("t", [negative, truth]), write("b.gz", [base, empty]),
                            write("j", [empty, joint]), write("l.gz", [local, empty]), out)

            def table(name):
                with (out / name).open(encoding="utf-8", newline="") as stream:
                    return list(csv.DictReader(stream, delimiter="\t"))

            rows = table("details.tsv")
            self.assertEqual(list(rows[0]), bridge.pe.DETAIL)
            base_rows = [row for row in rows if row["stage"] == "B"]
            self.assertEqual(sum(int(row["matched"]) for row in base_rows), 1)
            self.assertTrue(all(row["stable"] == "0" for row in base_rows))
            local_rows = [row for row in rows if row["stage"] == "L"]
            self.assertEqual([row["pred_index"] for row in local_rows], ["1", "2", "3"])
            self.assertEqual([row["stable"] for row in local_rows], ["1"] * 3)
            paths = [row for row in table("paths.tsv") if row["id"] == "r"]
            self.assertEqual([row["path_exact"] for row in paths], ["0", "1", "1"])
            self.assertEqual([row["hidden_issued"] for row in paths], ["0", "0", "1"])
            summaries = [r for r in table("summary.tsv") if r["quality"] == "ALL" and r["stage"] == "L"]
            self.assertEqual([(r["n"], r["hit"]) for r in summaries if r["stratum"] == "short60_hidden"], [("2", "2")])
            changes = [r for r in table("paths_summary.tsv") if r["quality"] == "ALL" and r["stratum"] == "all"]
            self.assertEqual([r["wrong_to_correct"] for r in changes], ["0", "1", "0"])

    def test_reject_unsafe_changes(self):
        saved = prediction("A", "B", 10, "I")
        joint = read([saved, prediction("B", "A")])
        for call, ranges in (("J", [[20, 20]]), ("U", [[18, 23]])):
            new = prediction("B", "A", 20, call)
            new["ranges"] = ranges
            with self.subTest(call=call), self.assertRaises(ValueError):
                bridge.check_transition(joint, read([saved, new]), "localized", "clean")
        for key, value in (("call", "U"), ("ranges", [[9, 11]]), ("source", "edited")):
            altered = copy.deepcopy(joint)
            altered["events"][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                bridge.check_transition(joint, altered, "localized", "low")
        with self.assertRaises(ValueError):
            bridge.check_transition(read([]), read([prediction("A", "B", 10)]), "joint", "high")
        with self.assertRaises(ValueError):
            bridge.check_transition(joint, read([saved]), "localized", "high")

    def test_joint_refines_unlocated_spans_around_anchor(self):
        saved = prediction("C", "D", 10, "I")
        old = read([prediction("A", "C"), saved, prediction("D", "E")])
        pairs = [("X", "Y"), ("A", "X"), ("Q", "R"), ("A", "B"), ("B", "C"),
                 ("Q", "R")]
        new = [prediction(left, right) for left, right in pairs]
        new += [saved, prediction("X", "Y"), prediction("D", "F"),
                prediction("F", "E"), prediction("Y", "Z")]
        bridge.check_transition(old, read(new), "joint", "high")

    def test_joint_rejects_broken_incomplete_or_overlapping_spans(self):
        cases = (
            ([("A", "C")], [("A", "B"), ("X", "Y"), ("B", "C")]),
            ([("A", "C")], [("A", "B"), ("B", "D")]),
            ([("A", "C"), ("B", "D")], [("A", "B"), ("B", "C"), ("C", "D")]),
        )
        for before, after in cases:
            old = read([prediction(*pair) for pair in before])
            new = read([prediction(*pair) for pair in after])
            with self.subTest(before=before, after=after), self.assertRaises(ValueError):
                bridge.check_transition(old, new, "joint", "high")

    def test_joint_cannot_use_located_anchor_inside_replacement(self):
        saved = prediction("B", "X", 10, "I")
        old = read([prediction("A", "C"), saved])
        new = read([prediction("A", "B"), saved, prediction("X", "C")])
        with self.assertRaises(ValueError):
            bridge.check_transition(old, new, "joint", "high")

    def test_reassignment_to_visible_interior_is_rejected(self):
        events = [truth_event("A", "B", 10, 10), truth_event("B", "A", 20, 20),
                  truth_event("A", "B", 30, 30)]
        truth = dict(id="r", template_id="t", error="high", loss="none",
                     length=100, strand="+", events=events)
        called = prediction("A", "B", 10, "J")
        base = read([called])
        old = bridge.match(base, truth)[0]
        target = 2 - old
        events[target]["generating_type"] = "I"
        pred = [prediction(e["left"], e["right"]) for e in events]
        pred[target] = called
        joint = read(pred)
        with self.assertRaisesRegex(ValueError, f"newly scored visible I->J.*truth index {target + 1}"):
            bridge.evaluate_read(truth, dict(B=base, J=joint, L=joint), Mock(), Mock(),
                                 defaultdict(bridge.pe.Summary), defaultdict(Counter))


if __name__ == "__main__":
    unittest.main()
