"""Conditional interval review with controlled lattice traces."""

import copy
import json
import random
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from recomb_eval.bp_window import WindowReview


class WindowReviewTests(unittest.TestCase):
    def setUp(self):
        rng = random.Random(47)
        self.left = bytes(rng.choice(b"ACGT") for _ in range(112))
        swap = bytes.maketrans(b"ACGT", b"CGTA")
        self.right = self.left[:51].translate(swap) + self.left[51:60] + self.left[60:].translate(swap)
        refs = [SimpleNamespace(construct_id=n, full_seq=s, split_coords=[(i, i + 28) for i in range(0, 112, 28)])
                for n, s in (("a", self.left), ("b", self.right))]
        self.engine = WindowReview(refs)
        self.old = dict(left="a", right="b", call="U", point=None, ranges=[], native=None)
        self.base = dict(id="r", state="D", strand="+", events=[self.old])
        self.core = self.left[:55] + self.right[55:]

    def run_review(self, reverse=False, joins=()):
        oriented = b"G" * 11 + self.core + b"T" * 17
        strand = "-" if reverse else "+"
        self.base["strand"] = strand
        raw = oriented.translate(bytes.maketrans(b"ACGT", b"TGCA"))[::-1] if reverse else oriented
        qualities = b"!" * 11 + b"I" * len(self.core) + b"#" * 17
        read = SimpleNamespace(read_id=b"r", sequence=raw, quality=qualities[::-1] if reverse else qualities)
        qc = dict(id="r", strand=strand, route="keep", allow_location="1", read_length=str(len(raw)),
                  lo="11", hi=str(11 + len(self.core)))
        calls = []

        def solve(s, q, refs, panel, penalty):
            off = 0 if s == self.core else 11
            self.assertEqual(s, self.core if off == 0 else oriented)
            self.assertEqual(q, b"I" * len(s) if off == 0 else qualities)
            self.assertEqual(panel, ["a", "b"])
            calls.append((off, penalty))
            edge = dict(left="a", right="b", point=55 + off, native=[55, 55])
            return dict(cost=1, donors=panel, events=[edge], joins=[j + off for j in joins if penalty == 9])

        before = copy.deepcopy(self.base)
        with patch("recomb_eval.bp_window._solve", side_effect=solve):
            result = self.engine.review(self.base, read, qc)
        self.assertEqual(before, self.base)
        self.assertEqual(calls, [(11, 6), (11, 9), (0, 6), (0, 9)])
        json.dumps(result, allow_nan=False)
        return result["events"][0]

    def test_alias_votes_and_reflection(self):
        for reverse in (False, True):
            with self.subTest(reverse=reverse):
                item = self.run_review(reverse)
                self.assertEqual(item["status"], "candidate", item)
                self.assertGreaterEqual(item["votes"], 2)
                self.assertGreaterEqual(item["gain"], 3)
                self.assertGreaterEqual(item["mass"], .95)
                self.assertEqual(item["alias"], [51, 60])
                points = {p for a, b in item["ranges"] for p in range(a, b + 1)}
                self.assertTrue(set(range(62, 72)) <= points)
                self.assertIn(item["point"], points)
                self.assertEqual(item["q"], 40)
                raw = item["raw_ranges"]
                self.assertEqual({p for a, b in raw for p in range(a, b + 1)},
                                 {140 - p if reverse else p for p in points})

    def test_second_trace_gap(self):
        item = self.run_review(joins=(61,))
        self.assertEqual(item["status"], "near_gap")
        for key in ("core_trace", "raw_trace"):
            self.assertEqual([t["joins"] for t in item[key]], [[], [72]])
            self.assertEqual(item[key][0]["point"], 66)
            self.assertEqual(item[key][0]["alias"], [51, 60])

    def test_partial_crop_and_existing_event(self):
        self.base["events"].append(dict(self.old, call="I", point=80, native=[80, 80], ranges=[[79, 81]]))
        read = SimpleNamespace(read_id="r", sequence=self.core, quality=b"I" * len(self.core))
        qc = dict(id="r", route="keep", allow_location="1", strand="+", lo="3", read_length="112")
        with patch("recomb_eval.bp_window._solve") as solve:
            result = self.engine.review(self.base, read, qc)
            solve.assert_not_called()
        self.assertEqual([(e["index"], e["status"]) for e in result["events"]],
                         [(0, "invalid_bounds"), (1, "existing_event")])

    def test_strict_coordinates(self):
        strict = dict(point=54, native=[53, 53], ranges=[[53, 55]])
        with patch.object(self.engine, "_consensus", return_value=(strict, [.99, .99])):
            item = self.run_review(reverse=True)
        self.assertEqual(item["strict"], dict(point=65, native=[53, 53], ranges=[[64, 66]]))
