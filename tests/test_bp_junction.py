import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from recomb_eval import bp_joint, bp_junction as junction


class JunctionTests(unittest.TestCase):
    def test_full_hybrid_equivalence(self):
        left, right = b"ACGTAC", b"TTCGTAG"
        for x in range(len(left) + 1):
            for y in range(len(right) + 1):
                hybrid = left[:x] + right[y:]
                cuts = [u for u in range(len(left) + 1)
                        if 0 <= u + y - x <= len(right)
                        and left[:u] + right[u + y - x:] == hybrid]
                self.assertEqual(junction.equivalent(left, right, x, y), (cuts[0], cuts[-1]))
                self.assertEqual(cuts, list(range(cuts[0], cuts[-1] + 1)))
        for x, y in ((-1, 0), (0, -1), (7, 0), (0, 8)):
            with self.assertRaises(ValueError):
                junction.equivalent(left, right, x, y)

    def test_class_evidence_and_read_projection(self):
        joint = np.log(np.array([[3., 3., 2.], [1., 9., 6.]])) - 2000
        log_mass = junction._evidence(joint, np.array([0, 0, 1]))
        mass = np.exp(log_mass - log_mass.max())
        mass /= mass.sum()
        np.testing.assert_allclose(mass, [.25, .25, .5])
        np.testing.assert_allclose(joint.sum(axis=0), 1.)
        np.testing.assert_allclose(joint @ mass, [.375, .625])

    def test_candidate_union(self):
        left = SimpleNamespace(split_coords=((0, 7), (7, 14), (14, 20)))
        right = SimpleNamespace(split_coords=((0, 11), (11, 14), (14, 19)))
        with patch.object(junction.local, "_homology",
                          side_effect=ValueError("no_homologous_cuts_between_anchors")):
            pairs = junction._pairs(left, right, 1, 3, (0, 20), (0, 19), 4, 16)
        self.assertEqual(pairs, sorted(set(pairs)))
        self.assertTrue({(5, 7), (5, 8), (5, 9), (7, 11), (14, 14)}.issubset(pairs))
        self.assertTrue(all(4 <= x <= 20 and 0 <= y <= 16 for x, y in pairs))
        self.assertNotIn((7, 14), pairs)

    def test_support_with_alias_outside_candidates(self):
        boundaries = {(2, 3): 1}
        for pair, raw in (((2, 3), "J"), ((1, 2), "I")):
            pairs = [pair]
            spans, member, hj, hi = junction._classes(b"AAAA", b"AAAAA", pairs, boundaries)
            result, mixed = junction._summary(
                np.zeros(1), np.ones((1, 1)), 0, pairs, boundaries,
                np.array([pair in boundaries]), spans, member, hj, hi)
            self.assertEqual((result["raw_call"], result["call"]), (raw, "B"))
            self.assertEqual(result["equiv"], [0, 4])
            self.assertTrue(mixed)

    def setUp(self):
        full = b"ACGTACGT"
        ref = SimpleNamespace(full_seq=full, fragments=(full[:4], full[4:]),
                              split_coords=((0, 4), (4, 8)))
        self.parents = {"a": ref, "b": ref}
        self.seq, self.qual = full, b"I" * 8
        self.left = dict(slot=1, parent="a", lo=0, hi=4, d=0, second=4)
        self.right = dict(slot=2, parent="b", lo=4, hi=8, d=0, second=4)

    def test_strong_prior_and_baseline(self):
        def event(losses=()):
            return bp_joint._event(self.seq, self.qual, "+", self.parents,
                                   self.left, self.right, losses, {})

        with patch.object(bp_joint, "_JUNCTION_ODDS", None):
            baseline = event()
            self.assertIsNotNone(baseline["point"])
            self.assertNotIn("junction_review", baseline)
            bp_joint._init(self.parents, junction_odds=100)
            annotated = event()
            result = annotated.pop("junction_review")
            self.assertEqual(annotated, baseline)
            self.assertNotIn("junction_review", event([dict(join=4, length=12)]))
            bp_joint._init(self.parents)
            self.assertEqual(event(), baseline)
        neutral, prior = result["neutral"], result["prior"]
        self.assertEqual(neutral["native"], [3, 3])
        self.assertFalse(neutral["map_j"])
        self.assertAlmostEqual(neutral["j_mass"], .25)
        self.assertEqual(neutral["junctions"], [1])
        self.assertEqual(prior["native"], [4, 4])
        self.assertTrue(prior["map_j"])
        self.assertAlmostEqual(prior["j_mass"], 100 / 103)
        self.assertEqual((prior["raw_call"], prior["call"]), ("J", "B"))
        self.assertEqual(prior["equiv"], [0, 8])
        self.assertTrue(result["reverted"])
        self.assertEqual(result["guarded"], neutral)
        json.dumps(result, allow_nan=False)

    def test_size_limit_and_unexpected_errors(self):
        args = self.seq, self.qual, self.parents, self.left, self.right, 4
        with patch.object(junction.local, "_CELL_LIMIT", 1):
            self.assertEqual(junction.review(*args),
                             {"unavailable": "window_too_large"})
        with patch.object(junction.local, "_forward",
                          side_effect=ValueError("unexpected shape")):
            with self.assertRaisesRegex(ValueError, "unexpected shape"):
                junction.review(*args)

    def test_unambiguous_prior_map_still_requires_neutral_support(self):
        parents = {}
        for name, base in (("a", b"A"), ("b", b"C")):
            parents[name] = SimpleNamespace(full_seq=base * 8, fragments=(base * 4, base * 4),
                                            split_coords=((0, 4), (4, 8)))

        def flat(read, qual, ref):
            return np.zeros((len(read) + 1, len(ref) + 1))

        with patch.object(junction.local, "_forward", flat):
            result = junction.review(b"AAAACCCC", self.qual, parents, self.left, self.right, 100)
        self.assertEqual((result["neutral"]["call"], result["prior"]["call"]), ("B", "J"))
        self.assertEqual(result["guarded"], result["neutral"])
        self.assertTrue(result["reverted"])
