"""Local evidence tests with known oriented read and donor coordinates."""

import random
import unittest
from types import SimpleNamespace

import numpy as np

from recomb_eval import bp_evidence


class BreakpointEvidenceTests(unittest.TestCase):
    def setUp(self):
        rng = random.Random(731)
        bases = b"ACGT"
        self.left = bytes(rng.choice(bases) for _ in range(80))
        right = bytearray(rng.choice(bases.replace(bytes([c]), b"")) for c in self.left)
        # Both pure controls match both anchors, so the ends alone cannot decide.
        right[:12] = self.left[:12]
        right[64:] = self.left[64:]
        self.right = bytes(right)
        self.slots = ((0, 38), (38, 80))
        self.refs = {k: SimpleNamespace(full_seq=s, split_coords=self.slots)
                     for k, s in (("L", self.left), ("R", self.right))}
        self.hit = dict(left="L", right="R", a=6, b=70, u=6, v=70)

    def call(self, seq, *, qual=None, hit=None, joins=()):
        return bp_evidence.infer(seq, qual if qual is not None else b"9" * len(seq),
                                 self.refs, self.hit if hit is None else hit, joins)

    def test_boundary_and_interior(self):
        for cut in (38, 43):
            with self.subTest(cut=cut):
                seq = self.left[:cut] + self.right[cut:]
                qual = b"9" * (cut - 3) + b"." * 6 + b"9" * (len(seq) - cut - 3)
                result = self.call(seq, qual=qual)
                self.assertIsNotNone(result)
                self.assertEqual(set(result), {"point", "ranges", "native", "mass", "reason"})
                self.assertEqual(result["point"], cut)
                self.assertEqual(result["native"], [cut, cut])
                (lo, hi), = result["ranges"]
                self.assertTrue(lo <= cut <= hi and hi - lo + 1 <= 5)
                self.assertTrue(0.975 <= result["mass"] <= 1)

    def test_pure_donors_with_and_without_deletion(self):
        for seq in (self.left, self.right):
            self.assertIsNone(self.call(seq))
            self.assertIsNone(self.call(seq[:23] + seq[34:], hit=dict(self.hit, b=59)))

    def test_shared_sequence_and_weak_observations(self):
        seq = self.left[:38] + self.right[38:]
        self.assertIsNone(self.call(seq, qual=b"9" * 12 + b"!" * 52 + b"9" * 16))
        shared = self.right[:28] + self.left[28:49] + self.right[49:]
        self.refs["R"] = SimpleNamespace(full_seq=shared, split_coords=self.slots)
        self.assertIsNone(self.call(self.left[:38] + shared[38:]))

    def test_join_guard_covers_interval_edges(self):
        seq = self.left[:38] + self.right[38:]
        result = self.call(seq)
        self.assertIsNotNone(result)
        (lo, hi), = result["ranges"]
        for join in (lo - 4, hi + 4):
            self.assertIsNone(self.call(seq, joins=[join]))
        self.assertEqual(self.call(seq, joins=[lo - 5, hi + 5]), result)

    def test_unreported_deletion_near_and_far(self):
        seq = self.left[:38] + self.right[38:]
        hit = dict(self.hit, b=60)
        self.assertIsNone(self.call(seq[:27] + seq[37:], hit=hit))
        result = self.call(seq[:16] + seq[26:], hit=hit)
        self.assertIsNotNone(result)
        self.assertEqual((result["point"], result["native"]), (28, [38, 38]))

    def test_fragmented_gap_uses_read_coordinates(self):
        trace = [(0, 0, 8, "="), (8, 8, 3, "D"), (8, 11, 3, "="),
                 (11, 14, 3, "D"), (11, 17, 4, "="), (15, 21, 2, "D")]
        self.assertTrue(bp_evidence._near_gap(trace, 15, 16))
        self.assertFalse(bp_evidence._near_gap(trace, 24, 25))
        self.assertFalse(bp_evidence._near_gap(trace[:-1] + [(15, 21, 1, "D")], 15, 16))

    def test_projected_gap_on_either_arm(self):
        obs = b"ACGTTGCCATGAGTCA"
        q = b"9" * len(obs)
        for join, expected in ((2, False), (14, True)):
            native = obs[:join] + b"TTTTTTTT" + obs[join:]
            with self.subTest(join=join):
                self.assertEqual(bp_evidence._projected_gap(obs, q, native, 12, 16), expected)
                self.assertEqual(bp_evidence._projected_gap(obs[::-1], q[::-1],
                                                           native[::-1], 0, 4), expected)

    def test_invalid_anchors_and_missing_candidates(self):
        seq = self.left[:38] + self.right[38:]
        for changes in (dict(a=70), dict(u=-1), dict(v=81)):
            self.assertIsNone(self.call(seq, hit=dict(self.hit, **changes)))
        self.refs["R"].split_coords = ()
        self.refs["L"].split_coords = ()
        self.assertIsNone(self.call(seq))

    def test_shortest_map_interval(self):
        self.assertEqual(bp_evidence._interval(np.array([0.015, 0.48, 0.50, 0.005]), 2)[:2], (1, 2))
        self.assertIsNone(bp_evidence._interval(np.array([1 / 6] * 6), 0))


if __name__ == "__main__":
    unittest.main()
