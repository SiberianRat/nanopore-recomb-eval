import json
import unittest
from unittest.mock import patch

import edlib

from recomb_eval import bp_compete as bp


A = b"ACGTTAGC"
B = b"GCAATCGA"
C = b"TGTACGCT"
D = b"ACCGTCGA"


def candidate(kind, template, parents=("a",), left=None, right=None):
    return dict(kind=kind, template=template, parents=parents, left=left, right=right)


class CompeteInferenceTests(unittest.TestCase):
    def run_case(self, seq, rows, refs=None, qual=None):
        if refs is None:
            refs = {"a": (A, B), "b": (C, D)}
        if qual is None:
            qual = b"I" * len(seq)

        def score(read, qualities, template, profile, drift):
            self.assertEqual((read, qualities), (seq, qual))
            self.assertLessEqual(drift, bp.MAX_DRIFT)
            return -8.0 * edlib.align(read, template, mode="NW")["editDistance"], 0.0

        with patch.object(bp, "generate", return_value=rows) as gen, \
                patch.object(bp, "score_single_parent_hmm", side_effect=score) as hmm:
            results = bp.infer_stages(seq, qual, refs, profile=object())
            gen.assert_called_once()
            self.assertEqual(hmm.call_count, results["full"]["counts"]["scored"])
            json.dumps(results, allow_nan=False)
            for r in results.values():
                self.assertFalse(any("template" in entry for entry in r["compatible"]))
            return results["full"]

    def test_boundary_and_low_quality(self):
        seq = A + D
        rows = [candidate("single", A+B), candidate("junction", seq, ("a", "b"), 8, 8)]
        self.assertEqual(self.run_case(seq, rows)["call"], "junction")
        self.assertEqual(self.run_case(seq, rows, qual=b"&"*16)["call"], "unknown")

    def test_shift_across_boundary(self):
        tail = b"GCCGTCGA"
        seq = A + tail
        rows = [candidate("single", A+B), candidate("internal", seq, ("a", "b"), 9, 9)]
        r = self.run_case(seq, rows, {"a": (A, B), "b": (C, tail)})
        self.assertEqual((r["call"], r["source"]), ("ambiguous", "cross"))
        # Both tails start GC; the third bases differ.
        self.assertEqual(r["ranges"], [[8, 10, 8, 10]])
        self.assertEqual(set(r["possible"]), {"internal", "junction"})

    def test_identical_and_duplicate_donors(self):
        seq = A+B
        a = candidate("single", seq)
        r = self.run_case(seq, [a, a, candidate("single", seq, ("b",))],
                          {"a": (A, B), "b": (A, B)})
        self.assertEqual(r["counts"]["scored"], 1)
        self.assertEqual((r["call"], r["parents"]), ("ambiguous", []))

    def test_deletion_shift(self):
        seq = A+B
        native = A+b"GG"+B
        r = self.run_case(seq, [candidate("single", native),
                                candidate("deletion", seq, ("a",), 8, 10)],
                          {"a": (native,)})
        self.assertEqual(r["call"], "deletion")
        self.assertEqual(r["ranges"], [[8, 9, 10, 11]])

    def test_candidate_variant_and_near_switch(self):
        seq = A+b"ACAATCGA"
        single = candidate("single", A+B)
        r = self.run_case(seq, [single])
        self.assertEqual((r["call"], r["variant_sites"]), ("variant", [8]))
        self.assertEqual(set(r["possible"]), {"single", "variant"})
        r = self.run_case(seq, [single, candidate("junction", seq, ("a", "b"), 8, 8)],
                          {"a": (A, B), "b": (C, seq[8:])})
        self.assertEqual((r["call"], r["source"]), ("ambiguous", "uncertain"))

    def test_internal_one_edit_from_junction(self):
        seq = A+B[:1]+D[1:]
        rows = [candidate("single", A+B), candidate("junction", A+D, ("a", "b"), 8, 8),
                candidate("internal", seq, ("a", "b"), 9, 9)]
        r = self.run_case(seq, rows)
        self.assertEqual((r["call"], r["source"]), ("ambiguous", "cross"))
        self.assertIn("junction+variant", r["possible"])
