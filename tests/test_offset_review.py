import random
import unittest
from copy import deepcopy

from recomb_eval.bp_offset_review import resolve


class OffsetReviewTests(unittest.TestCase):
    def setUp(self):
        rng = random.Random(817)
        self.refs = {
            p: tuple(bytes(rng.choice(b"ACGT") for _ in range(80)) for _ in range(3))
            for p in "ABCD"
        }
        self.base = dict(source="uncertain", call="unknown", parents=[], possible=[],
                         reasons=["old"], alternatives=[], variant_candidate=False,
                         molecular_origin="unresolved")
        self.raw = dict(best_ed=13, ranges=[])
        self.p = b"".join(self.refs["A"])
        self.q = b"".join(self.refs["B"])

    def run_read(self, seq):
        before = deepcopy((self.refs, self.raw, self.base))
        result = resolve(seq, b"I" * len(seq), self.refs, self.raw, self.base)
        self.assertEqual(before, (self.refs, self.raw, self.base))
        return result

    def test_signed_offsets(self):
        for l, r in [(112, 128), (128, 112)]:
            with self.subTest(l=l, r=r):
                result = self.run_read(self.p[:l] + self.q[r:])
                self.assertEqual(result["offset_status"], "accepted", result)
                self.assertEqual(result["call"], "internal")
                self.assertEqual(result["parents"], ["A", "B"])
                self.assertEqual(result["offset_gain"], 13)
                self.assertTrue(any(a <= l <= b and c <= r <= d and l-a == r-c
                                    for a, b, c, d in result["ranges"]))

    def test_single_and_deletion(self):
        for seq in (self.p, self.p[:110] + self.p[128:]):
            result = self.run_read(seq)
            self.assertEqual(result["call"], self.base["call"])
            self.assertNotEqual(result["offset_status"], "accepted")

    def test_scope_and_baseline_protection(self):
        seq = self.p[:112] + self.q[128:]
        self.raw["scope_flags"] = ["masked"]
        self.assertEqual(self.run_read(seq)["offset_status"], "scope_flags")
        self.raw.update(scope_flags=[], best_ed=1)
        self.assertEqual(self.run_read(seq)["source"], "uncertain")

    def test_alternate_prefix_donor(self):
        self.refs["E"] = self.refs["A"][:2] + self.refs["C"][2:]
        result = self.run_read(self.p[:112] + self.q[128:])
        self.assertEqual(result["offset_status"], "alternative_donors")
        self.assertIn(["E", "B"], result["offset_candidates"])
        self.assertEqual(result["parents"], [])


if __name__ == "__main__":
    unittest.main()
