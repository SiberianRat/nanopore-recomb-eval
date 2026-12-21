"""Integration checks using the real generator, aligner and scoring profile."""
import random
import unittest

from recomb_eval.bp_compete import infer


class EndToEndCompetitionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = random.Random(72031)
        cls.refs = {p: tuple(bytes(rng.choices(b"ACGT", k=40)) for _ in range(4))
                    for p in ("a", "b", "c", "d")}
        cls.parent = b"".join(cls.refs["a"])

    def predict(self, seq, qual=None, **kw):
        return infer(seq, b"I" * len(seq) if qual is None else qual, self.refs, **kw)

    def test_clean_parent(self):
        result = self.predict(self.parent)
        self.assertEqual((result["call"], result["source"]), ("single", "single"))

    def test_substitution_and_quality(self):
        i = 65
        alt = bytes([next(b for b in b"ACGT" if b != self.parent[i])])
        seq = self.parent[:i] + alt + self.parent[i+1:]
        result = self.predict(seq)
        self.assertEqual((result["call"], result["source"]), ("variant", "single"))
        self.assertIn(i, result["variant_sites"])
        qual = b"I" * i + b"+" + b"I" * (len(seq)-i-1)
        weak = self.predict(seq, qual)
        self.assertEqual((weak["call"], weak["source"]), ("ambiguous", "single"))
        self.assertLess(weak["variant_scores"][0]["log_odds"], 0)

    def test_long_deletion(self):
        result = self.predict(self.parent[:40] + self.parent[120:])
        self.assertEqual((result["call"], result["source"]), ("deletion", "single"))
        self.assertTrue(any(l <= 40 <= h and rl <= 120 <= rh
                            for l, h, rl, rh in result["ranges"]))

    def test_non_slot_deletion_with_equivalent_cuts(self):
        # Exactly one A can move across the gap in either representation.
        seq = self.parent[:43] + b"CAT" + self.parent[46:101] + b"GAC" + self.parent[104:]
        lo, hi = 45, 103
        refs = {"r": tuple(seq[i:i+40] for i in range(0, len(seq), 40))}
        read = seq[:lo] + seq[hi:]
        result = infer(read, b"I" * len(read), refs)
        self.assertEqual(result["call"], "deletion")
        self.assertIn([lo-1, lo, hi-1, hi], result["ranges"])

    def test_complete_parent_also_exact_boundary_switch(self):
        # The first slot is shared. The suffix identifies b, while both
        # unchanged b and the a-to-b boundary switch explain the whole read.
        refs = dict(self.refs)
        refs["b"] = (refs["a"][0], *refs["b"][1:])
        read = b"".join(refs["b"])
        result = infer(read, b"I" * len(read), refs)
        self.assertEqual((result["call"], result["source"]), ("ambiguous", "uncertain"))
        self.assertTrue({"single", "junction"} <= set(result["possible"]))

    def test_two_isolated_mismatches_are_alternative_sites(self):
        read = bytearray(self.parent)
        for i in (53, 102):
            read[i] = next(base for base in b"ACGT" if base != read[i])
        refs = {"a": self.refs["a"]}
        result = infer(bytes(read), b"I" * len(read), refs)
        self.assertEqual((result["call"], result["source"]), ("ambiguous", "single"))
        self.assertIn("variant", result["possible"])
        self.assertEqual({v["site"] for v in result["variant_scores"]}, {53, 102})

    def test_one_base_beyond_boundary(self):
        for p, parts in self.refs.items():
            a = b"".join(parts)
            for q, other in self.refs.items():
                b = b"".join(other)
                if p != q and a[80] != b[80] and a[81] != b[81]:
                    result = self.predict(a[:81] + b[81:])
                    self.assertEqual((result["call"], result["source"]), ("ambiguous", "cross"))
                    self.assertIn("junction+variant", result["possible"])
                    return
        self.fail("fixture needs an informative boundary")


if __name__ == "__main__":
    unittest.main()
