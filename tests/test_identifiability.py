import unittest
from copy import deepcopy

from recomb_eval.bp_identifiability import review


def placement(p="p", q="q", left=4, right=4):
    return dict(kind="junction", parents=[p, q], left=left, right=right)


def cross(*placements):
    return dict(call="junction", source="cross", parents=["p", "q"], possible=["junction"],
                compatible=list(placements), best_ed=0, best_single_ed=3)


class IdentifiabilityTests(unittest.TestCase):
    def setUp(self):
        self.refs = {"p": b"AAAACCCC", "q": b"GGGGTTTT"}

    def test_all_rivals_including_second_placement(self):
        refs = dict(self.refs, copy=b"CCCCGGGG", snv=b"CCCCTGGG",
                    shorter=b"CCCGGGG", longer=b"CCCCAGGGG", a=b"CCCCTTTT", b=b"AAAAGGGG")
        record = cross(placement(), placement("a", "b"))
        original = deepcopy(record)
        result = review(record, refs)
        expected = {("copy", "single"), ("snv", "single+SNV"),
                    ("shorter", "single+ins"), ("longer", "single+del")}
        self.assertEqual({(a["parent"], a["edit"]) for a in result["alternatives"]}, expected)
        self.assertEqual(set(result["possible"]), {"junction"} | {e for _, e in expected})
        self.assertEqual((result["source"], result["call"], result["parents"]),
                         ("uncertain", "ambiguous", []))
        self.assertEqual(record, original)

    def test_strong_switch_multiple_placements(self):
        refs = dict(self.refs, p2=self.refs["p"])
        record = cross(placement(), placement("p2"))
        record["parents"] = []
        result = review(record, refs)
        self.assertEqual((result["source"], result["call"]), ("cross", "junction"))
        self.assertEqual(result["cross_placements"], 2)
        self.assertEqual(result["molecular_origin"], "unresolved")

    def test_gain_and_empty_compatible(self):
        for gain, reason in ((1, "weak_observed_gain"), (None, "missing_observed_gain")):
            record = cross(placement())
            if gain is None:
                del record["best_single_ed"]
            else:
                record["best_single_ed"] = gain
            result = review(record, self.refs)
            self.assertIn(reason, result["reasons"])
            self.assertEqual(result["source"], "uncertain")
        self.assertIn("no_cross_placement", review(cross(), self.refs)["reasons"])

    def test_unknown_and_variant(self):
        unknown = review(dict(call="unknown", source="uncertain"), self.refs)
        self.assertEqual((unknown["source"], unknown["call"]), ("uncertain", "unknown"))
        variant = review(dict(call="variant", source="single", parents=["p"]), self.refs)
        self.assertTrue(variant["variant_candidate"])
        self.assertEqual((variant["source"], variant["call"], variant["parents"]),
                         ("single", "ambiguous", ["p"]))

    def test_bad_placements(self):
        for bad in (placement(left=-1), placement(right=9), placement(left=None),
                    placement(right=True), placement(q="absent")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                review(cross(bad), self.refs)


if __name__ == "__main__":
    unittest.main()
