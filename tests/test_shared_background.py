import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from recomb_eval.bp_shared_background import compare, condition, fingerprint


def counts(a, c, g=0):
    return dict(A=a, C=c, G=g, T=0)


class SharedBackgroundTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "profile.json"
        self.refs = {"q": (b"GT",), "p": (b"TT", b"AG")}
        digest = hashlib.sha256(b'[["p",["TT","NG"]],["q",["GT"]]]').hexdigest()
        self.profile = dict(parent="p", pos=3, alleles=["A", "C"], plus=counts(1, 99),
                            minus=counts(0, 100), evidence="independent toy counts",
                            masked_sha256=digest)

    def apply(self, refs, **changes):
        self.path.write_text(json.dumps({**self.profile, **changes}), encoding="utf-8")
        return condition(refs, self.path)

    def test_either_reference(self):
        c_panel = {**self.refs, "p": (b"TT", b"CG")}
        for original, refs in [("A", self.refs), ("C", c_panel)]:
            self.assertEqual(fingerprint(refs, "p", 3), self.profile["masked_sha256"])
            dominant, counter, audit = self.apply(refs)
            self.assertEqual(dominant, c_panel)
            self.assertEqual(counter, self.refs)
            self.assertEqual(refs["p"][1][:1], original.encode())
            self.assertEqual(audit, dict(profile=self.profile, input_allele=original,
                                         dominant_allele="C", counter_allele="A",
                                         support_fractions=dict(plus=.99, minus=1.0)))

    def test_invalid_registration(self):
        for changes in [dict(plus=counts(0, 99)), dict(minus=counts(100, 0)),
                        dict(plus=counts(0, 98, 2)), dict(plus=counts(0, 0, 100)),
                        dict(plus=counts(False, 100)), dict(alleles=["C", "G"]),
                        dict(alleles=["A", "A"]), dict(pos=True), dict(pos=0),
                        dict(evidence=" "), dict(extra=1)]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.apply(self.refs, **changes)
        for edits in [dict(q=(b"GA",)), dict(p=(b"T", b"TAG"))]:
            with self.subTest(edits=edits), self.assertRaises(ValueError):
                self.apply({**self.refs, **edits})
        duplicate = json.dumps(self.profile).replace('"A": 1,', '"A": 1, "A": 1,')
        self.path.write_text(duplicate, encoding="utf-8")
        with self.assertRaises(ValueError):
            condition(self.refs, self.path)

    def test_paired_status(self):
        decision = dict(source="s", call="x")
        final = dict(parents=["p", "q"], ranges=[[1, 3, 5, 7]])
        primary = dict(decision=decision, final=final)
        for ranges, path, changes, status in [
            ([[2, 3, 6, 7], [1, 1, 5, 5]], ["p", "q"], {}, "stable"),
            ([[1, 2, 5, 6], [3, 3, 6, 6]], ["p", "q"], {}, "cuts_changed"),
            ([], ["q", "p"], {}, "path_changed"),
            ([], [], dict(call="y"), "call_changed"),
            ([], [], dict(source="t", call="y"), "source_changed"),
        ]:
            alt = {**decision, **changes}
            row = dict(final=dict(parents=path, ranges=ranges), decision=alt)
            with self.subTest(status=status):
                self.assertEqual(compare(primary, row), dict(status=status, counter_call=alt["call"],
                                 counter_source=alt["source"], counter_parents=path,
                                 counter_ranges=ranges))
        empty = dict(final={}, decision=decision)
        self.assertEqual(compare(empty, dict(final=dict(ranges=[]), decision=decision))["status"],
                         "stable")
