import random
import unittest

from recomb_eval.bp_snv_review import corroborate, snv_evidence


class EvidenceTests(unittest.TestCase):
    parent = bytes(random.Random(734).choices(b"ACGT", k=120))

    def evidence(self, positions=(), indels=False, name="p", **raw):
        seq = bytearray(self.parent)
        for pos in positions:
            seq[pos] = ord("A") if seq[pos] != ord("A") else ord("C")
        if indels:
            del seq[90]
            seq[65:65] = b"T"
        base = dict(source="uncertain", call="U", variant_candidate=False)
        return snv_evidence(bytes(seq), b"I" * len(seq), {name: (self.parent,)},
                            dict({"call": "S", "scope_flags": []}, **raw), base)

    def test_uncertain_with_multiple_edits(self):
        row = self.evidence((20, 45), indels=True)
        self.assertTrue(row["eligible"])
        self.assertFalse(row["priority"])
        self.assertEqual([s["pos"] for s in row["sites"]], [20, 45])
        self.assertEqual(len(row["observations"]), 119)
        for kwargs in ({"call": "U"}, {"scope_flags": ["partial"]}, {"source": "cross"},
                       {"deletion": True}, {"structural_ed": 0}, {"best_ed": 0}):
            self.assertFalse(self.evidence((20, 45), **kwargs)["eligible"])

    def test_top_site_tracks_existing_priority(self):
        score = dict(site=40, parent_site=0, alt="C", parents=["p"])
        raw = dict(call="S", variant_scores=[score, dict(score, parents=["other"])],
                   variant_sites=[40])
        base = dict(source="single", parents=["p"], variant_candidate=True)

        def top():
            return snv_evidence(self.parent, b"I" * len(self.parent),
                                {"p": (self.parent,)}, raw, base)["top_site"]

        self.assertEqual(top(), {"pos": 0, "alt": "C"})
        base["variant_candidate"] = False
        self.assertIsNone(top())
        base.update(variant_candidate=True, parents=[])
        self.assertIsNone(top())
        raw["variant_scores"] = [score]
        self.assertEqual(top(), {"pos": 0, "alt": "C"})
        raw["variant_sites"] = []
        self.assertIsNone(top())
        raw["variant_sites"] = [40]
        del score["parent_site"]
        self.assertIsNone(top())

    def test_concordance_and_counterevidence(self):
        variant, ref = self.evidence((20,)), self.evidence()
        hit = corroborate([variant] * 4 + [ref])
        self.assertEqual(hit["status"], "supported")
        self.assertEqual((hit["supported"][0]["n"], hit["supported"][0]["support"]), (5, 4))
        for rows in ([variant] + [ref] * 3, [variant] * 3 + [ref] * 2):
            self.assertEqual(corroborate(rows)["status"], "unresolved")
        multiple = corroborate([self.evidence((20, 45)) for _ in range(3)])
        self.assertEqual((multiple["status"], len(multiple["supported"])), ("unresolved", 2))

    def test_group_exclusions(self):
        row = self.evidence((20,))
        for rows in ([row] * 3 + [self.evidence(name="other")],
                     [dict(row, id="dup")] * 3, [row] * 2,
                     [row] * 3 + [dict(row, eligible=False)]):
            self.assertEqual(corroborate(rows)["status"], "insufficient")
