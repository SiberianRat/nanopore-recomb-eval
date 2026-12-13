import unittest
from copy import deepcopy
from types import SimpleNamespace

from recomb_eval.bp_order_review import MarkerPanel, review


def construct(name, words):
    seq = b"".join(word + b"N" for word in words)
    return SimpleNamespace(construct_id=name, full_seq=seq,
                           split_coords=[(p, p + 10) for p in range(0, len(seq), 10)])


class OrderReviewTests(unittest.TestCase):
    def setUp(self):
        a = construct("A", [b"AAAAAAAAA", b"CCCCCCCCC", b"GGGGGGGGG"])
        b = construct("B", [b"TGTGTGTGT"])
        c = construct("C", [b"N" * 9] * 3 + [b"ACTACTACT", b"CGACGACGA", b"TATTATTAT"])
        self.panel = MarkerPanel([a, b, c])
        seq = c.full_seq[30:] + a.full_seq
        self.read = SimpleNamespace(read_id=b"r", sequence=seq, quality=b"I" * len(seq))
        self.base = dict(id="r", state="D", strand="+", read_length=60,
                         events=[dict(left="A", right="B", call="U", point=None, native=None, ranges=[])])
        item = dict(index=0, status="candidate", point=20, ranges=[[20, 20]], raw_ranges=[[20, 20]],
                    native=[5, 5], alias=[5, 5], peak=.6, mass=.9, gain=8, votes=3, gap=5, q=20,
                    confidence=dict(domain="standard", p_exact=.4, p_cover=.8, exact_support={"templates": 22}))
        self.scored = dict(id="r", events=[item])

    def test_backstep_and_abstention(self):
        before = deepcopy((self.base, self.scored))
        result = review(self.panel, self.base, self.read, self.scored)
        audit = result.pop("order_review")
        self.assertEqual(audit["status"], "out_of_path")
        self.assertEqual(audit["max_backstep"], 5)
        self.assertEqual(audit["tracks"], [
            dict(donor="C", offset=30, starts=[0, 10, 20], slots=[4, 5, 6], outside=True),
            dict(donor="A", offset=-30, starts=[30, 40, 50], slots=[1, 2, 3], outside=False)])
        expected = deepcopy(self.scored)
        expected["events"][0]["confidence"].update(order_abstained=True, p_exact=None, p_cover=None)
        self.assertEqual(result, expected)
        self.assertEqual((self.base, self.scored), before)

    def test_reverse_quality_and_support(self):
        self.read.quality = b"&" + b"'" * 59
        audit = review(self.panel, self.base, self.read, self.scored)["order_review"]
        self.assertEqual(audit["status"], "no_flag")
        self.assertEqual([t["donor"] for t in audit["tracks"]], ["A"])
        self.base["strand"] = "-"
        self.scored["events"][0]["raw_ranges"] = [[40, 40]]
        seq = self.read.sequence.translate(bytes.maketrans(b"ACGT", b"TGCA"))[::-1]
        raw = SimpleNamespace(read_id="r", sequence=seq,
                              quality=self.read.quality[::-1])
        result = review(self.panel, self.base, raw, self.scored)
        self.assertEqual(result["order_review"], audit)
        self.assertEqual(result["events"], self.scored["events"])

    def test_rescue_and_validation(self):
        self.base["rescue"] = dict(status="accepted", window=[30, 60])
        confidence = self.scored["events"][0]["confidence"]
        with self.assertRaises(ValueError):
            review(self.panel, self.base, self.read, self.scored)
        confidence["domain"] = "rescue"
        result = review(self.panel, self.base, self.read, self.scored)
        self.assertEqual(result["order_review"]["status"], "no_flag")
        self.assertEqual(result["order_review"]["tracks"][0]["starts"], [30, 40, 50])
        self.base["rescue"]["window"][1] = 61
        with self.assertRaises(ValueError):
            review(self.panel, self.base, self.read, self.scored)

    def test_unique_nonoverlapping_support(self):
        seq = b"A" * 9 + b"C" * 9 + b"G" * 9
        a = SimpleNamespace(construct_id="A", full_seq=seq, split_coords=[(0, 27)])
        def tracks(refs):
            return MarkerPanel(refs).tracks(seq, b"'" * len(seq), 0, len(seq), set())
        self.assertEqual(tracks([a])[0]["starts"], [0, 9, 18])
        b = construct("B", [b"C" * 9])
        self.assertEqual(tracks([a, b]), [])

    def test_missing_or_invalid_scores(self):
        for confidence in (None, dict(domain="standard"), dict(domain="standard", p_exact=True, p_cover=1)):
            with self.subTest(confidence=confidence), self.assertRaises(ValueError):
                self.scored["events"][0]["confidence"] = confidence
                review(self.panel, self.base, self.read, self.scored)

    def test_not_applicable(self):
        self.base["events"] = []
        self.scored["events"] = []
        result = review(self.panel, self.base, self.read, self.scored)
        self.assertEqual(result["order_review"], {"status": "not_applicable"})


if __name__ == "__main__":
    unittest.main()
