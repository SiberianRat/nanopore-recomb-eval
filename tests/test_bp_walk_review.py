import math
import random
import unittest
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

from recomb_eval import bp_walk_review as review
from scripts.fit_walk_review import examples, fit

try:
    from .test_bp_walk_points import fixture
except ImportError:
    from test_bp_walk_points import fixture


def rank(weight=0.):
    return dict(version=review.VERSION, weights=[weight] + [0.] * 7, n=12)


def option(value, pair):
    return [value] + [0.] * 7, pair


class RankingTests(unittest.TestCase):
    def test_real_features_oriented_internal_only(self):
        audits = []
        for strand in "+-":
            refs, pred, read = fixture(strand)
            before = deepcopy(pred)
            out = review.process(pred, read, refs, rank(1000))
            audit = out["rank_audit"][0]
            self.assertEqual([c["point"] for c in audit["candidates"]], [18, 20, 21])
            self.assertAlmostEqual(sum(c["probability"] for c in audit["candidates"]), 1.)
            self.assertEqual(out["primary"], "quality")
            self.assertEqual(before, pred)
            self.assertEqual(out["ranked"], out["recovered"])
            self.assertIsNot(out["ranked"]["selection"], out["recovered"]["selection"])
            audits.append(audit)
        self.assertEqual(*audits)

    def test_move_requires_strictly_more_than_fourfold(self):
        refs, pred, read = fixture()
        opts = {20: option(0, [202, 202]), 21: option(1, [203, 203])}
        for ratio, expected in ((2., "within_margin"), (4., "within_margin"), (4.01, "adopted")):
            with self.subTest(ratio=ratio), patch.object(review, "features", return_value=opts):
                out = review.process(pred, read, refs, rank(math.log(ratio)))
                self.assertEqual(out["rank_audit"][0]["reason"], expected)
                self.assertEqual(out["quality"]["selection"]["events"][0]["point"], 20)
                self.assertEqual(out["ranked"]["selection"]["events"][0]["point"],
                                 21 if expected == "adopted" else 20)

    def test_move_reverse_and_both_junction_vetoes(self):
        refs, pred, read = fixture("-")
        for existing, proposed, reason in ((False, [203, 203], "adopted"),
                                           (False, [200, 200], "junction_veto"),
                                           (True, [200, 200], "junction_veto"),
                                           (True, [203, 203], "junction_veto")):
            native = [200, 200] if existing else [202, 202]
            fits = {20: (0., 0., native, native), 18: (-3., -3., native, native)}
            opts = {20: option(0, native), 21: option(1, proposed)}
            with patch.object(review.pts, "_fits", return_value=fits), \
                    patch.object(review, "features", return_value=opts):
                model = review.pts.fit(dict(path={}, point={"walk_candidate": (20, 10)}))
                out = review.process(pred, read, refs, rank(2), model)
            self.assertEqual(out["rank_audit"][0]["reason"], reason)
            q, r = (out[k]["selection"]["events"][0] for k in ("quality", "ranked"))
            self.assertIsNotNone(q["point_confidence"])
            if reason == "adopted":
                self.assertEqual((r["point"], r["raw_point"]), (21, len(read.sequence) - 21))
                self.assertEqual((r["ranges"], r["raw_ranges"]), (q["ranges"], q["raw_ranges"]))
                self.assertIsNone(r["raw_support"])
                self.assertIsNone(r["point_confidence"])
                self.assertEqual(r["point_n"], 0)
            else:
                self.assertEqual(q, r)

    def test_training_alignment_and_conditional_fit(self):
        refs, pred, read = fixture("-")
        truth = dict(id="read", length=42, strand="-", blocks=pred["complete"]["blocks"],
                     events=[dict(left="A", right="B", cut=21)])
        def collect(t):
            return list(examples([(pred, read)], [t], refs))
        self.assertEqual(len(collect(truth)), 1)
        for wrong in (dict(truth, strand="+"), dict(truth, blocks=truth["blocks"][::-1]),
                      dict(truth, events=truth["events"] * 2),
                      dict(truth, events=[dict(truth["events"][0], cut=19)])):
            self.assertEqual(collect(wrong), [])
        reversed_pair = dict(truth["events"][0], left="B", right="A")
        with patch("scripts.fit_walk_review.match", side_effect=AssertionError):
            self.assertEqual(collect(dict(truth, events=[reversed_pair])), [])
        with self.assertRaises(ValueError):
            collect(dict(truth, id="wrong"))
        with self.assertRaises(ValueError):
            fit([])
        a, b = option(1, None)[0], option(-1, None)[0]
        data = [([a, b], 0), ([b, a], 1)] * 20
        fitted = fit(data)
        self.assertEqual(fitted, fit(data))
        self.assertEqual(fitted["n"], 40)
        prob = review.posterior({2: (a, None), 7: (b, None)}, fitted["weights"])
        self.assertGreater(prob[2], .8)
        for invalid in ([0.] * 7, [float("nan")] * 8):
            with self.assertRaises(ValueError):
                review.validate(dict(fitted, weights=invalid))

    def test_inherited_and_nonempty_selections(self):
        for source in ("baseline", "walk_candidate"):
            refs, pred, read = fixture(source=source)
            pred["reason"] = "local_quality_dropout"
            pred["complete"]["selection"]["base_state"] = "U"
            before = deepcopy(pred)
            with patch.object(review.candidates.low, "_orientation", side_effect=AssertionError), \
                    patch.object(review, "_directional_orientation", side_effect=AssertionError):
                out = review.process(pred, read, refs, rank(1000))
            self.assertEqual(out["recovery_reason"], "protected_selection")
            self.assertEqual(pred, before)
            if source == "baseline":
                self.assertEqual(out["ranked"], out["quality"])
                self.assertEqual(out["recovered"], out["quality"])
                self.assertEqual(out["rank_audit"][0]["candidates"], [])


class RecoveryTests(unittest.TestCase):
    def test_order_multiplicity_and_tolerance(self):
        donors = ["A", "B", "A", "B"]
        events = [dict(left=l, right=r, kind="return", point=p)
                  for l, r, p in zip(donors, donors[1:], (80, 190, 310))]
        row = dict(strand="+", selection=dict(donors=donors, events=events))
        def agrees(other):
            return review.corroborates(row, dict(row, selection=dict(donors=donors, events=other)))
        self.assertTrue(agrees([dict(e, point=e["point"] + 10) for e in events]))
        self.assertFalse(agrees([events[2], events[1], events[0]]))
        self.assertFalse(agrees(events[:-1]))
        self.assertFalse(agrees(events + events[-1:]))
        self.assertFalse(agrees([*events[:2], dict(events[2], point=321)]))
        self.assertFalse(agrees([dict(events[0], kind="ordered"), *events[1:]]))

    def setUp(self):
        rng = random.Random(42)
        parent = bytes(rng.choice(b"ACGT") for _ in range(450))
        seq = parent[:240] + parent[120:]
        self.refs = {"A": SimpleNamespace(full_seq=parent, split_coords=[(i, i + 30) for i in range(0, 450, 30)])}
        self.read = SimpleNamespace(read_id=b"r", sequence=seq, quality=b"I" * len(seq))
        self.ori = (seq, self.read.quality, 0, len(seq), "+")
        self.blocks = [dict(donor="A", start=10, end=235, x=10, y=235, count=12),
                       dict(donor="A", start=247, end=560, x=127, y=440, count=12)]
        event = dict(status="ok", left="A", right="A", kind="return", gap=-120, point=240,
                     ranges=[[238, 242]], raw_ranges=[[238, 242]], native=[240, 120])
        sel = dict(base_state="U", source="walk_candidate", donors=["A", "A"], events=[event],
                   official_change=False, confidence=None, topology="repeat", strand_conflict=False)
        self.seed = dict(id="r", strand="+", blocks=self.blocks, events=[event], selection=sel)
        empty = dict(sel, source="baseline", donors=[], events=[], topology="not_promoted", confidence=.9)
        self.pred = dict(id="r", length=len(seq), base_strand="+", reason="local_quality_dropout",
                         complete=dict(id="r", strand=None, blocks=[], events=[], selection=empty))
        words = {}
        for i in range(len(parent) - 8):
            word = parent[i:i + 9]
            words[word] = ("A", i, None) if word not in words else None
        self.walk = SimpleNamespace(panel=SimpleNamespace(unique=words), refs=self.refs)

    def test_directional_fallback_counts_each_donor_on_both_strands(self):
        rng = random.Random(409)
        seq = bytes(rng.choice(b"ACGT") for _ in range(420))
        rev = seq.translate(review.old._RC)[::-1]

        def isolated(s, opposite, count):
            positions = []
            for i in range(0, 180, 10):
                word = s[i:i + 9]
                if s.find(word) == s.rfind(word) and word not in opposite:
                    positions.append(i)
                    if len(positions) == count:
                        return positions
            self.fail("insufficient isolated fixture markers")

        plus, minus = isolated(seq, rev, 12), isolated(rev, seq, 8)
        unique = {seq[i:i + 9]: ("winner", i, None) for i in plus}
        unique.update({rev[i:i + 9]: (f"reverse{j}", i, None) for j, i in enumerate(minus)})
        panel = SimpleNamespace(panel=SimpleNamespace(unique=unique))
        qual = bytearray(b"I" * len(seq))
        for i in plus[:2]:
            qual[i] = 38
        qual = bytes(qual)
        with patch.object(review.old, "_walk", panel):
            for s, q, strand in ((seq, qual, "+"), (rev, qual[::-1], "-")):
                ori = review._directional_orientation(SimpleNamespace(sequence=s, quality=q))
                self.assertEqual(ori, (seq, qual, 0, len(seq), strand))
            # Ten strong forward hits lose the ratio check against four on one reverse donor.
            unique.update({rev[i:i + 9]: ("rival", i, None) for i in minus[:4]})
            self.assertIsNone(review._directional_orientation(SimpleNamespace(sequence=seq, quality=qual)))
        with patch.object(review.old, "_walk", None):
            self.assertIsNone(review._directional_orientation(SimpleNamespace(sequence=seq, quality=qual)))

    def test_short_internal_donor_vetoes(self):
        refs = dict.fromkeys(("A", "B", "C"), self.refs["A"])

        def evidence(third, span, middle_count):
            donors = ["A", "B", third, third]
            blocks, hits = [], []
            intervals = [(0, 90, 0, 6), (100, 100 + span, 100, middle_count),
                         (180, 230, 180, 5), (300, 570, 180, 6)]
            for d, (start, end, x, count) in zip(donors, intervals):
                blocks.append(dict(donor=d, start=start, end=end, x=x, y=x + end - start))
                for j in range(count):
                    offset = j * (end - start - 9) // (count - 1)
                    hits.append((start + offset, d, x + offset, 39))
            events = [dict(left=l, right=r, kind=k, gap=g, status="ok", point=p, ranges=[[p, p]])
                      for l, r, k, g, p in zip(donors, donors[1:], ("ordered", "ordered", "return"),
                                              (0, 0, -120), (95, 170, 260))]
            row = dict(selection=dict(source="walk_candidate"), blocks=blocks, events=events)
            with patch.object(review.pts.cut, "_axis", side_effect=lambda slots, pos: pos):
                return review._evidence(row, refs, hits, 570)

        self.assertIsNone(evidence("A", 54, 5))
        self.assertIsNone(evidence("A", 55, 4))
        self.assertIsNotNone(evidence("A", 55, 5))
        self.assertIsNone(evidence("C", 55, 2))
        self.assertIsNotNone(evidence("C", 55, 3))

    def test_width_counts_supported_coordinates(self):
        with patch.object(review.old, "_walk", self.walk):
            hits = list(review._markers(*self.ori[:2]))
        dense = review._evidence(self.seed, self.refs, hits, self.pred["length"])
        sparse = deepcopy(self.seed)
        sparse["events"][0]["ranges"] = [[238, 240], [242, 242]]
        self.assertEqual(dense[1], -5)
        self.assertEqual(review._evidence(sparse, self.refs, hits, self.pred["length"]), (dense[0], -4))

    def test_evidence_recounts_quality_diagonal_and_edges(self):
        with patch.object(review.old, "_walk", self.walk):
            hits = list(review._markers(*self.ori[:2]))
        n = self.pred["length"]
        evidence = lambda row, support: review._evidence(row, self.refs, support, n)
        self.assertIsNotNone(evidence(self.seed, hits))
        self.assertIsNone(evidence(self.seed, [(r, d, x, 37) for r, d, x, q in hits]))
        self.assertIsNone(evidence(self.seed, [(r, d, x + 20, q) for r, d, x, q in hits
                                               if x - r in (0, -120)]))
        self.assertIsNone(evidence(self.seed, hits[:2]))
        for delta in (dict(x=40), dict(start=180)):
            damaged = deepcopy(self.seed)
            damaged["blocks"][0].update(delta)
            self.assertIsNone(evidence(damaged, hits))
        damaged = deepcopy(self.seed)
        damaged["events"][0]["gap"] = -45
        self.assertIsNone(evidence(damaged, hits))

    def test_recovery_requires_two_supported_walks_and_full_read_qc(self):
        for ori, alt, expected in ((None, self.seed, "whole_read_qc"),
                                   (self.ori, None, "unsupported_alternative"),
                                   (self.ori, self.seed, "accepted_original_walk")):
            with patch.object(review.old, "_walk", self.walk), \
                    patch.object(review.candidates.low, "_orientation", return_value=ori) as orient, \
                    patch.object(review, "_directional_orientation", return_value=None) as fallback, \
                    patch.object(review.old, "_work", return_value=self.seed) as work, \
                    patch.object(review, "_alternative", return_value=alt):
                out = review.process(self.pred, self.read, self.refs, rank())
            orient.assert_called_once_with(self.read, None, 350, 1300)
            self.assertEqual(fallback.call_count, int(ori is None))
            self.assertEqual(out["recovery_reason"], expected)
            self.assertEqual(out["ranked"], out["quality"])
            sel = out["recovered"]["selection"]
            if expected.startswith("accepted"):
                work.assert_called_once_with((dict(state="U", strand=None, events=[]), self.read, None))
                self.assertEqual(sel["donors"], ["A", "A"])
                self.assertEqual(sel["base_state"], "U")
                self.assertFalse(sel["official_change"])
                self.assertIsNone(sel["confidence"])
                self.assertIsNone(sel["events"][0]["point_confidence"])
                self.assertIsNone(out["recovered"]["path_confidence"])
                self.assertTrue(out["recovered"]["review_only"])
                self.assertEqual(out["quality"]["selection"]["donors"], [])
            else:
                self.assertEqual(out["ranked"], out["recovered"])


if __name__ == "__main__":
    unittest.main()
