import io
import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from recomb_eval import bp_residual_review as rr


class ResidualTest(unittest.TestCase):
    def test_empirical_scores(self):
        ref = "TCGACTGACCTAGGTC"
        report = dict(snv=dict(eligible=True, parent="P"), decision=dict(source="single", call="P"))
        train = []
        for i in range(60):
            minus, j = divmod(i, 30)
            bases = list(ref)
            if j < 3:
                bases[4] = "T"
            if j < (1 if minus else 4):
                bases[8] = "A"
            seq = "".join(bases) + "N"*i
            train.append((str(i), seq, b"I"*len(seq), report, minus))
        args = SimpleNamespace(fingerprint="test")
        with patch.object(rr, "rows", return_value=train + [train[0]]):
            out = io.StringIO()
            rr.fit(args, {"P": ref}, out)
        model = json.loads(out.getvalue())
        self.assertEqual(model["background"]["38"], [60*(len(ref)-1), 4, 0, 0, 1])
        self.assertEqual(model["background"]["38GGT"][4], 1)
        seq = train[0][1]
        candidates = [dict(pos=p, alt=a, log_lr=2.5) for p, a in [(8, "A"), (4, "T"), (1, "A")]]
        row = dict(report, reranked=candidates)
        sites = rr.scores(row, seq, b"I"*len(seq), ref, 0, model)
        self.assertEqual([s["pos"] for s in sites], [8, 4, 1])
        self.assertAlmostEqual(sites[0]["penalty"], math.log(2.5))
        self.assertTrue(sites[1]["shared"])
        self.assertEqual(sites[1]["site_score"], sites[1]["context_score"])
        self.assertTrue(sites[2]["fallback_unadjusted"])
        self.assertEqual(sites[2]["site_score"], 2.5)
        self.assertEqual(candidates, [dict(pos=s["pos"], alt=s["alt"], log_lr=2.5) for s in sites])
        self.assertTrue(all(s["log_lr"] == 2.5 and "call" not in s for s in sites))
        with TemporaryDirectory() as directory:
            args.model = Path(directory) / "model.json"
            args.model.write_text(out.getvalue(), encoding="utf-8")
            for rid, core in [("0", "AAAA"), ("new", seq)]:
                with patch.object(rr, "rows", return_value=[(rid, core, b"I"*len(core), row, 0)]):
                    with self.assertRaisesRegex(ValueError, "overlap"):
                        rr.rank(args, {"P": ref}, io.StringIO())

class ResidualRankReviewTest(unittest.TestCase):
    def test_three_stable_rank_orders(self):
        sites = [
            dict(pos=7, log_lr=8, context_score=5, site_score=3),
            dict(pos=2, log_lr=8, context_score=8, site_score=2),
            dict(pos=9, log_lr=5, context_score=5, site_score=3),
            dict(pos=1, log_lr=4, context_score=7, site_score=7),
        ]
        original = [site.copy() for site in sites]
        rr.add_ranks(sites)
        expected = [(1, 3, 2), (2, 1, 4), (3, 4, 3), (4, 2, 1)]
        self.assertEqual(
            sites,
            [dict(site, raw_rank=r, context_rank=c, site_rank=s)
             for site, (r, c, s) in zip(original, expected)],
        )

    def test_eligible_parent_and_call_checks(self):
        refs = {"P": "AC", "Q": "GT"}
        report = dict(snv=dict(eligible=True, parent="missing"),
                      decision=dict(source="single", call="P"))
        for fitting in (True, False):
            with self.assertRaisesRegex(ValueError, "eligible parent absent"):
                rr.status(report, refs, fitting)
        report["snv"]["parent"] = "Q"
        self.assertEqual(rr.status(report, refs, True), "ok")
        for call in ("D", "U"):
            report["decision"]["call"] = call
            self.assertEqual(rr.status(report, refs, False), "skipped_call")

    def test_empty_background_fails_before_write(self):
        out = io.StringIO()
        with patch.object(rr, "rows", return_value=[]):
            with self.assertRaisesRegex(ValueError, "empty training background"):
                rr.fit(SimpleNamespace(fingerprint="toy"), {"P": "AC"}, out)
        self.assertEqual(out.getvalue(), "")
