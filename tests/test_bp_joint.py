import json
import random
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

from recomb_eval.bp_joint import _affine_block, _alignment, _event, _native_block_scorer, analyze
from recomb_eval.io_preprocess import revcomp


class JointTests(unittest.TestCase):
    def setUp(self):
        rng = random.Random(712)
        self.parents = {}
        for name in ("a", "b"):
            seq = bytes(rng.choice(b"ACGT") for _ in range(192))
            coords = tuple((i, i + 24) for i in range(0, len(seq), 24))
            self.parents[name] = NS(construct_id=name, full_seq=seq, split_coords=coords,
                                    fragments=tuple(seq[i:j] for i, j in coords))
        self.teacher = dict(chimeric=True, geneA="a", geneB="b")

    def call(self, seq, names, state="insufficient_evidence", **extra):
        read = NS(read_id="r", sequence=seq, quality=b"I" * len(seq))
        votes = [dict(slot=i + 1, parent=p, lo=i*24, hi=(i + 1)*24, d=0, second=12)
                 for i, p in enumerate(names)]
        diag = dict(inference_window=dict(strand="+", lo=0, hi=len(seq)),
                    teacher=self.teacher, evidence=dict(votes=votes))
        result = analyze(read, self.parents, dict(switch_detection=state, **extra), diag)
        json.dumps(result, allow_nan=False)
        return result

    def test_teacher_and_apparent_switch_do_not_override_single(self):
        seq = self.parents["a"].full_seq
        result = self.call(seq, "aaaabbbb")
        self.assertEqual((result["state"], result["events"]), ("U", []))
        self.assertEqual(result["single_gain"], 0)

    def test_two_internal_losses_on_negative_call(self):
        seq = self.parents["a"].full_seq
        observed = seq[:35] + seq[57:112] + seq[144:]
        result = self.call(observed, "a", "not_detected")
        self.assertEqual(result["state"], "N")
        losses = result["deletions"]
        self.assertEqual([d["length"] for d in losses], [22, 32])
        for d in reversed(losses):
            a, b = d["template_lo"], d["template_hi"]
            self.assertEqual(b - a, d["length"])
            seq = seq[:a] + seq[b:]
        self.assertEqual(seq, observed)

    def test_unobserved_termini(self):
        seq = self.parents["a"].full_seq
        for observed in (seq[24:], seq[:-24], seq[24:-24]):
            with self.subTest(length=len(observed)):
                _, losses = _alignment(seq, observed, 19)
                self.assertEqual(losses, [])

    def test_gain_and_replicated_flanks(self):
        seq = self.parents["a"].full_seq[:96] + self.parents["b"].full_seq[96:]
        result = self.call(seq, "aaaabbbb")
        self.assertEqual(result["state"], "D")
        self.assertEqual([(e["left"], e["right"]) for e in result["events"]], [("a", "b")])
        self.assertGreaterEqual(result["events"][0]["path_support"], .75)
        singleton = self.call(seq, "aaaab")
        self.assertEqual((singleton["state"], singleton["rescue_reason"]),
                         ("D", "distinctive_singleton_flank"))
        self.teacher["chimeric"] = False
        self.assertEqual(self.call(seq, "aaaab")["state"], "U")
        self.assertEqual(self.call(seq, "aaaabbbb")["state"], "D")
        gated = self.call(seq, "aaaabbbb", teacher_eligible="0")
        self.assertEqual((gated["state"], gated["read_score"]), ("U", None))

    def test_returning_donors_need_teacher_for_singleton_runs(self):
        path = "abababab"
        seq = b"".join(self.parents[p].fragments[i] for i, p in enumerate(path))
        result = self.call(seq, path)
        self.assertEqual((result["state"], result["rescue_reason"]),
                         ("D", "replicated_donors_across_runs"))
        self.assertLessEqual(result["read_score"], 1.)
        self.assertTrue(all(.9 <= e["path_support"] <= result["read_score"]
                            for e in result["events"]))
        self.teacher["geneB"] = "a"
        self.assertEqual(self.call(seq, path)["state"], "U")

    def test_missing_window_has_no_score(self):
        seq = self.parents["a"].full_seq
        read = NS(read_id="r", sequence=seq, quality=b"I" * len(seq))
        for qc in ({}, {"strand": "+"}):
            result = analyze(read, self.parents, {"switch_detection": "insufficient_evidence"},
                             {"qc": qc})
            self.assertEqual((result["state"], result["read_score"]), ("U", None))

    def test_obscured_event_hierarchy_and_cache_isolation(self):
        a = dict(slot=1, parent="a", lo=0, hi=20, extra={"tags": [1]})
        b = dict(slot=2, parent="b", lo=24, hi=48)
        details = dict(ranges90=[[21, 22]], ranges95=[[20, 23]], classification="localized",
                       reason="flanks", mass=.73)
        original = dict(left="a", right="b", point=22, ranges=[[20, 23]], details=details,
                        local_score=.7, junction_score=.8, visible_score=.9, event_score=.8)
        args = (b"A"*48, b"I"*48, "+", self.parents, a, b)
        cache = {}
        with patch("recomb_eval.bp_local.refine", return_value=original) as refine:
            local = _event(*args, [], cache)
            joint = _event(*args, [], cache, .25)
            self.assertEqual(refine.call_count, 1)
            self.assertAlmostEqual(joint["event_score"], .2)
            self.assertEqual(local["event_score"], .8)
            crossing = _event(*args, [dict(join=22, length=17)], cache, .25)
            refine.return_value = dict(original, details=dict(details, reason="deletion_obscures_crossing"))
            flagged = _event(*args, [dict(join=7, length=17)], cache, .25)
        for e in (crossing, flagged):
            self.assertTrue(e["obscured"])
            self.assertEqual((e["ranges"], list(e["raw_ranges"]), e["point"]), ([], [], None))
            self.assertEqual((e["local_score"], e["junction_score"], e["visible_score"]),
                             (None, None, 0.))
            self.assertEqual((e["details"]["ranges90"], e["details"]["ranges95"]), ([], []))
            self.assertEqual((e["details"]["classification"], e["details"]["reason"]),
                             ("obscured", "deletion_obscures_crossing"))
            self.assertEqual(e["details"]["mass"], .73)
            self.assertLessEqual(e["event_score"], e["path_support"])
        self.assertEqual(local["details"]["ranges95"], [[20, 23]])
        self.assertEqual(local["details"]["classification"], "localized")

    def test_native_score_matches_reference_when_available(self):
        score = _native_block_scorer()
        if score is None:
            self.skipTest("compatible optional native scorer unavailable")
        rng = random.Random(83)
        for n, m in ((0, 7), (9, 0), (18, 29), (41, 19), (37, 37)):
            ref = bytes(rng.choice(b"ACGTN") for _ in range(n))
            seq = bytes(rng.choice(b"ACGTN") for _ in range(m))
            self.assertEqual(score(ref, seq)[0], _affine_block(ref, seq)[0])

    def test_pure_deletion_with_teacher_and_spurious_singleton(self):
        seq = self.parents["a"].full_seq
        observed = seq[:130] + seq[150:]
        result = self.call(observed, "aaaab")
        self.assertEqual(result["state"], "U")
        self.assertEqual(result["events"], [])
        self.assertEqual([d["length"] for d in result["deletions"]], [20])

    def test_secondary_positive_gain_needs_three_ordered_markers(self):
        a, b = (self.parents[p].full_seq for p in "ab")
        # Four diagnostic bases pay the switch penalty with one edit to spare.
        variant = bytes({65: 67, 67: 71, 71: 84, 84: 65}[x] for x in a[48:52])
        b = b[:48] + variant + a[52:]
        parent = self.parents["b"]
        parent.full_seq = b
        parent.fragments = tuple(b[i:j] for i, j in parent.split_coords)
        seq = a[:48] + b[48:]
        votes = [dict(slot=i + 1, parent=p, lo=i*24, hi=(i + 1)*24, d=0, second=4)
                 for i, p in enumerate("aab")]
        read = NS(read_id="r", sequence=seq, quality=b"I" * len(seq))
        row = {"switch_detection": "insufficient_evidence", "teacher_eligible": "1"}
        diag = dict(inference_window=dict(strand="+", lo=0, hi=len(seq)),
                    teacher=dict(self.teacher, geneA="b", geneB="a"), evidence=dict(votes=votes))

        def candidate():
            return analyze(read, self.parents, row, diag, corroborate=True)

        strict = analyze(read, self.parents, row, diag)
        self.assertEqual(strict["state"], "U")
        self.assertGreater(strict["single_gain"], 0)
        self.assertLess(strict["single_gain"], 4)
        extra = candidate()
        self.assertEqual((extra["state"], extra["reason"]), ("D", "secondary_read_corroboration"))
        self.assertEqual([(e["left"], e["right"]) for e in extra["events"]], [("a", "b")])
        self.assertEqual(analyze(read, self.parents, row, diag), strict)
        votes[2]["lo"] -= 1
        self.assertEqual(candidate()["state"], "U")
        votes[2]["lo"] += 1
        read.quality = b"I"*48 + b"!!!!" + b"I"*(len(seq) - 52)
        self.assertEqual(candidate()["state"], "U")
        read.quality = b"I"*len(seq)
        diag["qc"] = dict(strand="-", lo=0, hi=len(seq))
        self.assertEqual(candidate()["state"], "U")
        diag.pop("qc")
        read.sequence = a
        negative = candidate()
        self.assertEqual((negative["state"], negative["single_gain"]), ("U", 0))

    def test_secondary_teacher_slots_without_observed_transition(self):
        seq = self.parents["a"].full_seq[:96] + self.parents["b"].full_seq[96:]
        read = NS(read_id="r", sequence=seq, quality=b"I"*len(seq))
        row = {"switch_detection": "insufficient_evidence"}
        teacher = dict(self.teacher, slot_dists=[[4, "a", 0, 7], [5, "b", 0, 8]])
        diag = dict(teacher=teacher, inference_window=dict(strand="+", lo=0, hi=len(seq)),
                    evidence=dict(votes=[dict(slot=4, parent="a", lo=72, hi=96, d=0, second=7)]))

        def candidate():
            return analyze(read, self.parents, row, diag, corroborate=True)

        self.assertEqual(analyze(read, self.parents, row, diag)["state"], "U")
        result = candidate()
        self.assertGreaterEqual(result["single_gain"], 8)
        self.assertEqual((result["state"], result["rescue_reason"], result["events"]),
                         ("D", "verified_teacher_slots_and_strong_gain", []))
        teacher["slot_dists"][1][3] = 2
        self.assertEqual(candidate()["state"], "U")
        teacher["slot_dists"][1][3] = 8
        diag["evidence"]["repeated_slots"] = [5]
        self.assertEqual(candidate()["state"], "U")

    def test_local_reverse_full_read_and_order(self):
        oriented = self.parents["a"].full_seq
        read = NS(read_id="r", sequence=revcomp(oriented), quality=bytes(range(33, 97))*3)
        votes = [dict(slot=i + 1, parent=p, lo=24*i, hi=24*(i + 1), d=0, second=8)
                 for i, p in enumerate("aba")]
        diag = dict(inference_window=dict(strand="-", lo=0, hi=len(oriented)),
                    evidence=dict(votes=votes))

        def refine(seq, quality, parents, a, b, losses):
            self.assertEqual((seq, quality, losses), (oriented, read.quality[::-1], []))
            cut = a["hi"]
            return dict(left=a["parent"], right=b["parent"], ranges=[[cut, cut]], point=cut,
                        event_score=1., visible_score=1., local_score=1., junction_score=1.)

        with patch("recomb_eval.bp_local.refine", side_effect=refine):
            result = analyze(read, self.parents, {"switch_detection": "detected"}, diag, joint=False)
        self.assertEqual([e["point"] for e in result["events"]], [24, 48])
        self.assertEqual([list(map(list, e["raw_ranges"])) for e in result["events"]],
                         [[[168, 168]], [[144, 144]]])


if __name__ == "__main__":
    unittest.main()
