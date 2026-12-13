"""Tests for fixed-path, multi-window breakpoint localization."""

import unittest
from copy import deepcopy
from random import Random
from types import SimpleNamespace
from unittest.mock import patch

from recomb_eval.bp_dual import DualLocal


class DualLocalTests(unittest.TestCase):
    def setUp(self):
        rng = Random(61)
        parents = {n: bytes(rng.choices(b"ACGT", k=100)) for n in "AB"}
        self.engine = DualLocal([SimpleNamespace(construct_id=n, full_seq=s,
                                 split_coords=[(0, 50), (50, 100)]) for n, s in parents.items()])
        self.seq = parents["A"][:40] + parents["B"][40:53] + parents["A"][53:]
        self.qual = bytes(45 + i % 30 for i in range(100))
        self.read = SimpleNamespace(read_id=b"r", sequence=self.seq, quality=self.qual)
        e = dict(left="A", right="B", point=None, native=None, ranges=[], call="U", source="none", tag=7)
        f = dict(left="B", right="A", point=53, native=[53, 53], ranges=[[52, 54]], call="J", source="G")
        self.base = dict(id="r", state="D", strand="+", events=[e, f], bridge={"status": "edited"})
        self.traces = []
        for _ in range(2):
            edges = [dict(e, point=40, native=[40, 40]), dict(f)]
            self.traces.append(dict(cost=1, donors=["A", "B", "A"], events=edges, joins=[]))

    def run_case(self, proof=None):
        with patch("recomb_eval.bp_dual._solve", side_effect=self.traces) as solve, \
             patch("recomb_eval.bp_dual._infer", side_effect=proof or self.proof) as infer:
            result = self.engine.localize(self.base, self.read)
        return result, solve, infer

    def proof(self, seq, qual, refs, hit, joins):
        self.assertEqual(seq, self.seq)
        self.assertEqual(qual, self.qual)
        return dict(point=40, native=[40, 40], ranges=[[38, 42]], mass=0.97)

    def test_repeated_donor_and_short_middle(self):
        original = deepcopy(self.base)
        result, solve, infer = self.run_case()
        self.assertEqual(self.base, original)
        self.assertEqual([c.args[3:] for c in solve.call_args_list], [(["A", "B"], 6), (["A", "B"], 9)])
        self.assertEqual(result["dual"]["localized"], [0])
        self.assertEqual(result["events"][1], original["events"][1])
        event = result["events"][0]
        self.assertEqual((event["point"], event["call"], event["tag"]), (40, "U", 7))
        self.assertEqual(event["ranges"], [[38, 42]])
        windows = [(c.args[3]["a"], c.args[3]["b"]) for c in infer.call_args_list]
        self.assertGreaterEqual(len(set(windows)), 2)
        self.assertEqual(result["dual"]["supporting_masses"], [[0.97] * len(set(windows))])

    def test_reverse_uses_full_read_and_reverses_quality(self):
        self.base["strand"] = "-"
        self.read.sequence = self.seq.translate(bytes.maketrans(b"ACGT", b"TGCA"))[::-1]
        self.read.quality = self.qual[::-1]
        result, _, _ = self.run_case()
        self.assertEqual(result["events"][0]["raw_ranges"], [[58, 62]])

    def test_gap_in_second_trace(self):
        self.traces[1]["joins"] = [46]
        result, _, infer = self.run_case()
        infer.assert_not_called()
        self.assertEqual(result["events"], self.base["events"])
        self.assertEqual(result["dual"]["joins"], [[], [46]])

    def test_design_junction(self):
        def junction(*args):
            return dict(self.proof(*args), native=[50, 50])
        result, _, _ = self.run_case(junction)
        self.assertEqual(result["dual"]["localized"], [])

    def test_conflicting_vote_vetoes_agreement(self):
        points = iter((40, 43, 40))
        def conflicting(*args):
            p = next(points)
            return dict(self.proof(*args), point=p, ranges=[[p, p]])
        result, _, _ = self.run_case(conflicting)
        self.assertEqual(result["events"], self.base["events"])

    def test_missing_proofs(self):
        result, _, _ = self.run_case(lambda *args: None)
        self.assertEqual(result["events"], self.base["events"])

    def test_third_donor_marker(self):
        with patch.object(self.engine, "_markers", return_value={"C": [36]}):
            result, _, _ = self.run_case()
        self.assertEqual(result["events"], self.base["events"])

    def test_unstable_located_edge_blocks_other_fill(self):
        self.traces[1]["events"][1]["point"] += 6
        result, _, infer = self.run_case()
        infer.assert_not_called()
        self.assertEqual(result["dual"]["status"], "unstable")

    def test_single_edge_requires_deletion(self):
        self.base["events"] = self.base["events"][:1]
        for trace in self.traces:
            trace["donors"].pop()
            trace["events"].pop()
        result, _, infer = self.run_case()
        infer.assert_not_called()
        self.assertEqual(result["events"], self.base["events"])
        for trace in self.traces:
            trace["joins"] = [75]
        result, _, _ = self.run_case()
        self.assertEqual(result["dual"]["localized"], [0])

    def test_protect_partially_located_event(self):
        self.base["events"][0]["ranges"] = [[39, 41]]
        result, solve, _ = self.run_case()
        solve.assert_not_called()
        self.assertEqual(result["events"], self.base["events"])
