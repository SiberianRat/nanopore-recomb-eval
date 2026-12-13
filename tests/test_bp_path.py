"""Synthetic read-space and topology regression tests for the opt-in sidecar."""

import copy
import random
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from recomb_eval.bp_path import BreakpointPath, Run, _reconcile


def event(left, right, point=None, call="U"):
    return dict(left=left, right=right, point=point, call=call, source="baseline",
                ranges=[] if point is None else [[point, point]], native=None)


class PathTest(unittest.TestCase):
    def setUp(self):
        rng = random.Random(9251)
        a = bytes(rng.choice(b"ACGT") for _ in range(174))
        b = a.translate(bytes.maketrans(b"ACGT", b"CGTA"))
        refs = []
        for name, seq in (("A", a), ("B", b)):
            refs.append(SimpleNamespace(construct_id=name, full_seq=seq,
                                        split_coords=[(0, len(seq))]))
        self.engine = BreakpointPath(refs)
        self.cuts = [60, 81, 106]
        self.seq = a[:60] + b[60:81] + a[81:106] + b[106:]
        # Leave 29 intact A bases after the early false seed and compensating indels.
        self.seq = self.seq[:12] + b[142:153] + b"N" + self.seq[23:30] + self.seq[31:]

    def rows(self, events, strand="+", state="D"):
        base = dict(id="r", state=state, strand=strand, events=events, extra_candidates=[])
        evidence = dict(id="r", state=state, strand=strand, deletions=[],
                        events=[dict(left=e["left"], right=e["right"]) for e in events])
        return base, evidence

    def read(self, strand="+", q=30):
        seq = self.seq
        if strand == "-":
            seq = seq.translate(bytes.maketrans(b"ACGT", b"TGCA"))[::-1]
        return SimpleNamespace(read_id=b"r", sequence=seq, quality=bytes([q + 33]) * len(seq))

    def test_short_blocks_and_repeated_pair(self):
        for strand in ("+", "-"):
            with self.subTest(strand=strand):
                old = event("A", "B", 106, "I")
                old.update(p_joint5=0.9, cut_sets_95=[[100, 112]])
                base, evidence = self.rows([old], strand)
                before = copy.deepcopy((base, evidence))
                result = self.engine.row(base, evidence, self.read(strand))
                events = result["events"]
                self.assertEqual([e["point"] for e in events], self.cuts)
                self.assertEqual(result["path_diagnostics"]["donors"], ["A", "B", "A", "B"])
                self.assertEqual(events[-1], old)
                for e in events[:2]:
                    self.assertEqual((e["source"], e["call"]), ("path", "U"))
                    raw = len(self.seq) - e["point"] if strand == "-" else e["point"]
                    self.assertEqual(e["raw_ranges"], [[raw, raw]])
                self.assertEqual((base, evidence), before)

    def test_guarded_topology(self):
        for call, join, state in (("J", None, "D"), ("I", 81, "D"), ("I", None, "N"), ("I", None, "U")):
            with self.subTest(call=call, join=join, state=state):
                base, evidence = self.rows([event("A", "B", 106, call)], state=state)
                if join is not None:
                    evidence["deletions"] = [dict(join=join, length=1)]
                result = self.engine.row(base, evidence, self.read())
                self.assertEqual(result["events"], base["events"])
                self.assertEqual(result["state"], state)

    def test_order_against_unaligned_located_event(self):
        old = [event("A", "B", 120), event("B", "A")]
        hits = [dict(left="B", right="A", a=72, b=88)]
        proposals = [event("B", "A", 81)]
        events, status = _reconcile(old, hits, proposals)
        self.assertEqual((events, status), (old, "unchanged"))

    def test_local_quality_gate_and_frozen_point(self):
        base, evidence = self.rows([event("A", "B", 106, "B")])
        def infer(seq, qual, refs, hit, joins):
            self.assertEqual((seq, joins), (self.seq, []))
            p = next(p for p in self.cuts if hit["a"] <= p <= hit["b"])
            return dict(point=p, ranges=[[p, p]], native=[p, p], mass=0.99, reason="test")

        module = SimpleNamespace(infer=infer)
        with patch.dict(sys.modules, {"recomb_eval.bp_evidence": module}), \
                patch.object(self.engine, "_exact", return_value=None):
            low = self.engine.row(base, evidence, self.read(q=17), "local")
            high = self.engine.row(base, evidence, self.read(q=18), "local")
        self.assertEqual([e["source"] for e in low["events"]], ["local", "local", "baseline"])
        self.assertEqual(low["events"][-1], base["events"][0])
        self.assertEqual(high["events"], base["events"])

    def test_indel_inside_exact_window(self):
        a, b = self.engine.seq["A"], self.engine.seq["B"]
        disrupted = a[:60] + b[60:81] + a[81:106] + b[106:]
        disrupted = disrupted[:20] + b[142:153] + b"N" + disrupted[31:48] + disrupted[49:]
        hit = dict(left="A", right="B", a=41, b=68, u=40, v=68)
        self.assertIsNone(self.engine._exact(disrupted, b"I" * len(disrupted), hit))

    def test_local_models_join_inside_anchors(self):
        base, evidence = self.rows([event("A", "B", 106, "I")])
        evidence["deletions"] = [dict(join=55, length=1)]
        def infer(seq, qual, refs, hit, joins):
            self.assertEqual(joins, [55])
            self.assertTrue(hit["a"] <= 55 < 60 <= hit["b"])
            return dict(point=60, native=[60, 60], ranges=[[60, 60]], mass=0.83, reason="test")

        with patch.dict(sys.modules, {"recomb_eval.bp_evidence": SimpleNamespace(infer=infer)}):
            result = self.engine.row(base, evidence, self.read(q=17), "local")
        self.assertEqual([e["point"] for e in result["events"]], self.cuts)
        first = result["events"][0]
        self.assertEqual((first["source"], first["mass"], first["call"]), ("local", 0.83, "U"))

    def test_slot_fallback_and_junction_guard(self):
        for ref in self.engine.refs.values():
            ref.split_coords = [(0, 60), (60, 80), (80, 174)]
        base, evidence = self.rows([event("A", "B")])
        evidence["events"][0].update(left_slot=1, right_slot=2, path_support=0.75)
        proof = dict(point=60, ranges=[[60, 60]], native=[60, 60], mass=0.73)
        module = SimpleNamespace(infer=lambda *args: proof)
        with patch.dict(sys.modules, {"recomb_eval.bp_evidence": module}), \
                patch.object(self.engine, "chain", return_value=([], [], "no_runs")):
            result = self.engine.row(base, evidence, self.read(q=16), "local")
            self.assertEqual(result["events"][0]["point"], 60)
            self.assertEqual(result["events"][0]["mass"], 0.73)
            broken = self.seq[:59] + b"N" + self.seq[60:]
            read = self.read(q=16)
            read.sequence = broken
            result = self.engine.row(base, evidence, read, "local")
            self.assertEqual(result["events"], base["events"])
            evidence["events"][0]["path_support"] = 0.74
            result = self.engine.row(base, evidence, self.read(q=16), "local")
            self.assertEqual(result["events"], base["events"])

    def test_disjoint_fallback_anchors(self):
        for ref in self.engine.refs.values():
            ref.split_coords = [(0, 60), (60, 174)]
        runs = [Run(24, 60, "A", 24), Run(60, 81, "B", 60),
                Run(124, 160, "A", 24), Run(160, 181, "B", 60)]
        detail = dict(left="A", right="B", left_slot=1, right_slot=2)
        self.assertIsNone(self.engine._slot_hit(runs, detail, -1, 200, [], None, None))

    def test_weak_and_unknown_singleton_blocks(self):
        a, b = self.engine.seq["A"], self.engine.seq["B"]
        c = b.translate(bytes.maketrans(b"ACGT", b"CGTA"))
        ref = SimpleNamespace(construct_id="C", full_seq=c,
                              split_coords=[(0, len(c))])
        engine = BreakpointPath([*self.engine.refs.values(), ref])
        for width in (16, 19, 22):
            with self.subTest(width=width):
                seq = a[:60] + c[60:60 + width] + b[60 + width:]
                qual = b"I" * len(seq)
                donors, _, _ = engine.chain(seq, qual, [], {"A", "B"})
                self.assertEqual(donors, ["A", "C", "B"] if width >= 22 else ["A", "B"])
                donors, _, _ = engine.chain(seq, qual, [], {"A", "B", "C"})
                self.assertEqual(donors, ["A", "C", "B"] if width >= 18 else ["A", "B"])

    def test_repeated_kmer_inside_overlap(self):
        seq = self.engine.seq["A"][:40]
        self.engine.index[seq[12:23]] = None
        runs = self.engine._runs(seq, b"I" * len(seq))
        self.assertEqual(runs, [Run(0, 40, "A", 0)])

    def test_local_veto_requires_contained_third_donor_run(self):
        hit = dict(left="A", right="B", a=6, b=28, u=6, v=28)
        infer = Mock(return_value=None)
        module = SimpleNamespace(infer=infer)
        qual = b"I" * len(self.seq)
        with patch.dict(sys.modules, {"recomb_eval.bp_evidence": module}), \
                patch.object(self.engine, "_runs") as runs:
            runs.return_value = [Run(16, 28, "C", 40)]
            self.engine._local(self.seq, qual, "+", hit, [28])
            infer.assert_not_called()
            runs.return_value = [Run(5, 17, "C", 40), Run(17, 29, "C", 60)]
            self.engine._local(self.seq, qual, "+", hit, [28])
            infer.assert_called_once_with(self.seq, qual, self.engine.refs, hit, [28])


if __name__ == "__main__":
    unittest.main()
