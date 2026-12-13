import random
import unittest
from types import SimpleNamespace

from recomb_eval.bp_walk_cut import _anchor
from recomb_eval.bp_walk_refine import refine


def parent(seed):
    rng = random.Random(seed)
    return bytes(rng.choice(b"ACGT") for _ in range(600))


def walk(**parents):
    slots = [(i, i + 40) for i in range(0, 600, 40)]
    return SimpleNamespace(refs={
        name: SimpleNamespace(full_seq=seq, split_coords=slots)
        for name, seq in parents.items()
    })


def block(donor, start, end, x):
    return dict(donor=donor, start=start, end=end, x=x,
                y=x + end - start, count=3)


class RefineTests(unittest.TestCase):
    def setUp(self):
        self.p, self.q = parent(71), parent(83)

    def test_recovers_both_terminals_without_panel_unique_words(self):
        p = self.p
        w = walk(A=p, B=p)
        core = p[:60] + p[220:300] + p[80:155] + p[345:]
        seq = b"NNN" + core + b"NN"
        a = block("A", 63, 143, 220)
        b = block("A", 143, 218, 80)
        old = [a.copy(), b.copy()]
        got = refine(w, seq, b"I" * len(seq), 3, len(seq) - 2, [a, b])
        self.assertEqual(got[1:-1], old)
        self.assertEqual([v["donor"] for v in got], ["A"] * 4)
        self.assertTrue(got[0]["local_only"] and got[-1]["local_only"])
        self.assertLessEqual(got[0]["start"] - 3, 9)
        self.assertLessEqual(len(seq) - 2 - got[-1]["end"], 9)
        for v in got:
            _anchor(w.refs, seq, v)
        self.assertTrue(all(l["end"] <= r["start"] for l, r in zip(got, got[1:])))
        self.assertEqual([a, b], old)

    def test_ordinary_chain_and_single_repeat(self):
        p = self.p
        seq = p
        blocks = [block("A", 30, 75, 30), block("A", 285, 360, 285)]
        w = walk(A=p)
        result = refine(w, seq, b"I" * len(seq), 0, len(seq), blocks)
        self.assertEqual(result, blocks)
        self.assertIsNot(result, blocks)
        self.assertIsNot(result[0], blocks[0])
        single = p[:240] + p[100:]
        blocks = [block("A", 20, 210, 20), block("A", 270, len(single) - 50, 130)]
        self.assertEqual(refine(w, single, b"I" * len(single), 0, len(single), blocks), blocks)

    def test_terminal_veto_for_competing_offset_or_low_quality(self):
        p = self.p
        p = p[:150] + p[:36] + p[186:]
        seq = p[:54] + p[204:270] + p[50:115]
        blocks = [block("A", 54, 120, 204), block("A", 120, 185, 50)]
        w = walk(A=p)
        self.assertEqual(refine(w, seq, b"I" * 185, 0, 185, blocks), blocks)
        seq = self.p[:54] + self.p[204:270] + self.p[50:115]
        qual = b"&" * 54 + b"I" * 131
        self.assertEqual(refine(walk(A=self.p), seq, qual, 0, 185, blocks), blocks)

    def test_long_gap_shrinks_with_valid_edges_and_original_counts(self):
        p, q = self.p, self.q
        seq = p[150:290] + q[70:210]
        blocks = [block("A", 0, 54, 150), block("B", 222, 280, 152)]
        w = walk(A=p, B=q)
        old = [v.copy() for v in blocks]
        got = refine(w, seq, b"I" * 280, 0, 280, blocks)
        a, b = got
        self.assertTrue(54 < a["end"] <= 140)
        self.assertTrue(140 <= b["start"] < 222)
        self.assertLess(b["start"] - a["end"], 40)
        self.assertEqual([v["count"] for v in got], [3, 3])
        self.assertEqual(blocks, old)
        for v in got:
            _anchor(w.refs, seq, v)
        narrow = [block("A", 0, 100, 150), block("B", 210, 280, 140)]
        self.assertEqual(refine(w, seq, b"I" * 280, 0, 280, narrow), narrow)

    def test_shared_gap_and_disconnected_evidence(self):
        p, q = self.p, self.q
        shared = q[:74] + p[314:482] + q[242:]
        blocks = [block("A", 0, 54, 260), block("B", 222, 280, 242)]
        seq = p[260:400] + shared[160:300]
        w = walk(A=p, B=shared)
        self.assertEqual(refine(w, seq, b"I" * 280, 0, 280, blocks), blocks)
        seq = p[260:400] + q[160:300]
        qual = bytearray(b"I" * 280)
        qual[54:101] = qual[175:222] = b"!" * 47
        result = refine(walk(A=p, B=q), seq, bytes(qual), 0, 280, blocks)
        self.assertEqual(result, blocks)
