"""Read-ordered inference on deterministic synthetic donors."""

import random
import unittest
from types import SimpleNamespace

from recomb_eval.bp_walk import Walk, _finish


class WalkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = random.Random(419)
        cls.seq = {name: bytes(rng.choice(b"ACGT") for _ in range(450)) for name in "ABC"}
        spans = [(i, i + 30) for i in range(0, 450, 30)]
        cls.walk = Walk(SimpleNamespace(construct_id=name, full_seq=seq, split_coords=spans)
                        for name, seq in cls.seq.items())

    def call(self, seq, names):
        result = self.walk.propose(seq, b"I" * len(seq), 0, len(seq))
        self.assertEqual(result["status"], "ok")
        blocks = result["blocks"]
        self.assertEqual([b["donor"] for b in blocks], list(names))
        self.assertTrue(set(names) <= set(result["panel"]))
        end = 0
        for b in blocks:
            self.assertEqual(set(b), {"donor", "start", "end", "x", "y", "count"})
            self.assertLessEqual(end, b["start"])
            self.assertLessEqual(b["end"], len(seq))
            self.assertGreaterEqual(b["count"], 2)
            self.assertLessEqual(9 * b["count"], min(b["end"] - b["start"], b["y"] - b["x"]))
            ref = self.seq[b["donor"]]
            self.assertEqual(seq[b["start"]:b["start"] + 9], ref[b["x"]:b["x"] + 9])
            self.assertEqual(seq[b["end"] - 9:b["end"]], ref[b["y"] - 9:b["y"]])
            end = b["end"]
        return result

    def test_duplicate(self):
        fragment = self.seq["A"][100:190]
        a, b = self.call(fragment * 2, "AA")["blocks"]
        self.assertLess(b["x"], a["y"] - 60)

    def test_return(self):
        a, b = self.seq["A"], self.seq["B"]
        blocks = self.call(a[270:360] + b[90:180] + a[30:120], "ABA")["blocks"]
        self.assertLess(blocks[2]["y"], blocks[0]["x"])

    def test_non_design_order(self):
        seq = self.seq["C"][300:390] + self.seq["A"][30:120] + self.seq["B"][180:270]
        self.call(seq, "CAB")

    def test_indel_and_deletion(self):
        a = self.seq["A"]
        self.call(a[:150] + b"G" + a[150:300], "A")
        left, right = self.call(a[:90] + a[240:330], "AA")["blocks"]
        self.assertGreater(right["x"] - left["y"], 130)

    def test_supported_interruption(self):
        a = self.seq["A"]
        self.call(a[:90] + self.seq["B"][90:144] + a[144:240], "ABA")

    def test_unsupported_gap(self):
        a = self.seq["A"]
        result = self.call(a[:90] + b"N" * 120 + a[210:300], "A")
        self.assertEqual([b["donor"] for b in result["stage1"]], ["A", "A"])

    def test_one_base_native_overlap(self):
        first = dict(donor="A", start=10, end=43, x=90, y=123, count=3)
        second = dict(donor="A", start=43, end=76, x=122, y=155, count=3)
        blocks = _finish([first, second], {"A": 6}, lambda lo, hi: False)
        self.assertEqual(blocks, [dict(first, end=76, y=155, count=5)])

    def test_weak_isolated_donor(self):
        left = dict(donor="A", start=0, end=27, x=90, y=117, count=3)
        island = dict(donor="B", start=27, end=45, x=9, y=27, count=2)
        right = dict(donor="A", start=45, end=72, x=135, y=162, count=3)
        path = [left, island, right]

        def supported(lo, hi):
            return lo <= island["start"] and island["end"] <= hi

        self.assertEqual(_finish(path, {"A": 6, "B": 2}, supported), [left, right])
        self.assertEqual(_finish(path, {"A": 6, "B": 3}, supported), path)
        weak_flank = [dict(left, count=2), island, right]
        self.assertEqual(_finish(weak_flank, {"A": 5, "B": 2}, supported), weak_flank)
        self.assertEqual(_finish(path[1:], {"A": 3, "B": 2}, supported), path[1:])

    def test_quality_and_bounds(self):
        a = self.seq["A"]
        for seq, q, lo, hi in [(a, b"&" * len(a), 0, len(a)), (b"", b"", 0, 0),
                               (a, b"I", 0, 9), (a, b"I" * len(a), -1, 30),
                               (a, b"\x7f" * len(a), 0, 30)]:
            with self.subTest(lo=lo, hi=hi):
                result = self.walk.propose(seq, q, lo, hi)
                self.assertFalse(result["blocks"] or result["stage1"])
                self.assertNotEqual(result["status"], "ok")


if __name__ == "__main__":
    unittest.main()
