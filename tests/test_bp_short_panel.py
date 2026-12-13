"""Short-panel evidence and baseline preservation on a mock lattice."""

import unittest
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

from recomb_eval.bp_short_panel import ShortPanel


def event(left, right, point=None):
    return dict(left=left, right=right, point=point, call="U",
                native=None if point is None else [12, 4], source="none" if point is None else "bridge",
                ranges=[] if point is None else [[point - 1, point + 1]])


class ShortPanelTests(unittest.TestCase):
    def setUp(self):
        self.a = b"AAAACCCCGGGGTTTT"
        self.b = b"GATTACAG" * 2
        self.c = b"TGCATGCAGTCATGCA"
        refs = dict(A=self.a, B=self.b, C=self.c, X=self.a[:8])
        self.engine = ShortPanel(SimpleNamespace(construct_id=n, full_seq=s)
                                 for n, s in refs.items())
        self.base = dict(id="r", state="D", strand="+", events=[event("A", "C", 20)])
        self.read = self.fastq(self.a + self.b[:8] + self.c)
        self.path = self.trace(["A", "B", "C"], [16, 8, 16], 12)

    @staticmethod
    def fastq(seq):
        return SimpleNamespace(sequence=seq, quality=b"I" * len(seq))

    @staticmethod
    def trace(chain, lengths, cost):
        edges = []
        point = 0
        for k, size in enumerate(lengths[:-1]):
            point += size
            edges.append(dict(left=chain[k], right=chain[k + 1], point=point, native=[size, 0]))
        return dict(donors=chain, events=edges, joins=[], cost=cost)

    def test_single_specific_eight_nominates_and_preserves_located_shortcut(self):
        rival = self.trace(["A", "C"], [16, 24], 13)
        before = deepcopy(self.base)
        self.assertNotIn("B", self.engine._markers(self.read.sequence, self.read.quality))
        self.assertEqual(self.engine.index8[self.b[:8]], "B")
        with patch("recomb_eval.bp_short_panel._solve", side_effect=[self.path, self.path, rival]) as solve:
            row = self.engine.expand(self.base, self.read)
        self.assertEqual(self.base, before)
        self.assertEqual([c.args[-1] for c in solve.call_args_list], [6, 9, 6])
        self.assertEqual(solve.call_args.args[-2], ["A", "C"])
        diag = row["short_panel"]
        self.assertEqual((diag["status"], diag["panel"]), ("expanded", ["A", "C", "B"]))
        self.assertEqual(diag["rough"], [16, 24])
        self.assertEqual(diag["edges"], self.path["events"])
        self.assertEqual(diag["superseded"], before["events"])
        self.assertEqual([(e["left"], e["right"]) for e in row["events"]], [("A", "B"), ("B", "C")])
        for e in row["events"]:
            self.assertEqual((e["call"], e["point"], e["native"], e["ranges"], e["source"]),
                             ("U", None, None, [], "none"))

    def test_known_return_with_shared_eight_and_ordered_anchors(self):
        old = dict(self.base, events=[event("A", "C", 16), event("C", "B")])
        read = self.fastq(self.a + self.c + self.a[:8] + self.b)
        path = self.trace(["A", "C", "A", "B"], [16, 16, 8, 16], 18)
        with patch("recomb_eval.bp_short_panel._solve", return_value=path) as solve:
            row = self.engine.expand(old, read)
        self.assertEqual(solve.call_count, 2)
        self.assertEqual(row["short_panel"]["status"], "expanded")
        self.assertIs(row["events"][0], old["events"][0])
        self.assertEqual(row["short_panel"]["superseded"], [])

    def test_shared_eight_cannot_add_another_direct_transition(self):
        old = dict(self.base, events=[event("A", "C", 16)])
        read = self.fastq(self.a + self.c + self.a[:8] + self.c)
        path = self.trace(["A", "C", "A", "C"], [16, 16, 8, 16], 18)
        with patch("recomb_eval.bp_short_panel._solve", return_value=path):
            row = self.engine.expand(old, read)
        self.assertEqual(row["short_panel"]["status"], "weak_block")
        self.assertIs(row["events"], old["events"])

    def test_competing_single_and_one_switch_retain_baseline(self):
        for rival in (self.trace(["A"], [40], 11),
                      self.trace(["A", "C"], [16, 24], 12)):
            with self.subTest(rival=rival["donors"]), patch("recomb_eval.bp_short_panel._solve",
                    side_effect=[self.path, self.path, rival]):
                row = self.engine.expand(self.base, self.read)
            self.assertEqual(row["short_panel"]["status"], "no_net_gain")
            self.assertIs(row["events"], self.base["events"])
            self.assertIn("B", row["short_panel"]["panel"])

    def test_j_retains_events_and_reports_panel(self):
        old = deepcopy(self.base)
        old["events"][0]["call"] = "J"
        with patch("recomb_eval.bp_short_panel._solve") as solve:
            row = self.engine.expand(old, self.read)
        solve.assert_not_called()
        self.assertIs(row["events"], old["events"])
        self.assertIn("B", row["short_panel"]["panel"])

    def test_reverse_orientation_and_join_union(self):
        seq = self.read.sequence.translate(bytes.maketrans(b"ACGT", b"TGCA"))[::-1]
        read = SimpleNamespace(sequence=seq, quality=b"H" + b"I" * (len(seq) - 1))
        rival = self.trace(["A"], [40], 15)
        second = dict(self.path, joins=[32])
        first = dict(self.path, joins=[2])
        with patch("recomb_eval.bp_short_panel._solve",
                   side_effect=[first, second, rival]) as solve:
            row = self.engine.expand(dict(self.base, strand="-"), read)
        self.assertEqual(solve.call_args_list[0].args[:2], (self.read.sequence, read.quality[::-1]))
        self.assertEqual(row["short_panel"]["status"], "expanded")
        self.assertEqual(row["short_panel"]["joins"], [2, 32])
