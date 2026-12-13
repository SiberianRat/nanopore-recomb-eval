import random
from types import SimpleNamespace
import unittest

from recomb_eval.io_preprocess import revcomp
from recomb_eval.mosaic_local import LocalPanel


def event(q, left="A", right="B", **changes):
    values = dict(left_parent=left, right_parent=right, read_cut=q, native_left=q, native_right=q,
                  kind="junction", read_cut_role="candidate_switch", position_source="exact_native_reconstruction")
    return dict(values, **changes)


class LocalEvidenceTests(unittest.TestCase):
    def setUp(self):
        rng = random.Random(41)
        a, b = (bytes(rng.choices(b"ACGT", k=140)) for _ in range(2))
        b = b[:80] + a[80:84] + b[84:]
        refs = {"A": a, "alias": a, "B": b, "C": a[:25] + b"ACGT"*5 + b[25:]}
        self.panel = LocalPanel(SimpleNamespace(construct_id=name, full_seq=seq)
                                for name, seq in refs.items())
        self.seq = a[:80] + b[80:]

    def rows(self, histories, strand="+", search="complete"):
        read = SimpleNamespace(read_id="sample",
                               sequence=self.seq if strand == "+" else revcomp(self.seq))
        result = dict(switch_detection="detected", strand=strand, search_status=search,
                      hypotheses=histories)
        return self.panel.rows(read, result)

    def test_reverse_partial_count_and_loss(self):
        first = dict(events=[event(80)])
        loss = dict(read_cut=25, parent="C", segment=1, native_start=25, native_end=45)
        second = dict(events=[event(25, "C", "alias", native_left=45),
                              event(80, "alias", kind="interior")], losses=[loss])
        one, join, two = self.rows([first, second], strand="-")
        self.assertEqual([(r["history_id"], r["history_event"]) for r in (one, two)], [(1, 1), (2, 2)])
        self.assertEqual((join["status"], join["oriented_loss_join"], join["raw_loss_join"]),
                         ("loss_unlocalized", 25, 115))
        self.assertIsNone(join["oriented_cut"])
        self.assertIsNone(join["raw_cut"])
        for row in (one, two):
            self.assertEqual((row["status"], row["local_class"]), ("consistent", "junction_or_interior"))
            self.assertEqual((row["left_group"], row["oriented_cut"], row["raw_cut"]), (("A", "alias"), 80, 60))
            for marker in (row["left_marker"], row["right_marker"]):
                a, b = marker["oriented"]
                self.assertEqual(marker["raw"], [140-b, 140-a])
                self.assertEqual(marker["word"].encode(), self.seq[a:b])

    def test_censored_projections_preserve_separate_points(self):
        histories = [dict(events=[event(q, read_cut_role="alignment_projection", kind="unknown",
                                        position_source="censored_feasible_alignment")]) for q in (80, 84)]
        rows = self.rows(histories, search="censored_state_or_edge_limit")
        self.assertEqual([(r["history_id"], r["oriented_cut"]) for r in rows], [(1, 80), (2, 84)])
        self.assertTrue(all(r["status"] == "candidate_only" for r in rows))
        self.assertTrue(all(r["local_class"] == "insufficient_evidence" for r in rows))
        self.seq = self.seq[:79] + b"N" + self.seq[80:]
        for row in self.rows(histories, search="censored_state_or_edge_limit"):
            self.assertEqual(row["status"], "incomplete")
            self.assertIsNone(row["oriented_cut"])

    def test_competitor_without_flanks_prevents_corroboration(self):
        rows = self.rows([dict(events=[event(80)]), dict(parents=["A", "B"], cuts=[80])])
        self.assertEqual([r["status"] for r in rows], ["candidate_only"])
        self.assertEqual(self.rows([dict(cuts=[80])]), [])
        row, = self.rows([dict(events=[event(80, right="alias")])])
        self.assertEqual(row["status"], "incomplete")
        self.assertIsNone(row["left_marker"])

    def test_explicit_join_without_affine_loss_record(self):
        row, = self.rows([dict(events=[event(80, read_cut_role="loss_join_only")])])
        self.assertEqual(row["status"], "loss_unlocalized")
        self.assertEqual(row["oriented_loss_join"], 80)
        self.assertIsNone(row["oriented_cut"])
