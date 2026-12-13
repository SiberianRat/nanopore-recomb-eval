import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from scripts.bp_gate_audit import audit_evidence, audit_read_evidence, replay


class GateTests(unittest.TestCase):
    def run_gate(self, j, margin=5, rel_min=0, div_max=1):
        call = SimpleNamespace(status="full_length", chimeric=False, junction=j,
                               improvement=5, E_single=20, E_split=15, best_gene="C",
                               geneA="A", geneB="B", strand="+")
        slots = [[1, 8, 4]] * 7 + [[9, 2, 6]] * 8
        detector = SimpleNamespace(genes=["A", "B", "C"], distances={},
                                   gene_slots={"A": ["a" * 4] * 15, "B": ["b" * 8] * 15},
                                   switch_margin=margin, short_improve_min=rel_min,
                                   short_div_max=div_max)

        def classify(sequence):
            detector.distances["+"] = slots
            return call

        detector.classify = classify
        return replay(detector, "ACGT", {"id": "r", "teacher_improvement": "5"})

    def test_left_short_all_fail(self):
        row = self.run_gate(7, margin=6, rel_min=22, div_max=0.24)
        self.assertEqual(row["rel_improve"], 21)
        self.assertEqual(row["divergence"], 0.25)
        self.assertEqual(row["first_gate"], "switch_margin")
        self.assertEqual(row["professor_gate"], "switch_margin|short_improve_min|short_div_max")

    def test_right_short(self):
        row = self.run_gate(8, rel_min=29)
        self.assertEqual(row["rel_improve"], 28)
        self.assertEqual(row["divergence"], 0.25)
        self.assertEqual(row["professor_gate"], "short_improve_min")

    def test_threshold_equality(self):
        with self.assertRaisesRegex(ValueError, "failed no gate"):
            self.run_gate(8, rel_min=28, div_max=0.25)

    def test_no_split(self):
        self.assertEqual(self.run_gate(None)["professor_gate"], "no_split")

    def test_unsafe_flags_and_markers(self):
        row = dict(id="r", reason="conflicting_evidence", strand="+",
                   chain_basis="global_quality_incompatible_switch_path")
        diag = dict(qc=dict(global_poor=True, strand="+"),
                    teacher=dict(strand="-", slot_dists=[
                        [1, "A", 12, 14], [3, "B", 0, 4], [5, "A", 4, 6],
                        [6, "A", 13, 20], [8, "B", 3, 4]]),
                    evidence=dict(conflicting_slots=[1, 3], repeated_slots=[5]))
        out = audit_evidence(row, diag)
        self.assertEqual(out["unsafe_flags"],
                         "global_poor|conflicting_slots|repeated_slots|opposite_strand|terminal_basis")
        self.assertEqual(out["conflicting_slots"], "[1,3]")
        self.assertEqual(out["repeated_slots"], "[5]")
        self.assertEqual(out["professor_marker_counts"], '{"A":2,"B":1}')

    def test_mosaic_strand_can_be_only_unsafe_flag(self):
        row = dict(id="r", reason="conflicting_evidence", strand="+",
                   chain_basis="panel_sequence_in_overhang", mosaic_strand="-")
        diag = {"qc": {"strand": "+"}, "teacher": {"strand": "+"}}
        self.assertEqual(audit_evidence(row, diag)["unsafe_flags"], "opposite_strand")
        for strand in ("+", "", None):
            with self.subTest(strand=strand):
                row["mosaic_strand"] = strand
                with self.assertRaisesRegex(ValueError, "no unsafe flags"):
                    audit_evidence(row, diag)

    def test_unsafe_requires_support(self):
        row = dict(id="r", reason="conflicting_evidence", strand="+", chain_basis="")
        with self.assertRaisesRegex(ValueError, "no unsafe flags"):
            audit_evidence(row, dict(qc=None, teacher=None, evidence=None))
        row["reason"] = "other"
        self.assertEqual(audit_evidence(row, {})["unsafe_flags"], "")

    def test_recompute_missing_votes(self):
        row = dict(id="r", reason="conflicting_evidence", strand="-", chain_basis="")
        diag = {"evidence": {"votes": [], "repeated_slots": [1]}}
        read, parents = object(), {"A": object()}
        window_for = Mock(return_value=("-", 3, 40, "qc"))
        new_chain = Mock()
        new_chain.return_value.assess.return_value = {"conflicting_slots": [4]}
        out = audit_read_evidence(row, diag, read, parents, window_for, new_chain)
        window_for.assert_called_once_with(read, diag, parents)
        new_chain.return_value.assess.assert_called_once_with(read, "-", 3, 40)
        self.assertEqual(out["evidence_recomputed"], 1)
        self.assertEqual(out["unsafe_flags"], "conflicting_slots")
        self.assertEqual(out["conflicting_slots"], "[4]")

    def test_recompute_conditions(self):
        row = dict(id="r", reason="conflicting_evidence", strand="+", chain_basis="")
        window_for, new_chain = Mock(return_value=None), Mock()
        diag = {"qc": {"global_poor": True}, "evidence": {"votes": [1]}}
        read, parents = object(), {}
        out = audit_read_evidence(row, diag, read, parents, window_for, new_chain)
        self.assertEqual(out["evidence_recomputed"], 0)
        window_for.assert_not_called()
        diag["evidence"] = None
        out = audit_read_evidence(row, diag, read, parents, window_for, new_chain)
        self.assertEqual(out["evidence_recomputed"], 0)
        self.assertEqual(out["unsafe_flags"], "global_poor")
        window_for.return_value = ("-", 3, 40, "qc")
        with self.assertRaisesRegex(ValueError, "window strand"):
            audit_read_evidence(row, diag, read, parents, window_for, new_chain)
        new_chain.assert_not_called()


if __name__ == "__main__":
    unittest.main()
