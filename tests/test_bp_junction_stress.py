"""Check near-junction truth against explicit donor splices on unequal native axes."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bp_junction_stress import shifted_template


def donor(name, seq, boundary):
    return SimpleNamespace(construct_id=name, full_seq=seq,
                           split_coords=[(0, boundary), (boundary, len(seq))])


class JunctionStressTests(unittest.TestCase):
    def setUp(self):
        self.left = donor("left", b"AAAAACGTACCCC", 7)
        self.right = donor("right", b"TTTTTTTCGTAGGGG", 9)

    def test_equivalent_splices_on_both_sides(self):
        for shift in (-4, -1, 1, 4):
            with self.subTest(shift=shift):
                seq, event = shifted_template(self.left, self.right, 1, shift)
                x, y = 7 + shift, 9 + shift
                a, b = self.left.full_seq, self.right.full_seq
                self.assertEqual(seq, a[:x] + b[y:])
                support = [p for p in range(1, len(a) + 1)
                           if 0 <= y + p - x < len(b) and a[:p] + b[y + p - x:] == seq]
                lo, hi = event["equivalent_clean"]
                self.assertEqual(support, list(range(lo, hi + 1)))
                crosses = abs(shift) == 1
                self.assertEqual((lo, hi), (5, 9) if crosses else (x, x))
                self.assertEqual(event, dict(
                    index=1, left="left", right="right", native=[x, y],
                    slot=1 if shift < 0 else 2, generating_type="I", clean_cut=x,
                    equivalent_clean=[lo, hi], boundary_index=1, signed_offset=shift,
                    location="junction_or_interior" if crosses else "interior_only",
                ))

    def test_interior_required_on_both_axes(self):
        short = donor("short", b"ACGTA", 3)
        for left, right in ((self.left, short), (short, self.right)):
            for shift in (-4, -3, 0, 2, 3):
                with self.subTest(left=left.construct_id, shift=shift):
                    self.assertIsNone(shifted_template(left, right, 1, shift))

    def test_equivalent_splices_keep_both_segments(self):
        ref = donor("a", b"AAAAAAA", 4)
        other = donor("b", b"AAAAAAA", 4)
        _, event = shifted_template(ref, other, 1, 1)
        self.assertEqual(event["equivalent_clean"], [1, 6])

    def test_deletion_touching_equivalence_changes_read_label(self):
        from bp_generate import event_truth

        seq, event = shifted_template(self.left, self.right, 1, 1)
        length = len(seq) - 2
        row = event_truth(event, [(3, 5)], list(range(length + 1)), length, False)
        self.assertEqual((row["location"], row["cut"]), ("insufficient_evidence", 6))


if __name__ == "__main__":
    unittest.main()
