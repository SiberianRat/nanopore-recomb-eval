"""Regression tests for Phred-weighted, gap-aware consensus calls."""

from multiprocessing import Pool
import unittest

from recomb_eval import audit
from recomb_eval.error_model import calibrate_from_control
from recomb_eval.io_preprocess import FastqRead
from recomb_eval.reference import discover_denovo_references, polish


def read(sequence, quality, rank=25):
    return FastqRead("read", sequence, quality, rank)


class QualityConsensusTests(unittest.TestCase):
    def test_conflicting_qualities_are_local_to_each_base(self):
        # The same minority read wins only at its high-quality position.
        reads = [read(b"AC", b"++"), read(b"AC", b"++"), read(b"GT", b"I#")]
        self.assertEqual(polish(reads), b"GC")

    def test_log_likelihood_and_quality_cap(self):
        # Two Q10 calls outweigh one Q21 call under the substitution model.
        self.assertEqual(polish([read(b"A", b"+")] * 2 + [read(b"C", b"6")]), b"A")
        # A Q93 byte counts as Q40, tying the seed.
        self.assertEqual(polish([read(b"G", b"I", 30), read(b"T", b"~")]), b"G")

    def test_equal_qualities_and_zero_weight_majority_and_ties(self):
        for byte in (b"I", b"!", b'"'):
            with self.subTest(quality=byte):
                # Seed G wins a tie at column 1. At column 2 the seed G is
                # outvoted and A precedes C. Column 3 has a clear majority.
                reads = [read(b"GGG", byte * 3, 30), read(b"GAC", byte * 3),
                         read(b"TAC", byte * 3), read(b"TCC", byte * 3),
                         read(b"NCC", byte * 3)]
                self.assertEqual(polish(reads), b"GAC")

    def test_ambiguous_calls_and_zero_evidence_are_column_local(self):
        reads = [read(b"NAN", b"~!~", 30), read(b"CCN", b"#!~"),
                 read(b"NCN", b"~!~")]
        self.assertEqual(polish(reads), b"CCN")

    def test_aligned_quality_after_insertion_and_structural_majorities(self):
        seed = b"TAGCTAGGATCTACGTGACT"
        # All three variant reads insert at boundary 4 and delete base 15.
        # Within that shifted block reference position 9 is query position 10.
        common = b"TAGCATAGGATCTACGGACT"
        minority = b"TAGCGTAGGACCTACGGACT"
        peak = bytearray(b"!" * len(minority))
        peak[4] = peak[10] = ord("I")
        reads = [read(seed, b"#" * len(seed), 40), read(common, b"#" * len(common)),
                 read(common, b"#" * len(common)), read(minority, bytes(peak))]
        # The two low-quality inserted As win, while the high-quality aligned C wins.
        self.assertEqual(polish(reads), b"TAGCATAGGACCTACGGACT")

    def test_equal_quality_tie_across_worker_chunks(self):
        # Sorted runs span three chunks. Only the final global tally is tied.
        reads = [read(b"T", b":", 30)] * 65 + [read(b"A", b":")] * 65
        self.assertEqual(polish(reads), b"T")
        with Pool(2) as pool:
            self.assertEqual(audit.consensus(pool, reads), (b"T", 1, 130))

    def test_denovo_and_inferred_calibration_use_weighted_polish(self):
        prefix = b"CATGCTCGTACGAGTCAGGA"
        reads = [read(prefix + b"A", b"I" * len(prefix) + b"#")] * 2
        reads.append(read(prefix + b"T", b"I" * (len(prefix) + 1)))
        references = discover_denovo_references(reads, num_fragments=1)
        self.assertEqual([c.full_seq for c in references.constructs], [prefix + b"T"])
        model = calibrate_from_control(reads, workers=1)
        # Against the inferred T, one read is exact and two have one edit.
        self.assertEqual(model.control_error_pmf, (1 / 3, 2 / 3))
