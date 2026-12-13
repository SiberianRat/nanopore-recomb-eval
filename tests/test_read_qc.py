import math
import random
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from recomb_eval.io_preprocess import revcomp
from recomb_eval.read_qc import QC_FIELDS, QCPanel


class ReadQCTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = random.Random(415)
        cls.slots = tuple(bytes(rng.choice(b"ACGT") for _ in range(30)) for _ in range(15))
        cls.core = b"".join(cls.slots)
        coords = tuple((30 * i, 30 * (i + 1)) for i in range(15))
        parents = [SimpleNamespace(construct_id="A", full_seq=cls.core,
                                   fragments=cls.slots, split_coords=coords)]
        cls.panel = QCPanel(SimpleNamespace(constructs=tuple(parents)))

    def check_read(self, seq, quality=True):
        if quality is True:
            quality = b"I" * len(seq)
        read = SimpleNamespace(read_id="read", sequence=seq, quality=quality, q_mean=3.0)
        result = self.panel.inspect(read)
        self.assertEqual(set(result), set(QC_FIELDS))
        return result

    def test_flanks_and_orientation(self):
        oriented = b"T" * 57 + self.core + b"A" * 65
        for strand, seq in (("+", oriented), ("-", revcomp(oriented))):
            with self.subTest(strand=strand):
                r = self.check_read(seq)
                self.assertEqual((r["route"], r["strand"], r["lo"], r["hi"]),
                                 ("standard", strand, 57, 57 + len(self.core)))
                self.assertTrue(r["allow_location"])

    def test_two_ended_loss(self):
        shortened = b"".join(self.slots[:3] + self.slots[11:])
        r = self.check_read(shortened)
        self.assertEqual((r["route"], r["lo"], r["hi"]), ("loss", 0, len(shortened)))
        self.assertTrue(r["suspected_loss"])
        self.assertTrue(r["allow_location"])

        q = b"I" * 80 + b"*" * 10 + b"I" * (len(shortened) - 90)
        r = self.check_read(shortened, q)
        self.assertEqual((r["route"], r["reason"]), ("rescue", "local_quality_dropout"))
        self.assertTrue(r["suspected_loss"])
        self.assertTrue(r["allow_location"])

    def test_exclusions(self):
        for seq in (self.core[:180], self.core[150:300], self.core * 2,
                    b"G" * 450, b"N" * 450, self.core + revcomp(self.core)):
            with self.subTest(length=len(seq), prefix=seq[:8]):
                r = self.check_read(seq)
                self.assertEqual(r["route"], "excluded")
                self.assertFalse(r["allow_location"])

    def test_damaged_end_can_be_rescued(self):
        oriented = b"N" * 30 + self.core[30:]
        r = self.check_read(revcomp(oriented))
        self.assertEqual((r["route"], r["strand"], r["lo"], r["hi"]),
                         ("rescue", "-", None, len(oriented)))
        self.assertIsNone(r["core_q"])

    def test_missing_endpoint_uses_whole_read_quality_budget(self):
        seq = self.core[30:]
        for quality, poor in ((b"+", True), (b",", False)):  # Q10 and Q11, 30 bases per fragment
            with self.subTest(quality=quality):
                r = self.check_read(seq, quality * len(seq))
                self.assertEqual((r["route"], r["reason"]), ("rescue", "uncertain_panel_end"))
                self.assertIsNone(r["lo"])
                self.assertIsNone(r["expected_errors_per_fragment"])
                self.assertIs(r["global_poor"], poor)
                self.assertIs(r["quality_alert"], poor)
                self.assertFalse(r["allow_location"])

    def test_quality_measures_follow_oriented_core(self):
        seq = b"G" * 20 + self.core + b"A" * 10
        q = b"+" * 20 + b"?" * 50 + b"I" * 100 + b"+" * 50 + b"I" * 250 + b"+" * 10
        r = self.check_read(revcomp(seq), q[::-1])
        self.assertEqual(r["route"], "rescue")
        self.assertTrue(r["quality_alert"])
        self.assertTrue(r["allow_location"])
        self.assertEqual(r["longest_weak_run"], 50)
        self.assertAlmostEqual(r["poor_fraction"], 100 / 450)
        total = 50 * 0.001 + 350 * 0.0001 + 50 * 0.1
        self.assertAlmostEqual(r["raw_q"], -10 * math.log10((total + 30 * 0.1) / 480), places=5)
        self.assertAlmostEqual(r["core_q"], -10 * math.log10(total / 450), places=5)
        self.assertAlmostEqual(r["worst50_q"], 10, places=5)
        self.assertAlmostEqual(r["left50_q"], 30, places=5)
        self.assertAlmostEqual(r["right50_q"], 40, places=5)

    def test_relative_variation_in_good_calls(self):
        q = b":" * 200 + b"I" * 250  # Q25 and Q40
        r = self.check_read(self.core, q)
        self.assertAlmostEqual(r["poor_fraction"], 200 / 450)
        self.assertEqual(r["longest_weak_run"], 200)
        self.assertEqual((r["route"], r["quality_alert"]), ("standard", False))

    def test_uniform_high_error_burden(self):
        r = self.check_read(self.core, b"*" * len(self.core))
        self.assertEqual(r["poor_fraction"], 0)
        self.assertTrue(r["global_poor"])
        self.assertTrue(r["quality_alert"])
        self.assertAlmostEqual(r["expected_errors_per_fragment"], 30 * 10 ** -0.9, places=5)
        self.assertEqual((r["route"], r["allow_location"]), ("rescue", False))

    def test_location_requires_internal_support_and_unambiguous_sequence(self):
        seq = self.core[:150] + b"N" * 6 + self.core[156:]
        sparse = b"".join(self.slots[:2] + self.slots[-2:])
        for damaged in (seq, sparse):
            q = b"*" * 10 + b"I" * (len(damaged) - 10)
            r = self.check_read(damaged, q)
            self.assertEqual(r["route"], "rescue")
            self.assertTrue(r["quality_alert"])
            self.assertFalse(r["allow_location"])

    def test_profile_preserves_instrument_phred_aggregates(self):
        seq = revcomp(b"A" * 20 + self.core + b"C" * 10)
        q = (b"!" * 20 + b"I" * 450 + b"5" * 10)[::-1]
        with patch.object(self.panel, "profile", {}), patch(
            "recomb_eval.read_qc.error_probs", return_value=np.full(len(seq), 0.01)
        ):
            r = self.check_read(seq, q)
        self.assertAlmostEqual(r["raw_q"], 20)
        self.assertAlmostEqual(r["core_q"], 20)
        self.assertAlmostEqual(r["core_phred_q"], 40)
        mean_error = (20 + 450 * 0.0001 + 10 * 0.01) / len(seq)
        self.assertAlmostEqual(r["raw_phred_q"], -10 * math.log10(mean_error))

    def test_missing_quality_abstains(self):
        for quality in (None, b"", b"\x00" * len(self.core)):
            r = self.check_read(self.core, quality)
            self.assertEqual(r["route"], "excluded")
            self.assertIs(r["global_poor"], False)
            self.assertIsNone(r["raw_q"])
            self.assertIsNone(r["core_q"])
            self.assertIsNone(r["raw_phred_q"])
            self.assertIsNone(r["core_phred_q"])
