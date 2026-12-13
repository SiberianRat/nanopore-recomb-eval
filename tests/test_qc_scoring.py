import unittest
from types import SimpleNamespace

import numpy as np

from recomb_eval.io_preprocess import revcomp
from recomb_eval.mosaic import MosaicCaller, _qc_scoring
from recomb_eval.qc_profile import error_probs


class QCScoringTests(unittest.TestCase):
    def setUp(self):
        self.seq = b"ACGTTAGCACCTGATCGATGGACCTACTGA"
        coords = tuple((i, i + 2) for i in range(0, len(self.seq), 2))
        fragments = tuple(self.seq[a:b] for a, b in coords)
        parent = SimpleNamespace(construct_id="P", full_seq=self.seq,
                                 fragments=fragments, split_coords=coords)
        self.caller = MosaicCaller(SimpleNamespace(constructs=(parent,)))

    def score(self, char):
        return _qc_scoring(self.caller.panel, self.seq, char * len(self.seq),
                           0, len(self.seq), None, self.caller.cfg)

    def test_raw_quality_orders_cost_and_fit_in_opposite_directions(self):
        low_weights, low_fit = self.score(b"+")
        high_weights, high_fit = self.score(b"I")
        self.assertTrue(np.all(low_weights < high_weights))
        self.assertGreater(low_fit["expected_xi"], high_fit["expected_xi"])
        self.assertGreater(low_fit["limit"], high_fit["limit"])
        self.assertIsNone(low_fit["expected_d"])

    def test_context_changes_both_called_error_and_deletion_expectations(self):
        profile = dict(probabilities=[[.01] * 94, [.20] * 94],
                       query_bases=1000, deletions_by_context=[0, 20])
        def score(seq):
            return _qc_scoring(self.caller.panel, seq, b"I" * len(seq), 0,
                               len(seq), profile, self.caller.cfg)
        run_weights, run = score(b"AAAA")
        other_weights, other = score(b"ACAC")
        self.assertTrue(np.all(run_weights < other_weights))
        self.assertAlmostEqual(run["expected_xi"], .8)
        self.assertGreater(run["expected_d"], other["expected_d"])
        self.assertEqual(other["expected_d"], 0.)
        self.assertGreater(run["limit"], other["limit"])

    def test_oriented_core_and_config_isolation(self):
        seq = b"A" + self.seq + b"TT"
        quality = b"!" + b"5" * len(self.seq) + b"!I"
        read = SimpleNamespace(sequence=revcomp(seq), quality=quality[::-1])
        cfg = dict(self.caller.cfg)
        baseline = self.caller.infer(read)
        self.assertEqual(baseline["quality_source"], "phred")
        self.assertNotIn("qc_fit", baseline)
        self.caller.qc_profile = None
        raw = self.caller.infer(read)
        self.assertEqual(raw["strand"], "-")
        self.assertEqual(raw["oriented_core"], [1, len(seq) - 2])
        self.assertAlmostEqual(raw["qc_fit"]["expected_xi"], .01 * len(self.seq))
        profile = dict(probabilities=[[.01] * 94, [.20] * 94],
                       query_bases=1000, deletions_by_context=[0, 20])
        self.caller.qc_profile = profile
        fit = self.caller.infer(read)["qc_fit"]
        self.assertAlmostEqual(fit["expected_xi"],
                               error_probs(seq, quality, profile)[1:-2].sum())
        self.assertEqual(self.caller.cfg, cfg)
        del self.caller.qc_profile
        self.assertEqual(self.caller.infer(read), baseline)

    def test_invalid_quality_abstains_before_scoring(self):
        self.caller.qc_profile = None
        for quality in (None, b"", b"I", b"\x7f" * len(self.seq)):
            with self.subTest(quality=quality):
                result = self.caller.infer(SimpleNamespace(sequence=self.seq, quality=quality))
                self.assertIsNone(result["c0"])
                self.assertEqual(result["switch_basis"], "invalid_quality")
