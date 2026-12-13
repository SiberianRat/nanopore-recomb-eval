"""Breakpoint truth uses interbase coordinates throughout."""

import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bp_generate import after_losses, distance_bucket, event_truth, shuffle_panel


class BreakpointTruthTests(unittest.TestCase):
    def test_panel_shuffle_and_template_rng_state(self):
        for panel_seed in (None, 0):
            for seed in (11, 29):
                with self.subTest(panel_seed=panel_seed, seed=seed):
                    groups = list(range(12))
                    expected = groups.copy()
                    rng = random.Random(seed)
                    expected_rng = random.Random(seed)
                    if panel_seed is None:
                        expected_rng.shuffle(expected)
                    else:
                        random.Random(panel_seed).shuffle(expected)
                    shuffle_panel(groups, rng, panel_seed)
                    self.assertEqual(groups, expected)
                    self.assertEqual(rng.getstate(), expected_rng.getstate())

    def test_distance_boundaries_and_competing_cuts(self):
        spans = [(50, 75)]
        for cut, expected in ((29, "far"), (30, "mid"), (44, "mid"), (45, "close"),
                              (49, "close"), (50, "touch"), (51, "hidden"), (75, "touch"),
                              (76, "close"), (81, "mid"), (96, "far")):
            with self.subTest(cut=cut):
                self.assertEqual(distance_bucket([cut], spans), expected)
        self.assertEqual(distance_bucket([50, 100], spans + [(95, 110)]), "hidden")
        self.assertEqual(distance_bucket([150, 75], spans), "touch")
        self.assertEqual(distance_bucket([50], []), "none")

    def test_two_losses_then_noise_then_orientation(self):
        spans = [(4, 7), (10, 12)]
        self.assertEqual([after_losses(p, spans) for p in (0, 4, 6, 7, 9, 10, 11, 12, 14)],
                         [0, 4, 4, 4, 6, 7, 7, 7, 9])
        projection = [0, 1, 2, 3, 4, 6, 6, 7, 9, 10]
        for p in (4, 5, 7, 10, 11, 12, 13):
            with self.subTest(cut=p):
                event = {"clean_cut": p, "equivalent_clean": [3, 13]}
                row = event_truth(event, spans, projection, 10, True)
                self.assertEqual(row["hidden"], p != 13)
                self.assertEqual(row["cut"], 4 if p <= 7 else 7 if p <= 12 else 9)
                self.assertEqual(row["raw_cut"], 10 - row["cut"])
                self.assertEqual(row["equivalent_oriented"], [[3, 4], [6, 7], [9, 9]])
                self.assertEqual(row["location"], "insufficient_evidence")


if __name__ == "__main__":
    unittest.main()
