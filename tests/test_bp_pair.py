import unittest

from scripts import bp_pair


class BreakpointPairTests(unittest.TestCase):
    def event(self):
        return dict(left="parent_one", right="parent_two", left_slot=2, right_slot=5,
                    point=0, ranges=[[0, 1], [6, 9]], raw_ranges=[[1, 4], [9, 10]],
                    cut_sets_95=[[0, 1], [6, 9]], raw_cut_sets_95=[[1, 4], [9, 10]], p_joint5=.90)

    def test_relations(self):
        expected = (("both", "updated_only", "updated_vs_U"),
                    ("prof_only", "neither", "neither"),
                    ("prof_vs_U", "neither", "neither"))
        for i, updated in enumerate("DNU"):
            for j, prof in enumerate("DNU"):
                with self.subTest(updated=updated, prof=prof):
                    self.assertEqual(bp_pair.relation(updated, prof), expected[i][j])

    def test_obscured(self):
        event = self.event()
        event.update(obscured=True, point=None, p_joint5=None, ranges=[], raw_ranges=[],
                     cut_sets_95=[], raw_cut_sets_95=[])
        row = bp_pair.event_row(event, 10, "-")
        self.assertEqual((row["position_class"], row["raw_point"], row["width"], row["high"]),
                         ("obscured", None, 0, 0))
        event["point"] = 0
        with self.assertRaisesRegex(ValueError, "obscured"):
            bp_pair.event_row(event, 10, "-")

    def test_reverse_disjoint_closed_ranges(self):
        event = self.event()
        row = bp_pair.event_row(event, 10, "-")
        self.assertEqual((row["point"], row["raw_point"]), (0, 10))
        self.assertEqual(row["raw_sets95"], "[[1,4],[9,10]]")
        self.assertEqual(row["width"], 6)
        self.assertEqual(row["high"], 1)

    def test_reject_wrong_mapping_and_preserve_missing_confidence(self):
        event = self.event()
        event["raw_cut_sets_95"] = [[0, 1], [6, 9]]
        with self.assertRaisesRegex(ValueError, "raw 95%"):
            bp_pair.event_row(event, 10, "-")
        event = self.event()
        event.update(cut_sets_95=None, raw_cut_sets_95=None, p_joint5=None)
        row = bp_pair.event_row(event, 10, "-")
        self.assertEqual((row["width"], row["p_joint5"], row["high"]), (None, None, 0))
        self.assertEqual(row["sets95"], "null")
