import sys
import unittest
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

from recomb_eval import bp_walk_low as low


def block(start, count=5, donor="A"):
    return dict(start=start, end=start + 35, donor=donor, count=count, x=20, y=55)


def edges(seq, qual, blocks, strand, lo, hi):
    events = []
    for a, b in zip(blocks, blocks[1:]):
        point = b["start"] - 1
        raw = point if strand == "+" else len(seq) - point
        events.append(dict(kind="return", gap=-35, status="ok", left=a["donor"], right=b["donor"],
                           point=point, ranges=[[point, point]], raw_ranges=[[raw, raw]]))
    return events


class LowReviewTests(unittest.TestCase):
    def setUp(self):
        self.read = SimpleNamespace(read_id=b"r", sequence=b"A" * 600, quality=b"I" * 600)
        self.base = dict(id="r", state="U", strand="+", events=[])
        self.qc = dict(id="r", reason="globally_poor_core", route="rescue", strand="+",
                       lo="40", hi="570", read_length="600", allow_location="false")
        self.blocks = [block(130), block(470)]
        walk = SimpleNamespace(panel=SimpleNamespace(unique={b"A" * 9}), refs={"A": self.read},
                               propose=lambda *args: dict(stage1=[], panel=["A"], status="ok",
                                                          blocks=deepcopy(self.blocks)))
        for key, value in (("_walk", walk), ("_events", edges), ("_review_repeats", True), ("_lattice", False)):
            patcher = patch.object(low.old, key, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def run_row(self, refiner=None):
        sibling = SimpleNamespace(refine=refiner or (lambda *args: args[-1]))
        with patch.dict(sys.modules, {low.__package__ + ".bp_walk_refine": sibling}):
            return low._work((self.base, self.read, self.qc))

    def test_reverse_selection_and_immutable_inputs(self):
        self.read.sequence = b"T" * 600
        self.qc["strand"] = "-"
        self.base["strand"] = "-"
        before = deepcopy((self.base, self.read, self.qc))
        result = self.run_row()
        self.assertEqual(result["base_strand"], "-")
        self.assertEqual(result["length"], 600)
        baseline, structural = result["baseline"], result["structural"]
        self.assertEqual(baseline, low.old._work((self.base, self.read, self.qc)))
        self.assertEqual(structural["selection"]["source"], "walk_candidate")
        self.assertEqual(structural["strand"], "-")
        self.assertEqual(structural["events"][0]["raw_ranges"], [[131, 131]])
        self.assertFalse(structural["selection"]["official_change"])
        self.assertEqual((self.base, self.read, self.qc), before)

    def test_vetoes_preserve_all_stages(self):
        original = self.qc
        for state, strand, changes in (
                ("N", "+", {}), ("D", "+", {}), ("U", "-", {}),
                ("U", "+", {"reason": "other"}), ("U", "+", {"strand": "-"}),
                ("U", "+", {"lo": "-1"}), ("U", "+", {"route": "exclude"})):
            with self.subTest(state=state, strand=strand, changes=changes):
                self.base.update(state=state, strand=strand)
                self.qc = dict(original, **changes)
                row = self.run_row()
                for stage in ("structural", "local", "extended"):
                    self.assertEqual(row[stage], row["baseline"])

    def test_skip_alone_is_not_promoted(self):
        def skipped(*args):
            return [dict(e, kind="skip") for e in edges(*args)]

        with patch.object(low.old, "_events", skipped):
            row = self.run_row()
        self.assertEqual(row["extended"], row["baseline"])
        self.assertEqual(row["audit"]["structural"], "not_candidate")

    def test_unresolved_return_retained_only_with_strong_flanks(self):
        def unresolved(*args):
            return [dict(e, status="unknown", point=None, ranges=[], raw_ranges=[]) for e in edges(*args)]

        with patch.object(low.old, "_events", unresolved):
            row = self.run_row()
            self.assertEqual(row["structural"]["selection"]["events"][0]["ranges"], [])
            self.blocks[0]["count"], self.blocks[1]["count"] = 4, 6
            weaker = self.run_row()
        self.assertEqual(weaker["structural"], weaker["baseline"])

    def test_local_adds_supported_left_edge_without_mutating_original(self):
        def prepend(walk, seq, qual, lo, hi, blocks):
            blocks.insert(0, dict(block(50, 2), local_only=True))
            return blocks

        row = self.run_row(prepend)
        self.assertEqual(row["audit"]["local"], "accepted")
        self.assertEqual(len(row["structural"]["blocks"]), 2)
        self.assertEqual(row["local"]["selection"]["events"][1:], row["structural"]["events"])
        self.assertEqual(row["extended"], row["local"])

    def test_local_vetoes_shifted_interval_and_unresolved_addition(self):
        def prepend(*args):
            return [dict(block(50, 2), local_only=True)] + args[-1]

        for mode in ("shift", "unknown", "point", "native"):
            def changed(*args):
                events = edges(*args)
                events[-1].update(ranges=[[468, 469]], raw_ranges=[[468, 469]], native=[20, 55])
                if len(events) == 2:
                    if mode == "shift":
                        events[1].update(point=468, ranges=[[468, 468]], raw_ranges=[[468, 468]])
                    elif mode == "point":
                        events[1]["point"] = 468
                    elif mode == "native":
                        events[1]["native"] = [21, 56]
                    else:
                        events[0].update(status="unknown", point=None, ranges=[], raw_ranges=[])
                return events


            with self.subTest(mode=mode), patch.object(low.old, "_events", changed):
                row = self.run_row(prepend)
                self.assertEqual(row["local"], row["structural"])
                self.assertEqual(row["audit"]["local"], "no_preserved_localization_gain")

    def setup_reorder(self):
        self.read.sequence = b"A" * 820
        self.read.quality = b"I" * 820
        self.read.full_seq = b"A" * 740
        self.qc.update(hi="780", read_length="820")
        self.blocks = [block(130), block(330), block(470)]

    def reorder(self, gaps, refiner=None):
        def located(*args):
            events = edges(*args)
            for event in events:
                gap = gaps[event["point"]]
                kind = "return" if gap is not None and gap < 0 else "skip"
                event.update(kind=kind, gap=gap)
            return events

        with patch.object(low.old, "_events", located):
            return self.run_row(refiner)

    def test_balanced_original_is_local_only(self):
        self.setup_reorder()
        row = self.reorder({329: -620, 469: 600})
        self.assertEqual(row["structural"], row["baseline"])
        self.assertEqual(row["audit"]["structural"], "gap_or_conflict")
        self.assertEqual(row["audit"]["local"], "accepted_balance")
        self.assertEqual(row["local"]["selection"]["source"], "walk_candidate")
        self.assertEqual(row["extended"], row["local"])

    def test_unbalanced_requires_new_localization_and_balance(self):
        self.setup_reorder()
        gaps = {129: 40, 329: -620, 469: 580}
        unchanged = self.reorder(gaps)
        self.assertEqual(unchanged["local"], unchanged["baseline"])

        def prepend(*args):
            return [dict(block(50, 2), local_only=True)] + args[-1]

        improved = self.reorder(gaps, prepend)
        self.assertEqual(improved["audit"]["local"], "accepted_balance")
        self.assertEqual(len(improved["local"]["events"]), 3)
        self.assertEqual(improved["structural"], improved["baseline"])
        gaps[129] = 10
        rejected = self.reorder(gaps, prepend)
        self.assertEqual(rejected["local"], rejected["baseline"])

    def test_balance_respects_unrelated_veto_missing_gap_and_read_gap(self):
        self.setup_reorder()
        self.base["strand"] = "-"
        unrelated = self.reorder({329: -620, 469: 620}, lambda *args: self.fail("unexpected refine"))
        self.assertEqual(unrelated["audit"]["structural"], "strand_conflict")
        self.assertEqual(unrelated["local"], unrelated["baseline"])
        self.base["strand"] = "+"
        missing = self.reorder({329: None, 469: -620})
        self.assertEqual(missing["audit"]["structural"], "gap_or_conflict")
        self.assertEqual(missing["local"], missing["baseline"])
        self.blocks = [block(60), block(680), block(730)]
        distant = self.reorder({679: -620, 729: 620})
        self.assertEqual(distant["local"], distant["baseline"])

    def test_extended_uses_full_read_and_existing_repeat_guard(self):
        self.qc.update(route="excluded", reason="repeated_panel_structure", lo="", hi="")
        self.read.quality = b"+" * 600
        self.read.full_seq = b"A" * 100
        row = self.run_row()
        self.assertEqual(row["baseline"]["decision"], "abstain")
        self.assertEqual(row["local"], row["baseline"])
        self.assertEqual(row["extended"]["selection"]["source"], "walk_candidate")
        self.blocks[0]["x"] = 101
        rejected = self.run_row()
        self.assertEqual(rejected["extended"], rejected["local"])
        self.assertEqual(rejected["audit"]["extended"], "unsupported_repeat")


if __name__ == "__main__":
    unittest.main()
