import random
import unittest
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

from recomb_eval import bp_walk_candidates as c


class CandidateTests(unittest.TestCase):
    def setUp(self):
        rng = random.Random(328)
        self.p = bytes(rng.choice(b"ACGT") for _ in range(750))
        ref = SimpleNamespace(full_seq=self.p, split_coords=[(i, i + 50) for i in range(0, 750, 50)])
        self.walk = object.__new__(c.walk.Walk)
        self.walk.refs = {"A": ref}
        self.walk.panel = SimpleNamespace(unique={w: ("A", x, 0)
                                                 for w, x in c.local._index(self.p).items() if x >= 0})
        swap = patch.object(c.old, "_walk", self.walk)
        swap.start()
        self.addCleanup(swap.stop)
        self.base = dict(state="U", events=[], strand="+")

    def record(self, seq, strand="+"):
        raw = seq if strand == "+" else seq.translate(c.old._RC)[::-1]
        read = SimpleNamespace(read_id=b"r", sequence=raw, quality=b"I" * len(seq))
        qc = dict(route="standard", reason="standard", strand=strand,
                  lo="0", hi=str(len(seq)), allow_location="true")
        return self.base, read, qc

    def run_frame(self, record, row):
        snapshot = deepcopy((record, row))
        with patch.object(c.ends, "_work", return_value=dict(id="r", joint=row)):
            result = c._work(record)
        self.assertEqual(snapshot, (record, row))
        self.assertIs(result["baseline"], row)
        return result

    def test_protected_states_keep_previous_joint(self):
        record = self.record(self.p[:700] + self.p[610:])
        row = c.old._work(record)
        for state in ("N", "D"):
            self.base.update(state=state, events=[dict(left="A", right="B", kind="J")])
            with self.subTest(state=state), patch.object(c.low, "_orientation", side_effect=AssertionError):
                result = self.run_frame(record, row)
                for stage in ("generated", "verified", "complete"):
                    self.assertIs(result[stage], row)

    def test_ordinary_read_is_not_promoted(self):
        record = self.record(self.p)
        row = c.old._work(record)
        result = self.run_frame(record, row)
        self.assertEqual(result["complete"]["selection"]["source"], "baseline")
        self.assertIsNone(result["integrity"])

    def test_two_panel_markers_supplemented_on_weak_flank(self):
        record = self.record(self.p[:700] + self.p[610:])
        positions = set(range(0, 600, 9)) | {662, 680}
        self.walk.panel.unique = {w: hit for w, hit in self.walk.panel.unique.items()
                                  if hit[1] in positions}
        row = c.old._work(record)
        self.assertEqual(row["blocks"][-1]["count"], 2)
        result = self.run_frame(record, row)
        generated = result["generated"]
        self.assertEqual(result["audit"]["generated"], "accepted")
        self.assertEqual(generated["blocks"][0], row["blocks"][0])
        self.assertGreater(generated["blocks"][-1]["count"], 2)
        self.assertTrue(result["integrity"])

    def split_row(self):
        seq = self.p[:700] + self.p[610:]
        record = self.record(seq, "-")
        self.base["strand"] = "-"
        blocks = [dict(donor="A", start=s, end=e, x=x, y=x + e - s,
                       count=(e - s) // 9) for s, e, x in
                  ((0, 171, 0), (189, 700, 189), (700, 810, 610))]
        row = c._candidate(self.base, dict(id="r", strand="-"), blocks,
                           (seq, record[1].quality, 0, len(seq), "-"))
        return record, row

    def test_merge_preserves_reverse_localization_exactly(self):
        record, row = self.split_row()
        event = deepcopy(row["events"][-1])
        self.assertEqual([e["status"] for e in row["events"]], ["collinear", "ok"])
        result = self.run_frame(record, row)
        merged, tail = result["complete"]["blocks"]
        self.assertEqual((merged["start"], merged["x"], merged["end"], merged["y"]), (0, 0, 700, 700))
        self.assertEqual(tail, row["blocks"][-1])
        self.assertEqual(result["complete"]["events"], [event])
        self.assertTrue(result["integrity"])
        for key in ("kind", "left", "right", "ranges", "raw_ranges", "point", "native"):
            changed = deepcopy(result["complete"])
            changed["events"][0][key] = None
            self.assertFalse(c._preserved(row, changed), key)

    def test_known_end_conflict_vetoes_new_candidate(self):
        record, row = self.split_row()
        ori = c.low._orientation(record[1], record[2], 350, 1300)
        row = c._candidate(self.base, row, c._collapse(row, ori), ori)
        record[2]["hi"] = "815"
        blank = dict(row, blocks=[], events=[], decision="abstain")
        blank["selection"] = c.old.select_path(blank, self.base)
        with patch.object(c.old, "_work", return_value=row):
            result = self.run_frame(record, blank)
        self.assertEqual(result["audit"]["generated"], "edge_projection")
        self.assertIs(result["complete"], blank)

    def test_mismatched_collinear_bridge_is_retained(self):
        record, row = self.split_row()
        seq = self.p[:700] + self.p[610:]
        seq = seq[:171] + b"N" * 18 + seq[189:]
        ori = (seq, record[1].quality, 0, len(seq), "-")
        self.assertEqual(c._collapse(row, ori), row["blocks"])

    def test_review_preserves_emitted_positions_and_selected_raw_events(self):
        record, split = self.split_row()
        ori = c.low._orientation(record[1], record[2], 350, 1300)
        row = c._candidate(self.base, split, c._collapse(split, ori), ori)
        event = row["events"][0]
        changed = dict(event, raw_ranges=[])
        prior = dict(row, events=[changed], decision="review")
        prior["selection"] = c.old.select_path(prior, self.base)
        self.assertEqual(c._review(row, prior, ori, set(), False), "accepted")

        for emitted in ([changed], [dict(event, point=0)], [event, event]):
            with self.subTest(emitted=emitted):
                prior["selection"]["events"] = emitted
                self.assertEqual(c._review(row, prior, ori, set(), False), "located_event_changed")
        prior["selection"]["events"] = [dict(point=None), deepcopy(event)]
        self.assertEqual(c._review(row, prior, ori, set(), False), "accepted")
        prior["selection"] = deepcopy(row["selection"])
        self.assertEqual(c._review(row, prior, ori, set(), False), "located_event_changed")

    def test_tiny_bridge_requires_exact_flanks_for_one_edit_allowance(self):
        left = dict(donor="A", end=90, y=90)
        for gap, native, expected in ((b"A", 0, True), (b"", 1, True), (b"NN", 2, False)):
            with self.subTest(gap=gap, native=native):
                seq = self.p[:90] + gap + self.p[90 + native:]
                right = dict(donor="A", start=90 + len(gap), x=90 + native)
                ori = (seq, b"I" * len(seq), 0, len(seq), "+")
                self.assertEqual(c._bridge(left, right, ori), expected)
                for i in (89, right["start"]):
                    broken = seq[:i] + b"N" + seq[i + 1:]
                    self.assertFalse(c._bridge(left, right, (broken, *ori[1:])))

    def test_running_panel_diagonal_counts_only_independent_in_band_markers(self):
        positions = list(range(0, 109, 18))
        self.walk.panel.unique = {self.p[x:x + 9]: ("A", x, 0) for x in positions}
        # Each insertion shifts subsequent read coordinates by another two bases.
        seq = b"AA".join(self.p[x:x + 18] for x in positions)
        b = dict(donor="A", start=0, end=len(seq), x=0, y=126)
        qual = b"I" * len(seq)
        expected = [(20 * i, x) for i, x in enumerate(positions)]
        self.assertEqual(c._panel_points(b, seq, qual), expected[:3])
        self.assertEqual(c._panel_points(b, seq, qual, running=True), expected[:6])
        cropped = dict(b, y=80)
        self.assertEqual(c._panel_points(cropped, seq, qual, running=True), expected[:4])

        # A single six-base step stays inside the start band but breaks the chain.
        seq = self.p[:18] + b"AAAAAA" + self.p[18:126]
        b["end"] = len(seq)
        self.assertEqual(c._panel_points(b, seq, b"I" * len(seq), running=True), [(0, 0)])

    def test_adjacent_weak_blocks_cannot_extend_into_each_other(self):
        blocks = [c.walk._block("A", [(r, r), (r + 9, r + 9)]) for r in (0, 18)]
        seq = self.p[:36]
        ori = (seq, b"I" * len(seq), 0, len(seq), "+")
        with patch.object(c.local, "_words", wraps=c.local._words) as words:
            self.assertEqual(c._supplement(blocks, ori), blocks)
        self.assertEqual([(call.args[2], call.args[3]) for call in words.call_args_list],
                         [(0, 18), (18, 36)])


if __name__ == "__main__":
    unittest.main()
