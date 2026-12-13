import random
import unittest
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

from recomb_eval import bp_walk_ends as ends


class EndsTests(unittest.TestCase):
    def setUp(self):
        rng = random.Random(134)
        self.parent = bytes(rng.choice(b"ACGT") for _ in range(750))
        ref = SimpleNamespace(full_seq=self.parent, split_coords=[(i, i + 50) for i in range(0, 750, 50)])
        unique = {w: ("A", x, 0) for w, x in ends.local._index(self.parent).items() if x >= 0}
        walk = SimpleNamespace(refs={"A": ref}, panel=SimpleNamespace(unique=unique))
        swap = patch.object(ends.old, "_walk", walk)
        swap.start()
        self.addCleanup(swap.stop)
        self.base = dict(state="U", strand="+", events=[])
        self.qc = dict(route="standard", reason="standard", lo="0", hi="750",
                       strand="+", allow_location="true")

    def path(self, segments, retained, strand="+"):
        seq = b"".join(self.parent[x:y] for x, y in segments)
        qual = b"I" * len(seq)
        blocks = []
        start = 0
        for i, (x, y) in enumerate(segments):
            if i in retained:
                blocks.append(dict(donor="A", start=start, end=start + y - x,
                                   x=x, y=y, count=(y - x) // 9))
            start += y - x
        raw = seq if strand == "+" else seq.translate(ends.old._RC)[::-1]
        read = SimpleNamespace(sequence=raw, quality=qual, read_id=b"r")
        events = ends.old._events(seq, qual, blocks, strand, 0, len(seq))
        row = dict(id="r", strand=strand, blocks=blocks, events=events, panel=["A"],
                   repeat_review=False, decision=ends.old._decision(blocks, events))
        row["selection"] = ends.old.select_path(row, self.base)
        return read, row

    def run_stages(self, read, row):
        frame = dict(id="r", extended=row, audit={})
        with patch.object(ends.low, "_work", return_value=frame):
            return ends._work((self.base, read, self.qc))

    def test_terminal_gain_on_reverse_large_return(self):
        self.qc["strand"] = "-"
        self.base["strand"] = "-"
        read, row = self.path([(0, 60), (580, 650), (60, 580), (650, 750)], {1, 2, 3}, "-")
        before = deepcopy((self.base, read, self.qc, row))
        result = self.run_stages(read, row)
        self.assertEqual(result["baseline"], before[-1])
        self.assertEqual((self.base, read, self.qc, row), before)
        self.assertEqual(result["terminal"]["events"][1:], row["events"])
        first = result["terminal"]["events"][0]
        self.assertEqual(first["kind"], "skip")
        self.assertEqual(first["raw_ranges"], [[750 - y, 750 - x] for x, y in reversed(first["ranges"])])
        self.assertFalse(result["terminal"]["selection"]["official_change"])

    def test_middle_gain_preserves_located_flank(self):
        read, row = self.path([(0, 300), (550, 650), (300, 550), (650, 750)], {0, 2, 3})
        self.assertIn(row["events"][0]["status"], ("high_cost", "long_gap"))
        result = self.run_stages(read, row)
        self.assertEqual(result["terminal"], row)
        events = result["joint"]["events"]
        self.assertEqual([e["kind"] for e in events], ["skip", "return", "skip"])
        self.assertEqual([e["status"] for e in events], ["ok"] * 3)
        self.assertEqual(events[-1], row["events"][-1])

    def test_pending_boundary_requires_successful_terminal(self):
        read, trial = self.path([(0, 60), (440, 520), (60, 440), (520, 750)], {1, 2, 3})
        empty = dict(trial, strand=None, blocks=[], events=[], decision="abstain")
        empty["selection"] = ends.old.select_path(empty, self.base)
        self.qc.update(route="rescue", reason="uncertain_panel_end", lo=None, allow_location="false")
        before = deepcopy(self.qc)
        with patch.object(ends.old, "_work", return_value=trial) as retry:
            result = self.run_stages(read, empty)
        self.assertEqual(retry.call_args.args[0][2], dict(before, lo="0", allow_location="true"))
        self.assertEqual(self.qc, before)
        self.assertEqual(result["boundary"], empty)
        self.assertEqual(result["audit"]["boundary"], "deferred_lo")
        self.assertEqual(result["audit"]["proposed_bounds"]["projected_lo"], -380)
        self.assertEqual(result["terminal"]["selection"]["source"], "walk_candidate")

    def test_invalid_bounds_strand_routes_and_protected_states(self):
        read, candidate = self.path([(0, 300), (550, 650), (300, 550), (650, 750)], {0, 1, 2, 3})
        empty = dict(candidate, strand=None, blocks=[], events=[], decision="abstain")
        empty["selection"] = ends.old.select_path(empty, self.base)
        qc = dict(self.qc, route="rescue", reason="uncertain_panel_end", lo="", allow_location="false")
        for changes in (dict(hi="-1"), dict(hi=751), dict(hi=0.5), dict(strand="-"),
                        dict(lo="0"), dict(route="exclude"), dict(reason="other")):
            with self.subTest(changes=changes), patch.object(ends.old, "_work") as retry:
                self.qc = dict(qc, **changes)
                result = self.run_stages(read, empty)
                retry.assert_not_called()
                self.assertEqual(result["joint"], empty)
        for state in ("N", "D"):
            self.base["state"] = state
            with patch.object(ends.low, "_orientation", side_effect=AssertionError):
                result = self.run_stages(read, candidate)
            for stage in ("baseline", "boundary", "terminal", "joint"):
                self.assertEqual(result[stage], candidate)

    def test_changed_native_localization_vetoes_middle(self):
        read, row = self.path([(0, 300), (550, 650), (300, 550), (650, 750)], {0, 2, 3})
        locate = ends.old._events

        def shifted(*args):
            events = locate(*args)
            if len(events) == 3:
                events[-1]["native"] = [0, 0]
            return events

        with patch.object(ends.old, "_events", shifted):
            result = self.run_stages(read, row)
        self.assertEqual(result["joint"], row)
        self.assertEqual(result["audit"]["joint"], "no_supported_gain")

    def test_noisy_edges_and_adapter_veto(self):
        parent = b"A" * 750
        ref = ends.old._walk.refs["A"]
        with patch.object(ref, "full_seq", parent):
            for span in (36, 64):
                first = dict(donor="A", start=span, x=span)
                last = dict(donor="A", end=750 - span, y=750 - span)
                row = dict(blocks=[first, last])
                cases = [
                    ("distributed_errors", range(3, span, 7), set()),
                    ("adapter", range(24), {"lo", "hi"}),
                    ("distal_errors", [0, 1, 2, 3, 4, 5, 6, 12, 19], {"lo", "hi"}),
                ]
                for name, changes, expected in cases:
                    with self.subTest(span=span, name=name):
                        flank = bytearray(parent[:span])
                        for i in changes:
                            flank[i] = ord("C")
                        self.assertNotIn(b"A" * 9, bytes(flank[:24]))
                        seq = bytes(flank) + parent[span:-span] + bytes(flank[::-1])
                        ori = (seq, b"I" * 750, 0, 750, "+")
                        self.assertEqual(ends._edges(row, ori)[1], expected)
                        if name == "distributed_errors" and span == 36:
                            shifted = dict(blocks=[dict(first, x=span + 10), last])
                            self.assertEqual(ends._edges(shifted, ori)[1], {"lo"})

    def test_collinear_markers_outside_short_terminal(self):
        parent = self.parent
        head_read = parent[:20] + parent[220:550] + parent[350:]
        tail_read = parent[:400] + parent[200:530] + parent[730:]
        cases = [
            (head_read, dict(start=150, end=195, x=350, y=395), 0, 150, 0, False),
            (tail_read, dict(start=555, end=600, x=355, y=400), 600, 750, 750, True),
        ]
        for seq, block, lo, hi, edge, right in cases:
            with self.subTest(right=right):
                words = ends.local._words(seq, b"I" * len(seq), lo, hi)
                blocks = list(ends._terminal_blocks(dict(block, donor="A"), words, edge, right))
                self.assertTrue(any(b["count"] >= 2 and
                                    (b["start"] >= 730 if right else b["end"] <= 20)
                                    for b in blocks))

    def test_ambiguity_uses_actual_ranges_and_keeps_winning_row(self):
        event = dict(left="A", right="A", kind="skip", status="ok", point=100,
                     ranges=[[90, 90], [99, 102]], native=[50, 220])
        nearby = dict(event, point=103, ranges=[[90, 91], [102, 104]], native=[55, 215])
        original, revised = dict(events=[event]), dict(events=[nearby])
        before = deepcopy((original, revised))
        best, reason = ends._choose([(4, original), (5, revised)])
        self.assertEqual(reason, "accepted")
        self.assertIs(best, revised)
        self.assertIs(ends._choose([(5, original), (5, revised)])[0], original)
        self.assertEqual((original, revised), before)

        for changes in (dict(point=103, ranges=[[91, 92], [103, 104]]),
                        dict(point=104), dict(native=[55, 214]), dict(right="B"),
                        dict(kind="return"), dict(status="diffuse"), dict(ranges=[])):
            with self.subTest(changes=changes):
                rival = dict(events=[dict(nearby, **changes)])
                self.assertEqual(ends._choose([(5, original), (4, rival)]),
                                 (None, "ambiguous_path"))

    def test_overlap_with_winner_does_not_bridge_disjoint_alternatives(self):
        event = dict(left="A", right="A", kind="skip", status="ok", point=100,
                     ranges=[[98, 102]], native=[50, 220])
        candidates = [(5, dict(events=[event]))]
        for p in (98, 102):
            candidates.append((4, dict(events=[dict(event, point=p, ranges=[[p, p]])])))
        self.assertEqual(ends._choose(candidates), (None, "ambiguous_path"))


if __name__ == "__main__":
    unittest.main()
