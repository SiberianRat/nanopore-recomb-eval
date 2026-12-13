import random
import unittest
from types import SimpleNamespace

from recomb_eval.bp_recover import BreakpointRecovery, _specific


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        rng = random.Random(501)
        self.a = bytes(rng.choice(b"ACGT") for _ in range(100))
        self.b = self.a.translate(bytes.maketrans(b"ACGT", b"CGTA"))
        self.slots = ((0, 50), (50, 100))

    def recover(self, point=50, deletion=None, state="D", strand="+", neutral=None,
                extra=False, right=None, quality=None, events=None):
        b = right or self.b
        refs = [SimpleNamespace(construct_id=name, full_seq=seq,
                                split_coords=self.slots) for name, seq in (("A", self.a), ("B", b))]
        seq = self.a[:point] + b[point:]
        losses = []
        if deletion:
            join, length = deletion
            seq = seq[:join] + seq[join + length:]
            losses = [dict(join=join, length=length)]
        qual = b"I" * len(seq) if quality is None else quality
        if strand == "-":
            seq = seq.translate(bytes.maketrans(b"ACGT", b"TGCA"))[::-1]
            qual = qual[::-1]
        read = SimpleNamespace(read_id="r", sequence=seq, quality=qual)
        event = dict(left="A", right="B", left_slot=1, right_slot=2,
                     point=None, obscured=True, path_support=0.75)
        if neutral is not None:
            event["junction_review"] = {"neutral": neutral}
        if events is None:
            events = [] if extra else [event]
        pred = dict(id="r", state=state, strand=strand, single_gain=1, template_path=["A", "B"],
                    events=events, deletions=losses)
        return BreakpointRecovery(refs).row(pred, read)

    def test_near_loss(self):
        event = self.recover(point=37, deletion=(47, 15))["events"][0]
        self.assertEqual((event["native"], event["ranges"], event["call"]), ([37, 37], [[37, 37]], "U"))
        self.assertGreaterEqual(event["left_support"] + event["right_support"], 24)
        self.assertLessEqual(event["right_support"], 10)

    def test_internal(self):
        event = self.recover(point=21)["events"][0]
        self.assertEqual((event["point"], event["source"]), (21, "recovered"))

    def test_ambiguity(self):
        b = self.b[:50] + self.a[50:51] + self.b[51:]
        event = self.recover(right=b)["events"][0]
        self.assertIsNone(event["point"])
        self.assertGreaterEqual(event["diagnostics"]["solutions"], 2)

    def test_deletion_guard(self):
        event = self.recover(deletion=(54, 13))["events"][0]
        self.assertIsNone(event["point"])
        self.assertEqual(event["diagnostics"]["solutions"], 0)

    def test_existing_and_read_states(self):
        neutral = dict(point=48, ranges=[[47, 49]], native=[48, 48], call="I")
        for state in ("D", "N", "U"):
            event = self.recover(state=state, neutral=neutral)["events"][0]
            self.assertEqual({k: event[k] for k in neutral}, neutral)
        for state in ("N", "U"):
            event = self.recover(state=state)["events"][0]
            self.assertEqual((event["source"], event["point"], event["call"]), ("none", None, "U"))

    def test_reverse(self):
        event = self.recover(point=32, strand="-", deletion=(43, 15))["events"][0]
        self.assertEqual(event["ranges"], [[32, 32]])
        self.assertEqual(event["raw_ranges"], [[53, 53]])

    def test_extra(self):
        row = self.recover(extra=True)
        self.assertEqual(row["events"], [])
        self.assertEqual([(e["point"], e["call"]) for e in row["extra_candidates"]], [(50, "U")])
        self.assertFalse(self.recover()["extra_candidates"])

    def test_equivalent_native_when_shift_falls_one_base_short(self):
        for shared, low_quality in ((49, 42), (50, 57)):
            with self.subTest(shared=shared):
                right = self.b[:shared] + self.a[shared:shared + 1] + self.b[shared + 1:]
                quality = b"I" * low_quality + b"!" + b"I" * (99 - low_quality)
                event = self.recover(right=right, quality=quality)["events"][0]
                self.assertEqual(event["diagnostics"]["solutions"], 1)
                self.assertEqual((event["reason"], event["point"]), ("equivalent_native", None))

    def test_non_specific_selected_flank(self):
        a, b = self.a, self.b
        for side, word in (("left", a[38:50]), ("right", b[50:62])):
            for host in ("left", "right"):
                with self.subTest(side=side, host=host):
                    self.a = a[:80] + word + a[92:] if host == "left" else a
                    right = b[:8] + word + b[20:] if host == "right" else b
                    event = self.recover(right=right)["events"][0]
                    self.assertEqual(event["diagnostics"]["solutions"], 1)
                    self.assertEqual((event["reason"], event["point"]), ("non_specific_flank", None))

    def test_flank_occurrences_include_overlaps(self):
        self.assertFalse(_specific(b"ACAC", b"ACACAC", 0, b"TTTTTT"))
        self.assertFalse(_specific(b"ACAC", b"ACACAC", 2, b"TTTTTT"))

    def test_order_relative_to_original_points(self):
        event = dict(left="A", right="B", left_slot=1, right_slot=2, path_support=1)
        unlocated = dict(event, path_support=0)
        for point, index, reason in ((49, 0, "unique_exact_witness"), (50, 0, "out_of_order"),
                                     (51, 0, "out_of_order"), (51, 2, "unique_exact_witness"),
                                     (50, 2, "out_of_order"), (49, 2, "out_of_order")):
            with self.subTest(point=point, index=index):
                neutral = dict(point=point, ranges=[[point, point]], native=[point, point], call="U")
                baseline = dict(event, junction_review={"neutral": neutral})
                events = [baseline, unlocated, event] if index == 0 else [event, unlocated, baseline]
                issued = self.recover(events=events)["events"]
                self.assertEqual({k: issued[index][k] for k in neutral}, neutral)
                proposal = issued[2 - index]
                self.assertEqual(proposal["reason"], reason)
                if reason == "out_of_order":
                    self.assertEqual([proposal[k] for k in ("source", "call", "point", "ranges", "native")],
                                     ["none", "U", None, [], None])
                    self.assertNotIn("raw_ranges", proposal)

    def test_order_conflict_vetoes_both_recoveries(self):
        event = dict(left="A", right="B", left_slot=1, right_slot=2, path_support=1)
        issued = self.recover(events=[event, event])["events"]
        self.assertEqual([e["reason"] for e in issued], ["out_of_order", "out_of_order"])
        self.assertEqual([e["point"] for e in issued], [None, None])
