import random
import unittest
from importlib.util import find_spec
from types import SimpleNamespace

from recomb_eval.io_preprocess import revcomp
from recomb_eval.slot_chain import SlotChain, _Vote, _confirm_coverage, _hole, _placement


@unittest.skipUnless(find_spec("edlib"), "alignment tests require edlib")
class SlotChainTests(unittest.TestCase):
    def setUp(self):
        rng = random.Random(417)
        self.a = [bytes(rng.choices(b"ACGT", k=48)) for _ in range(15)]
        self.b = [bytes(rng.choices(b"ACGT", k=48)) for _ in range(15)]

    def assess(self, parts, *, reverse=False, b=None, c=None):
        constructs = []
        donors = [("a", self.a), ("b", self.b if b is None else b)]
        if c is not None:
            donors.append(("c", c))
        for name, frags in donors:
            constructs.append(SimpleNamespace(
                construct_id=name, fragments=tuple(frags), full_seq=b"".join(frags),
                split_coords=tuple((48 * i, 48 * (i + 1)) for i in range(15)),
            ))
        core = b"".join(parts)
        pad = self.a[0][:9]
        seq = pad + core + pad[:4]
        read = SimpleNamespace(sequence=revcomp(seq) if reverse else seq,
                               quality=bytes([73]) * len(seq))
        return SlotChain(SimpleNamespace(constructs=tuple(constructs))).assess(
            read, "-" if reverse else "+", len(pad), len(pad) + len(core))

    def test_intact_and_reverse_coordinates(self):
        for reverse in (False, True):
            with self.subTest(reverse=reverse):
                r = self.assess(self.a, reverse=reverse)
                self.assertEqual((r["state"], r["parents"]), ("single", ["a"]))
                self.assertEqual(len(r["votes"]), 15)
                for i, v in enumerate(r["votes"]):
                    self.assertEqual(set(v), {"slot", "parent", "lo", "hi", "d", "second"})
                    self.assertEqual((v["slot"], v["parent"], v["d"]), (i + 1, "a", 0))
                    self.assertEqual((v["lo"], v["hi"]), (9 + 48 * i, 57 + 48 * i))

    def test_adjacent_deletions_and_noisy_allele(self):
        parts = self.a[:4] + self.a[8:]
        parts[2] = parts[2][:17] + parts[2][20:]
        r = self.assess(parts)
        self.assertEqual(r["state"], "single")
        self.assertEqual(r["omitted_slots"], [5, 6, 7, 8])
        self.assertEqual(r["votes"][2]["d"], 3)

    def test_gapped_multiple_switches(self):
        r = self.assess(self.a[:3] + self.b[6:9] + self.a[12:])
        self.assertEqual((r["state"], r["parents"]), ("switch", ["a", "b", "a"]))
        self.assertEqual(r["omitted_slots"], [4, 5, 6, 10, 11, 12])
        self.assertEqual(r["best_single"], "a")
        self.assertGreater(r["gain"], 0)

    def test_singleton_strength(self):
        parts = self.a[:7] + self.b[7:8] + self.a[8:]
        self.assertEqual(self.assess(parts)["parents"], ["a", "b", "a"])
        b = self.b.copy()
        near = bytearray(self.a[7])
        for i in (10, 20, 30):
            near[i] = next(x for x in b"ACGT" if x != near[i])
        b[7] = parts[7] = bytes(near)
        self.assertEqual(self.assess(parts, b=b)["state"], "unknown")

    def test_shared_or_sparse_evidence(self):
        r = self.assess(self.a, b=self.a)
        self.assertEqual((r["state"], r["votes"]), ("unknown", []))
        r = self.assess(self.a[:4])
        self.assertEqual((r["state"], len(r["votes"])), ("unknown", 4))

    def test_rearrangement(self):
        r = self.assess(self.a[:3] + self.a[8:12] + self.a[3:8] + self.a[12:])
        self.assertEqual(r["state"], "unknown")
        self.assertTrue(r["conflicting_slots"])

    def test_repeated_placement_abstains(self):
        r = self.assess(self.a + self.a[5:6])
        self.assertIn(6, r["omitted_slots"])
        self.assertEqual(r["state"], "unknown")

    def test_edge_overlap_is_scored_once(self):
        self.a[3] = self.a[2][-2:] + self.a[3][2:]
        r = self.assess(self.a[:3] + [self.a[3][2:]] + self.a[4:])
        self.assertEqual(r["state"], "single")
        self.assertEqual(r["votes"][2]["hi"], r["votes"][3]["lo"])
        self.assertEqual(r["votes"][3]["d"], 2)

    def test_large_unexplained_spans(self):
        for parts in ([self.b[7]] + self.a, self.a[:7] + [self.b[13]] + self.a[7:]):
            self.assertEqual(self.assess(parts)["state"], "unknown")


    def test_one_or_two_partial_deletions(self):
        for two in (False, True):
            parts = self.a.copy()
            parts[3:6] = [self.a[3][:22] + self.a[5][25:]]
            if two:
                parts[-5:-2] = [self.a[10][:20] + self.a[12][28:]]
            with self.subTest(two=two):
                r = self.assess(parts)
                self.assertEqual(r["state"], "single")
                losses = [h for h in r["holes"] if h["loss"] > 48]
                self.assertEqual(len(losses), 1 + int(two))

    def test_missing_ends_and_unrelated_remnant(self):
        self.assertTrue(self.assess(self.a[2:-2])["missing_both_ends"])
        parts = self.a[:4] + [self.b[6][:30]] + self.a[8:]
        r = self.assess(parts)
        self.assertEqual(r["state"], "unknown")
        if "holes" in r:
            self.assertTrue(any(not h["ok"] for h in r["holes"]))
        else:
            self.assertIn(r["reason"], {"conflicting_slot_order", "contrary_overlap_vote",
                                       "weak_singleton_donor", "weak_switch_gain",
                                       "competing_donor_path", "repeated_slot_placement"})

    def test_hole_checks_the_retained_sequence(self):
        from edlib import align

        ref = b"".join(self.a[4:8])
        for read, ok in ((ref[:16] + ref[-14:], True),
                         (self.b[6][:30], False),
                         (ref[:48] + self.b[6][:8] + ref[48:], False)):
            with self.subTest(length=len(read), expected=ok):
                self.assertEqual(_hole(ref, read, 0.0, 2, align)["ok"], ok)

    def test_minor_overlap_without_independent_margin(self):
        frag = self.a[5][-7:] + self.a[6][7:]
        near = bytearray(frag)
        for i in (16, 26, 36):
            near[i] = next(x for x in b"ACGT" if x != near[i])
        self.a[6] = frag
        self.b[6] = bytes(near)
        parts = self.a[:6] + [frag[7:]] + self.a[7:]
        r = self.assess(parts)
        self.assertEqual((r["state"], r["minor_overlap_slots"]), ("single", [7]))
        self.assertEqual(r["conflicting_slots"], [])
        self.assertNotIn(7, [v["slot"] for v in r["votes"]])
        self.a[6], self.b[6] = self.b[6], self.a[6]
        r = self.assess(parts)
        self.assertEqual(r["state"], "unknown")
        self.assertEqual(r["reason"], "contrary_overlap_vote")

    def test_seven_base_overlap_is_independent(self):
        self.a[3] = self.a[2][-7:] + self.a[3][7:]
        r = self.assess(self.a[:3] + [self.a[3][7:]] + self.a[4:])
        self.assertEqual((r["state"], len(r["votes"])), ("single", 15))
        self.assertEqual(r["votes"][2]["hi"], r["votes"][3]["lo"])

    def test_large_ordered_overlap(self):
        for width in (12, 30):
            self.a[6] = self.a[5][-width:] + self.a[6][width:]
            core = self.a[:6] + [self.a[6][width:]] + self.a[7:10]
            for tail, state in ((self.a[10:], "single"), (self.b[10:], "switch")):
                with self.subTest(width=width, state=state):
                    r = self.assess(core + tail)
                    self.assertEqual(r["state"], state)
                    self.assertEqual(len(r["votes"]), 14)
                    self.assertEqual(len(r["boundary_overlap_slots"]), 1)
                    slots = {v["slot"] for v in r["votes"]}
                    self.assertTrue(slots.isdisjoint(r["boundary_overlap_slots"]))
                    self.assertTrue(all(a["hi"] <= b["lo"]
                                        for a, b in zip(r["votes"], r["votes"][1:])))

    def test_one_weak_boundary_overhang(self):
        left = SimpleNamespace(slot=5, lo=20, hi=60)
        v = SimpleNamespace(slot=6, lo=18, hi=75, d=4, second=8)
        self.assertEqual(_placement(v, [left, v], {5}), "boundary")
        v.hi = 55
        self.assertEqual(_placement(v, [left, v], {5}), "conflict")
        v.lo, v.hi = 0, 18
        self.assertEqual(_placement(v, [left, v], {5}), "conflict")

    def test_coverage_retry_rechecks_merged_hole(self):
        from edlib import align

        seq = b"".join(self.a)
        parent = SimpleNamespace(full_seq=seq, fragments=self.a,
                                 split_coords=[(48*i, 48*i + 48) for i in range(15)])
        anchors = []
        for i, frag in enumerate(self.a):
            if i == 4:
                continue
            shift = 5 if i == 5 else 0
            start = 48 * i - shift
            anchors.append(_Vote(i + 1, "a", start, start + 48, 2 * shift,
                                 20, frag, {"a": 2 * shift, "b": 20}))
        result = {}
        self.assertFalse(_confirm_coverage(anchors, set(), parent, seq, 0, len(seq), result, align))
        self.assertTrue(_confirm_coverage(anchors, {6}, parent, seq, 0, len(seq), result, align))
        self.assertEqual(result["coverage_excluded_slots"], [6])
        self.assertTrue(all(h["ok"] for h in result["holes"]))
        self.assertEqual(len(result["votes"]), len(anchors) - 1)
        self.assertFalse(_confirm_coverage(anchors[:7], {6}, parent, seq, 0, len(seq), {}, align))

    def test_unstable_third_donor(self):
        rng = random.Random(518)
        c = [bytes(rng.choices(b"ACGT", k=48)) for _ in self.a]
        near = bytearray(self.b[8])
        for i in (10, 20, 30):
            near[i] = next(x for x in b"ACGT" if x != near[i])
        c[8] = bytes(near)
        r = self.assess(self.a[:5] + self.b[5:8] + c[8:9] + self.b[9:], c=c)
        self.assertEqual((r["state"], r["parents"]), ("switch", ["a", "b"]))
        self.assertEqual(r["reason"], "ambiguous_donor_path")
        self.assertEqual(r["unstable_slots"], [9])
        self.assertNotIn(9, [v["slot"] for v in r["votes"]])

    def test_repeat_with_two_supported_donors(self):
        r = self.assess(self.a[:7] + self.b[7:] + self.a[4:5])
        self.assertEqual(r["state"], "unknown")
        self.assertIn(5, r["repeated_slots"])


class ExtentTests(unittest.TestCase):
    def test_invalid_extents(self):
        assess = SlotChain(SimpleNamespace(constructs=())).assess
        for lo, hi in ((-1, 3), (1, 1), (0, 5), (None, 2)):
            r = assess(SimpleNamespace(sequence=bytes(4)), "+", lo, hi)
            self.assertEqual((r["state"], r["votes"], r["reason"]), ("unknown", [], "invalid_extent"))
