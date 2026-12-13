import random
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from recomb_eval.chain_intervals import candidates
from recomb_eval.io_preprocess import revcomp


def _ref(parts):
    ends = []
    pos = 0
    for part in parts:
        ends.append((pos, pos + len(part)))
        pos += len(part)
    return SimpleNamespace(full_seq=b"".join(parts), fragments=tuple(parts), split_coords=tuple(ends))


def _read(seq):
    return SimpleNamespace(sequence=seq, quality=b"I" * len(seq))


def _vote(slot, parent, a, b):
    return dict(slot=slot, parent=parent, lo=a, hi=b, d=0, second=1)


class ChainIntervalTests(unittest.TestCase):
    def setUp(self):
        rng = random.Random(401)
        self.parents = {}
        for name in ("a", "b"):
            parts = [bytes(rng.choices(b"ACGT", k=32)) for _ in range(15)]
            self.parents[name] = _ref(parts)

    def test_multiple_switches_and_reverse_raw_coordinates(self):
        names = ("a", "a", "b", "a")
        core = b"".join(self.parents[name].fragments[i] for i, name in enumerate(names))
        seq = b"N" * 5 + core + b"N" * 11
        votes = [_vote(i + 1, name, 5 + 32*i, 37 + 32*i) for i, name in enumerate(names)]
        for strand, raw in (("+", seq), ("-", revcomp(seq))):
            with self.subTest(strand=strand):
                out = candidates(_read(raw), strand, 5, 133, self.parents, votes)
                self.assertEqual([h["index"] for h in out], [1, 2])
                self.assertEqual([(h["left_parent"], h["right_parent"]) for h in out], [("a", "b"), ("b", "a")])
                for hit, cut in zip(out, (69, 101)):
                    self.assertEqual(hit["position_strand"], strand)
                    self.assertEqual(hit["candidate_read_cut_ranges"], [[cut, cut]])
                    c = cut if strand == "+" else len(seq) - cut
                    self.assertEqual(hit["raw_cut_ranges"], [[c, c]])
                    self.assertFalse(hit["gap"])
                    for marker in hit["markers"].values():
                        a, b = marker["oriented"]
                        self.assertEqual(marker["raw"], [a, b] if strand == "+" else [len(seq)-b, len(seq)-a])

    def test_shared_parent_markers_abstain(self):
        ref = self.parents["a"]
        parents = dict(a=ref, b=ref)
        votes = [_vote(1, "a", 0, 32), _vote(2, "b", 32, 64)]
        hit, = candidates(_read(ref.full_seq[:64]), "+", 0, 64, parents, votes)
        self.assertEqual(hit["candidate_read_cut_ranges"], [])
        self.assertEqual(hit["markers"]["left"]["reason"], "no_unique_diagnostic_marker")

    def test_unobserved_slot_and_deletion(self):
        a, b = self.parents["a"].fragments, self.parents["b"].fragments
        for slot, left, reason in (
            (3, a[0], "unobserved_slots"),
            (2, a[0][:15] + a[0][19:], "deletion_or_clipping"),
        ):
            seq = left + b[slot - 1]
            votes = [_vote(1, "a", 0, len(left)), _vote(slot, "b", len(left), len(seq))]
            hit, = candidates(_read(seq), "+", 0, len(seq), self.parents, votes)
            self.assertTrue(hit["gap"])
            self.assertEqual(hit["reason"], reason)
            self.assertEqual(hit["candidate_read_cut_ranges"], [])

    def test_opposing_markers_overlap(self):
        left = self.parents["a"].fragments[0]
        parts = list(self.parents["b"].fragments)
        parts[1] = left[-2:] + parts[1][2:]
        parents = dict(a=self.parents["a"], b=_ref(parts))
        seq = left + parts[1][2:]
        votes = [_vote(1, "a", 0, 32), _vote(2, "b", 30, 62)]
        hit, = candidates(_read(seq), "+", 0, 62, parents, votes)
        self.assertEqual(hit["reason"], "opposing_markers_overlap_or_cross")
        self.assertEqual(hit["raw_cut_ranges"], [])
        self.assertEqual(hit["review_cut_ranges"], [])

    def test_repeated_read_and_invalid_chain(self):
        left, right = self.parents["a"].fragments[0], self.parents["b"].fragments[1]
        seq = left + right + left
        votes = [_vote(1, "a", 0, 32), _vote(2, "b", 32, 64)]
        hit, = candidates(_read(seq), "+", 0, 64, self.parents, votes)
        self.assertEqual(hit["markers"]["left"]["count"], 0)
        self.assertEqual(hit["candidate_read_cut_ranges"], [])
        self.assertEqual(hit["review_cut_ranges"], [])
        self.assertEqual(candidates(_read(seq), "+", 0, 64, self.parents, votes[::-1]), [])
        self.assertEqual(candidates(_read(seq), "+", 0, 64, self.parents, votes[:1]), [])

    def test_shared_tract_on_reverse(self):
        a, b = self.parents["a"], self.parents["b"]
        parts = list(b.fragments)
        parts[0] = parts[0][:16] + a.fragments[0][16:]
        parts[1] = a.fragments[1][:16] + parts[1][16:]
        parents = dict(a=a, b=_ref(parts))
        core = a.fragments[0] + parts[1]
        seq = b"N" * 3 + core + b"N" * 7
        votes = [_vote(1, "a", 3, 35), _vote(2, "b", 35, 67)]
        hit, = candidates(_read(revcomp(seq)), "-", 3, 67, parents, votes)
        (x, y), = hit["candidate_read_cut_ranges"]
        self.assertLess(x, 35)
        self.assertGreater(y, 35)
        self.assertEqual(hit["raw_cut_ranges"], [[len(seq) - y, len(seq) - x]])

    def test_small_deletion_and_score_padding_on_reverse(self):
        a, b = self.parents["a"].fragments, self.parents["b"].fragments
        left = a[0][:13] + a[0][14:]
        core = left + b[1]
        seq = b"N" * 5 + core + b"N" * 11
        mid = 5 + len(left)
        hi = 5 + len(core)
        votes = [_vote(1, "a", 5, mid), _vote(2, "b", mid, hi)]
        def run():
            return candidates(_read(revcomp(seq)), "-", 5, hi, self.parents, votes)[0]
        base = run()
        votes[0]["d"] = 4
        hit = run()
        self.assertEqual(hit["candidate_read_cut_ranges"], [])
        self.assertEqual(hit["reason"], "deletion_or_clipping")
        self.assertEqual(hit["review_reason"], "coarse_marker_search")
        (x, y), = base["review_cut_ranges"]
        self.assertLessEqual(x, hit["markers"]["left"]["oriented"][0])
        self.assertGreaterEqual(y, hit["markers"]["right"]["oriented"][1])
        self.assertEqual(hit["review_cut_ranges"], [[x - 3, y + 3]])
        self.assertEqual(hit["raw_review_cut_ranges"], [[len(seq) - y - 3, len(seq) - x + 3]])

    def test_homopolymer_deletion_with_inconsistent_marker_spacing_abstains(self):
        a, b = self.parents["a"].fragments, self.parents["b"].fragments
        left = a[0][:15] + a[0][16:]
        seq = left + b[1]
        votes = [_vote(1, "a", 0, len(left)), _vote(2, "b", len(left), len(seq))]
        hit, = candidates(_read(seq), "+", 0, len(seq), self.parents, votes)
        self.assertEqual(hit["markers"]["left"]["reason"], "inconsistent_marker_order_or_spacing")
        self.assertEqual(hit["review_reason"], "unsupported_left_arm")
        self.assertEqual(hit["review_cut_ranges"], [])
        self.assertEqual(hit["raw_review_cut_ranges"], [])

    def test_skipped_slot_needs_retained_sequence(self):
        a, b = self.parents["a"].fragments, self.parents["b"].fragments
        for middle, retained in (
            (a[1], True),
            (a[1][:15] + a[1][16:], True),
            (b"", False),
            (a[5], False),
        ):
            with self.subTest(middle=middle):
                seq = a[0] + middle + b[2]
                start = 32 + len(middle)
                votes = [_vote(1, "a", 0, 32), _vote(3, "b", start, len(seq))]
                hit, = candidates(_read(seq), "+", 0, len(seq), self.parents, votes)
                self.assertEqual(hit["candidate_read_cut_ranges"], [])
                self.assertTrue(hit["gap"])
                self.assertEqual(bool(hit["review_cut_ranges"]), retained)
                if retained:
                    self.assertIn("retained", hit["review_reason"])
                    (x, y), = hit["review_cut_ranges"]
                    self.assertLessEqual(x, 32)
                    self.assertGreaterEqual(y, start)
                else:
                    self.assertEqual(hit["review_reason"], "unverified_skipped_slot")

    def test_neighbor_can_corroborate_a_short_terminal_vote(self):
        a, b = self.parents["a"], self.parents["b"]
        parts = list(a.fragments)
        parts[1] = parts[1][:9]
        parents = dict(a=_ref(parts), b=b)
        seq = parts[0] + parts[1] + b.fragments[2]
        votes = [_vote(1, "a", 0, 32), _vote(2, "a", 32, 41), _vote(3, "b", 41, len(seq))]
        hit, = candidates(_read(seq), "+", 0, len(seq), parents, votes)
        self.assertEqual(hit["candidate_read_cut_ranges"], [])
        self.assertTrue(hit["review_cut_ranges"])
        alone, = candidates(_read(seq), "+", 0, len(seq), parents, votes[1:])
        self.assertEqual(alone["review_cut_ranges"], [])
        self.assertEqual(alone["review_reason"], "unsupported_left_arm")

    def test_review_width_cap(self):
        a, b = (list(self.parents[name].fragments) for name in ("a", "b"))
        shared = a[7] * 4
        a[0] += shared
        b[0] += shared
        parents = dict(a=_ref(a), b=_ref(b))
        seq = a[0] + b[1]
        votes = [_vote(1, "a", 0, len(a[0])), _vote(2, "b", len(a[0]), len(seq))]
        hit, = candidates(_read(seq), "+", 0, len(seq), parents, votes)
        self.assertEqual(hit["review_cut_ranges"], [])
        self.assertEqual(hit["review_reason"], "review_width_exceeded")
