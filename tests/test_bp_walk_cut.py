import unittest
from types import SimpleNamespace

from recomb_eval.bp_walk_cut import locate


T = b"T" * 750
G = b"G" * 750
SLOTS = [(p, p + 50) for p in range(0, 750, 50)]


def case(read=b"TTGGGG", lp=T, rp=G, y=200, x=None, same=False, width=18):
    x = y + len(read) if x is None else x
    names = ("A", "A" if same else "B")
    if same:
        rp = lp
    refs = {name: SimpleNamespace(full_seq=p, split_coords=SLOTS)
            for name, p in zip(names, (lp, rp))}
    seq = lp[y - width:y] + read + rp[x:x + width]
    a = dict(donor=names[0], start=0, end=width, x=y - width, y=y, count=2)
    b = dict(donor=names[1], start=width + len(read), end=len(seq),
             x=x, y=x + width, count=2)
    return refs, seq, b"I" * len(seq), a, b


class WalkCutTests(unittest.TestCase):
    def test_exact_and_quality(self):
        refs, seq, q, a, b = case()
        hit = locate(refs, seq, q, a, b)
        self.assertEqual((hit["status"], hit["kind"], hit["gap"]), ("ok", "ordered", 0))
        self.assertEqual((hit["point"], hit["ranges"], hit["native"]), (20, [[19, 21]], [202, 202]))
        q = q[:18] + b"!!" + q[20:]
        weak = locate(refs, seq, q, a, b)
        self.assertEqual(weak["ranges"], [[18, 21]])

    def test_projection_across_both_marker_edges(self):
        lp = T[:195] + b"A" * 8 + T[203:]
        rp = G[:195] + b"A" * 8 + G[203:]
        hit = locate(*case(read=b"", lp=lp, rp=rp))
        self.assertEqual((hit["ranges"], hit["point"], hit["native"]), ([[13, 21]], 17, [199, 199]))

    def test_disjoint_support(self):
        lp = T[:200] + b"C" * 20 + T[220:]
        rp = G[:180] + b"A" * 24 + G[204:]
        hit = locate(*case(read=b"AACC", lp=lp, rp=rp))
        self.assertEqual(hit["ranges"], [[18, 19], [21, 22]])
        self.assertIn(hit["point"], (18, 22))

    def test_indel_on_left_arm(self):
        lp = T[:200] + b"ACGTAC" + T[206:]
        hit = locate(*case(read=b"ACGTTACGGGG", lp=lp))
        self.assertEqual((hit["point"], hit["native"]), (25, [206, 207]))

    def test_repeat_and_forward_jump_on_one_donor(self):
        parent = G[:300] + T[300:]
        for y, x, read, kind, gap in ((475, 175, b"TTGGGG", "return", -306),
                                      (175, 475, b"GGTTTT", "skip", 294)):
            hit = locate(*case(read=read, lp=parent, y=y, x=x, same=True))
            self.assertEqual((hit["status"], hit["kind"], hit["gap"]), ("ok", kind, gap))
            self.assertEqual(hit["native"], [y + 2, x - 4])

    def test_cutoff_and_fractional_slots(self):
        for delta, kind in ((-25, "return"), (-24, "ordered"), (24, "ordered"), (25, "skip")):
            hit = locate(*case(x=206 + delta))
            self.assertEqual((hit["kind"], hit["gap"]), (kind, delta))
        args = case(read=b"", x=230)
        # Thirty native bases in the widened slot span twenty equivalent bases.
        slots = SLOTS[:4] + [(200, 275), (275, 300)] + SLOTS[6:]
        for ref in args[0].values():
            ref.split_coords = slots
        hit = locate(*args)
        self.assertEqual((hit["kind"], hit["gap"]), ("ordered", 20))

    def test_quality_anchors_and_gap_bounds(self):
        for length, status in ((155, "ok"), (156, "long_gap")):
            read = b"T" * 77 + b"G" * (length - 77)
            self.assertEqual(locate(*case(read=read))["status"], status)
        hit = locate(*case(read=b"C" * 30))
        self.assertEqual((hit["status"], hit["kind"], hit["ranges"]), ("high_cost", "ordered", []))
        refs, seq, q, a, b = case()
        self.assertEqual(locate(refs, seq, q[:-1], a, b)["status"], "invalid_quality")
        a["y"] += 2000
        self.assertEqual(locate(refs, seq, q, a, b)["status"], "invalid_anchors")

    def test_diffuse_and_collinear_abstention(self):
        args = case(lp=T, rp=T, read=b"", width=60)
        hit = locate(*args)
        self.assertEqual((hit["status"], hit["point"], hit["ranges"]), ("diffuse", None, []))
        self.assertIsNone(hit["native"])
        hit = locate(*case(lp=T, same=True))
        self.assertEqual((hit["status"], hit["gap"], hit["point"]), ("collinear", 0, None))
