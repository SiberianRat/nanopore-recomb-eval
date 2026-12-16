import unittest
from types import SimpleNamespace

from recomb_eval.bp_lattice import has_lattice_accel, solve


def ref(seq, coords=None):
    return SimpleNamespace(full_seq=seq, split_coords=((0, len(seq)),) if coords is None else coords)


@unittest.skipUnless(has_lattice_accel(), "No native lattice library available")
class BreakpointLatticeTests(unittest.TestCase):
    def align(self, seq, refs, penalty=3.0):
        return solve(seq, b"I" * len(seq), refs, list(refs), penalty)

    def test_short_return(self):
        refs = {"A": ref(b"A" * 30), "B": ref(b"C" * 30)}
        result = self.align(b"A" * 13 + b"CCC" + b"A" * 14, refs)
        self.assertEqual(result["cost"], 6)
        self.assertEqual(result["donors"], ["A", "B", "A"])
        self.assertEqual(result["events"], [
            dict(left="A", right="B", point=13, native=[13, 13]),
            dict(left="B", right="A", point=16, native=[16, 16]),
        ])

    def test_three_switches(self):
        refs = {"A": ref(b"A" * 36), "B": ref(b"C" * 36)}
        result = self.align(b"A" * 9 + b"C" * 8 + b"A" * 10 + b"C" * 9, refs)
        self.assertEqual(result["cost"], 9)
        self.assertEqual(result["donors"], ["A", "B", "A", "B"])
        self.assertEqual([e["point"] for e in result["events"]], [9, 17, 27])
        self.assertEqual(result["joins"], [])

    def test_native_cuts(self):
        refs = {"A": ref(b"A"*20, ((0, 8), (8, 20))), "B": ref(b"C"*30, ((0, 12), (12, 30)))}
        result = self.align(b"A" * 12 + b"C" * 12, refs)
        self.assertEqual(result["cost"], 3)
        self.assertEqual(result["events"], [dict(left="A", right="B", point=12, native=[12, 18])])

    def test_gaps(self):
        refs = {"A": ref(b"AAAA" + b"C" * 10 + b"TTTT")}
        deletion = self.align(b"AAAATTTT", refs)
        self.assertAlmostEqual(deletion["cost"], 11 + 9 * .045)
        self.assertEqual(deletion["joins"], [4])
        insertion = self.align(b"AAAAGGG" + b"C" * 10 + b"TTTT", refs)
        self.assertAlmostEqual(insertion["cost"], 4.5 + 2 * 1.35)
        self.assertEqual(insertion["joins"], [])

    def test_single_parent_and_quality(self):
        refs = {"A": ref(b"A"), "B": ref(b"C")}
        self.assertEqual(self.align(b"C", refs),
                         dict(cost=0., donors=["B"], events=[], joins=[]))
        for qual, cost in [(b"!", 2.), (b"I", 6.)]:
            result = solve(b"C", qual, refs, ["A"], 10.)
            self.assertAlmostEqual(result["cost"], cost)

    def test_invalid_inputs(self):
        refs = {"A": ref(b"AAA")}
        cases = [
            (b"AAA", b"II", refs, ["A"], 3.),
            (b"AXA", b"III", refs, ["A"], 3.),
            (b"AAA", b"I I", refs, ["A"], 3.),
            (b"AAA", b"III", refs, ["A", "A"], 3.),
            (b"AAA", b"III", refs, ["B"], 3.),
            (b"AAA", b"III", refs, [], 3.),
            (b"AAA", b"III", refs, ["A"], float("nan")),
            (b"AAA", b"III", refs, ["A"], 0.),
        ]
        for coords in [((0, 2),), ((0, 1), (2, 3)), ((0, 3.0),), ((0, 0), (0, 3))]:
            cases.append((b"AAA", b"III", {"A": ref(b"AAA", coords)}, ["A"], 3.))
        cases.append((b"A", b"I", dict(refs, B=ref(b"AA", ((0, 1), (1, 2)))), ["A", "B"], 3.))
        for args in cases:
            with self.subTest(args=args), self.assertRaises(ValueError):
                solve(*args)


if __name__ == "__main__":
    unittest.main()
