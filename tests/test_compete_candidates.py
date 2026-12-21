import random
import unittest

from recomb_eval.bp_compete_candidates import generate


class CandidateTests(unittest.TestCase):
    @staticmethod
    def panel():
        rng = random.Random(319)
        return {
            name: tuple(bytes(rng.choice(b"ACGT") for _ in range(n)) for n in sizes)
            for name, sizes in (("a", (24, 17, 26)), ("b", (27, 22, 21)))
        }

    def assert_reconstructs(self, rows, refs):
        parents = {n: b"".join(slots) for n, slots in refs.items()}
        for row in rows:
            self.assertEqual(set(row), {"kind", "template", "parents", "left", "right"})
            names = row["parents"]
            p = parents[names[0]]
            a, b = row["left"], row["right"]
            if row["kind"] == "single":
                self.assertEqual((a, b), (None, None))
                expected = p
            else:
                expected = p[:a] + parents[names[-1]][b:]
                if row["kind"] == "deletion":
                    self.assertEqual(len(names), 1)
                    self.assertLess(a, b)
                else:
                    self.assertEqual(len(set(names)), 2)
            self.assertEqual(row["template"], expected)

    def test_variable_slot_edges(self):
        refs = self.panel()
        p, q = (b"".join(refs[n]) for n in ("a", "b"))
        for kind, a, b in (("junction", 24, 27), ("internal", 30, 33),
                           ("internal", 35, 43)):
            with self.subTest(kind=kind, a=a, b=b):
                seq = p[:a] + q[b:]
                rows = generate(seq, refs)
                self.assert_reconstructs(rows, refs)
                self.assertTrue(any(r["template"] == seq and r["kind"] == kind
                                    and r["parents"] == ("a", "b") for r in rows))

    def test_shared_template_and_order_invariance(self):
        refs = self.panel()
        refs.update({str(i): refs["a"] for i in range(5)})
        seq = b"".join(refs["a"])
        rows = generate(seq, refs)
        self.assertEqual(rows, generate(seq, dict(reversed(list(refs.items())))))
        exact = [r for r in rows if r["template"] == seq]
        aliases = set(refs) - {"b"}
        self.assertEqual({r["parents"][0] for r in exact if r["kind"] == "single"},
                         aliases)
        for kind in ("junction", "internal"):
            pairs = {r["parents"] for r in exact if r["kind"] == kind}
            self.assertTrue(all((x, y) in pairs for x in aliases for y in aliases if x != y))

    def test_one_parent_deletions(self):
        slots = self.panel()["a"]
        p = b"".join(slots)
        for a, b in ((15, 28), (24, 41)):
            seq = p[:a] + p[b:]
            rows = generate(seq, {"a": slots})
            self.assert_reconstructs(rows, {"a": slots})
            self.assertTrue(any(r["kind"] == "deletion" and r["template"] == seq
                                for r in rows))
            self.assertTrue(all(r["parents"] == ("a",) for r in rows))

    def test_incompatible_internal_offsets(self):
        refs = self.panel()
        rows = generate(b"".join(refs["a"]), refs)
        for row in rows:
            if row["kind"] != "internal":
                continue
            x, y = row["parents"]
            a, b = row["left"], row["right"]
            ax = by = 0
            for sx, sy in zip(refs[x], refs[y]):
                end_x, end_y = ax + len(sx), by + len(sy)
                if ax < a < end_x and by < b < end_y:
                    self.assertTrue(a - ax == b - by or end_x - a == end_y - b)
                    break
                ax, by = end_x, end_y
            else:
                self.fail("cuts must both lie inside the same slot")

    def test_validation(self):
        with self.assertRaises(ValueError):
            generate(b"A", {"a": (b"A",), "b": (b"A", b"C")})
        with self.assertRaises(TypeError):
            generate(b"A", {"a": ("A",)})
        self.assertEqual(generate(b"A", {}), [])


if __name__ == "__main__":
    unittest.main()
