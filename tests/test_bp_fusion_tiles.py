import random
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from recomb_eval import bp_fusion_tiles as tiles


def call(**changes):
    fields = dict(status="gapped_chimera", strand="-", insert_len=650, best_gene="B",
                  E_single=0, E_split=0, improvement=0, chimeric=True,
                  geneA="B", geneB="A", junction=None, missing_slots=[3, 11])
    return SimpleNamespace(**(fields | changes))


class FusionTilesTests(unittest.TestCase):
    def test_gapped_parents_and_slot_evidence(self):
        matrix = [[0, 4]] * 6 + [[5, 1]] * 9
        row = tiles.build(call(), ["A", "B"], matrix)
        self.assertEqual((row["geneA"], row["geneB"], row["junction"]), ("B", "A", None))
        self.assertEqual(row["missing"], [3, 11])
        self.assertEqual(row["leads"], [["A", 0, 4]] * 6 + [["B", 1, 5]] * 9)
        self.assertEqual(row["profile"][5], ["A", "B", 9])
        self.assertEqual(row["matrix"], matrix)
        matrix[0][0] = 99
        self.assertEqual(row["matrix"][0], [0, 4])
        self.assertEqual(row["E_split"], 0)

    def test_early_returns_clear_previous_evidence(self):
        for status in ("truncated", "concatemer"):
            early = call(status=status, best_gene=None, chimeric=False,
                         geneA=None, geneB=None, missing_slots=None)
            detector = SimpleNamespace(genes=["A", "B"], matrix=[[0, 1]] * 15)
            def classify(sequence):
                self.assertEqual(sequence, "acgt")
                self.assertIsNone(detector.matrix)
                return early
            detector.classify = classify
            cache = dict.fromkeys(range(40_001))
            with patch.object(tiles, "_DETECTOR", detector), patch.object(tiles, "_CACHE", cache):
                row = tiles._work(("read1", b"acgt"))
            self.assertEqual((row["id"], row["length"]), ("read1", 4))
            self.assertEqual((row["matrix"], row["leads"], row["profile"]), (None, [], []))
            self.assertFalse(cache)

    def test_profile_against_all_distinct_pairs(self):
        genes = ["A", "B", "C", "D"]
        rng = random.Random(17)
        matrices = [[[0, 0, 0, 0]] * 15, [[0, 2, 2, 5]] * 15]
        matrices.extend([[rng.randrange(4) for _ in genes] for _ in range(15)]
                        for _ in range(8))
        for matrix in matrices:
            profile = tiles.build(call(), genes, matrix)["profile"]
            expected = []
            for j in range(1, 15):
                cost, left, right = min(
                    (sum(row[a] for row in matrix[:j]) + sum(row[b] for row in matrix[j:]),
                     genes[a], genes[b])
                    for a in range(len(genes)) for b in range(len(genes)) if a != b
                )
                expected.append([left, right, cost])
            self.assertEqual(profile, expected)

    def test_invalid_evidence(self):
        good = [[0, 1]] * 15
        self.assertEqual(len(tiles.build(call(), ["A", "B"], good[:-1])["leads"]), 14)
        with self.assertRaisesRegex(ValueError, "expected 15 slots"):
            tiles.build(call(), ["A", "B"], good[:-1], expected_slots=15)
        for genes, matrix in [
            (["B", "A"], good), (["A", "A"], good), (["A", "B"], good[:1]),
            (["A", "B"], good[:-1] + [[0]]), (["A", "B"], good[:-1] + [[0, -1]]),
            (["A", "B"], good[:-1] + [[0, True]]), (["A", "B"], good[:-1] + [[0, 1.0]]),
        ]:
            with self.subTest(genes=genes, last=matrix[-1]), self.assertRaises(ValueError):
                tiles.build(call(), genes, matrix)

    def test_verify_every_original_column(self):
        row = tiles.build(call(), ["A", "B"], [[1, 0]] * 15)
        row["id"] = "read1"
        tsv = dict(read="read1", status="gapped_chimera", strand="-", best_gene="B",
                   E_single="0", E_split="0", improvement="0", chimeric="1",
                   geneA="B", geneB="A", junction="None", missing="3;11")
        tiles.verify(row, tsv)
        for key in tsv:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                tiles.verify(row, tsv | {key: "incorrect"})
        with self.assertRaisesRegex(ValueError, "missing"):
            tiles.verify(row, tsv | {"missing": "11;3"})
        with self.assertRaisesRegex(ValueError, "junction"):
            tiles.verify(row, tsv | {"junction": ""})
        row["E_single"] = 9007199254740993
        with self.assertRaisesRegex(ValueError, "E_single"):
            tiles.verify(row, tsv | {"E_single": "9007199254740992"})

    def test_pairing_counts_and_duplicate_ids(self):
        reads = [SimpleNamespace(read_id=b"r1", sequence=b"A"),
                 SimpleNamespace(read_id="r2", sequence=b"C")]
        references = [{"read": "r1"}, {"read": "r2"}]
        self.assertEqual(list(tiles._pairs(reads, references)),
                         [(("r1", b"A"), references[0]), (("r2", b"C"), references[1])])
        for fastq, tsv in [(reads[:1], references), (reads, references[:1])]:
            with self.assertRaisesRegex(ValueError, "counts"):
                list(tiles._pairs(fastq, tsv))
        reads[1].read_id = "r1"
        with self.assertRaisesRegex(ValueError, "duplicate"):
            list(tiles._pairs(reads, references))


if __name__ == "__main__":
    unittest.main()
