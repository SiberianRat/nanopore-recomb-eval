import gzip
import hashlib
import json
import random
import sys
import tempfile
import unittest
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import qc_negatives as qc


class NegativePanelTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        rng = random.Random(71)
        self.refs = []
        for i in range(2):
            fragments = tuple(bytes(rng.choices(b"ACGT", k=49)) for _ in range(15))
            self.refs.append(SimpleNamespace(
                construct_id=str(i), full_seq=b"".join(fragments), fragments=fragments,
                split_coords=tuple((49 * j, 49 * (j + 1)) for j in range(15))))

    def rows(self, folder):
        return [json.loads(line) for line in (folder / "truth.jsonl").read_text().splitlines()]

    def test_matched_reads_and_geometry(self):
        out = self.root / "batch"
        qc.generate(self.refs, 19, 3, out)
        rows = self.rows(out)
        with gzip.open(out / "reads.fastq.gz", "rb") as fastq:
            lines = fastq.read().splitlines()
        self.assertEqual(len(lines), 4 * len(rows))
        self.assertEqual(len({row["id"] for row in rows}), len(rows))
        self.assertEqual(Counter(r["kind"] for r in rows),
                         {"intact": 6, "deletion": 9, "multi_deletion": 9})
        grouped = defaultdict(list)
        expected_hashes = set()
        for i, row in enumerate(rows):
            header, seq, plus, quality = lines[4 * i:4 * i + 4]
            self.assertEqual(header, b"@" + row["id"].encode())
            self.assertRegex(row["id"], r"^[0-9a-f]{32}$")
            self.assertEqual(plus, b"+")
            self.assertEqual(len(seq), len(quality))
            q = {"clean": 40, "high": 24, "low": 12}[row["error"]]
            self.assertEqual(quality, bytes([q + 33]) * len(seq))
            self.assertEqual(row["events"], [])
            self.assertIn(row["strand"], ("+", "-"))
            grouped[row["template_id"]].append(row)
            if row["error"] != "clean":
                continue
            name, = row["donors"]
            parent = self.refs[int(name)].full_seq
            spans = row["loss"]
            n = {"intact": 0, "deletion": 1, "multi_deletion": 2}[row["kind"]]
            self.assertEqual(len(spans), n)
            self.assertEqual(row["reused_intact_control"], n == 0)
            if n == 0:
                self.assertEqual(row["round"], 1)
            if n == 2:
                self.assertLess(spans[0][1], spans[1][0])
            for a, b in reversed(spans):
                self.assertGreaterEqual(a, 49)
                self.assertLessEqual(b, len(self.refs[int(name)].full_seq) - 49)
                self.assertTrue(21 <= b - a <= (155 if n == 1 else 85))
                parent = parent[:a] + parent[b:]
            self.assertGreater(len(parent), 450)
            self.assertEqual(seq, parent if row["strand"] == "+" else qc.revcomp(parent))
            orientations = (parent, qc.revcomp(parent))
            self.assertEqual(row["clean_hash"], hashlib.sha256(min(orientations)).hexdigest())
            expected_hashes.update(hashlib.sha256(s).hexdigest() for s in orientations)
        for group in grouped.values():
            self.assertCountEqual([r["error"] for r in group], ["clean", "high", "low"])
            for key in ("clean_hash", "kind", "round", "loss", "donors", "reused_intact_control"):
                self.assertTrue(all(r[key] == group[0][key] for r in group))
        self.assertEqual(len(expected_hashes), 2 * len(grouped))
        self.assertEqual(set((out / "exclude.txt").read_text().splitlines()), expected_hashes)

    def test_reproducibility_and_reverse_only_exclusions(self):
        a, b, c = (self.root / x for x in ("a", "b", "c"))
        qc.generate(self.refs, 31, 2, a)
        qc.generate(self.refs, 31, 2, b)
        for file in ("truth.jsonl", "reads.fastq.gz", "exclude.txt"):
            self.assertEqual((a / file).read_bytes(), (b / file).read_bytes())
        rows = self.rows(a)
        excluded = set()
        for r in rows:
            if r["error"] != "clean":
                continue
            seq = self.refs[int(r["donors"][0])].full_seq
            for lo, hi in reversed(r["loss"]):
                seq = seq[:lo] + seq[hi:]
            excluded.add(hashlib.sha256(qc.revcomp(seq)).hexdigest())
        deny = self.root / "prior.txt"
        deny.write_text("\n".join(sorted(excluded)), encoding="ascii")
        qc.generate(self.refs, 31, 2, c, exclude=deny)
        new = self.rows(c)
        old_losses = {r["clean_hash"] for r in rows if r["loss"]}
        self.assertTrue(all(r["clean_hash"] not in old_losses for r in new if r["loss"]))
        self.assertCountEqual([r["donors"] for r in new if r["reused_intact_control"]
                               and r["error"] == "clean"], [[r.construct_id] for r in self.refs])
        with self.assertRaises(FileExistsError):
            qc.generate(self.refs, 32, 1, a)


if __name__ == "__main__":
    unittest.main()
