import gzip
import hashlib
import json
import random
import sys
import tempfile
import unittest
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import order_holdout as bench


def toy_constructs():
    rng = random.Random(83)
    donors = []
    for i in range(7):
        pieces = [bytes(rng.choices(b"ACGT", k=23 + (i + j) % 13))
                  for j in range(15)]
        bounds = []
        start = 0
        for piece in pieces:
            bounds.append((start, start + len(piece)))
            start += len(piece)
        donors.append(SimpleNamespace(construct_id=f"donor-{i}", full_seq=b"".join(pieces),
                                      split_coords=tuple(bounds)))
    return donors


def load_outputs(path):
    rows = [json.loads(line) for line in (path / "truth.jsonl").read_text().splitlines()]
    with gzip.open(path / "reads.fastq.gz", "rt", encoding="ascii") as stream:
        lines = stream.read().splitlines()
    if len(lines) != 4 * len(rows):
        raise AssertionError("FASTQ and truth counts differ")
    reads = {}
    for j in range(0, len(lines), 4):
        name, bases, plus, scores = lines[j:j + 4]
        if not name.startswith("@") or plus != "+" or len(bases) != len(scores):
            raise AssertionError("Malformed FASTQ record")
        reads[name[1:]] = bases, scores
    return rows, reads


class OrderHoldoutTests(unittest.TestCase):
    def test_error_mapping(self):
        seq = "ACGT" * 1500
        bases, scores, boundary, edits = bench.noise(seq, 0.09, random.Random(12))
        self.assertEqual((boundary[0], boundary[-1], len(scores)), (0, len(bases), len(bases)))
        self.assertEqual(len(boundary), len(seq) + 1)
        counts = Counter()
        differences = 0
        for base, lo, hi in zip(seq, boundary, boundary[1:]):
            piece = bases[lo:hi]
            counts[hi - lo] += 1
            if hi - lo == 2:
                self.assertEqual(piece[0], base)
            differences += piece != base
        self.assertEqual(set(counts), {0, 1, 2})
        self.assertEqual(edits, differences)

    def assert_layout(self, kind, blocks, donors):
        slots, offsets = [], []
        for b in blocks:
            bounds = [0] + [hi for _, hi in donors[b["donor"]].split_coords]
            idx = [bisect_right(bounds, b[key]) - 1 for key in ("lo", "hi")]
            slots.append(tuple(idx))
            offsets.append((b["lo"] - bounds[idx[0]], b["hi"] - bounds[idx[1]]))
            self.assertTrue(0 <= b["lo"] < b["hi"] <= bounds[-1])
        ids = [b["donor"] for b in blocks]
        sizes = {"pure": 1, "loss": 2, "switch": 2, "multi": 3, "backjump": 2,
                 "repeat": 2, "reorder": 4, "mixed": 3}
        self.assertEqual(len(blocks), sizes[kind])
        self.assertEqual(len(set(ids)), {"switch": 2, "multi": 3, "backjump": 2, "mixed": 3}.get(kind, 1))
        if kind == "pure":
            self.assertIn(slots[0][1] - slots[0][0], range(10, 16))
            self.assertEqual(offsets, [(0, 0)])
        else:
            self.assertEqual((slots[0][0], slots[-1][1], offsets[0][0], offsets[-1][1]), (0, 15, 0, 0))
        deltas = [right[0] - left[1] for left, right in zip(slots, slots[1:])]
        for left, right in zip(offsets, offsets[1:]):
            self.assertEqual(left[1], right[0])
            self.assertIn(left[1], [0, *range(5, 21)])
        if kind in ("switch", "multi"):
            self.assertEqual(deltas, [0] * (len(slots) - 1))
            self.assertTrue(all(z - x >= 2 for x, z in slots))
        elif kind == "loss":
            self.assertIn(deltas[0], range(1, 5))
        elif kind in ("backjump", "repeat"):
            allowed = range(2, 6) if kind == "backjump" else range(1, 5)
            self.assertIn(-deltas[0], allowed)
        elif kind == "reorder":
            (_, x), (y, z), (u, v), (w, _) = slots
            self.assertEqual((x, y, z), (u, v, w))
            self.assertGreaterEqual(y - x, 2)
            self.assertGreaterEqual(z - y, 2)
        elif kind == "mixed":
            self.assertIn(slots[1][1] - slots[1][0], range(2, 5))
            self.assertGreaterEqual(deltas[0], 2)
            self.assertLessEqual(deltas[1], -2)
        shifts = [hi for _, hi in offsets[:-1]]
        self.assertTrue(all(shifts) or not any(shifts))
        return any(shifts)

    def test_blind_pairs(self):
        parents = toy_constructs()
        donors = {d.construct_id: d for d in parents}
        calls = {}
        real_noise = bench.noise

        def capture(seq, rate, rng):
            bases, qual, bounds, edits = real_noise(seq, rate, rng)
            calls[seq, bases, qual] = bounds, edits
            return bases, qual, bounds, edits

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest, exclude = root / "manifest", root / "exclude"
            manifest.touch()
            exclude.write_text("", encoding="ascii")

            def run(out):
                with patch.object(bench, "load_design_manifest", return_value=SimpleNamespace(constructs=parents)) as loader:
                    bench.main(["--manifest", str(manifest), "--exclude", str(exclude),
                                "--out", str(out), "--seed", "154", "--per-kind", "4"])
                    loader.assert_called_once_with(manifest, num_fragments=15, split_points=None)

            first, second, third = [root / name for name in ("first", "second", "third")]
            with patch.object(bench, "noise", side_effect=capture):
                run(first)
            rows, reads = load_outputs(first)
            self.assertEqual({p.name for p in first.iterdir()}, {"reads.fastq.gz", "truth.jsonl"})
            run(second)
            for path in first.iterdir():
                self.assertEqual(path.read_bytes(), (second / path.name).read_bytes())
            forbidden = {r["clean_hash"] for r in rows}
            exclude.write_text("\n".join(sorted(forbidden)), encoding="ascii")
            run(third)
            self.assertTrue(forbidden.isdisjoint(r["clean_hash"] for r in load_outputs(third)[0]))

        self.assertEqual(len(rows), 64)
        self.assertEqual({r["id"] for r in rows}, set(reads))
        self.assertEqual(len(reads), len(rows))
        siblings = defaultdict(list)
        shifts = Counter()
        for row in rows:
            siblings[row["template_id"]].append(row)
            self.assertRegex(row["id"], r"^[0-9a-f]{32}$")
            self.assertRegex(row["template_id"], r"^[0-9a-f]{32}$")
            blocks = row["blocks"]
            clean = b"".join(donors[b["donor"]].full_seq[b["lo"]:b["hi"]] for b in blocks)
            self.assertEqual(hashlib.sha256(clean).hexdigest(), row["clean_hash"])
            shifted = self.assert_layout(row["kind"], blocks, donors)
            if row["quality"] == "high" and shifted:
                shifts[row["kind"]] += 1
            bases, qual = reads[row["id"]]
            self.assertEqual(len(bases), row["length"])
            self.assertIn(row["strand"], ("+", "-"))
            if row["strand"] == "-":
                bases, qual = bases[::-1].translate(str.maketrans("ACGT", "TGCA")), qual[::-1]
            boundary, edits = calls[clean.decode("ascii"), bases, qual]
            self.assertEqual(row["edits"], edits)
            self.assertEqual(len(row["events"]), len(blocks) - 1)
            pos = 0
            for left, right, event in zip(blocks, blocks[1:], row["events"]):
                pos += left["hi"] - left["lo"]
                cut = boundary[pos]
                self.assertEqual(event, dict(left=left["donor"], right=right["donor"],
                                             native=[left["hi"], right["lo"]], cut=cut,
                                             raw_cut=cut if row["strand"] == "+" else len(bases) - cut))
        self.assertEqual(len(siblings), 32)
        self.assertEqual(len(forbidden), len(siblings))
        self.assertEqual({r["strand"] for r in rows}, {"+", "-"})
        self.assertEqual(shifts, dict.fromkeys(("switch", "multi", "backjump", "repeat", "mixed"), 2))
        for pair in siblings.values():
            self.assertCountEqual([r["quality"] for r in pair], ["low", "high"])
            for key in ("kind", "clean_hash", "blocks"):
                self.assertEqual(pair[0][key], pair[1][key])
        self.assertEqual(Counter(p[0]["kind"] for p in siblings.values()), dict.fromkeys(bench.KINDS, 4))


if __name__ == "__main__":
    unittest.main()
