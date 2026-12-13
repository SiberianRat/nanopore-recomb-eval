import gzip
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "qc_stress.py"
SPEC = importlib.util.spec_from_file_location("qc_stress", SCRIPT)
stress = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(stress)


class QCStressTest(unittest.TestCase):
    def test_closed_cut_sets_on_both_strands(self):
        event = dict(clean_cut=4, cut=2, equivalent_clean=[2, 8],
                     equivalent_oriented=[[1, 3], [5, 6]])
        cuts = [0, 1, 3, 3, 4, 5, 7]
        for strand, raw in (("+", 3), ("-", 4)):
            with self.subTest(strand=strand):
                got = stress.project(event, cuts, strand)
                self.assertEqual((got["cut"], got["raw_cut"]), (3, raw))
                self.assertEqual(got["equivalent_oriented"], [[1, 1], [3, 3], [5, 5], [7, 7]])
                self.assertEqual(got["equivalent_clean"], [2, 8])
                self.assertEqual(got["clean_cut"], 4)

    def test_matched_panels_are_strand_invariant(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seq = b"AAGTCCG" * 37
            qual = bytes(60 + i % 11 for i in range(len(seq)))
            by_strand = {}
            for strand, tag in (("+", "forward"), ("-", "reverse")):
                source = root / tag
                source.mkdir()
                rid = "source"
                event = dict(cut=67, clean_cut=75, equivalent_oriented=[[65, 70]],
                             raw_cut=67 if strand == "+" else len(seq) - 67)
                row = dict(id=rid, split="blind", block="blind-2", kind="switch",
                           clean_hash="template", strand=strand, error="clean", edits={},
                           length=len(seq), deletion=[21, 29], events=[event])
                raw = seq if strand == "+" else seq.translate(bytes.maketrans(b"ACGT", b"TGCA"))[::-1]
                raw_q = qual if strand == "+" else qual[::-1]
                (source / "reads.fastq").write_bytes(b"@source\n" + raw + b"\n+\n" + raw_q + b"\n")
                (source / "truth.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
                target = source / "output"
                stress.generate(source, target, 61313)
                with gzip.open(target / "reads.fastq.gz", "rb") as handle:
                    lines = handle.read().splitlines()
                rows = [json.loads(s) for s in (target / "truth.jsonl").read_text().splitlines()]
                meta = json.loads((target / "metadata.json").read_text())
                self.assertEqual(meta["counts"], dict.fromkeys(stress.MODES, 1))
                self.assertEqual(len({r["id"] for r in rows}), 7)
                panel = {}
                for i, r in enumerate(rows):
                    head, bases, plus, qs = lines[4*i:4*i+4]
                    self.assertEqual((head, plus), (b"@" + r["id"].encode(), b"+"))
                    self.assertNotEqual(r["id"], rid)
                    self.assertEqual((r["source_id"], r["deletion"], r["block"]), (rid, [21, 29], "blind-2"))
                    self.assertEqual((len(bases), len(qs)), (r["length"], r["length"]))
                    e = r["events"][0]
                    self.assertEqual(e["raw_cut"], e["cut"] if strand == "+" else len(bases) - e["cut"])
                    self.assertEqual(e["clean_cut"], 75)
                    oriented = stress.orient(bases, qs, strand)
                    panel[r["error"]] = (*oriented, e["cut"], e["equivalent_oriented"], r["edits"])
                self.assertEqual(panel["clean"][:2], (seq, qual))
                dispersed, shifted = panel["dispersed"], panel["miscalibrated"]
                self.assertEqual(dispersed[0], shifted[0])
                self.assertEqual(dispersed[2:], shifted[2:])
                self.assertEqual(bytes(q + 9 for q in dispersed[1]), shifted[1])
                for mode in stress.MODES[1:]:
                    for op in "XID":
                        self.assertGreater(panel[mode][-1][op], 0)
                        self.assertEqual(panel[mode][-1][op], dispersed[-1][op])
                by_strand[strand] = panel
                with self.assertRaises(FileExistsError):
                    stress.generate(source, target, 61313)
                repeat = source / "repeat"
                stress.generate(source, repeat, 61313)
                for name in ("reads.fastq.gz", "truth.jsonl", "metadata.json"):
                    self.assertEqual((repeat / name).read_bytes(), (target / name).read_bytes())
            self.assertEqual(by_strand["+"], by_strand["-"])

    def test_exactly_one_clean_row_per_template(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)
            row = dict(id="a", split="blind", clean_hash="template", error="high")
            path = source / "truth.jsonl"
            for rows in ([row], [dict(row, error="clean"), dict(row, id="b", error="clean")]):
                with self.subTest(rows=rows):
                    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "clean row"):
                        stress.load_clean(source)
