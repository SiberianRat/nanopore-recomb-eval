import gzip
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from recomb_eval import bp_followup as flow


def edge(left="x", right="y", point=None, call="U"):
    return dict(left=left, right=right, point=point, call=call, native=None,
                ranges=[] if point is None else [[point, point]])


class Transitions(unittest.TestCase):
    def test_rescue(self):
        old = dict(id="r", state="U", strand=".", events=[])
        new = dict(old, state="D", strand="+", events=[edge()])
        prof = dict(status="gapped_chimera", chimeric="1", strand="+")
        flow._validate("A", old, new, prof)
        for bad, p in ((new, dict(prof, chimeric="0")), (new, dict(prof, status="other")),
                       (dict(new, strand="-"), prof), (dict(new, id="s"), prof),
                       (dict(new, events=[]), prof),
                       (dict(new, events=[edge(point=3)]), prof), (dict(new, state="X"), prof)):
            with self.subTest(bad=bad, p=p), self.assertRaises(ValueError):
                flow._validate("A", old, bad, p)

    def test_expansion_accounts_for_exact_events(self):
        j, u = edge("w", "x", 1, "J"), edge(point=4)
        old = dict(id="r", state="D", strand="-", events=[j, u])
        new = dict(old, events=[deepcopy(j), edge("x", "a"), edge("a", "y")], short_panel={"superseded": [u]})
        flow._validate("B", old, new, {})
        for bad in (dict(new, short_panel={}), dict(new, short_panel={"superseded": [dict(u, point=3)]}),
                    dict(new, short_panel={"superseded": [u, u]}), dict(new, events=[j, edge()]),
                    dict(new, events=[edge("w", "x"), *new["events"][1:]], short_panel={"superseded": [j, u]})):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                flow._validate("B", old, bad, {})

    def test_localize(self):
        old = dict(id="r", state="D", strand="+", events=[edge(), edge("y", "z", 20, "J")])
        located, j = dict(edge(point=8), ranges=[[5, 6], [8, 10]]), old["events"][1]
        flow._validate("C", old, dict(old, events=[located, j]), {})
        for events in ([dict(located, ranges=[[5, 7], [8, 10]]), j], [dict(located, right="z"), j],
                       [dict(located, ranges=[[5, 7], [7, 8]]), j], [dict(located, ranges=[[8, 9], [5, 6]]), j],
                       [located, dict(j, point=21)], [dict(located, call="J"), j],
                       [dict(located, point=11), j], [located]):
            with self.subTest(events=events), self.assertRaises(ValueError):
                flow._validate("C", old, dict(old, events=events), {})
        for partial in (dict(edge(), native=[1, 2]), dict(edge(), ranges=[[7, 9]])):
            prior = dict(old, events=[partial, j])
            flow._validate("C", prior, deepcopy(prior), {})
            with self.subTest(partial=partial), self.assertRaises(ValueError):
                flow._validate("C", prior, dict(prior, events=[located, j]), {})


class Pipeline(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.base = self.root / "base.gz"
        self.prof = self.root / "prof.tsv"
        self.qc = self.root / "qc.tsv"
        self.out = self.root / "new"
        self.ids = list("abcd")
        self.rows = [dict(id=i, state="D", strand="+", events=[edge()]) for i in self.ids]
        with gzip.open(self.base, "wt", encoding="utf-8") as stream:
            stream.writelines(json.dumps(row) + "\n" for row in self.rows)
        self.prof.write_text("read\tstatus\tstrand\tchimeric\tgeneA\tgeneB\n" +
                             "".join(f"{i}\tother\t+\t0\tx\ty\n" for i in self.ids), encoding="utf-8")
        self.qc.write_text("id\troute\tstrand\tlo\thi\tread_length\tallow_location\n"
                           "a\tstandard\t+\t1\t3\t4\tTrue\n"
                           "b\texcluded\t+\t0\t4\t4\t1\n"
                           "c\tstandard\t+\t.\t.\t4\t1\n"
                           "d\tstandard\t+\t0\t4\t4\tFalse\n", encoding="utf-8")
        self.reads = [SimpleNamespace(read_id=i.encode() if i == "a" else i,
                                      sequence=b"ACGT", quality=b"IIII") for i in self.ids]
        engines = [Mock() for _ in range(3)]
        self.a, self.b, self.c = engines
        self.a.rescue.side_effect = lambda row, read, p, q: row
        self.b.expand.side_effect = lambda row, read: row
        self.c.localize.side_effect = lambda row, read: dict(row, events=[edge(point=2)])
        for target in (patch("recomb_eval.reference.load_design_manifest", return_value=SimpleNamespace(constructs=[])),
                       patch("recomb_eval.io_preprocess.iter_fastq", return_value=self.reads),
                       patch.object(flow, "_engines", engines, create=True),
                       patch.object(flow, "_init")):
            target.start()
            self.addCleanup(target.stop)

    def run_cli(self):
        flow.main(["--manifest", "panel.tsv", "--fastq", "reads.fastq", "--base", str(self.base),
                   "--professor", str(self.prof), "--qc", str(self.qc), "--out", str(self.out)])

    def test_order_gating_and_exclusive_output(self):
        self.run_cli()
        for stage in "ABC":
            with gzip.open(self.out / f"{stage}.jsonl.gz", "rt", encoding="utf-8") as stream:
                rows = [json.loads(line) for line in stream]
            self.assertEqual(rows[1:], self.rows[1:])
            self.assertEqual(rows[0], dict(self.rows[0], events=[edge(point=2)]) if stage == "C" else self.rows[0])
        self.assertEqual(self.a.rescue.call_count, 2)
        self.assertEqual(self.b.expand.call_count, 2)
        self.assertEqual(self.c.localize.call_args.args[1].sequence, b"ACGT")
        summary = json.loads((self.out / "summary.json").read_text())
        self.assertEqual([summary[k] for k in ("rows", "excluded", "invalid_window", "location_disabled", "localized_events")],
                         [4, 1, 1, 1, 1])
        with self.assertRaises(FileExistsError):
            self.run_cli()

    def test_damaged_inputs_remove_partial_outputs(self):
        original = self.qc.read_text()
        for text in (original.replace("read_length", "size"), original.replace("allow_location", "flag"),
                     original.replace("d\tstandard", "z\tstandard"),
                     original.replace("4\tFalse", "5\tFalse"),
                     original[:original.index("d\tstandard")],
                     original + "e\tstandard\t+\t0\t4\t4\t1\n"):
            self.qc.write_text(text)
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.run_cli()
            self.assertFalse(self.out.exists())

    def test_duplicate_ids(self):
        read = SimpleNamespace(read_id=b"a", sequence=b"A", quality=b"I")
        prof = {"read": "a"}
        qc = dict(id="a", lo="0", hi="1", read_length="1", allow_location="1")
        rows = flow._records(['{"id":"a"}'] * 2, [read] * 2, [prof] * 2, [qc.copy(), qc.copy()])
        next(rows)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            next(rows)

    def one(self, state="U", **fields):
        row = dict(id="a", state=state, strand="+", events=[])
        read = SimpleNamespace(read_id=b"a", sequence=b"A" * 12, quality=b"I" * 12)
        p = dict(read="a", status="gapped_chimera", strand="+", chimeric="1")
        q = dict(id="a", read_length="12", route="rescue", reason="uncertain_panel_end",
                 lo="", hi="4", allow_location="false", strand="+")
        q.update(fields)
        return flow._work(next(flow._records([json.dumps(row)], [read], [p], [q])))

    def test_single_end_runs_only_validated_rescue(self):
        self.a.rescue.side_effect = lambda row, read, p, q: dict(row, state="D", events=[edge()])
        for lo, hi in (("", "4"), ("", "12"), ("0", ""), ("8", "")):
            with self.subTest(lo=lo, hi=hi):
                rows, counts = self.one(lo=lo, hi=hi)
                self.assertEqual([r["state"] for r in rows], ["D"] * 3)
                self.assertEqual(rows, (rows[0],) * 3)
                self.assertEqual(counts["rescued"], 1)
                qc = self.a.rescue.call_args.args[3]
                self.assertEqual((qc["lo"], qc["hi"]), (int(lo) if lo else None, int(hi) if hi else None))
        self.assertEqual(self.a.rescue.call_count, 4)
        self.a.rescue.side_effect = lambda row, read, p, q: dict(row, state="D")
        with self.assertRaisesRegex(ValueError, "stage A"):
            self.one()
        self.b.expand.assert_not_called()
        self.c.localize.assert_not_called()

    def test_unusable_routes_and_windows(self):
        for fields in (dict(lo="bad"), dict(hi="bad"), dict(lo=" ", hi="4"), dict(lo="1", hi="?"),
                       dict(hi=""), dict(hi="3"), dict(hi="13"), dict(lo="9", hi=""),
                       dict(lo="-1", hi=""), dict(state="D"), dict(route="standard"),
                       dict(route="loss"), dict(reason="other"), dict(allow_location="1")):
            with self.subTest(fields=fields):
                rows, counts = self.one(**fields)
                self.assertIn("invalid_window", counts)
                self.assertEqual(rows, (rows[0],) * 3)
        for route, counter in (("exclude", "excluded"), ("typo", "unknown_route")):
            _, counts = self.one(route=route, lo="0", hi="12")
            self.assertIn(counter, counts)
        self.a.rescue.assert_not_called()
        self.b.expand.assert_not_called()
        self.c.localize.assert_not_called()

    def test_invalid_sequence_skips_inference(self):
        self.reads[0].sequence = b"ACGR"
        self.reads[3].sequence = b"ACGN"
        self.run_cli()
        summary = json.loads((self.out / "summary.json").read_text())
        self.assertEqual(summary["invalid_sequence"], 1)
        for stage in "ABC":
            with gzip.open(self.out / f"{stage}.jsonl.gz", "rt") as stream:
                self.assertEqual([json.loads(line) for line in stream], self.rows)
        self.assertEqual(self.a.rescue.call_count, 1)
        self.assertEqual(self.a.rescue.call_args.args[1].read_id, "d")
        self.assertEqual(self.b.expand.call_count, 1)
        self.c.localize.assert_not_called()

    def test_fastq_corruption(self):
        read = self.reads[0]
        for rid, quality in ((b"other", b"IIII"), (b"", b"IIII"), (b"a", b"III"),
                             (b"a", b"III\x20"), (b"a", b"III\x7f")):
            read.read_id, read.quality = rid, quality
            with self.subTest(rid=rid, quality=quality), self.assertRaises(ValueError):
                self.run_cli()
            self.assertFalse(self.out.exists())
        self.a.rescue.assert_not_called()

    def test_in_place_corruption_and_foreign_file(self):
        def corrupt(row, read):
            row["events"][0]["point"] = 2
            (self.out / "foreign").write_text("keep")
            return row
        self.b.expand.side_effect = corrupt
        with self.assertRaisesRegex(ValueError, "stage B"):
            self.run_cli()
        self.assertEqual(list(self.out.iterdir()), [self.out / "foreign"])


if __name__ == "__main__":
    unittest.main()
