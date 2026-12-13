import copy
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from recomb_eval import bp_window_cli as cli


def example(i=0):
    base = dict(id=f"read{i}", state="D", strand="+", events=[
        dict(left="A", right="B", call="U", native=None, point=None, ranges=[])])
    event = dict(index=0, status="candidate", point=10, ranges=[[9, 10], [13, 13]],
                 raw_ranges=[[9, 10], [13, 13]], native=[20, 25], alias=[19, 21],
                 peak=.35, mass=.9, gain=8, votes=3, gap=9999, q=24)
    return base, dict(id=base["id"], events=[event])


class WindowTests(unittest.TestCase):
    def test_candidate(self):
        base, diag = example()
        qc = dict(allow_location="true", route="standard")
        cli._check(base, diag, 40, qc, {"A": 30, "B": 30})
        for patch in (dict(index=False), dict(point=11), dict(ranges=[[1, 26]]), dict(alias=[21, 22]),
                      dict(gain=float("nan")), dict(q=True), dict(status="skipped"), dict(raw_ranges=[[9, 13]])):
            broken = copy.deepcopy(diag)
            broken["events"][0].update(patch)
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                cli._check(base, broken, 40, qc)
        for key, value in (("allow_location", "0"), ("route", "excluded")):
            with self.assertRaises(ValueError):
                cli._check(base, diag, 40, {**qc, key: value})
        base["strand"] = "-"
        diag["events"][0]["raw_ranges"] = [[27, 27], [30, 31]]
        cli._check(base, diag, 40, qc)
        base["events"].append(dict(point=13))
        diag["events"].append(dict(index=1, status="skipped"))
        with self.assertRaises(ValueError):
            cli._check(base, diag, 40, qc)

    def test_skipped_gap_and_candidate_order(self):
        base, diag = example()
        base["events"] *= 3
        first = diag["events"][0]
        skipped = dict(index=1, status="skipped", gap=7)
        last = dict(first, index=2, point=14, ranges=[[14, 16]], raw_ranges=[[14, 16]])
        diag["events"] = [first, skipped, last]
        cli._check(base, diag, 40)
        last.update(ranges=[[13, 16]], raw_ranges=[[13, 16]])
        with self.assertRaises(ValueError):
            cli._check(base, diag, 40)

    def test_streams(self):
        base, diag = example()
        read = SimpleNamespace(read_id=b"read0", sequence=b"AC", quality=b"II")
        header = "id\troute\tstrand\tlo\thi\tread_length\tallow_location\n"
        line = "read0\tstandard\t+\t0\t2\t2\t1\n"
        def records(count, rows):
            return list(cli._records(io.StringIO((json.dumps(base) + "\n") * count), [read] * count,
                                     io.StringIO(header + rows)))
        self.assertEqual(records(1, line)[0][2]["read_length"], "2")
        for n, rows in ((2, line * 2), (1, ""), (1, line.replace("read0", "other")), (1, line.replace("\t2\t1", "\t3\t1"))):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                records(n, rows)
        with self.assertRaises(ValueError):
            list(cli._pairs([json.dumps(base)], [json.dumps(dict(diag, id="other"))]))

    def test_labels(self):
        base, diag = example()
        truth = dict(strand="+")
        def label(**changes):
            target = dict(left="A", right="B", hidden=False, cut=10)
            row = dict(truth, events=[{**target, **changes}])
            return list(cli._labels(base, diag, row))[0][1:]
        self.assertEqual(label(), (1, 1))
        self.assertEqual(label(cut=13), (0, 1))
        self.assertEqual(label(cut=11), (0, 0))
        self.assertEqual(label(hidden=True, cut=None), (0, 0))
        self.assertEqual(label(left="B", right="A"), (0, 0))
        with self.assertRaises(ValueError):
            label(hidden=0)
        with self.assertRaises(ValueError):
            list(cli._labels(base, diag, dict(truth, events=[
                dict(left="A", right="B", hidden=False)])))
        truth["strand"] = "-"
        self.assertEqual(label(), (0, 0))

    def test_pooling_and_sparse_support(self):
        pairs, truths = [], []
        for i in range(23):
            base, diag = example(i)
            if i >= 21:
                base["rescue"] = {"status": "accepted"}
            template = 19 if i == 20 else i
            cut = 11 if i == 20 else 10
            truths.append(dict(id=base["id"], split="calibration", template_id=f"t{template}",
                               clean_hash=f"h{template}", strand="+",
                               events=[dict(left="A", right="B", hidden=False, cut=cut)]))
            pairs.append((base, diag))
        model = cli._model(cli._fit(pairs, reversed(truths)))
        item = pairs[0][1]["events"][0]
        scores = cli._score(item, model)
        self.assertAlmostEqual(scores["p_exact"], 20 / 21)
        self.assertEqual(scores["exact_support"]["templates"], 20)
        self.assertEqual(scores["domain"], "standard")
        self.assertEqual(scores["exact_support"]["bin"], "p1/multi-low")
        self.assertEqual(cli._score(dict(item, gap=12), model)["exact_support"]["level"], "single")
        low = cli._score(dict(item, peak=.1), model)
        self.assertEqual(low["exact_support"], dict(templates=20, events=21, level="overall", bin="all"))
        self.assertIsNone(low["p_exact"])
        self.assertIsNotNone(low["p_cover"])
        wide = cli._score(dict(item, ranges=[[9, 20]]), model)
        self.assertIsNone(wide["p_cover"])
        self.assertIsNone(wide["p_exact"])
        rescue = cli._score(item, model, rescued=True)
        self.assertEqual(rescue["domain"], "rescue")
        self.assertEqual(rescue["exact_support"], dict(templates=2, events=2, level="overall", bin="all"))
        self.assertIsNone(rescue["p_exact"])
        self.assertIsNone(rescue["p_cover"])
        sparse = cli._model(cli._fit(pairs[:19], truths[:19]))
        self.assertIsNone(cli._score(item, sparse)["p_cover"])
        bad = copy.deepcopy(model)
        bad["cells"]["exact"]["all"]["events"] += 1
        with self.assertRaises(ValueError):
            cli._model(bad)
        with self.assertRaises(ValueError):
            cli._model({k: v for k, v in model.items() if k != "rescue_cells"})
        bad = copy.deepcopy(model)
        bad["rescue_cells"]["exact"]["all"]["templates"] = 0
        with self.assertRaises(ValueError):
            cli._model(bad)

    def test_exclusive_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "diag.gz"
            with self.assertRaises(ValueError):
                with cli._out(path) as write:
                    write({"id": "first"})
                    write({"x": float("inf")})
            self.assertFalse(path.exists())
            path.write_bytes(b"existing")
            with self.assertRaises(FileExistsError):
                with cli._out(path):
                    self.fail("opened existing output")
            self.assertEqual(path.read_bytes(), b"existing")


if __name__ == "__main__":
    unittest.main()
