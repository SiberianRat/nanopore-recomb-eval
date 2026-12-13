import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from recomb_eval import bp_calibrate as bp


def call(left, right, point):
    return {
        "left": left, "right": right, "point": point, "ranges": [] if point is None else [[point, point]],
        "event_score": 0.8, "visible_score": 0.6,
        "local_score": 0.4, "junction_score": 0.5,
    }


def row(identifier, events, strand="+"):
    return {"id": identifier, "state": "D" if events else "U", "strand": strand,
            "events": events, "read_score": 0.5, "deletions": []}


def label(left, right, cut, hidden=False):
    return {"left": left, "right": right, "cut": cut,
            "hidden": hidden, "generating_type": "J"}


def truth(identifier, events, kind="switch"):
    return {"id": identifier, "strand": "+", "kind": kind, "events": events}


class CalibrationTests(unittest.TestCase):
    def test_ordered_match_ignores_cut_distance(self):
        pred = row("x", [call("A", "B", 9), call("B", "C", 35)])
        t = truth("x", [label("B", "C", 35), label("A", "B", 30)])
        self.assertEqual(bp.match(pred, t), {0: 1})
        t["events"] = [label("A", "B", 40), label("A", "B", 9)]
        self.assertEqual(bp.match(pred, t), {0: 0})
        t["strand"] = "-"
        self.assertEqual(bp.match(pred, t), {})

    def test_denominators_and_abstention(self):
        abstain = call("A", "B", None)
        abstain["local_score"] = None
        rows = [row("1", [abstain]), row("2", [call("A", "B", 0)]),
                row("3", [call("B", "A", 10)]), row("4", [call("A", "B", 10)])]
        labels = [truth("1", [label("A", "B", 4)]), truth("2", [label("A", "B", 0, True)]),
                  truth("3", [], "deletion"), truth("4", [label("A", "B", 15)])]
        model = bp._fit(rows, labels, dict.fromkeys(("1", "2", "3", "4"), 60), 1)
        self.assertEqual(model["sample_counts"], {
            "p_read": 4, "p_event": 4, "p_visible_given_event": 3,
            "p_within5": 1, "p_joint5": 3, "p_junction": 2})
        self.assertEqual(model["interval_count"], 1)
        result = next(bp._apply([row("5", [abstain])], model, {"5": 60}))["events"][0]
        for key in ("point", "p_joint5", "p_within5"):
            self.assertIsNone(result[key])
        self.assertEqual(result["raw_cut_sets_95"], [])
        joint_bin, = model["curves"]["p_joint5"]
        self.assertAlmostEqual(joint_bin["p"], 2 / 5)

    def test_margins_and_reverse_disjoint_sets(self):
        self.assertEqual(bp._margin(list(range(1, 20)), 90), 18)
        self.assertEqual(bp._margin(list(range(1, 20)), 95), 19)
        self.assertEqual(bp._margin([0] * 18, 95), "full")
        e = call("A", "B", 10)
        e["ranges"] = [[8, 10], [19, 21]]
        ids = [str(i) for i in range(19)]
        model = bp._fit([row(i, [e]) for i in ids],
                        [truth(i, [label("A", "B", 13 if i == "18" else 11)]) for i in ids],
                        dict.fromkeys(ids, 35), 20)
        got = next(bp._apply([row("new", [e], "-")], model, {"new": 35}))["events"][0]
        self.assertEqual(got["cut_sets_90"], [[7, 11], [18, 22]])
        self.assertEqual(got["cut_sets_95"], [[5, 13], [16, 24]])
        self.assertEqual(got["raw_cut_sets_95"], [[11, 19], [22, 30]])
        self.assertEqual(got["ranges"], [[8, 10], [19, 21]])
        self.assertIsNone(got["p_event"])
        self.assertEqual(bp._expand([[0, 1], [4, 5]], 2, 5), [[0, 5]])

    def test_ties_and_pooling(self):
        samples = [(0.1, 1)] * 3 + [(0.6, 0)] * 3 + [(1, 1)] * 3
        curve = bp._curve(samples, 2)
        self.assertEqual([b["n"] for b in curve], [6, 3])
        self.assertEqual([b["p"] for b in curve], [0.5, 0.8])

    def test_cli_ids_and_exclusive_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fastq, pred, labels, model, out = (root / x for x in ("reads.fastq", "p", "t", "m", "o"))
            fastq.write_text("@r1\nACGT\n+\nIIII\n@r2\nACGT\n+\nIIII\n", encoding="ascii")
            def put(path, rows):
                path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

            put(pred, [row("r1", [])])
            put(labels, [truth("r1", [], "multi_deletion")])
            fit = ["fit", "--fastq", fastq, "--pred", pred, "--truth", labels, "--out", model]
            apply = ["apply", "--fastq", fastq, "--pred", pred, "--model", model, "--out", out]
            def run(args):
                bp.main(list(map(str, args)))

            run(fit)
            with self.assertRaises(SystemExit):
                run(apply)
            self.assertFalse(out.exists())
            put(pred, [row("r2", [])])
            run(apply)
            saved = out.read_bytes()
            with self.assertRaises(SystemExit):
                run(apply)
            self.assertEqual(out.read_bytes(), saved)
            model.unlink()
            with self.assertRaises(SystemExit):
                run(fit)
            self.assertFalse(model.exists())
            put(pred, [row("r1", [])] * 2)
            with self.assertRaises(SystemExit):
                run(fit)
            self.assertFalse(model.exists())

    def test_quality_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fq, pred, labels, model, out = (root / x for x in ("reads.fastq", "p", "t", "m", "o"))

            def fastq(records):
                fq.write_text("".join(f"@{i}\nACGT\n+\n{q}\n" for i, q in records), encoding="ascii")

            def write(path, rows):
                path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

            def run(*args):
                bp.main([str(x) for x in (*args, "--fastq", fq, "--pred", pred)])

            fit_rows, targets, qualities = [], [], []
            e = call("A", "B", 0)
            for n in range(19):
                for prefix, quality, cut in (("l", "2222", 0), ("h", "!E!E", 3)):
                    i = f"{prefix}{n}"
                    fit_rows.append(row(i, [e]))
                    targets.append(truth(i, [label("A", "B", cut)]))
                    qualities.append((i, quality))
                i = f"d{n}"
                fit_rows.append(row(i, []))
                targets.append(truth(i, [], "deletion"))
                qualities.append((i, "!E!E"))
            fit_rows.append(dict(row("na", []), read_score=None))
            targets.append(truth("na", [], "deletion"))
            qualities.append(("na", "2222"))
            write(pred, fit_rows)
            write(labels, reversed(targets))
            fastq(qualities)
            run("fit", "--truth", labels, "--out", model, "--by-quality", "--min-bin", 2)
            labels.unlink()
            apply = ("apply", "--model", model, "--out", out)
            fastq([("low", "2222"), ("high", "!E!E"), ("unscored", "2222")])
            write(pred, [row("high", [e]), dict(row("unscored", []), read_score=None), row("low", [e])])
            run(*apply)
            result = [json.loads(s) for s in out.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([r["id"] for r in result], ["high", "unscored", "low"])
            self.assertEqual([r["p_read"] for r in result], [0.5, None, 20 / 21])
            self.assertEqual(result[0]["events"][0]["cut_sets_95"], [[0, 3]])
            self.assertEqual(result[2]["events"][0]["cut_sets_95"], [[0, 0]])
            out.unlink()
            fastq([("l0", "!E!E")])
            write(pred, [row("l0", [e])])
            with self.assertRaises(SystemExit):
                run(*apply)
            self.assertFalse(out.exists())
            write(pred, [row("missing", [e])])
            with self.assertRaises(SystemExit):
                run(*apply)
            write(pred, [row("one", [e])])
            write(labels, [truth("one", [label("A", "B", 0)])])
            fastq([("one", "2222")])
            sparse = root / "sparse"
            run("fit", "--truth", labels, "--out", sparse, "--by-quality")
            fastq([("another", "!E!E")])
            write(pred, [row("another", [e])])
            with self.assertRaises(SystemExit):
                run("apply", "--model", sparse, "--out", out)
            self.assertFalse(out.exists())

    def test_invalid_quality(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        for q in (b"", b"\x20", b"\xff", b"II"):
            with self.subTest(q=q):
                read = SimpleNamespace(read_id="x", sequence=b"A", quality=q)
                with patch.object(bp, "iter_fastq", return_value=[read]):
                    with self.assertRaisesRegex(ValueError, "quality|Phred"):
                        bp._read_info("reads.fastq", True)
