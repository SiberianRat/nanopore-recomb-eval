import copy
import gzip
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path

from recomb_eval import bp_ranges as bp


def prediction(rid, source="baseline", strand="+"):
    event = {
        "left": "A", "right": "B", "point": 4, "ranges": [[3, 4], [9, 10]],
        "native": 4, "call": "J", "source": source, "reason": "test",
    }
    return dict(id=rid, strand=strand, state="D", events=[event], extra_candidates=[{"score": 1}])


def truth(row, cut):
    return {
        "id": row["id"], "strand": row["strand"], "length": 20,
        "events": [{"left": "A", "right": "B", "cut": cut, "hidden": False,
                    "generating_type": "I" if cut == 6 else "J"}],
    }


def cohort(recovered=1):
    rows = [prediction(str(i), "baseline" if i < 100 else "recovered") for i in range(100 + recovered)]
    labels = [truth(row, 6 if row["events"][0]["source"] == "baseline" else 17) for row in rows]
    lengths = {row["id"]: 20 for row in rows}
    return rows, labels, lengths, dict.fromkeys(lengths, "below_q18")


class RangeTests(unittest.TestCase):
    def test_finite_rank_and_support(self):
        self.assertEqual(bp._quantile({0: 97, 4: 1, 9: 2}, 97), 4)
        for hist, level in (({0: 99}, 97), ({0: 100}, 100)):
            with self.subTest(hist=hist, level=level), self.assertRaises(ValueError):
                bp._quantile(hist, level)

    def test_fit_filters_and_source_margins(self):
        rows, labels, lengths, groups = cohort(100)
        for i, reason in enumerate(("high", "hidden", "orientation", "unissued", "unmatched"), 200):
            row = prediction(str(i))
            label = truth(row, 20)
            if reason == "hidden":
                label["events"][0]["hidden"] = True
            elif reason == "orientation":
                label["strand"] = "-"
            elif reason == "unissued":
                row["events"][0]["point"] = None
            elif reason == "unmatched":
                label["events"][0]["right"] = "C"
            rows.append(row)
            labels.append(label)
            lengths[str(i)] = 20
            groups[str(i)] = "at_least_q18" if reason == "high" else "below_q18"
        model = bp._fit(rows, reversed(labels), lengths, groups)
        self.assertEqual(model["count"], 200)
        self.assertEqual(model["sources"]["baseline"], {"count": 100, "histogram": {"2": 100}, "margin": 2})
        self.assertEqual(model["sources"]["recovered"]["margin"], 7)
        self.assertEqual(len(model["training_id_hashes"]), 205)

    def test_apply_preserves_calls_and_uses_pooled_fallback(self):
        model = bp._fit(*cohort())
        low = prediction("low", "recovered", "-")
        high = prediction("high")
        high["events"][0]["ranges"] = [[1, 2], [3, 4]]
        low["events"].append(dict(low["events"][0], point=None, source="none"))
        original = copy.deepcopy([low, high])
        a, b = bp._apply([low, high], model, {"low": 20, "high": 20},
                         {"low": "below_q18", "high": "at_least_q18"})
        self.assertEqual([low, high], original)
        self.assertEqual(a["events"][0]["margin"], 2)
        self.assertEqual(a["events"][0]["ranges"], [[1, 12]])
        self.assertEqual(a["events"][0]["raw_ranges"], [[8, 19]])
        self.assertEqual(a["events"][1]["raw_ranges"], [[10, 11], [16, 17]])
        for result, before in zip((a, b), original):
            self.assertEqual(dict(result, events=before["events"]), before)
            for out, event in zip(result["events"], before["events"], strict=True):
                self.assertEqual(out["original_ranges"], event["ranges"])
                self.assertEqual({k: out[k] for k in event if k != "ranges"},
                                 {k: v for k, v in event.items() if k != "ranges"})
        for event in (a["events"][1], b["events"][0]):
            self.assertEqual(event["margin"], 0)
            self.assertEqual(event["ranges"], event["original_ranges"])

    def test_invalid_records_even_outside_fit_group(self):
        for key, value in (("source", "other"), ("point", True), ("ranges", [[4, 3]]),
                           ("ranges", [[3, 5], [5, 8]]), ("ranges", [[21, 21]])):
            rows, labels, lengths, groups = cohort()
            rows[0]["events"][0][key] = value
            groups["0"] = "at_least_q18"
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                bp._fit(rows, labels, lengths, groups)
        for key, value in (("hidden", 1), ("cut", 21)):
            rows, labels, lengths, groups = cohort()
            labels[0]["events"][0][key] = value
            with self.assertRaises(ValueError):
                bp._fit(rows, labels, lengths, groups)

    def test_mismatch_leakage_and_invalid_model(self):
        rows, labels, lengths, groups = cohort()
        model = bp._fit(rows, labels, lengths, groups)
        for pred, target in ((rows[:-1], labels), (rows, labels[:-1]), (rows + rows[:1], labels)):
            with self.assertRaises(ValueError):
                bp._fit(pred, target, lengths, groups)
        labels[0]["length"] = 19
        with self.assertRaises(ValueError):
            bp._fit(rows, labels, lengths, groups)
        with self.assertRaisesRegex(ValueError, "reused"):
            list(bp._apply(rows, model, lengths, groups))
        model["margin"] = True
        with self.assertRaises(ValueError):
            list(bp._apply([prediction("x")], model, {"x": 20}, {"x": "below_q18"}))

    def test_cli_quality_boundary_and_partial_output_cleanup(self):
        with tempfile.TemporaryDirectory() as dirname:
            root = Path(dirname)
            fq, pred, frozen, out = (root / p for p in ("reads.fastq.gz", "f.jsonl", "model.json", "r.jsonl"))
            with gzip.open(fq, "wt", encoding="ascii") as stream:
                for rid, q in (("a", "2"), ("b", "3")):
                    stream.write(f"@{rid}\n{'A' * 20}\n+\n{q * 20}\n")
            frozen.write_text(json.dumps(bp._fit(*cohort())), encoding="utf-8")
            argv = ["apply", "--model", str(frozen), "--fastq", str(fq), "--pred", str(pred), "--out", str(out)]
            first = json.dumps(prediction("a")) + "\n"
            pred.write_text(first, encoding="utf-8")
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                bp.main(argv)
            self.assertFalse(out.exists())
            pred.write_text(first + json.dumps(prediction("b")) + "\n", encoding="utf-8")
            bp.main(argv)
            data = out.read_bytes()
            self.assertEqual([json.loads(line)["events"][0]["margin"] for line in data.splitlines()], [2, 0])
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                bp.main(argv)
            self.assertEqual(out.read_bytes(), data)


if __name__ == "__main__":
    unittest.main()
