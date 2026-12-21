import gzip
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from recomb_eval import bp_compete_cli as cli


class CompetitionReviewTests(unittest.TestCase):
    def setUp(self):
        self.read = SimpleNamespace(read_id="r1", sequence=b"AACTGA", quality=b"ABCDEF")
        self.row = dict(read_id="r1", read_length=6, member_ids=["r1"], cluster_size=1,
                        strand="-", core_span=[1, 4], truncation_5p=0, truncation_3p=0,
                        donors=["a", "b"], events=[{"kind": "ordered"}], fused_state="D")

    def test_pairing_requires_order_count_and_unique_ids(self):
        cases = [
            ([self.read], [dict(self.row, read_id="other")]),
            ([self.read], []),
            ([], [self.row]),
            ([self.read, self.read], [self.row, self.row]),
            ([self.read], [dict(self.row, read_length=5)]),
        ]
        for reads, rows in cases:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                list(cli._jobs(reads, rows))

    def test_rejects_cluster_metadata(self):
        for change in (dict(cluster_size=2), dict(member_ids=["other"]),
                       dict(is_consensus=True)):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "cluster"):
                list(cli._jobs([self.read], [dict(self.row, **change)]))

    def test_reverse_then_slice_in_oriented_coordinates(self):
        result = dict(call="junction", source="cross", possible=["junction"],
                      parents=["a", "b"], reason="supported", left=2, right=1, ranges=[])
        with patch.object(cli, "infer", return_value=result) as infer:
            records = list(cli._predictions(cli._jobs([self.read], [self.row]), {}, None, 1))
        infer.assert_called_once_with(b"CAG", b"EDC", {}, profile=None,
                                      hints=("a", "b"), stage="full")
        self.assertEqual(records[0]["call"], "junction")
        self.assertEqual(records[0]["fused_state"], "D")

    def test_unsupported_rows_stay_in_denominator(self):
        second = SimpleNamespace(**{**vars(self.read), "read_id": "r2"})
        rows = [dict(self.row, events=[{"kind": "skip"}]),
                dict(self.row, read_id="r2", member_ids=["r2"], donors=["a"],
                     truncation_3p=1)]
        with tempfile.TemporaryDirectory() as tmp, patch.object(cli, "infer") as infer:
            directory = Path(tmp)
            jobs = cli._jobs([self.read, second], rows)
            cli._write_results(directory, cli._predictions(jobs, {}, None, 1),
                               "archived_calls", "default")
            summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
            with gzip.open(directory / "predictions.jsonl.gz", "rt", encoding="utf-8") as f:
                records = [json.loads(line) for line in f]
        infer.assert_not_called()
        self.assertEqual([r["id"] for r in records], ["r1", "r2"])
        self.assertEqual([r["reason"] for r in records], ["cross_and_skip", "truncation_3p"])
        self.assertEqual(summary["denominator"], 2)
        self.assertEqual(summary["call_counts"], {"unknown": 2})
        self.assertEqual(summary["source_counts"], {"uncertain": 2})
        self.assertEqual(summary["raw_D_breakdown"],
                         {"same_donor": 1, "different_donors": 1, "missing_donor": 0})


if __name__ == "__main__":
    unittest.main()
