import gzip
import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from recomb_eval import bp_evidence_cli as cli


class EvidenceDefaultsTest(unittest.TestCase):
    def test_review_modes(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as mocks:
            root = Path(tmp)
            args = ["--manifest", "design.tsv", "--fastq", "reads.fastq", "--oriented-core"]
            job = ({"id": "r", "scope_flags": []}, b"AC", b"II", {"hint": 1})
            raw = {"id": "r", "scope_flags": [], "ranges": []}
            refs = {"p": (b"AC",)}
            design = SimpleNamespace(constructs=[
                SimpleNamespace(construct_id="p", fragments=refs["p"])
            ])
            def mock(name, **kwargs):
                return mocks.enter_context(patch(name, **kwargs))

            prefix = cli.__name__ + "."
            mock(prefix + "_fragment_count", return_value=1)
            mock(prefix + "load_design_manifest", return_value=design)
            mock(prefix + "iter_fastq", return_value=())
            mock(prefix + "_jobs", side_effect=lambda *_: iter([job]))
            profile = object()
            make_profile = mock(prefix + "default_phred_profile_v3", return_value=profile)
            predict = mock(prefix + "_predict", return_value=raw)
            base = {"source": "base", "call": "D"}
            final = {"source": "offset", "call": "D", "offset_status": "located"}
            mock(prefix + "review", return_value=base)
            resolve = mock("recomb_eval.bp_offset_review.resolve", return_value=final)
            sensitivity = mock("recomb_eval.bp_evidence_checks.sensitivity",
                               return_value={"strict_call": "U"})
            rerank = mock("recomb_eval.bp_evidence_checks.rerank", return_value=[])
            snv = mock(prefix + "snv_evidence", side_effect=lambda *_: dict(
                eligible=True, priority=False, sites=[], observations=[], reference="p"))

            def run(name, *extra):
                dest = root / name
                cli.main([*args, "--out-dir", str(dest), *extra])
                with gzip.open(dest / "reports.jsonl.gz", "rt", encoding="utf-8") as stream:
                    row, = map(json.loads, stream)
                return row, json.loads((dest / "summary.json").read_text(encoding="utf-8"))

            direct, summary = run("direct")
            self.assertIs(predict.call_args.args[0], job)
            predict.assert_called_once_with(job, refs, profile)
            self.assertEqual(direct["final"], final)
            self.assertEqual(direct["decision"], dict(source="offset", call="U",
                                                      molecular_origin="unresolved"))
            self.assertTrue(direct["snv"]["exploratory"])
            self.assertTrue(summary["offset_enabled"])
            self.assertTrue(summary["snv_exploratory"])
            self.assertEqual(summary["prediction_mode"], "direct")
            self.assertEqual(summary["reads"], 1)
            self.assertEqual(summary["decision_source"], {"offset": 1})
            self.assertEqual(summary["decision_call"], {"U": 1})
            self.assertEqual(summary["offset_status"], {"located": 1})
            self.assertFalse((root / "direct" / "groups.jsonl").exists())

            cache = root / "predictions.jsonl"
            cache.write_text(json.dumps({"id": "r", "stages": {"full": raw}}) + "\n",
                             encoding="utf-8")
            cached, totals = run("cached", "--predictions", str(cache))
            self.assertEqual(cached, direct)
            self.assertEqual(totals, dict(summary, prediction_mode="cached"))
            structural, totals = run("structure", "--predictions", str(cache), "--structure-only")
            self.assertEqual(structural["decision"], direct["decision"])
            self.assertIsNone(structural["snv"])
            self.assertEqual(structural["reranked"], [])
            self.assertEqual(totals["eligible"], 0)
            self.assertEqual(snv.call_count, 2)
            self.assertEqual(rerank.call_count, 2)

            legacy, totals = run("legacy", "--no-offset", "--predictions", str(cache))
            self.assertFalse(totals["offset_enabled"])
            self.assertEqual(legacy["decision"]["call"], base["call"])
            self.assertEqual(legacy["decision"]["source"], base["source"])
            self.assertEqual(resolve.call_count, 3)
            self.assertEqual(sensitivity.call_count, 3)
            make_profile.assert_called_once_with()
            predict.assert_called_once()

    def test_groups_rejected_for_structure_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "review"
            with self.assertRaises(SystemExit) as error:
                cli.main(["--manifest", "m", "--fastq", "f", "--oriented-core",
                          "--groups", "g", "--structure-only", "--out-dir", str(dest)])
            self.assertEqual(error.exception.code, 2)
            self.assertFalse(dest.exists())
