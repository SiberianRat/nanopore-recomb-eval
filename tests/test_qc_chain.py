import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from recomb_eval import qc_engine as qe
from recomb_eval.mosaic import _result


class ChainTests(unittest.TestCase):
    def setUp(self):
        self.read = NS(read_id="r", sequence=b"AACG" * 8, quality=b"I" * 32)
        self.t = NS(status="full_length", strand="+", chimeric=True,
                    geneA="A", geneB="B", best_gene="A")
        self.s = NS(strand="+", label="", reason="")
        self.qc = dict(route="standard", reason="", strand="+", lo=0, hi=32,
                       quality_alert=False, allow_location=True)
        self.raw = dict(_result("no_feasible_switch_witness"), strand="+", oriented_core=[2, 30])
        self.e = dict(state="switch", reason="slots", parents=["A", "B"], votes=[])

    def decide(self):
        return qe._chain_decide(self.raw, self.qc, self.t, self.s, self.e, 0.25)[0]

    def test_two_routes_to_switch(self):
        self.assertEqual(self.decide(), "detected")
        self.t.geneB = "C"
        self.assertEqual(self.decide(), qe.UNKNOWN)
        self.t.chimeric = False
        self.e["votes"] = [dict(slot=i + 1, parent=p, lo=2 + 4 * i, hi=6 + 4 * i, d=0, second=2)
                           for i, p in enumerate(("A", "A", "B", "B"))]
        self.assertEqual(self.decide(), "detected")
        self.e["votes"][-1]["slot"] = 3
        self.assertEqual(self.decide(), qe.UNKNOWN)
        self.e["votes"][-1].update(slot=4, lo=12)
        self.assertEqual(self.decide(), qe.UNKNOWN)

    def test_equivalence_and_global_quality(self):
        for basis in ("single_parent_subsequence", "indistinguishable_parents"):
            self.raw["switch_basis"] = basis
            self.assertEqual(self.decide(), qe.UNKNOWN)
        self.raw.update(switch_basis="incomplete_switch_search",
                        search={"unobservable_exact_one_switch_histories": 1})
        self.assertEqual(self.decide(), qe.UNKNOWN)
        self.raw["search"] = {}
        self.raw["switch_basis"] = "score_indifference_band"
        self.assertEqual(self.decide(), "detected")
        self.qc["global_poor"] = True
        self.assertEqual(self.decide(), qe.UNKNOWN)
        self.raw.update(switch_detection="detected", event_count_min=1, event_count_max=1)
        self.assertEqual(self.decide(), "detected")
        self.e["parents"] = ["A", "B", "A"]
        self.assertEqual(self.decide(), qe.UNKNOWN)

    def test_teacher_window_and_guards(self):
        teacher = Mock(anchor_ed=2)
        caller = NS(heads=set(), tails=set(), anchor=4)

        def window():
            return qe._chain_window(self.read, self.raw, self.qc, self.t, self.s, teacher, caller)

        self.assertEqual(window()["lo"], 2)
        teacher._orient.assert_not_called()
        self.raw.update(strand="", oriented_core=None)
        self.assertIsNone(window())
        self.raw["switch_basis"] = "unsupported_or_ambiguous_ends"
        self.qc["strand"] = self.t.strand = self.s.strand = "-"
        teacher._orient.return_value = "-", qe.revcomp(self.read.sequence).decode("ascii")
        teacher._anchor.return_value = (3, 33, 1, 2)
        used = window()
        self.assertEqual((used["strand"], used["lo"], used["hi"]), ("-", 3, 32))
        teacher._anchor.assert_called_with(teacher._orient.return_value[1])
        teacher._anchor.return_value = (3, 33, 1, 3)
        self.assertIsNone(window())
        self.raw.update(strand="-", oriented_core=[2, 30])
        for reason in ("repeated_end", "panel_sequence_in_overhang"):
            self.s.reason = reason
            self.assertIsNone(window())
        self.s.reason = ""
        self.qc["strand"] = "+"
        self.assertIsNone(window())

    def test_analysis_counts_and_diagnostics(self):
        a = qe.Analysis.__new__(qe.Analysis)
        a.only, a.stage, a.profile = False, "chain", None
        a.qc, a.teacher, a.structure, a.mosaic, a.chain = (Mock() for _ in range(5))
        a.parents, a.footprints, a.words, a.local = {}, {}, None, None
        a.qc.inspect.return_value = self.qc
        a.teacher.classify.return_value = self.t
        a.structure.classify.return_value = self.s
        a.mosaic.infer_qc.return_value = self.raw
        a.mosaic.cfg = {"tolerance": 0.25}
        a.chain.assess.side_effect = lambda *args: dict(self.e)

        def records(read, raw, legacy, local):
            row = {k: raw[k] for k in ("event_count_min", "event_count_max")}
            return row, list(raw["events"]), '{"diagnostics":{}}'

        with patch.object(qe.bm, "integrate", return_value=({}, [])), \
                patch.object(qe.mo, "_records", side_effect=records), \
                patch("recomb_eval.chain_intervals.candidates", return_value=[{"lo": 8}]) as interval:
            row, events, encoded, _ = a.analyze(self.read)
            d = json.loads(encoded)["diagnostics"]
            interval.assert_called_once_with(self.read, "+", 2, 30, a.parents, [])
            self.assertEqual(d["evidence"]["candidate_intervals"], [{"lo": 8}])
            self.assertEqual(d["raw_call"]["switch_detection"], qe.UNKNOWN)
            self.assertEqual((row["switch_detection"], row["event_count_min"], row["event_count_max"],
                              events), ("detected", None, None, []))
            self.e.update(state="single", parents=["A"])
            self.t.chimeric = False
            for status, basis in (("full_length", "exact_single_parent"),
                                  ("internal_deletion", "score_indifference_band")):
                self.t.status, self.raw["switch_basis"] = status, basis
                row, events, _, _ = a.analyze(self.read)
                self.assertEqual((row["switch_detection"], row["event_count_min"],
                                  row["event_count_max"], events), ("not_detected", 0, 0, []))
            prior = {"switch_detection": "detected"}
            with patch.object(qe.bm, "integrate", return_value=(prior, [])):
                row, events, _, qc = a.analyze(self.read)
            self.assertEqual((row["switch_detection"], row["event_count_min"], row["event_count_max"],
                              events), (qe.UNKNOWN, None, None, []))
            self.assertEqual((row["teacher_eligible"], qc["route"]), (1, "standard"))
            self.t.best_gene = "C"
            self.assertEqual(a.analyze(self.read)[0]["switch_detection"], qe.UNKNOWN)
            self.raw.update(switch_detection="detected", event_count_min=1, event_count_max=2,
                            events=[{"candidate_read_cut_ranges": "[]"}])
            row, events, _, _ = a.analyze(self.read)
            self.assertEqual((row["switch_detection"], row["event_count_min"], row["event_count_max"],
                              events), ("detected", 1, 2, self.raw["events"]))
            self.s.reason = "repeated_end"
            a.chain.assess.reset_mock()
            self.assertEqual(a.analyze(self.read)[0]["switch_detection"], qe.UNKNOWN)
            a.chain.assess.assert_not_called()
            interval.assert_called_once()


class ChainOutputTests(unittest.TestCase):
    def run_output(self, root, records=(), *, engine="qc", stage="chain", only=False):
        args = NS(engine=engine, qc_stage=stage, qc_only=only, design=root / "design.tsv",
                  teacher_ref=None, teacher_fragments=None, fastq="reads.fastq", plot=False,
                  out=root / f"{engine}-{stage}-{only}")
        args.design.write_bytes(b"")
        reads = [NS(read_id=row["id"]) for row, _, _, _ in records]
        with patch.object(qe.mo, "_load"), patch.object(qe.mo, "_analysis") as analysis, \
                patch.object(qe.bm, "iter_fastq", return_value=reads):
            analysis.return_value.analyze.side_effect = records
            qe.mo.run(args)
        return args.out

    def test_export_uses_final_detection_and_preserves_counts(self):
        path = ["A", "B", "A"]
        first = dict(index=1, left_parent="A", right_parent="B", reason="markers", gap=2,
                     candidate_read_cut_ranges=[[8, 10]], raw_cut_ranges=[[22, 24]])
        second = dict(index=2, left_parent="B", right_parent="A", reason="markers", gap=2,
                      candidate_read_cut_ranges=[[14, 16]], raw_cut_ranges=[[16, 18]],
                      review_cut_ranges=[[12, 18]], raw_review_cut_ranges=[[14, 20]],
                      review_reason="coarse")

        def record(name, state, raw_state, intervals):
            n = 0 if state == "not_detected" else None
            row = dict(id=name, switch_detection=state, mosaic_detection=raw_state,
                       event_count_min=n, event_count_max=n)
            diagnostics = dict(inference_window={"strand": "-"},
                               evidence=dict(parents=path, candidate_intervals=intervals))
            return row, [], json.dumps({"diagnostics": diagnostics}), dict(id=name, route="standard")

        records = [record("rescued", "detected", qe.UNKNOWN, [first, second]),
                   record("withheld", qe.UNKNOWN, "detected", [first]),
                   record("single", "not_detected", qe.UNKNOWN, [first]),
                   record("empty", "detected", "detected", [])]
        with TemporaryDirectory() as tmp:
            out = self.run_output(Path(tmp), records)

            def table(name):
                with (out / name).open(encoding="utf-8", newline="") as stream:
                    return list(csv.DictReader(stream, delimiter="\t"))

            rows = table("chain_candidates.tsv")
            self.assertEqual([(r["id"], r["index"], r["left_parent"], r["right_parent"]) for r in rows],
                             [("rescued", "1", "A", "B"), ("rescued", "2", "B", "A")])
            for r, item in zip(rows, [first, second]):
                self.assertEqual(json.loads(r["chain_path"]), path)
                self.assertEqual((r["position_strand"], r["reason"], r["gap"]), ("-", "markers", "2"))
                for key in ("candidate_read_cut_ranges", "raw_cut_ranges", "review_cut_ranges",
                            "raw_review_cut_ranges"):
                    self.assertEqual(json.loads(r[key]), item.get(key, []))
                self.assertEqual(r["review_reason"], item.get("review_reason", "unavailable"))
            self.assertEqual(table("events.tsv"), [])
            self.assertEqual([(r["event_count_min"], r["event_count_max"]) for r in table("reads.tsv")],
                             [("", ""), ("", ""), ("0", "0"), ("", "")])
            uncertain = next(r for r in table("summary.tsv") if r["category"] == "event_count_uncertain")
            self.assertEqual((uncertain["count"], uncertain["denominator"]), ("2", "2"))

    def test_candidate_file_scope(self):
        with TemporaryDirectory() as tmp:
            for engine, stage, only, expected in (("qc", "chain", False, True),
                                                  ("qc", "chain", True, False),
                                                  ("qc", "robust", False, False),
                                                  ("mosaic", "chain", False, False)):
                with self.subTest(engine=engine, stage=stage, only=only):
                    out = self.run_output(Path(tmp), engine=engine, stage=stage, only=only)
                    self.assertEqual((out / "chain_candidates.tsv").is_file(), expected)
