from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from recomb_eval import qc_engine as qe
from recomb_eval.mosaic import MosaicCaller, _result


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.a = qe.Analysis.__new__(qe.Analysis)
        self.a.only, self.a.stage = False, "robust"
        self.a.profile = None
        self.read = NS(read_id="r", sequence=b"ACGT", quality=b"IIII")
        self.qc = dict(route="standard", reason="", quality_alert=False, allow_location=True,
                       strand="+", lo=0, hi=4)
        self.a.qc = Mock()
        self.a.qc.inspect.return_value = self.qc
        self.a.teacher, self.a.structure, self.a.mosaic, self.a.evidence = (Mock() for _ in range(4))
        self.t = NS(status="full_length", strand="+", chimeric=True, geneA="A", geneB="B", best_gene="A")
        self.a.teacher.classify.return_value = self.t
        self.a.structure.classify.return_value = NS(strand="+", label="unresolved")
        self.a.mosaic.cfg = {"tolerance": 0.25}
        self.raw = dict(_result("weak_witness_markers"), strand="+", oriented_core=[0, 4],
                        best_single_parents=["A"], c0=5)
        self.a.mosaic.infer_qc.return_value = self.raw
        self.a.evidence.assess.return_value = dict(state="switch", parents=["A", "B", "A"], reason="tiles")
        self.a.parents, self.a.footprints, self.a.words, self.a.local = {}, {}, None, None
        legacy = dict(switch_detection=qe.UNKNOWN, switch_basis="legacy", teacher_raw_class="full_length",
                      structure_raw_class="unresolved", **{"class": "unknown", "class_reason": "legacy"})
        integrate = patch.object(qe.bm, "integrate", return_value=(legacy, []))
        self.addCleanup(integrate.stop)
        integrate.start()

    def test_excluded_and_qc_only_skip_models(self):
        self.qc.update(route="excluded", reason="no_panel")
        row, events, history, qc = self.a.analyze(self.read)
        self.assertEqual((qc["id"], row["switch_detection"], row["mosaic_detection"]), ("r", qe.UNKNOWN, ""))
        self.assertIn("no_panel", row["switch_basis"])
        self.assertEqual((events, json.loads(history)["diagnostics"]["evidence"]), ([], {}))
        self.a.only = True
        self.qc.update(route="standard")
        self.assertIsNone(self.a.analyze(self.read)[0])
        self.a.teacher.classify.assert_not_called()
        self.a.structure.classify.assert_not_called()
        self.a.mosaic.infer_qc.assert_not_called()

    def test_provisional_switch_and_equivalence_veto(self):
        self.raw["oriented_core"] = [1, 4]
        row, events, history, qc = self.a.analyze(self.read)
        self.assertEqual((row["switch_detection"], row["event_count_min"], events), ("detected", None, []))
        self.assertEqual((qc["lo"], self.a.evidence.assess.call_args.args[1]["lo"]), (0, 1))
        self.assertEqual(json.loads(history)["diagnostics"]["raw_call"]["switch_detection"], qe.UNKNOWN)
        self.raw["hypotheses"] = [{"single_template_equivalent": True}]
        self.assertEqual(self.a.analyze(self.read)[0]["switch_detection"], qe.UNKNOWN)

    def test_negative_requires_compatible_parent(self):
        self.t.chimeric = False
        self.a.evidence.assess.return_value.update(state="single", parents=["A"])
        row, events, _, _ = self.a.analyze(self.read)
        self.assertEqual((row["switch_detection"], row["event_count_max"], events), ("not_detected", 0, []))
        self.t.best_gene = "B"
        self.assertEqual(self.a.analyze(self.read)[0]["switch_detection"], qe.UNKNOWN)

    def test_location_gate_and_conflict(self):
        event = dict(index=1, left_parent="A", right_parent="B", location_class="junction_only",
                     position_source="exact", candidate_read_cut_ranges=[[2, 2]],
                     candidate_junction_ranges=[[2, 2]], candidate_interior_ranges=[])
        self.raw.update(switch_detection="detected", events=[event], event_count_min=1, event_count_max=1)
        self.qc["allow_location"] = False
        row, events, history, _ = self.a.analyze(self.read)
        self.assertEqual((row["event_count_min"], events[0]["location_class"]), (1, "insufficient_evidence"))
        self.assertEqual(json.loads(history)["diagnostics"]["raw_call"]["events"], [event])
        self.a.evidence.assess.return_value.update(state="single", parents=["A"])
        row, events, _, _ = self.a.analyze(self.read)
        self.assertEqual((row["switch_detection"], row["event_count_max"], events), (qe.UNKNOWN, None, []))
        self.assertEqual((row["screen_positive"], row["mosaic_detection"]), (1, "detected"))

    def test_teacher_window_is_limited_to_one_failure_mode(self):
        caller = qe.EndpointCaller.__new__(qe.EndpointCaller)
        caller.heads, caller.tails, caller.anchor = set(), set(), 27
        caller.context = self.a.teacher, self.t, self.qc
        self.t.chimeric = False
        raw = b"A" * 500
        self.a.teacher._orient.return_value = "+", raw.decode()
        self.a.teacher._anchor.return_value = (0, 500, 1, 1)
        self.a.teacher.anchor_ed = 2
        with patch.object(MosaicCaller, "_window") as window:
            window.return_value = None, "repeated_end"
            self.assertEqual(caller._window(raw), window.return_value)
            window.return_value = None, "unsupported_or_ambiguous_ends"
            self.assertEqual(caller._window(raw)[0], ("+", 0, 500))
            self.qc["strand"] = "-"
            self.assertEqual(caller._window(raw), window.return_value)

    def test_teacher_ineligible_stops_before_structure(self):
        self.t.status = "concatemer"
        row, _, _, _ = self.a.analyze(self.read)
        self.assertEqual((row["teacher_eligible"], row["mosaic_detection"]), (0, ""))
        self.a.structure.classify.assert_not_called()

    def test_alert_allows_only_switch_rescue(self):
        self.qc.update(quality_alert=True, global_poor=False)
        row, events, _, _ = self.a.analyze(self.read)
        self.assertEqual((row["switch_detection"], row["event_count_max"], events), ("detected", None, []))
        self.t.chimeric = False
        self.a.evidence.assess.return_value.update(state="single", parents=["A"])
        self.assertEqual(self.a.analyze(self.read)[0]["switch_detection"], qe.UNKNOWN)

    def test_global_poor_requires_corroborated_raw_positive(self):
        self.qc.update(global_poor=True, quality_alert=True)
        self.assertEqual(self.a.analyze(self.read)[0]["switch_detection"], qe.UNKNOWN)
        self.raw.update(switch_detection="detected", parents=["A", "B", "A"])
        self.assertEqual(self.a.analyze(self.read)[0]["switch_detection"], "detected")
        self.a.evidence.assess.return_value["parents"] = ["A", "B"]
        self.assertEqual(self.a.analyze(self.read)[0]["switch_detection"], qe.UNKNOWN)
        self.a.evidence.assess.return_value["parents"] = ["A", "B", "A"]
        self.t.chimeric = False
        self.assertEqual(self.a.analyze(self.read)[0]["switch_detection"], qe.UNKNOWN)

    def test_ablation_stages_preserve_raw_decisions(self):
        self.qc.update(global_poor=True, strand="-")
        self.raw.update(switch_detection="not_detected", event_count_min=0, event_count_max=0)
        self.a.mosaic.infer.return_value = self.raw
        for stage in ("audit", "endpoint", "weighted"):
            with self.subTest(stage=stage):
                self.a.stage = stage
                row, _, _, _ = self.a.analyze(self.read)
                self.assertEqual((row["switch_detection"], row["switch_basis"]),
                                 ("not_detected", self.raw["switch_basis"]))
        self.a.evidence.assess.assert_not_called()
        self.raw["event_count_max"] = 1
        with self.assertRaisesRegex(ValueError, "count bounds"):
            self.a.analyze(self.read)

    def test_local_gate_uses_oriented_components_and_clipped_width(self):
        # The gap between the first event's candidates spans the damaged tract.
        self.read.sequence = b"A" * 200
        oriented_q = b"I" * 75 + b"!" * 50 + b"I" * 72 + b"!" * 3
        self.read.quality = oriented_q[::-1]
        qc = dict(self.qc, strand="-", lo=0, hi=200, quality_alert=True, route="loss")
        events = [dict(position_strand="-", location_class="junction_only", position_source="exact",
                       candidate_read_cut_ranges=json.dumps(ranges),
                       candidate_junction_ranges=json.dumps(ranges), candidate_interior_ranges="[]")
                  for ranges in ([[30, 30], [155, 155]], [[90, 110]], [[200, 200]])]
        original = events[0].copy()
        qe._gate_locations(events, self.read, qc, qc, None)
        self.assertEqual(events[0], original)
        for event in events[1:]:
            self.assertEqual(event["position_source"], "qc_local_error_budget")
            self.assertTrue(all(event[k] == "[]" for k in qe.mo.RANGES))

    def test_qc_only_provenance_and_profile_identity(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            design = root / "design.tsv"
            design.write_bytes(b"panel\n")
            digest = sha256(design.read_bytes()).hexdigest()
            args = NS(engine="qc", qc_stage="weighted", qc_only=True, design=design,
                      out=root / "result", fastq=root / "sample.fastq", qc_profile=root / "control.json",
                      teacher_ref="cores", teacher_fragments="tiles", sample_metadata=["sample=rep1"])
            with patch("recomb_eval.qc_profile.load_profile") as load:
                for bad in ({}, {"design_sha256": "0" * 64}, None):
                    load.return_value = bad
                    with self.assertRaisesRegex(ValueError, "design_sha256"):
                        qe.options(args)
                load.return_value = {"design_sha256": digest}
                with patch.object(qe.mo, "_load"), patch.object(qe.mo, "_analysis"), \
                        patch.object(qe.bm, "iter_fastq", return_value=()):
                    qe.mo.run(args)
                self.assertEqual({p.name for p in args.out.iterdir()},
                                 {"qc.tsv", "qc_summary.tsv", "provenance.json"})
                data = json.loads((args.out / "provenance.json").read_text(encoding="utf-8"))
                self.assertEqual(data["sample_metadata"], {"sample": "rep1"})
                self.assertEqual((data["input_basename"], data["design_sha256"], data["stage"]),
                                 ("sample.fastq", digest, "weighted"))
                self.assertEqual(data["calibration_source"], "control.json")
                self.assertNotIn(str(root), json.dumps(data, ensure_ascii=False))
                args.sample_metadata = []
                self.assertNotIn("sample_metadata", qe.options(args)["provenance"])
                args.sample_metadata = ["sample=/private/path"]
                with self.assertRaisesRegex(ValueError, "KEY=LABEL"):
                    qe.options(args)
