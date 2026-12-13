import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from xml.etree import ElementTree as ET

import numpy as np

from recomb_eval import breakmap as bm, mosaic_output as mo


def result():
    event = dict(index=1, left_parent="A", right_parent="B", location_class="junction_or_interior",
                 candidate_read_cut_ranges=[[1, 1], [3, 3]], candidate_junction_ranges=[[1, 1]],
                 candidate_interior_ranges=[[3, 3]], position_source="joint_alignment")
    return dict(switch_detection="detected", switch_basis="joint_fit", strand="-", parents=["A", "B"],
                event_count_min=1, event_count_max=1, c0=7.0, c1=2.0, delta=5.0,
                loss_status="none", search_status="complete", events=[event],
                hypotheses=[dict(parents=["A", "B"], cuts=[q], native=[[q, q]], losses=[], cost=2.0)
                            for q in (1, 3)])


def table(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def spawn_fixture(paths, config):
    class Analyzer:
        def analyze(self, read):
            return read.read_id
    mo._worker = Analyzer()


class OutputTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.fastq = root / "input.fastq"
        self.out = root / "result"
        self.args = ["--engine", "mosaic", "--fastq", str(self.fastq), "--design", "design.tsv",
                     "--teacher-ref", "cores.fa", "--teacher-fragments", "tiles.tsv",
                     "--out", str(self.out), "--plot"]

        def mock(target, name, **kwargs):
            ctx = patch.object(target, name, **kwargs)
            self.addCleanup(ctx.stop)
            return ctx.start()

        self.teacher, self.structure, self.mosaic = Mock(), Mock(), Mock()
        refs = SimpleNamespace(constructs=[SimpleNamespace(construct_id=g, fragments=[b"AA", b"CC"])
                                           for g in ("A", "B")])
        mock(bm, "load_panel", return_value=(self.teacher, refs, {}))
        mock(bm, "StructureCaller", return_value=self.structure)
        mock(bm, "_PanelWords")
        mock(bm, "integrate", return_value=(dict(switch_detection="not_detected", switch_basis="old",
             teacher_raw_class="full_length", structure_raw_class="intact", **{"class": "intact"},
             class_reason="single_parent"), []))
        mock(mo, "_caller", return_value=self.mosaic)

    def write_reads(self, ids):
        self.fastq.write_text("".join(f"@{i}\nANCT\n+\nI!II\n" for i in ids), encoding="ascii")

    def test_cli(self):
        self.write_reads(["r&1", "r2", "r3"])
        definite = result()
        unknown = dict(definite, event_count_max=2, events=[], hypotheses=[])
        abstain = dict(unknown, switch_detection="insufficient_evidence", event_count_min=None,
                       event_count_max=None, search_status="limited", strand="", parents=[])
        self.mosaic.infer.side_effect = [definite, unknown, abstain]
        bm.main(self.args)
        first, second, third = table(self.out / "reads.tsv")
        self.assertEqual([first["class"], first["legacy_switch_detection"], first["switch_detection"]],
                         ["intact", "not_detected", "detected"])
        self.assertEqual(json.loads(first["mosaic_parents"]), ["A", "B"])
        self.assertEqual((second["event_count_max"], third["search_status"]), ("2", "limited"))
        event, = table(self.out / "events.tsv")
        self.assertEqual((event["id"], event["position_strand"], event["counted"]), ("r&1", "-", "1"))
        self.assertEqual(json.loads(event["candidate_read_cut_ranges"]), [[1, 1], [3, 3]])
        histories = (self.out / "hypotheses.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual([json.loads(h)["id"] for h in histories], ["r&1", "r2", "r3"])
        self.assertEqual(json.loads(histories[0])["hypotheses"], definite["hypotheses"])
        summary = {r["category"]: r for r in table(self.out / "summary.tsv")}
        for key, count, denominator in (("detected", 2, 3), ("event_count_uncertain", 1, 2),
                                        ("junction_or_interior", 1, 1)):
            self.assertEqual((summary[key]["count"], summary[key]["denominator"]),
                             (str(count), str(denominator)))
        labels = " ".join(ET.parse(self.out / "fragments.svg").getroot().itertext())
        for value in ("r&1", "strand -", "J  [[1,1]]", "I  [[3,3]]", "Event count uncertain"):
            self.assertIn(value, labels)
        self.teacher.classify.assert_called_with("ANCT")
        self.structure.classify.assert_called_with(b"ANCT")
        read, t, s = self.mosaic.infer.call_args.args
        self.assertEqual(read.quality, b"I!II")
        self.assertIs(t, self.teacher.classify.return_value)
        self.assertIs(s, self.structure.classify.return_value)

    def test_spawn_preserves_order(self):
        ids = [f"read{i}" for i in range(21)]
        self.write_reads(ids)
        with patch.object(mo, "_initialize", spawn_fixture):
            outputs = mo._parallel(bm.iter_fastq(self.fastq), 2, (), {})
            self.assertEqual(list(outputs), ids)

    def test_empty(self):
        self.write_reads([])
        bm.main(self.args)
        self.assertEqual(table(self.out / "reads.tsv"), [])
        self.assertTrue(all(r["denominator"] == "0" for r in table(self.out / "summary.tsv")))

    def test_atomic_failures(self):
        self.out.mkdir()
        self.mosaic.infer.return_value = result()
        self.write_reads(["duplicate", "duplicate"])
        with self.assertRaisesRegex(ValueError, "Duplicate FASTQ ID"):
            mo.run(self.namespace())
        self.write_reads(["r"])
        unlocated = dict(result()["events"][0], location_class="insufficient_evidence",
                         candidate_read_cut_ranges=[], candidate_junction_ranges=[], candidate_interior_ranges=[])
        for invalid in (dict(result(), event_count_max=2), dict(result(), delta=float("nan")),
                        dict(result(), event_count_min=0, event_count_max=2, events=[]),
                        dict(result(), delta=-5), dict(result(), strand="", events=[unlocated]),
                        dict(result(), stats={"costs": np.array([np.inf])}),
                        dict(result(), hypotheses=[{"cost": np.float32("nan")}])):
            self.mosaic.infer.return_value = invalid
            with self.assertRaises(ValueError):
                mo.run(self.namespace())
        self.assertEqual(list(self.out.iterdir()), [])

    def test_preserve_diagnostics_for_every_state(self):
        self.write_reads(["r1", "r2", "r3"])
        base = dict(result(), c0=np.float32(7), delta=np.float64(5), event_count_min=np.int64(1),
                    state_limit=np.int32(20), best_single_parents=np.array(["B"]),
                    oriented_core=np.array([0, 4]), quality_source="fastq",
                    search_stats={"states": np.uint32(12), "censored": np.bool_(True)},
                    bounds={"upper": None}, alternatives=[{"provenance": "panel"}])
        base["events"][0].update(index=np.int32(1), candidate_read_cut_ranges=np.array([[1, 1], [3, 3]]),
                                 native_candidates=np.array([[1, 2], [3, 4]]))
        base["hypotheses"][0]["cost"] = np.float32(2.5)
        self.mosaic.infer.side_effect = [
            base, dict(base, switch_detection="not_detected", events=[], event_count_min=0, event_count_max=0),
            dict(base, switch_detection="insufficient_evidence", events=[], event_count_min=None,
                 event_count_max=None, c1=None, delta=None)]
        bm.main(self.args)
        records = [json.loads(s) for s in (self.out / "hypotheses.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual([r["id"] for r in records], ["r1", "r2", "r3"])
        for r in records:
            self.assertEqual(r["diagnostics"], {"state_limit": 20, "best_single_parents": ["B"],
                             "oriented_core": [0, 4], "quality_source": "fastq",
                             "search_stats": {"states": 12, "censored": True}, "bounds": {"upper": None},
                             "alternatives": [{"provenance": "panel"}]})
            self.assertEqual(r["hypotheses"][0]["cost"], 2.5)
        self.assertEqual(records[0]["event_diagnostics"],
                         [{"index": 1, "diagnostics": {"native_candidates": [[1, 2], [3, 4]]}}])
        self.assertNotIn("event_diagnostics", records[2])

    def test_constructor_validation_before_dispatch(self):
        config = self.fastq.with_suffix(".json")
        config.write_text('{"delta_positive":2}', encoding="ascii")
        args = self.namespace()
        args.calibration = config
        with patch.object(mo, "_caller", side_effect=ValueError("caller rejected threshold")) as caller, \
                patch.object(mo, "_parallel") as parallel:
            for ids in ([], ["r"]):
                self.write_reads(ids)
                for workers in (1, 2):
                    args.workers = workers
                    with self.subTest(ids=ids, workers=workers), self.assertRaisesRegex(ValueError, "caller rejected"):
                        mo.run(args)
                    self.assertEqual(caller.call_args.args[1], {"delta_positive": 2.0})
                    self.assertFalse(self.out.exists())
            parallel.assert_not_called()

    def test_plot_exact_endpoints_and_evaluated_alternatives(self):
        self.write_reads(["r" * 500])
        call = result()
        call["events"][0].update(candidate_read_cut_ranges=[[0, 1], [4, 4]],
                                 candidate_junction_ranges=[[0, 1]], candidate_interior_ranges=[[4, 4]])
        call["hypotheses"].extend([{"parents": ["B"], "score_above_best": 10},
                                   {"parents": ["B", "A"], "score_above_best": 12}])
        self.mosaic.infer.return_value = call
        bm.main(self.args)
        svg = ET.parse(self.out / "fragments.svg").getroot()
        self.assertEqual(svg.get("width"), "920")
        labels = list(svg.itertext())
        self.assertIn("Evaluated order: B", labels)
        self.assertIn("Evaluated order: B > A", labels)
        self.assertIn("Reported order (detected read): A > B", labels)
        self.assertFalse(any("Compatible order" in label for label in labels))
        lines = svg.findall("{*}line")
        axis = next(mark for mark in lines if mark.findtext("{*}title") == "full oriented read")
        start, end = float(axis.get("x1")), float(axis.get("x2"))
        for title, expected in (("J [0,1]", {start, start + (end - start) / 4}), ("I [4,4]", {end})):
            ticks = {float(mark.get("x1")) for mark in lines
                     if mark.findtext("{*}title") == title and mark.get("x1") == mark.get("x2")}
            self.assertEqual(ticks, expected)

    def namespace(self):
        return SimpleNamespace(out=self.out, fastq=self.fastq, design="d", teacher_ref="r",
                               teacher_fragments="f", workers=1, plot=False)

    def test_strict_config(self):
        path = self.fastq.with_suffix(".json")
        for raw in ('[]', '{"other":1}', '{"gap_open":1,"gap_open":2}', '{"gap_open":true}',
                    '{"gap_open":"1"}', '{"tolerance":-1}', '{"c0":NaN}', '{"switch_cost":1e400}',
                    '{"delta_negative":2,"delta_positive":1}'):
            with self.subTest(raw=raw):
                path.write_text(raw, encoding="ascii")
                with self.assertRaises(ValueError):
                    mo._config(path)
        path.write_text('{"delta_negative":-2,"gap_open":0}', encoding="ascii")
        self.assertEqual(mo._config(path), dict(delta_negative=-2.0, gap_open=0.0))
