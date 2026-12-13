"""Synthetic fusion calibration checks. Patch prepared without shell or test execution."""

import gzip
import hashlib
import json
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from recomb_eval import bp_fusion_cal as cal


COORDS = {d: [(0, 10), (10, 30)] for d in "ABC"}
EMPTY = {"probability": None, "n": 0, "key": None}


def example(i):
    rid = str(i)
    pairs = [("A", "B"), ("B", "A")]
    events = [dict(left=a, right=b, point=p, point_confidence=.8, identifiability="unique")
              for (a, b), p in zip(pairs, (10, 21))]
    events[0]["kind"] = "skip"
    events[1]["kind"] = "return"
    sel = dict(source="walk_candidate", donors=["A", "B", "A"], events=events)
    row = dict(id=rid, length=30, fused_state="U", route="none", low_quality=False, professor=True,
               status="full_length", advantage=4, reliable_slots={"A": 3, "B": 2}, teacher_agreement=False,
               integrated=dict(id=rid, strand="+", selection=sel), baseline_metadata={"path_confidence": .2},
               event_context=[dict(left=a, right=b, left_reliable_slots=3, right_reliable_slots=2,
                                   professor_pair=True, split_margin=1) for a, b in pairs])
    truth = dict(id=rid, length=30, strand="+", blocks=[dict(donor=d) for d in "ABA"],
                 events=[dict(left="A", right="B", cut=10, native=[5, 10]),
                         dict(left="B", right="A", cut=20, native=[20, 10])])
    return row, truth


def trained(change=None, n=20):
    rows, truths = zip(*(example(i) for i in range(n)))
    if change:
        for row, truth in zip(rows, truths):
            change(row, truth)
    return cal.fit(iter(rows), iter(truths), COORDS)


def result(model, change=None):
    row, truth = example("blind")
    if change:
        change(row, truth)
    return cal.annotate(row, model)["fusion_confidence"]


class FusionCalibrationTests(unittest.TestCase):
    def test_repeated_path_half_slot_boundaries_and_separate_denominators(self):
        model = trained()
        row, _ = example("held-out")
        before = deepcopy(row)
        out = cal.annotate(row, model)
        self.assertEqual(row, before)
        self.assertEqual({k: out[k] for k in row}, before)
        c = out["fusion_confidence"]
        self.assertEqual(c["cross"]["probability"], 20.5 / 21)
        self.assertEqual(c["path"]["probability"], 20.5 / 21)
        self.assertEqual(c["points"][0]["probability"], 20.5 / 41)
        self.assertEqual(c["points"][0]["n"], 40)
        self.assertEqual(json.loads(c["cross"]["key"])["state"], "U")
        self.assertEqual(json.loads(c["path"]["key"])["source"], "structural_walk")
        self.assertEqual(json.loads(c["points"][0]["key"])["support"][0], "confidence")

    def test_direction_and_unmatched_predictions(self):
        def reverse(row, truth):
            truth["strand"] = "-"

        def extra(row, truth):
            truth["events"].pop()
            truth["blocks"].pop()

        wrong = result(trained(reverse))
        self.assertEqual(wrong["path"]["probability"], .5 / 21)
        self.assertEqual(wrong["points"][0]["probability"], .5 / 41)
        unmatched = result(trained(extra))
        self.assertEqual(unmatched["points"][0]["probability"], 20.5 / 41)
        self.assertEqual(unmatched["path"]["probability"], .5 / 21)

    def test_wrong_kind_and_unissued_point(self):
        def change(row, truth):
            first = row["integrated"]["selection"]["events"][0]
            first.pop("kind")
            first["point"] = None
            second = row["integrated"]["selection"]["events"][1]
            second["point_confidence"] = None
            second["raw_support"] = 4

        c = result(trained(change), change)
        self.assertEqual(c["path"]["probability"], .5 / 21)
        self.assertEqual(c["points"][0], EMPTY)
        self.assertEqual(c["points"][1]["n"], 20)
        self.assertEqual(json.loads(c["points"][1]["key"])["support"][0], "raw")

    def test_no_path_single_donor_truth_and_sparse_backoff(self):
        def empty(row, truth):
            row["integrated"]["selection"].update(donors=[], events=[])
            row["event_context"] = []
            truth.update(events=[], blocks=[dict(donor="A")])

        c = result(trained(empty), empty)
        self.assertEqual(c["cross"]["probability"], .5 / 21)
        self.assertEqual((c["path"], c["points"]), (EMPTY, []))
        sparse = result(trained(n=9))
        self.assertEqual(sparse, dict(cross=EMPTY, path=EMPTY, points=[EMPTY, EMPTY]))
        backed = result(trained(), lambda row, _: row.update(low_quality=True))
        self.assertEqual(json.loads(backed["cross"]["key"]), {"state": "U"})
        self.assertEqual(json.loads(backed["path"]["key"]), {"source": "structural_walk"})
        self.assertEqual(set(json.loads(backed["points"][0]["key"])), {"source", "support"})

    def test_gapped_teacher_is_unordered(self):
        def change(row, _):
            row.update(status="gapped", teacher_agreement=True)

        c = result(trained(change), change)
        self.assertIsNone(json.loads(c["path"]["key"])["agreement"])
        self.assertTrue(json.loads(c["points"][0]["key"])["pair"])

    def test_alignment_and_duplicate_development_ids(self):
        row, truth = example(1)
        for predictions, truths in (([], []), ([row], []), ([], [truth]), ([row, row], [truth, truth]),
                                   ([row], [dict(truth, id="other")]), ([row], [dict(truth, length=31)])):
            with self.subTest(predictions=len(predictions), truths=len(truths)), self.assertRaises(ValueError):
                cal.fit(iter(predictions), iter(truths), COORDS)

    def test_fingerprints_and_validation(self):
        model = trained()
        self.assertEqual(model["training_sha256"], sorted(hashlib.sha256(str(i).encode()).hexdigest()
                                                         for i in range(20)))
        with self.assertRaises(ValueError):
            cal.annotate(example(0)[0], model)
        for bad in (dict(model, version=True), dict(model, training_sha256=[]), dict(model, groups={}),
                    dict(model, training_sha256=list(reversed(model["training_sha256"])))):
            with self.assertRaises(ValueError):
                cal.annotate(example("blind")[0], bad)
        table = model["groups"]["points"]
        table[next(iter(table))] = [41, 40]
        with self.assertRaises(ValueError):
            cal.validate(model)

    def test_invalid_prediction_evidence(self):
        model = trained()
        for change in (lambda r: r.update(low_quality=1), lambda r: r.update(advantage=float("nan")),
                       lambda r: r["event_context"].pop(),
                       lambda r: r["integrated"]["selection"]["events"][0].update(point=True)):
            row, _ = example("blind")
            change(row)
            with self.assertRaises(ValueError):
                cal.annotate(row, model)

    def test_apply_stream_rejects_duplicate_blind_id(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            model, predictions, out = [root / p for p in ("model.json", "blind.jsonl.gz", "out.jsonl.gz")]
            model.write_text(json.dumps(trained()), encoding="utf-8")
            row, _ = example("blind")
            with gzip.open(predictions, "wt", encoding="utf-8") as stream:
                stream.write((json.dumps(row) + "\n") * 2)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                cal.main(["apply", "--pred", str(predictions), "--model", str(model), "--out", str(out)])


if __name__ == "__main__":
    unittest.main()
