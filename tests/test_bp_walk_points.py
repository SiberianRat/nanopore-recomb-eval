import unittest
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

from recomb_eval import bp_walk_points as pts
from scripts.calibrate_walk_points import calibrate


def fixture(strand="+", source="walk_candidate"):
    slots = [(x, x + 50) for x in range(0, 750, 50)]
    refs = {name: SimpleNamespace(full_seq=base * 750, split_coords=slots)
            for name, base in (("A", b"T"), ("B", b"G"))}
    blocks = [dict(donor="A", start=0, end=18, x=182, y=200, count=2),
              dict(donor="B", start=24, end=42, x=206, y=224, count=2)]
    event = dict(left="A", right="B", kind="ordered", status="ok", native=[200, 200],
                 point=18, ranges=[[18, 18], [20, 21]], raw_ranges=[[18, 18], [20, 21]])
    seq, q = b"T" * 20 + b"G" * 22, b"I" * 19 + b"5" + b"J" * 22
    if strand == "-":
        seq, q = seq.translate(pts.old._RC)[::-1], q[::-1]
        event["raw_ranges"] = [[21, 22], [24, 24]]
    selection = dict(source=source, donors=["A", "B"], events=[event], official_change=False)
    complete = dict(id="read", blocks=blocks, events=[deepcopy(event)], selection=selection,
                    strand=strand if source != "baseline" else None)
    pred = dict(id="read", length=42, complete=complete, audit={"integrity": "consistent"},
                base_strand=strand, reason="test")
    return refs, pred, SimpleNamespace(read_id=b"read", sequence=seq, quality=q)


class PointTests(unittest.TestCase):
    def test_direction_disjoint_support_and_frozen_selection(self):
        masses = []
        for strand in "+-":
            refs, pred, read = fixture(strand)
            pred["complete"]["selection"]["official_label"] = "J"
            before = deepcopy(pred)
            out = pts.process(pred, read, refs)
            self.assertEqual(before, pred)
            original = pred["complete"]["selection"]
            self.assertEqual(out["baseline"]["selection"], original)
            for name in ("quality", "refined"):
                e = out[name]["selection"]["events"][0]
                self.assertEqual(out[name]["selection"]["official_label"], "J")
                self.assertEqual((e["point"], e["native"]), (20, [202, 202]))
                for key in ("ranges", "raw_ranges", "kind", "status", "left", "right"):
                    self.assertEqual(e[key], original["events"][0][key])
                self.assertEqual(e["raw_point"], 20 if strand == "+" else 22)
                self.assertFalse(e["prior_used"])
                self.assertFalse(e["native_junction"])
                self.assertIsNone(e["point_confidence"])
                self.assertIsNone(e["point_calibration_key"])
                self.assertGreater(e["raw_support"], 0)
            self.assertIsNone(out["path_confidence"])
            masses.append([out[s]["selection"]["events"][0]["raw_support"] for s in ("quality", "refined")])
        self.assertEqual(*masses)

    def test_bonus_requires_two_boundaries_and_compatible_pair(self):
        left = [(20, 100, True, .5), (21, 101, False, .5)]
        right = [(30, 100, True, .4), (31, 101, False, .6), (60, 150, True, 1)]
        raw, weighted, _, pair = pts._joint(left, right, "ordered")
        self.assertAlmostEqual(raw, 1)
        self.assertAlmostEqual(weighted, 2)
        self.assertEqual(pair, [20, 30])

    def test_prior_restraint_and_homology_tie(self):
        self.assertEqual(pts.choose({3: (0., 0.), 4: (-1.1, .6)}, 3)[:2], (3, 3))
        self.assertEqual(pts.choose({3: (0., 0.), 4: (-.5, .6)}, 3)[:2], (3, 4))
        self.assertEqual(pts.choose({3: (.05, .05), 4: (0., 0.)}, 4)[:2], (4, 4))

    def test_theoretical_equivalence_and_reference_edges(self):
        refs = {k: SimpleNamespace(full_seq=v) for k, v in (("L", b"TACG"), ("R", b"GACG"))}
        e = dict(left="L", right="R", native=[2, 2])
        self.assertEqual(pts.shifts(refs, e), ("equivalent", -1, 2))
        self.assertEqual(pts.shifts(refs, dict(e, native=[-1, 2])), ("unknown", None, None))

    def test_invalid_anchor_missing_native_and_unresolved(self):
        for damage in ("anchor", "native", "unresolved"):
            refs, pred, read = fixture()
            row = pred["complete"]
            original = row["selection"]["events"][0]
            if damage == "anchor":
                row["blocks"][0]["y"] = 999
            elif damage == "native":
                del original["native"]
            else:
                original.update(point=None, native=None, ranges=[], status="conflict")
            row["events"] = [deepcopy(original)]
            out = pts.process(pred, read, refs)
            self.assertEqual(out["baseline"]["selection"], row["selection"])
            for name in ("quality", "refined"):
                event = out[name]["selection"]["events"][0]
                self.assertEqual({k: event[k] for k in original}, original)
                self.assertEqual(event["raw_point"], original["point"])
                self.assertIsNone(event["raw_support"])
                self.assertIsNone(event["point_confidence"])
                self.assertEqual(event["point_n"], 0)
                if damage == "unresolved":
                    self.assertEqual(event["identifiability"], "unknown")
                    self.assertIsNone(event["point_group"])

    def test_inherited_and_empty(self):
        refs, pred, read = fixture("-", "baseline")
        del pred["complete"]["selection"]["events"][0]["status"]
        out = pts.process(pred, read, refs)
        event = out["refined"]["selection"]["events"][0]
        self.assertEqual((out["baseline"]["strand"], event["point"], event["raw_point"]), ("-", 18, 24))
        self.assertTrue(event["native_junction"])
        self.assertFalse(event["prior_used"])
        pred["complete"]["selection"].update(donors=[], events=[])
        model = pts.fit({"path": {out["path_group"]: (20, 20)}, "point": {}})
        self.assertIsNone(pts.process(pred, read, refs, model)["path_confidence"])

    def test_smoothing_backoff_and_invalid_model(self):
        keys = pts.point_keys("walk_candidate|clean|high|8|equivalent")
        model = pts.fit({"point": {keys[0]: (2, 0), keys[1]: (20, 20)}, "path": {}})
        self.assertEqual(pts.confidence(model, "point", keys), (20.5 / 21, 20))
        self.assertEqual(pts.confidence(model, "path", keys), (None, 0))
        model["point"][keys[1]][1] = 1.
        with self.assertRaises(ValueError):
            pts.validate(model)

    def test_separate_stage_calibration_and_backoff(self):
        refs, pred, read = fixture("-")
        coords = {k: ref.split_coords for k, ref in refs.items()}
        truth = dict(id="read", length=42, strand="-", blocks=pred["complete"]["blocks"],
                     events=[dict(left="A", right="B", cut=20, native=[202, 202])])
        # Controlled arm marginals: the junction wins only after context weighting.
        fits = {18: (-2., -2., [200, 198], [200, 198]),
                20: (0., 0., [202, 202], [202, 202]),
                21: (-.5, .6, [203, 203], [200, 200])}
        with patch.object(pts, "_fits", return_value=fits):
            row = pts.process(pred, read, refs)
            self.assertEqual((row["primary"], row["refined_role"]), ("quality", "exploratory_junction_prior"))
            q, r = (row[s]["selection"]["events"][0] for s in ("quality", "refined"))
            self.assertEqual((q["point"], q["raw_point"], q["prior_used"]), (20, 22, False))
            self.assertEqual((r["point"], r["raw_point"], r["prior_used"]), (21, 21, True))
            self.assertTrue(r["native_junction"])
            self.assertAlmostEqual(q["raw_support"], pts._support(fits, 20, 0))
            self.assertAlmostEqual(r["raw_support"], pts._support(fits, 21, 1))
            self.assertIsNone(q["point_confidence"])
            self.assertIsNone(r["point_confidence"])
            predictions, truths = [], []
            for i in range(pts.MIN_COUNT):
                p = deepcopy(row)
                rid = str(i)
                p["id"] = p["quality"]["id"] = p["refined"]["id"] = rid
                predictions.append(p)
                truths.append(dict(truth, id=rid))
            model = calibrate(coords, predictions, truths)
            self.assertEqual(model["path"][row["path_group"]][0], pts.MIN_COUNT)
            for table, event in (("point", q), ("prior_point", r)):
                del model[table][event["point_group"]]
            scored = pts.process(pred, read, refs, model)
            self.assertEqual(scored["path_calibration_key"], row["path_group"])
            for stage, left, right in (("quality", .5, 1.), ("refined", 0., .5)):
                event = scored[stage]["selection"]["events"][0]
                self.assertLess(left, event["point_confidence"])
                self.assertLess(event["point_confidence"], right)
                self.assertEqual(event["point_n"], pts.MIN_COUNT)
                self.assertEqual(event["point_calibration_key"], pts.point_keys(event["point_group"])[1])
            predictions[0]["refined"]["selection"]["events"][0]["right"] = "A"
            with self.assertRaises(ValueError):
                calibrate(coords, predictions, truths)

    def test_calibration_eligibility(self):
        for source in ("walk_candidate", "baseline"):
            refs, pred, read = fixture(source=source)
            row = pred["complete"]
            row["blocks"][0]["y"] = 999
            if source == "baseline":
                del row["selection"]["events"][0]["status"]
            output = pts.process(pred, read, refs)
            truth = dict(id="read", length=42, strand="+", blocks=[dict(donor="A")], events=[])
            model = calibrate({k: v.split_coords for k, v in refs.items()}, [output], [truth])
            for table in ("point", "prior_point"):
                if source == "walk_candidate":
                    self.assertEqual(model[table], {})
                else:
                    self.assertEqual(model[table][source], [1, .25])

    def test_empty_band_and_candidate_lengths(self):
        self.assertEqual(list(pts._arm(b"", b"", b"")), [(0., {0: 1.})])
        self.assertEqual(list(pts._arm(b"A" * 10, b"I" * 10, b""))[-1][1], {})
        with self.assertRaises(ValueError):
            list(pts._arm(b"AA", b"I", b"AA"))
        refs, pred, read = fixture()
        pred["complete"]["length"] = 41
        with self.assertRaises(ValueError):
            pts.process(pred, read, refs)
        del pred["complete"]["length"]
        pred["complete"]["strand"] = None
        pred["complete"]["selection"].update(donors=[], events=[])
        with self.assertRaises(ValueError):
            pts.process(pred, read, refs)

    def test_read_alignment_errors(self):
        refs, pred, read = fixture()
        for key, value in (("length", 41), ("id", "other")):
            with self.assertRaises(ValueError):
                pts.process(dict(pred, **{key: value}), read, refs)
        pred["complete"]["strand"] = "?"
        with self.assertRaises(ValueError):
            pts.process(pred, read, refs)
        with self.assertRaises(ValueError):
            list(pts.records([pred, pred], [read, read]))
        with self.assertRaises(ValueError):
            list(pts.records([], [read]))
