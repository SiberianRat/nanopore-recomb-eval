import math
import unittest
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

from recomb_eval import bp_walk_anchors as anchors
from recomb_eval import bp_walk_points as pts


def fixture(strand="+", source="walk_candidate"):
    slots = [(x, x + 50) for x in range(0, 750, 50)]
    refs = {k: SimpleNamespace(full_seq=base * 750, split_coords=slots)
            for k, base in (("A", b"T"), ("B", b"G"))}
    blocks = [dict(donor="A", start=0, end=18, x=182, y=200, count=2),
              dict(donor="B", start=24, end=42, x=206, y=224, count=2)]
    ranges = [[16, 16], [18, 18]]
    event = dict(left="A", right="B", kind="ordered", status="ok", native=[200, 201],
                 point=18, ranges=ranges, raw_ranges=deepcopy(ranges) if strand == "+"
                 else [[24, 24], [26, 26]])
    selection = dict(source=source, donors=["A", "B"], events=[event], official_label="J")
    row = dict(id="r", selection=selection, events=[deepcopy(event)], blocks=blocks, strand=strand)
    seq, q = b"T" * 20 + b"G" * 22, b"I" * 42
    if strand == "-":
        seq, q = seq.translate(pts.old._RC)[::-1], q[::-1]
    return (dict(id="r", length=42, base_strand=strand, complete=row),
            SimpleNamespace(read_id=b"r", sequence=seq, quality=q), refs)


def score(raw, weighted, pair, coherent=True):
    return math.log(raw), math.log(weighted), pair, pair, coherent


class AnchorTests(unittest.TestCase):
    def test_fixed_window_both_edges_and_hole(self):
        pred, read, refs = fixture()
        row = pred["complete"]
        args = (refs, read.sequence, read.quality, *row["blocks"], row["events"][0])
        original = pts._fits(*args)
        expanded, internal = anchors._fits(*args)
        self.assertEqual(internal, {16, 18})
        self.assertEqual(set(expanded), {13, 14, 15, 16, 18, 19, 20, 21})
        for p in internal:
            self.assertAlmostEqual(expanded[p][0], original[p][0], places=11)
            self.assertEqual(expanded[p][2], original[p][2])
        inside, points = anchors._points([[10, 11], [30, 32]], *row["blocks"])
        self.assertEqual(set(points), inside)

    def test_real_edge_adoption_in_both_orientations(self):
        for strand in "+-":
            with self.subTest(strand=strand):
                pred, read, refs = fixture(strand)
                # Keep the quality endpoint off the exact junction as well.
                pred["complete"]["blocks"][1].update(x=207, y=225)
                model = pts.fit({"path": {"walk_candidate|flagged|high": (20, 18)},
                                 "point": {"walk_candidate": (20, 19)}})
                before = deepcopy(pred)
                original = pts.process(pred, read, refs, model)
                out = anchors.process(pred, read, refs, model)
                self.assertEqual(pred, before)
                self.assertEqual(out["quality"], original["quality"])
                self.assertEqual(out["primary"], "quality")
                self.assertIn("guarded", out["experimental_stages"])
                self.assertEqual(out["path_confidence"], original["path_confidence"])
                quality = out["quality"]["selection"]["events"][0]
                self.assertIsNotNone(quality["point_confidence"])
                event = out["anchor"]["selection"]["events"][0]
                self.assertEqual(event["point"], 20)
                self.assertEqual(event["native"], [202, 203])
                self.assertEqual(event["raw_point"], 20 if strand == "+" else 22)
                self.assertEqual(event["ranges"], [[16, 16], [18, 18], [20, 20]])
                raw = event["ranges"] if strand == "+" else [[22, 22], [24, 24], [26, 26]]
                self.assertEqual(event["raw_ranges"], raw)
                self.assertIsNone(event["point_confidence"])
                self.assertIsNone(event["point_calibration_key"])
                self.assertEqual(event["point_n"], 0)
                self.assertEqual(event["point_calibration_status"], "uncalibrated")
                self.assertFalse(event.get("offset_prior_used", False))
                self.assertFalse(quality.get("offset_prior_used", False))
                self.assertEqual(out["anchor"]["selection"]["official_label"], "J")
                self.assertTrue(out["anchor_diagnostics"]["anchor"][0]["moved"])

    def test_signed_offsets_radius_midpoint_and_pair_marginal(self):
        slots = [(x, x + 40) for x in range(0, 600, 40)]
        coords = anchors._coordinates(slots, [42, 43, 38, 60, 1])
        self.assertEqual([coords[p][1] for p in (42, 43, 38, 60, 1)], [2, 3, -2, 20, None])
        left = [(42, coords[42], 1.)]
        right = [(38, coords[38], .6), (42, coords[42], .2), (43, coords[43], .4)]
        raw, weighted, best, wp, coherent = anchors._joint(left, right, "ordered")
        self.assertAlmostEqual(raw, 1.2)
        self.assertAlmostEqual(weighted, 3.4)
        self.assertEqual((best, wp, coherent), ([42, 38], [42, 42], True))

    def decide(self, fits, column=0, internal=(18, 19), native=(202, 202), bounds=(0, 42)):
        pred, read, refs = fixture()
        out = pts.process(pred, read, refs)
        event = out["quality"]["selection"]["events"][0]
        event.update(point=18, native=list(native), native_junction=native == (200, 200),
                     ranges=anchors.cut._runs(internal))
        before = deepcopy(event)
        audit = anchors._apply(event, fits, set(internal), column, bounds, refs, out, "+", "no_fit")
        if not audit["moved"]:
            self.assertEqual(event, before)
        return audit

    def test_veto_and_no_fallback(self):
        for old, proposed in [((202, 202), [200, 200]), ((200, 200), [202, 202]),
                              ((200, 200), [250, 250])]:
            for column in (0, 1):
                fits = {18: score(1, 1, list(old)), 19: score(4, 4, proposed),
                        20: score(3, 3, [203, 203])}
                audit = self.decide(fits, column, internal=fits, native=old)
                self.assertTrue(audit["veto"])
                self.assertEqual(audit["proposal_native"], proposed)
                self.assertEqual(audit["reason"], "junction_veto")
        fits = {18: score(1, 1, [202, 202]), 19: score(3, 3, [203, 203])}
        self.assertEqual(self.decide(fits, bounds=(0, 19))["reason"], "neighbor_veto")

    def test_thresholds_and_abstention(self):
        pair = [202, 202]
        for column, ratio in [(0, 1.02), (1, 1.10)]:
            fits = {18: score(1, 1, pair), 19: score(ratio, ratio, pair)}
            self.assertEqual(self.decide(fits, column)["reason"], "within_margin")
            fits[19] = score(ratio + .001, ratio + .001, pair)
            self.assertTrue(self.decide(fits, column)["moved"])
            fits[20] = score(1.9, 1.9, pair)
            self.assertEqual(self.decide(fits, column)["reason"], "outside_margin")
        fits = {18: score(1, 1, pair), 19: score(.11, 1.2, pair)}
        self.assertEqual(self.decide(fits, 1)["reason"], "weak_unweighted_mass")
        fits[19] = score(.13, 1.2, pair, False)
        self.assertEqual(self.decide(fits, 1)["reason"], "unequal_or_distant_offsets")
        fits[19] = score(1, 1, [203, 203])
        self.assertEqual(self.decide(fits)["reason"], "tie")
        self.assertEqual(self.decide({})["reason"], "no_fit")
        self.assertEqual(self.decide({18: score(1, 1, [201, 201])})["reason"], "original_best")

    def test_guard_selection_and_calibration(self):
        for old_info, cp, ap, new_info, expected in (
                ("equivalent", 20, 21, "equivalent", "coherent"),
                ("local_unique", 19, 21, "local_unique", "coherent"),
                ("equivalent", 19, 21, "local_unique", "quality"),
                ("local_unique", 18, 21, "local_unique", "anchor"),
                ("local_unique", 18, 21, "equivalent", "quality"),
                ("local_unique", 18, 18, "local_unique", "quality")):
            with self.subTest(old=old_info, cp=cp, ap=ap, new=new_info):
                def stage(p, info):
                    event = dict(point=p, native=[p, p], identifiability=info,
                                 point_confidence=.8 if p == 18 else None)
                    return dict(selection=dict(events=[event]))

                row = dict(quality=stage(18, old_info), anchor=stage(ap, new_info),
                           coherent=stage(cp, "equivalent"))
                row["guarded"] = deepcopy(row["quality"])
                row["anchor_diagnostics"] = {
                    name: [dict(moved=p != 18, reason="adopted" if p != 18 else "original_best",
                                scored_ranges=[[18, 21]])]
                    for name, p in (("anchor", ap), ("coherent", cp))}
                before = deepcopy(row)
                audit = anchors._guard(row, 0, (-1, 42))
                self.assertEqual(audit["source_stage"], expected)
                self.assertEqual(audit["moved"], expected != "quality")
                self.assertEqual(audit["scored_ranges"], [[18, 21]])
                if old_info == "equivalent" and cp == 19:
                    self.assertEqual(audit["coherent_reason"], "ambiguous_one_base_move")
                self.assertEqual(row["guarded"], before[expected])
                row["guarded"]["selection"]["events"][0]["native"][0] = -1
                for name in ("quality", "anchor", "coherent", "anchor_diagnostics"):
                    self.assertEqual(row[name], before[name])

    def test_guard_respects_prior_guarded_and_frozen_neighbors(self):
        def stage(points):
            return dict(selection=dict(events=[dict(point=p, native=[p, p],
                                                    identifiability="local_unique") for p in points]))

        row = dict(quality=stage([10, 20, 30]), guarded=stage([15, 20, 30]),
                   anchor=stage([15, 20, 30]), coherent=stage([10, 15, 30]))
        row["anchor_diagnostics"] = {
            name: [{}, dict(moved=name == "coherent", reason="test", scored_ranges=[[10, 30]])]
            for name in ("anchor", "coherent")}
        frozen = row["quality"]["selection"]["events"]
        guarded = row["guarded"]["selection"]["events"]
        for previous, proposal in ((15, 15), (8, 10), (15, 30)):
            guarded[0]["point"] = previous
            row["coherent"]["selection"]["events"][1]["point"] = proposal
            before = deepcopy(row)
            audit = anchors._guard(row, 1, anchors._bounds(frozen, guarded, 1, 42))
            self.assertEqual((audit["source_stage"], audit["reason"]), ("quality", "neighbor_veto"))
            self.assertTrue(audit["veto"])
            self.assertFalse(audit["moved"])
            self.assertEqual(row, before)

    def test_coherent_move_records_offset_prior_only(self):
        pred, read, refs = fixture()
        pred["complete"]["blocks"][1].update(x=207, y=225)
        fits = {18: score(1, 1, [200, 201]), 20: score(1, 4, [202, 202])}
        with patch.object(anchors, "_fits", return_value=(fits, {16, 18})):
            out = anchors.process(pred, read, refs)
        for name in ("coherent", "guarded"):
            event = out[name]["selection"]["events"][0]
            self.assertTrue(event["offset_prior_used"])
            self.assertFalse(event["prior_used"])
            self.assertIsNone(event["point_confidence"])

    def test_inherited_and_damaged_anchor(self):
        for source in ("baseline", "walk_candidate"):
            pred, read, refs = fixture("-", source)
            if source == "walk_candidate":
                pred["complete"]["blocks"][0]["y"] = 999
            before = deepcopy(pred)
            with patch.object(anchors, "_fits", side_effect=AssertionError("ineligible event scored")):
                out = anchors.process(pred, read, refs)
            self.assertEqual(pred, before)
            for stage in ("anchor", "coherent", "guarded"):
                self.assertEqual(out[stage], out["quality"])
                self.assertIsNot(out[stage]["selection"], out["quality"]["selection"])
                self.assertEqual(out["anchor_diagnostics"][stage][0]["scored_ranges"], [])
