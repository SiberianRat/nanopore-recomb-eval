import random
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from recomb_eval.bp_rescue import Rescue


def path(point=None, cost=20, joins=(40,)):
    donors = ["A"] if point is None else ["A", "B"]
    edges = [] if point is None else [dict(left="A", right="B", point=point, native=[90, 110])]
    return dict(donors=donors, events=edges, cost=cost, joins=list(joins))


class TestRescue(unittest.TestCase):
    def setUp(self):
        rng = random.Random(921)
        self.a, b = (bytes(rng.choices(alphabet, k=200)) for alphabet in (b"AC", b"GT"))
        self.engine = Rescue([SimpleNamespace(construct_id=n, full_seq=s)
                              for n, s in (("A", self.a), ("B", b))])
        self.seq = self.a[:90] + b[110:]
        self.qual = b"I" * 90 + b"J" * 90
        self.read = SimpleNamespace(sequence=self.seq, quality=self.qual)
        self.base = dict(id="r", state="U", strand="?", events=[], old_diagnostic=3)
        self.qc = dict(id="r", route="loss", strand="+", lo="4", hi="175", read_length="180",
                       allow_location="1")
        self.prof = dict(read="r", status="gapped_chimera", chimeric="1", strand="+", geneA="B", geneB="A")

    def run_paths(self, *paths):
        with patch("recomb_eval.bp_rescue._solve", side_effect=paths) as solve:
            row = self.engine.rescue(self.base, self.read, self.prof, self.qc)
        return row, solve.call_args_list

    def test_reverse_full_read_and_unlocated_switch(self):
        self.qc["strand"] = self.prof["strand"] = "-"
        self.read.sequence = self.seq.translate(bytes.maketrans(b"ACGT", b"TGCA"))[::-1]
        self.read.quality = self.qual[::-1]
        row, calls = self.run_paths(path(90), path(96), path(cost=26))
        self.assertEqual([(c.args[0], c.args[1], c.args[3], c.args[4]) for c in calls],
                         [(self.seq, self.qual, ["B", "A"], p) for p in (9, 12, 1e6)])
        self.assertEqual((row["state"], row["strand"], row["old_diagnostic"]), ("D", "-", 3))
        self.assertEqual(row["rescue"]["support_mode"], "strict")
        self.assertEqual(row["events"], [dict(left="A", right="B", call="U", point=None, native=None,
                                             ranges=[], reason="rescue", source="none")])
        self.assertEqual(self.base, dict(id="r", state="U", strand="?", events=[], old_diagnostic=3))

    def test_conflicting_strands_and_bounds_skip_lattice(self):
        for target, key, value in ((self.base, "strand", "-"), (self.prof, "strand", "-"),
                                   (self.qc, "lo", "9"), (self.qc, "allow_location", "0")):
            with self.subTest(key=key), patch.dict(target, {key: value}):
                row, calls = self.run_paths()
                self.assertEqual((row["state"], calls), ("U", []))

    def test_path_rejections(self):
        for paths, status in (((path(90), path(97)), "unstable"),
                              ((path(90, joins=(9,)), path(90, joins=(171,))), "missing_switch_or_loss"),
                              ((path(90), path(90), path(cost=25)), "single_competes")):
            with self.subTest(status=status):
                row, _ = self.run_paths(*paths)
                self.assertEqual((row["state"], row["rescue"]["status"]), ("U", status))

    def test_pure_deletion_despite_apparent_cost_advantage(self):
        self.read.sequence = self.a[:90] + self.a[110:]
        row, _ = self.run_paths(path(90), path(90), path(cost=60))
        self.assertEqual(row["events"], [])
        self.assertEqual(row["rescue"]["status"], "weak_support")
        self.assertEqual(row["rescue"]["supports"][1]["unique_bp"], 0)

    def test_short_support_at_thresholds(self):
        starts = {"A": [1], "B": [100, 109]}
        with patch.object(self.engine, "_markers", return_value=starts):
            row, _ = self.run_paths(path(12), path(10), path(cost=32))
        diag = row["rescue"]
        self.assertEqual((row["state"], diag["status"], diag["support_mode"]),
                         ("D", "accepted", "short_supported"))
        self.assertEqual([(s["hi"] - s["lo"], s["unique_bp"]) for s in diag["supports"]],
                         [(10, 9), (168, 18)])
        self.assertIsNone(row["events"][0]["point"])

    def test_short_support_rejections(self):
        starts = {"A": [0], "B": [100, 109]}
        missing = dict(route="rescue", reason="uncertain_panel_end", allow_location="0", lo="")
        cases = [
            ("margin", {}, starts, path(10), 31),
            ("missing_end", missing, starts, path(10), 32),
            ("zero_markers", {}, dict(starts, A=[]), path(10), 32),
            ("overlapping_markers", {}, dict(starts, B=[100, 108]), path(10), 32),
            ("single_internal_join", {}, starts, path(10, joins=(9,)), 32),
            ("short_segment", {}, starts, path(9), 32),
        ]
        for label, qc, markers, strict_path, cost in cases:
            with self.subTest(case=label), patch.dict(self.qc, qc), patch.object(
                    self.engine, "_markers", return_value=markers):
                row, _ = self.run_paths(path(12), strict_path, path(cost=cost))
                self.assertEqual((row["state"], row["events"], row["rescue"]["status"]),
                                 ("U", [], "weak_support"))
                self.assertNotIn("support_mode", row["rescue"])

    def test_trim_flanks_after_orienting(self):
        full = b"N" * 12 + self.seq + b"N" * 160
        quality = b"!" * 12 + self.qual + b"#" * 160
        self.read.sequence = full.translate(bytes.maketrans(b"ACGT", b"TGCA"))[::-1]
        self.read.quality = quality[::-1]
        self.qc.update(strand="-", route="standard", lo="12", hi="192", read_length=str(len(full)))
        self.prof["strand"] = "-"
        row, calls = self.run_paths(path(90), path(96, joins=(50,)), path(cost=26))
        self.assertEqual(row["state"], "D")
        for call in calls:
            self.assertEqual(call.args[:2], (self.seq, self.qual))
        diag = row["rescue"]
        self.assertEqual((diag["window"], diag["rough_point_offset"]), ([12, 192], 12))
        self.assertEqual((diag["rough_points"], diag["joins"]), ([102], [52, 62]))
        self.assertEqual([(s["lo"], s["hi"]) for s in diag["supports"]], [(12, 102), (108, 192)])
        self.assertIsNone(row["events"][0]["point"])

    def test_single_missing_end_uses_whole_read(self):
        self.qc.update(route="rescue", reason="uncertain_panel_end", allow_location="False")
        for lo, hi in ((None, "172"), ("8", "")):
            with self.subTest(lo=lo, hi=hi), patch.dict(self.qc, lo=lo, hi=hi):
                row, calls = self.run_paths(path(90, joins=(10,)), path(90, joins=(170,)), path(cost=29))
                self.assertEqual((row["state"], row["rescue"]["window"]), ("D", [0, 180]))
                self.assertTrue(row["rescue"]["missing_end"])
                self.assertTrue(all(c.args[:2] == (self.seq, self.qual) for c in calls))
                self.assertEqual(row["events"][0], dict(left="A", right="B", call="U", point=None,
                                                       native=None, ranges=[], reason="rescue", source="none"))

    def test_missing_end_requires_stronger_evidence(self):
        self.qc.update(lo="", route="rescue", reason="uncertain_panel_end", allow_location="0")
        for paths, status in (((path(90), path(90), path(cost=28)), "single_competes"),
                              ((path(90), path(90, joins=(171,))), "missing_switch_or_loss")):
            with self.subTest(status=status):
                row, _ = self.run_paths(*paths)
                self.assertEqual((row["state"], row["rescue"]["status"]), ("U", status))

    def test_untrusted_missing_end_skips_lattice(self):
        self.qc.update(lo="", route="rescue", reason="uncertain_panel_end", allow_location="0")
        for changes in (dict(hi=None), dict(hi="171"), dict(lo="9", hi=None), dict(hi="181"),
                        dict(route="loss"), dict(route="excluded"), dict(reason="other"), dict(allow_location="1")):
            with self.subTest(changes=changes), patch.dict(self.qc, changes):
                self.assertEqual(self.run_paths()[1], [])

    def test_invalid_flanks_skip_lattice(self):
        for lo, hi in ((9, 171), (12, 172), (161, 168)):
            with self.subTest(lo=lo, hi=hi), patch.dict(self.qc, lo=str(lo), hi=str(hi)):
                self.assertEqual(self.run_paths()[1], [])
