import io
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

from recomb_eval import bp_walk_cli as cli


def read(seq, rid=b"r"):
    return SimpleNamespace(read_id=rid, sequence=seq, quality=b"I" * len(seq))


def block(start, end, donor="A"):
    return dict(start=start, end=end, donor=donor, x=0, y=end-start, count=3)


class WalkCliTests(unittest.TestCase):
    def setUp(self):
        self.blocks = [block(15, 45), block(75, 105)]
        self.walk = SimpleNamespace(refs={"A": object()}, panel=SimpleNamespace(unique={b"A"*9: ("A", 0, 0)}),
                                    propose=Mock())
        self.walk.propose.return_value = dict(stage1=self.blocks, blocks=self.blocks, panel=["A"], status="ok")
        self.q = dict(route="loss", strand="-", lo="10", hi="120", allow_location="yes")
        for name, value in (("_walk", self.walk), ("_lattice", False)):
            patcher = patch.object(cli, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_real_read_without_prior_d(self):
        r = read(b"A" * 140)
        r.quality = bytes(range(33, 103)) * 2
        event = dict(left="A", right="A", kind="return", gap=-32, point=58,
                     native=[80, 48], ranges=[[56, 60], [62, 63]], status="ok")
        with patch.object(cli, "locate", return_value=event):
            row = cli._work(({"state": "U"}, r, self.q))
        self.walk.propose.assert_called_once_with(b"T"*140, r.quality[::-1], 10, 120)
        self.assertEqual((row["id"], row["strand"], row["status"], row["decision"]), ("r", "-", "ok", "candidate"))
        self.assertEqual(row["events"][0]["raw_ranges"], [[77, 78], [80, 84]])
        self.assertEqual(row["events"][0]["native"], [80, 48])
        self.assertIsNone(row["legacy"])
        selected = row["selection"]
        self.assertEqual((selected["source"], selected["topology"], selected["donors"]),
                         ("walk_candidate", "repeat", ["A", "A"]))
        self.assertEqual(selected["events"], row["events"])

    def test_qc_veto(self):
        for fields in (dict(allow_location="no"), dict(route="exclude"), dict(strand="?"),
                       dict(lo="-1"), dict(hi="141"), dict(lo="120"), dict(lo="NA")):
            with self.subTest(fields=fields):
                row = cli._work(({"state": "D"}, read(b"A"*140), dict(self.q, **fields)))
                self.assertEqual((row["decision"], row["events"], row["blocks"]), ("abstain", [], []))
                self.assertEqual((row["selection"]["source"], row["selection"]["donors"]), ("baseline", []))
        self.walk.propose.assert_not_called()

    def test_repeat_review_requires_supported_chain(self):
        qc = dict(self.q, route="excluded", strand="?", allow_location="no", reason="repeated_panel_structure")
        base = {"state": "U"}
        r = read(b"T" * 500)
        blocks = [dict(block(40, 240), x=40, y=240), dict(block(260, 480), x=180, y=400)]
        self.walk.propose.return_value["blocks"] = blocks
        self.walk.refs["A"] = SimpleNamespace(full_seq=b"A" * 500)
        event = dict(kind="return", left="A", right="A", gap=-60, status="ok",
                     point=250, ranges=[[250, 250]], native=[240, 180])
        with patch.object(cli, "_review_repeats", True), patch.object(cli, "locate", return_value=event):
            row = cli._work((base, r, qc))
            self.assertTrue(row["repeat_review"])
            self.assertEqual((row["strand"], row["decision"]), ("-", "candidate"))
            self.assertEqual((row["selection"]["source"], row["selection"]["base_state"]), ("walk_candidate", "U"))
            self.assertFalse(row["selection"]["official_change"])
            blocks[-1]["y"] -= 1
            weaker = cli._work((base, r, qc))
            self.assertEqual((weaker["decision"], weaker["selection"]["source"]), ("review", "baseline"))
            blocks[-1]["y"] += 1
            event["status"] = "ambiguous"
            self.assertEqual(cli._work((base, r, qc))["decision"], "review")

    def test_repeat_review_vetoes(self):
        qc = dict(self.q, route="exclude", allow_location="no", reason="repeated_panel_structure")
        seq = b"A" * 500
        with patch.object(cli, "_review_repeats", False):
            row = cli._work(({}, read(seq), qc))
            self.assertFalse(row["repeat_review"])
        cases = [
            (dict(qc, reason="repeated_panel_structure "), seq, b"I" * 500),
            (dict(qc, route="rescue"), seq, b"I" * 500),
            (dict(qc, allow_location="yes"), seq, b"I" * 500),
            (qc, seq, b"+" * 500),
            (qc, seq, b"\x7f" * 500),
            (qc, seq, b"I" * 499),
            (qc, seq[:-1] + b"N", b"I" * 500),
            (qc, seq[:449], b"I" * 449),
            (qc, b"A" * 1151, b"I" * 1151),
            (qc, b"A" * 408 + b"T" * 88, b"I" * 496),
        ]
        with patch.object(cli, "_review_repeats", True):
            for fields, sequence, quality in cases:
                with self.subTest(fields=fields, length=len(sequence), quality=quality[:1]):
                    r = read(sequence)
                    r.quality = quality
                    row = cli._work(({}, r, fields))
                    self.assertEqual((row["repeat_review"], row["decision"]), (False, "abstain"))
        self.walk.propose.assert_not_called()

    def test_benchmark_orientation_and_ids(self):
        for seq, strand in ((b"A"*100, "+"), (b"T"*100, "-")):
            oriented = cli._orient(seq, b"I"*100, None)
            self.assertEqual((oriented[0], *oriented[2:]), (b"A"*100, 0, 100, strand))
        for seq, quality in ((b"A"*99, b"I"*99), (b"A"*100, b"!"*100), (b"A"*50+b"T"*50, b"I"*100),
                             (b"A"*10+b"C"*90, b"I"*100), (b"A"*100, b"I"*99)):
            self.assertIsNone(cli._orient(seq, quality, None))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            list(cli._benchmark_records([read(b"A", "r"), read(b"T", b"r")]))

    def test_conflicting_edges_keep_path(self):
        blocks = [block(0, 30), block(40, 70), block(80, 110)]
        def edge(x, y):
            return dict(left="A", right="A", kind="return", gap=-40, point=x,
                        ranges=[[x, y]], native=[40, 0], status="ok")
        self.walk.propose.return_value["blocks"] = blocks
        with patch.object(cli, "locate", side_effect=[edge(30, 40), edge(40, 75)]):
            row = cli._work(({}, read(b"A"*140), dict(self.q, lo="0")))
        self.assertEqual((row["blocks"], row["decision"]), (blocks, "review"))
        self.assertEqual([e["status"] for e in row["events"]], ["conflict", "conflict"])
        for e in row["events"]:
            self.assertEqual((e["point"], e["ranges"], e["raw_ranges"], e["native"]), (None, [], [], None))

    def test_structural_support_without_localization(self):
        a, b = self.blocks
        e = dict(kind="return", gap=-32, status="ambiguous", left="A", right="A")
        self.assertEqual(cli._decision([a, b], [e]), "candidate")
        self.assertEqual(cli._decision([a, dict(b, count=2)], [e]), "review")
        self.assertEqual(cli._decision([dict(a, end=a["start"]+25), b], [e]), "review")
        self.assertEqual(cli._decision([a, b], [dict(e, gap=-31)]), "review")
        self.assertEqual(cli._decision([a, b], [dict(e, kind="skip")]), "ordinary")
        self.assertEqual(cli._decision([a, b], [dict(e, kind="skip", right="B")]), "review")

    def test_lattice_uses_same_panel_and_bounds(self):
        r = read(b"A"*140)
        legacy = dict(events=[dict(left="A", right="A", point=12, native=[30, 4])], donors=["A"], joins=[12], cost=9)
        fake = SimpleNamespace(solve=Mock(return_value=legacy))
        with patch.dict("sys.modules", {"recomb_eval.bp_lattice": fake}), patch.object(cli, "_lattice", True):
            self.walk.propose.return_value["blocks"] = []
            row = cli._work(({}, r, self.q))
        fake.solve.assert_called_once_with(b"T"*110, b"I"*110, self.walk.refs, ["A"], 9.)
        self.assertEqual(row["legacy"]["events"][0]["point"], 22)
        self.assertEqual(row["legacy"]["events"][0]["native"], [30, 4])
        self.assertEqual(row["decision"], "abstain")
        self.assertEqual(row["legacy"]["joins"], [22])
        self.assertEqual(row["selection"]["source"], "baseline")
        selected = cli.select_path(row, None)
        self.assertEqual((selected["source"], selected["events"]), ("lattice", row["legacy"]["events"]))

    def test_selection_fallbacks(self):
        residual = dict(kind="ordered", left="A", right="B")
        row = dict(events=[residual], blocks=[block(0, 30), block(40, 70, "B")],
                   strand="+", legacy={"donors": [], "events": []})
        for decision in ("ordinary", "review"):
            row["decision"] = decision
            for state in ("N", "U"):
                selected = cli.select_path(row, dict(state=state, strand="-"))
                self.assertEqual((selected["source"], selected["donors"], selected["events"]), ("baseline", [], []))
                self.assertFalse(selected["strand_conflict"])
        self.assertEqual(cli.select_path(row, None),
                         dict(source="abstain", topology="not_promoted", donors=[], events=[],
                              base_state=None, official_change=False, confidence=None, strand_conflict=False))

    def test_candidate_topologies_and_strand_conflict(self):
        edge = dict(kind="return", left="A", right="B")
        row = dict(decision="candidate", strand="+", blocks=[{"donor": d} for d in "ABA"],
                   events=[edge, dict(kind="skip", left="B", right="A")])
        self.assertEqual(cli.select_path(row, None)["topology"], "mixed")
        self.assertEqual(cli.select_path(dict(row, events=[edge]), None)["topology"], "cross_return")
        row["events"][0] = dict(edge, right="A")
        self.assertEqual(cli.select_path(row, None)["topology"], "reordered_or_combined")
        base = dict(state="D", strand="-", events=[dict(left="B", right="C", point=None, native=[2, 3])])
        selected = cli.select_path(row, base)
        self.assertTrue(selected["strand_conflict"])
        self.assertEqual((selected["source"], selected["topology"], selected["donors"]), ("baseline", "not_promoted", ["B", "C"]))
        self.assertEqual((selected["base_state"], selected["events"]), ("D", base["events"]))
        self.assertIsNot(selected["events"][0]["native"], base["events"][0]["native"])

    def test_main_streams_synchronized_rows(self):
        reads = [read(b"A"*140, rid) for rid in ("b", "a")]
        base = ''.join('{"id":"%s"}\n' % r.read_id for r in reads)
        qc = "id\troute\tstrand\tlo\thi\tread_length\tallow_location\n"
        qc += "".join(f"{r.read_id}\tstandard\t+\t0\t140\t140\tno\n" for r in reads)
        rows = []
        with patch.object(cli, "load_design_manifest", return_value=SimpleNamespace(constructs=[])), \
             patch.object(cli, "Walk", return_value=self.walk), patch.object(cli, "iter_fastq", return_value=reads), \
             patch.object(cli.cli, "_open", side_effect=[io.StringIO(base), io.StringIO(qc)]), \
             patch.object(cli.cli, "_out", return_value=nullcontext(rows.append)):
            cli.main("--manifest m --fastq f --base b --qc q --out o.gz".split())
        self.assertEqual([(r["id"], r["decision"]) for r in rows], [("b", "abstain"), ("a", "abstain")])
