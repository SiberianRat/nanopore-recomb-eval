import gzip
import json
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from recomb_eval import bp_bridge as bridge


def missing(left, right):
    return dict(left=left, right=right, native=None, point=None,
                call="U", source="none", ranges=[])


class BridgeTest(unittest.TestCase):
    def setUp(self):
        rng = random.Random(2718)
        self.refs = {}
        for name in "ABC":
            seq = bytes(rng.choice(b"ACGT") for _ in range(128))
            self.refs[name] = SimpleNamespace(construct_id=name, full_seq=seq, split_coords=((0, 128),))
        self.engine = bridge.BreakpointBridge(self.refs.values())

    def exercise(self, chain, points, old, strand="+", joins=(), cost=1., shift=0, mask=False, mass=0.99,
                 resolved=False, third_marker=False, diagnostics=None):
        bounds = [0, *points, 128]
        seq = b"".join(self.refs[n].full_seq[a:b] for n, a, b in zip(chain, bounds, bounds[1:]))
        q = bytes(39 + i % 34 for i in range(128))
        events = [dict(left=l, right=r, point=p, native=[p, p])
                  for l, r, p in zip(chain, chain[1:], points)]
        path = dict(donors=list(chain), events=events, joins=list(joins), cost=cost)
        second = dict(path, events=[dict(e, point=e["point"] + shift) for e in events])
        if mask:
            seq = seq[:points[0]] + b"N" * (points[1] - points[0]) + seq[points[1]:]
        if third_marker:
            a, b = points[0] - 6, points[0] + 6
            seq = seq[:a] + self.refs["C"].full_seq[a:b] + seq[b:]
        raw = seq if strand == "+" else seq.translate(bytes.maketrans(b"ACGT", b"TGCA"))[::-1]
        read = SimpleNamespace(read_id=b"id", sequence=raw, quality=q if strand == "+" else q[::-1])
        base = dict(id="id", state="D", strand=strand, events=old,
                    path_diagnostics=dict(donors=diagnostics or (["B"] if mask else [])))
        def infer(observed, quality, refs, hit, gaps):
            self.assertEqual((observed, quality), (seq, q))
            self.assertEqual(list(gaps), sorted(joins))
            for event in events:
                p = event["point"]
                if hit["a"] < p < hit["b"] and bridge._pair(event) == bridge._pair(hit):
                    return dict(point=p, native=[p, p], ranges=[[p - 1, p + 1]],
                                mass=mass, reason="localized_split")
            return None

        with patch.object(bridge, "_solve", side_effect=[path, second]) as solve, \
                patch.object(bridge, "_infer", side_effect=infer):
            method = self.engine.row3 if resolved else self.engine.row
            rows = method(base, read)
        self.assertEqual([c.args[-1] for c in solve.call_args_list], [9., 12.])
        for call in solve.call_args_list:
            self.assertEqual(call.args[:2], (seq, q))
        return rows

    def test_shortcut(self):
        j, l = self.exercise("ABC", [36, 80], [missing("A", "C")])
        self.assertEqual(j["events"], [dict(missing(a, b), reason="joint_path") for a, b in ("AB", "BC")])
        self.assertEqual(j["bridge"]["proposed"], [0, 1])
        self.assertEqual([e["point"] for e in l["events"]], [36, 80])
        self.assertTrue(all(e["call"] == "U" and e["source"] == "bridge" for e in l["events"]))

    def test_repeated_directions_and_reverse_quality(self):
        e = dict(missing("A", "B"), point=31, native=[31, 31], source="old", retained=17)
        j, l = self.exercise("ABAB", [30, 64, 96], [e], strand="-")
        self.assertEqual(j["bridge"]["donors"], list("ABAB"))
        self.assertEqual(j["bridge"]["proposed"], [1, 2])
        self.assertEqual(l["events"][0], e)
        self.assertEqual([v["point"] for v in l["events"]], [31, 64, 96])
        self.assertEqual(l["events"][2]["raw_ranges"], [[31, 33]])

    def test_unchanged_path_and_existing_ranges(self):
        old = [dict(missing("A", "B"), metadata=7), dict(missing("B", "A"), ranges=[[83, 83]])]
        j, l = self.exercise("ABA", [40, 83], old)
        self.assertEqual(j["events"], old)
        self.assertEqual((l["events"][0]["point"], l["events"][0]["metadata"]), (40, 7))
        self.assertEqual(l["events"][1], old[1])

    def test_ambiguous_repeat(self):
        old = [missing("A", "B")]
        j, l = self.exercise("ABAB", [30, 64, 96], old)
        self.assertEqual(j["events"], old)
        self.assertEqual(l["events"], old)

    def test_vetoes(self):
        for kwargs in (dict(joins=[41]), dict(mask=True), dict(shift=7), dict(cost=float("inf"))):
            with self.subTest(kwargs=kwargs):
                old = [missing("A", "C")]
                j, l = self.exercise("ABC", [36, 80], old, **kwargs)
                self.assertEqual(j["events"], old)
                self.assertEqual(l["events"], old)

    def test_protected_j(self):
        e = dict(missing("A", "B"), call="J", point=36, native=[36, 36])
        j, l = self.exercise("ABC", [36, 80], [e])
        self.assertEqual(j["events"], [e])
        self.assertEqual(l["events"], [e])

    def test_low_local_mass(self):
        j, l = self.exercise("ABC", [36, 80], [missing("A", "C")], mass=.90)
        self.assertEqual(j["bridge"]["status"], "edited")
        self.assertEqual(l["events"], j["events"])

    def test_resolved_located_shortcut_keeps_original_audit_record(self):
        for call in ("I", "B"):
            with self.subTest(call=call):
                old = dict(missing("A", "C"), call=call, point=53, native=[51, 54],
                           ranges=[[52, 54]], raw_ranges=[[74, 76]], details={"rank": 3})
                j, l, r = self.exercise("ABC", [36, 80], [old], strand="-", resolved=True)
                self.assertEqual(j["events"], [old])
                self.assertEqual(l["events"], [old])
                self.assertEqual(r["bridge"]["superseded"], [old])
                self.assertEqual(r["bridge"]["rough_points"], [36, 80])
                self.assertEqual(r["bridge"]["proposed"], [0, 1])
                self.assertEqual([m["donor"] for m in r["bridge"]["markers"]], list("ABC"))
                self.assertTrue(all(m["unique_bp"] >= 11 for m in r["bridge"]["markers"]))
                self.assertEqual([e["point"] for e in r["events"]], [36, 80])
                self.assertTrue(all(e["call"] == "U" for e in r["events"]))

    def test_resolved_protects_j_and_requires_supported_compatible_span(self):
        for changes, kwargs in ((dict(call="J"), {}), (dict(point=110), {}),
                                ({}, dict(mask=True)), ({}, dict(shift=7))):
            with self.subTest(changes=changes, kwargs=kwargs):
                event = dict(missing("A", "C"), point=55, native=[55, 55], call="I")
                event.update(changes)
                _, l, r = self.exercise("ABC", [36, 80], [event], resolved=True, **kwargs)
                self.assertEqual(r, l)
                self.assertEqual(r["events"], [event])

    def test_resolved_repeated_pair_assignment(self):
        old = missing("A", "B")
        _, l, r = self.exercise("ABAB", [30, 64, 96], [old], resolved=True)
        self.assertEqual(l["events"], [old])
        self.assertEqual(r["events"][0], old)
        self.assertEqual(r["bridge"]["proposed"], [1, 2])
        located = dict(old, point=91, native=[89, 90], ranges=[[90, 92]], call="B")
        _, l, r = self.exercise("ABAB", [30, 64, 96], [located], resolved=True, diagnostics=["C"])
        self.assertEqual(l["events"], [located])
        self.assertEqual(r["events"][2], located)
        self.assertEqual(r["bridge"]["proposed"], [0, 1])
        self.assertEqual(r["bridge"]["superseded"], [])

    def test_resolved_topology_at_deletion(self):
        old = [dict(missing("A", "C"), call="I", point=55, native=[55, 55])]
        _, l, r = self.exercise("ABC", [36, 80], old, joins=[38], resolved=True)
        self.assertEqual(l["events"], old)
        self.assertEqual(r["bridge"]["rough_points"], [36, 80])
        self.assertEqual([e["point"] for e in r["events"]], [None, 80])
        self.assertEqual(r["events"][0]["ranges"], [])

    def test_join_clearance_for_existing_and_new_empty_events(self):
        for gap in (44, 45, 47, 48):
            with self.subTest(gap=gap):
                expected = 36 if gap == 48 else None
                _, l = self.exercise("AB", [36], [missing("A", "B")], joins=[gap])
                self.assertEqual(l["events"][0]["point"], expected)
                _, l, r = self.exercise("ABC", [36, 80], [missing("A", "C")],
                                        joins=[gap], resolved=True)
                for row in (l, r):
                    self.assertEqual(row["events"][0]["point"], expected)
                    self.assertEqual(row["events"][1]["point"], 80)

    def test_third_donor_veto_for_both_kinds_of_fill(self):
        old = [missing("A", "B")]
        _, l = self.exercise("AB", [36], old, third_marker=True)
        self.assertEqual(l["events"], old)
        _, l, r = self.exercise("ABA", [36, 80], [], third_marker=True, resolved=True)
        self.assertEqual([e["point"] for e in l["events"]], [None, 80])
        self.assertEqual(r["events"], l["events"])

    def test_cli_cleanup_and_exclusive_creation(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            args = SimpleNamespace(manifest=d / "m", fastq=d / "f", base=d / "b.gz", workers=1,
                                   penalties=(9., 12.), joint=d / "j", localized=d / "l")
            row = dict(id="dup", state="S", strand="+", events=[])
            with gzip.open(args.base, "wt") as f:
                f.write((json.dumps(row) + "\n") * 2)
            read = SimpleNamespace(read_id=b"dup", sequence=b"A", quality=b"I")
            with patch("recomb_eval.reference.load_design_manifest", return_value=SimpleNamespace(constructs=[])), \
                    patch("recomb_eval.io_preprocess.iter_fastq", return_value=[read, read]):
                with self.assertRaisesRegex(ValueError, "duplicate"):
                    bridge.run(args)
                self.assertFalse(args.joint.exists() or args.localized.exists())
                args.localized.write_bytes(b"existing")
                with self.assertRaises(FileExistsError):
                    bridge.run(args)
                self.assertFalse(args.joint.exists())
                self.assertEqual(args.localized.read_bytes(), b"existing")

                args.localized.unlink()
                args.resolved = d / "r.gz"
                args.resolved.write_bytes(b"third exists")
                with self.assertRaises(FileExistsError):
                    bridge.run(args)
                self.assertFalse(args.joint.exists() or args.localized.exists())
                self.assertEqual(args.resolved.read_bytes(), b"third exists")
                args.resolved.unlink()
                with self.assertRaisesRegex(ValueError, "duplicate"):
                    bridge.run(args)
                self.assertFalse(any(p.exists() for p in (args.joint, args.localized, args.resolved)))
                with gzip.open(args.base, "wt") as f:
                    f.write(json.dumps(row) + "\n" + json.dumps(dict(row, id="next")) + "\n")
                with patch("recomb_eval.io_preprocess.iter_fastq", return_value=[read, SimpleNamespace(
                        read_id=b"next", sequence=b"T", quality=b"I")]):
                    bridge.run(args)
                with gzip.open(args.resolved, "rt") as f:
                    self.assertEqual([json.loads(line)["id"] for line in f], ["dup", "next"])

if __name__ == "__main__":
    unittest.main()
