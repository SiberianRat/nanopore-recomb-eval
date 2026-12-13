"""Independent fixtures for study plumbing. Run via unittest discovery in scripts/."""

import json
import random
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace

from recomb_eval.io_preprocess import FastqRead, iter_fastq
from recomb_eval.reference import construct

from mosaic_evidence import teacher_files, verified_delta, verify_comparators, verify_histories
from mosaic_evidence import validate_positive, verified_bounds
from mosaic_generate import canonical, digest, dump, file_hash, generate, load, revcomp, template
from mosaic_outputs import calls, read_truth, ranges, run
from mosaic_stats import measure, paired, representatives, reported_coverage_issue, upper
from mosaic_study import thresholds


class StudyTests(unittest.TestCase):
    def test_exact_zero_and_clustering(self):
        self.assertGreater(upper(0, 597, .05), .005)
        self.assertLess(upper(0, 598, .05), .005)
        self.assertEqual(len(representatives([("family", (str(i), 1)) for i in range(80)])), 1)
        self.assertEqual(paired([], .05), [-1, 1])

    def test_range_hole_and_order(self):
        self.assertEqual(ranges("1-2;5-6", 8), [[1, 2], [5, 6]])
        with self.assertRaises(ValueError):
            ranges("7-9", 8)
        t = dict(events=[dict(index=1, left="A", right="B", cut=3, location="junction_only",
                              equivalent_clean=[3, 3], equivalent_oriented=[[3, 3]])],
                 kind="switch", strand="-", pattern="J",
                 loss="none", error="clean", equals_panel_parent=False)
        event = dict(strand="-", left="A", right="B", location="junction_only",
                     ranges=[[1, 2], [5, 6]])
        p = dict(decision="detected", events={1: event})
        aliases = {"A": ["A"], "B": ["B"]}
        result, _, _ = measure({"r": t}, {"r": p}, aliases)
        self.assertEqual(result["coverage_assigned"], {"n": 0, "denominator": 1, "rate": 0.})
        event["strand"] = "+"
        result, _, _ = measure({"r": t}, {"r": p}, aliases)
        self.assertEqual((result["extra_events"], result["missing_events"]), (1, 1))

    def test_release_adapter(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dump(root/"study.json", {})
            reads = root/"reads.tsv"
            reads.write_text("read_id\tteacher_chimeric\tstructure_label\tstructure_parents\tstructure_strand\n"
                             "r\t0\trecombination_only\tA>B>A\t+\n")
            events = root/"events.tsv"
            events.write_text("read_id\tevent_index\tread_cut_ranges\tposition_strand\tstrand\n"
                              "r\t1\t2-3\t\t-\n"
                              "r\t2\t5\t-\t+\n")
            dump(root/"run.json", dict(role="v031", exit_code=0, split="blind",
                                       study=file_hash(root/"study.json"),
                                       reads=[reads.name, file_hash(reads)],
                                       events=[events.name, file_hash(events)]))
            t = {"r": {"length": 7}}
            release, _ = calls(root, root, "blind", "v031", t)
            teacher, _ = calls(root, root, "blind", "professor", t)
            e = release["r"]["events"][1]
            self.assertEqual((e["left"], e["right"], e["strand"]), ("A", "B", "-"))
            self.assertEqual(e["ranges"], [[2, 3]])
            self.assertEqual(release["r"]["events"][2]["strand"], "-")
            self.assertEqual(e["location"], "insufficient_evidence")
            self.assertEqual(teacher["r"]["decision"], "not_detected")
            with self.assertRaises(ValueError):
                calls(root, root, "train", "v031", t)

    def test_collections(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root/"panel.csv"
            rng = random.Random(987)
            seqs = ["".join(rng.choices("ACGT", k=150)) for _ in range(12)]
            manifest.write_text("construct_id,full_seq\n"+"".join(
                f"P{i},{seq}\n" for i, seq in enumerate(seqs)), encoding="ascii")
            reject = root/"exclude.txt"
            reject.write_text(revcomp(seqs[0].encode()).decode()+"\n")
            out = root/"study"
            def duplicate_outside(donors, pattern, kind, loss, rng):
                if kind == "outside":
                    return b"A"*150, [], None
                return template(donors, pattern, kind, loss, rng)
            with patch("mosaic_generate.template", side_effect=duplicate_outside):
                generate(SimpleNamespace(manifest=manifest, out=out, seed=5, split_points=None,
                                         blocks=2, rounds=1, replicas=2, cluster_distance=.03,
                                         train_empirical=None, blind_empirical=None,
                                         empirical_limit=3, exclude=[reject]))
            train, _ = read_truth(out, "train")
            blind, meta = read_truth(out, "blind")
            def hashes(rows):
                return {t["clean_hash"] for t in rows.values()}
            self.assertFalse(hashes(train) & hashes(blind))
            self.assertNotIn(canonical(seqs[0].encode()), hashes(train) | hashes(blind))
            self.assertEqual({len(t["events"]) for t in blind.values()}, {0, 1, 2, 3})
            for split, rows in (("train", train), ("blind", blind)):
                blocks = meta["splits"][split]["blocks"]
                self.assertEqual(len(blocks), 2)
                owners = {}
                for t in rows.values():
                    self.assertEqual(owners.setdefault(t["clean_hash"], t["block"]), t["block"])
                if split == "train":
                    self.assertGreater(meta["splits"][split]["skipped"]["cross_block_draw"], 0)
                lines = (out/split/"reads.fastq").read_bytes().splitlines()
                self.assertEqual(len(lines), 4*len(rows))
                for i in range(0, len(lines), 4):
                    t = rows[lines[i][1:].decode()]
                    self.assertEqual(len(lines[i+1]), len(lines[i+3]))
                    for e in t["events"]:
                        q = e["cut"]
                        self.assertEqual(e["raw_cut"], q if t["strand"] == "+" else len(lines[i+1])-q)
            json.dumps(meta, allow_nan=False)

    def test_runner_gives_caller_a_fresh_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"blind").mkdir()
            fastq = root/"blind"/"reads.fastq"
            fastq.write_bytes(b"@r\nACGT\n+\nIIII\n")
            manifest = root/"panel.csv"
            manifest.write_text("construct_id,full_seq\nA,ACGT\n", encoding="ascii")
            dump(root/"study.json", {"manifest": file_hash(manifest),
                                     "splits": {"blind": {"fastq": file_hash(fastq)}}})
            caller = root/"caller.py"
            caller.write_text(
                "from pathlib import Path\n"
                "import sys\n"
                "manifest, fastq, out = map(Path, sys.argv[1:4])\n"
                "assert manifest.is_file() and fastq.is_file()\n"
                "out.mkdir()\n"
                "(out/'reads.tsv').write_text('id\\tswitch_detection\\nr\\tdetected\\n')\n"
                "(out/'events.tsv').write_text('id\\tindex\\tcandidate_read_cut_ranges"
                "\\tread_cut_ranges\\nr\\t1\\t\\t2-3\\n')\n",
                encoding="ascii")
            out = root/"run"
            run(SimpleNamespace(study=root, out=out, manifest=manifest, role="baseline",
                                split="blind", calibration=None, source=[caller],
                                argv=[sys.executable, str(caller), "{manifest}", "{reads}", "{out}",
                                      "--teacher-ref", str(manifest), "--teacher-fragments", str(manifest)],
                                read_table="reads.tsv", event_table="events.tsv"))
            record = load(out/"run.json")
            for key in ("reads", "events"):
                rel = f"pred/{key}.tsv"
                self.assertEqual(record[key], [rel, file_hash(out/rel)])
            self.assertTrue((out/"stdout.log").is_file())
            self.assertTrue((out/"stderr.log").is_file())
            data, _ = calls(out, root, "blind", "baseline", {"r": {"length": 4}})
            self.assertEqual(data["r"]["events"][1]["ranges"], [])

    def test_fragment_manifest_and_historical_orientation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rng = random.Random(42)
            seqs = [bytes(rng.choices(b"ACGT", k=150)) for _ in range(8)]
            manifest = root/"panel.tsv"
            rows = ["construct_id\tfragment_index\tfragment_seq\toverlap_bp"]
            for parent, seq in enumerate(seqs):
                for slot in range(15):
                    overlap = 2 if slot else 0
                    fragment = seq[10*slot-overlap:10*(slot+1)].decode("ascii")
                    rows.append(f"P{parent}\t{slot+1}\t{fragment}\t{overlap}")
            manifest.write_text("\n".join(rows)+"\n", encoding="ascii")
            # Each stored hash is deliberately the noncanonical orientation.
            reject = root/"history.txt"
            reject.write_text("".join(digest(max(s, revcomp(s)))+"\n" for s in seqs),
                              encoding="ascii")
            controls = root/"controls.fastq"
            controls.write_bytes(b"".join(b"@p%d\n" % i + s + b"\n+\n" + b"I"*len(s) + b"\n"
                                          for i, s in enumerate(seqs)))
            out = root/"study"
            options = SimpleNamespace(manifest=manifest, out=out, seed=9, split_points=None,
                                     blocks=1, rounds=1, replicas=1, cluster_distance=.03,
                                     train_empirical=controls, blind_empirical=None,
                                     empirical_limit=len(seqs), exclude=[reject])
            generate(options)
            rejected = {canonical(s) for s in seqs}
            for split in ("train", "blind"):
                truth, meta = read_truth(out, split)
                self.assertTrue(truth)
                self.assertTrue(rejected.isdisjoint(t["clean_hash"] for t in truth.values()))
                self.assertGreater(meta["splits"][split]["skipped"]["intact"], 0)
                reads = list(iter_fastq(out/split/"reads.fastq"))
                self.assertEqual({r.read_id for r in reads}, set(truth))
                for read in reads:
                    self.assertIsInstance(read, FastqRead)
                    self.assertEqual(read.raw_length, truth[read.read_id]["length"])
            self.assertGreater(meta["splits"]["train"]["empirical_counts"]["accepted"], 0)
            options.out, options.reuse_intact_controls = root/"reuse", True
            generate(options)
            hashes = []
            for split in ("train", "blind"):
                rows, meta = read_truth(options.out, split)
                hashes.append({t["clean_hash"] for t in rows.values()})
                reused = [t for t in rows.values() if t["clean_hash"] in rejected]
                self.assertGreater(len(reused), 0)
                self.assertTrue(all(t["reused_intact_control"] and t["kind"] == "intact" for t in reused))
                double = next(t for t in rows.values() if t["kind"] == "multi_deletion")
                self.assertEqual((len(double["donors"]), double["events"]), (1, []))
                self.assertLess(double["deletions"][0][1], double["deletions"][1][0])
                self.assertEqual(meta["splits"][split]["reused_intact_reads"], len(reused))
            self.assertTrue(hashes[0].isdisjoint(hashes[1]))

    def test_loss_anchors_and_distances(self):
        donors = [construct(name, [base*20]*15) for name, base in (("a", b"A"), ("b", b"C"))]
        for seed in range(80):
            for loss in ("near", "remote"):
                result = template(donors, "J", "switch", loss, random.Random(seed))
                if result is None:
                    self.assertEqual(loss, "near")
                    continue
                seq, events, (x, y) = result
                n = len(seq)+y-x
                self.assertGreaterEqual(min(x, n-y), min(40, n//6))
                q = events[0]["clean_cut"]
                if loss == "near":
                    self.assertTrue(x < q < y)
                else:
                    width = y-x
                    expected = max(max(p-q, q-p-width) for p in range(40, n-width-40+1))
                    self.assertEqual(max(x-q, q-y), expected)
                    self.assertGreater(expected, 0)

    def test_calibration_support_and_domain(self):
        for a, b in ((-3.8, 24.), (2., 8.), (8., 2.), (0., 0.), (-100., 100.), (101., -101.)):
            config, reasons, _ = thresholds(dict(intact=[a], deletion=[a], switch=[b]), .05)
            lo, hi = config["delta_negative"], config["delta_positive"]
            self.assertTrue(-100 <= lo <= 0 <= hi <= 100 and lo < hi)
            self.assertEqual(config["tolerance"], .25)
            if a == -3.8:
                self.assertEqual((lo, hi), (-1., 2.))
            if 0 <= a < 100:
                self.assertGreater(hi, a)
            if a > 100:
                self.assertTrue(reasons)
        _, reasons, _ = thresholds(dict(deletion=[-3], switch=[12]), .05)
        self.assertIn("intact_unscored", reasons)
        row = dict(c0="7", c1="4", delta="3", search_status="complete")
        self.assertEqual(verified_delta(row), 3)
        self.assertIsNone(verified_delta(dict(row, search_status="best_effort")))
        self.assertIsNone(verified_delta(dict(row, c1="")))
        with self.assertRaises(ValueError):
            verified_delta(dict(row, delta="2"))

    def test_bounded_negative_veto(self):
        from mosaic_stats import score_support
        pred = dict(search="resource_capped", c0="9")
        diag = dict(c1_upper_bound=7, delta_lower_bound=2)
        self.assertEqual(verified_bounds(pred, {"delta_lower_bound": 2}), {})
        with self.assertRaises(ValueError):
            verified_bounds(pred, dict(diag, c1_upper_bound=8))
        pred["delta_bounds"] = verified_bounds(pred, diag)
        t = dict(kind="deletion", error="low", events=[])
        support, blockers = score_support({"r": t}, {"r": pred}, -1, 2)
        self.assertEqual(support["deletion/low"]["bounded"], 1)
        self.assertEqual(blockers, ["deletion_all_abstained", "deletion_bounded_negative_at_positive"])

    def test_history_fingerprint_count_and_coordinates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root/"hypotheses.jsonl"
            def signed(histories):
                path.write_text(json.dumps(dict(id="r", hypotheses=histories))+"\n")
                return {"hypotheses": [path.name, file_hash(path)]}
            joint = dict(parents=["A", "B"], events=[{"read_cut": 2}], losses=[])
            good = signed([joint])
            event = dict(left="A", right="B", ranges=[[1, 2]], location="interior_only", strand="+")
            pred = dict(decision="detected", bounds=(1, 1), events={1: event}, strand="+", search="complete")
            def check(info, **changes):
                verify_histories(root, info, {"r": dict(pred, **changes)}, {"r": {"length": 6}}, ranges)
            check(good)
            for fields in (dict(bounds=(2, 2)), dict(events={}), dict(events={1: event, 3: event})):
                with self.assertRaises(ValueError):
                    check(good, **fields)
            with self.assertRaises(ValueError):
                check(good, events={1: dict(event, ranges=[[3, 4]])})
            check(good, bounds=(1, None), events={}, search="censored")
            with self.assertRaises(ValueError):
                check(good, bounds=(1, None), events={})
            bad = signed([{}])
            for info in (good, bad):
                with self.assertRaises(ValueError):
                    check(info)
            check(signed([dict(joint, events=[{"censored": True}])]),
                  events={1: dict(event, location="insufficient_evidence", ranges=[])})

    def test_unfixed_censored_loss_at_switch(self):
        event = dict(read_cut=4, read_cut_role="loss_join_only", kind="unknown",
                     position_source="censored_loss_at_switch")
        history = dict(parents=["P", "Q"], events=[event], losses=[])
        pred = dict(bounds=(1, None), events={}, search="censored")
        validate_positive(pred, [history], 10, ranges)
        with self.assertRaises(ValueError):
            validate_positive(pred, [history], 3, ranges)

    def test_mixed_loss_join_histories(self):
        join = dict(read_cut=4, read_cut_role="loss_join_only", kind="unknown",
                    position_source="loss_at_switch", left_parent="P", right_parent="Q")
        loss = dict(segment=1, parent="P", read_cut=4, native_start=6, native_end=9)
        ordinary = dict(read_cut=3)
        call = dict(left="P", right="Q", strand="+", ranges=[[2, 3], [5, 6]],
                    location="insufficient_evidence", source="loss_at_switch+noisy_joint_alignment")

        def check(event=join, witness=loss, peer=ordinary, counted=call):
            first = dict(parents=["P", "Q"], events=[peer], losses=[loss])
            second = dict(parents=["P", "Q"], events=[event], losses=[witness])
            pred = dict(bounds=(1, 1), events={1: counted}, search="complete", strand="+")
            validate_positive(pred, [first, second], 10, ranges)

        check()
        check(witness=dict(loss, segment=2, parent="Q"))
        check(peer=dict(join, position_source="censored_loss_at_switch"))
        ambiguous = dict(call, left="", right="", source="censored_ambiguous_donor_pairs")
        check(counted=ambiguous)
        with self.assertRaises(ValueError):
            check(counted=dict(ambiguous, strand="-"))
        with self.assertRaises(ValueError):
            check(counted=dict(ambiguous, right="Q"))
        for changes in (dict(kind="junction"), dict(position_source="noisy_joint_alignment"),
                        dict(q=5), dict(candidate_read_cut_ranges=[[3, 4]]),
                        dict(read_cut=None), dict(read_cut=11)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                check(event=dict(join, **changes))
        for changes in (dict(segment=2), dict(parent="Q"), dict(read_cut=3), dict(native_end=6)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                check(witness=dict(loss, **changes))
        for changes in (dict(location="junction_only"), dict(left="X", source="censored"),
                        dict(strand="-", source="censored")):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                check(counted=dict(call, **changes))
        with self.assertRaises(ValueError):
            check(peer=dict(read_cut=4, censored=True))

    def test_reported_and_equivalence_coverage(self):
        event = dict(index=1, left="A", right="B", cut=3, location="interior_only",
                     equivalent_clean=[2, 4], equivalent_oriented=[[2, 4]])
        truth = dict(events=[event], kind="switch", strand="+", pattern="I", loss="none",
                     error="clean", equals_panel_parent=False)
        call = dict(strand="+", left="A", right="B", location="interior_only", ranges=[[3, 3]])
        rows = {"r": truth, "p": dict(truth, equals_panel_parent=True)}
        def assess(events):
            return measure(rows, {"r": dict(decision="detected", events=events)},
                           {"A": ["A"], "B": ["B"]})[0]
        old = assess({1: dict(call, ranges=[[2, 4]])})
        new = assess({1: call, 2: call})
        self.assertEqual(new["sensitivity"]["rate"], .5)
        self.assertEqual(new["observable_sensitivity"]["rate"], 1.)
        self.assertEqual(old["complete_equivalence_coverage"]["rate"], 1.)
        self.assertEqual(new["complete_equivalence_coverage"]["rate"], 0.)
        self.assertEqual(new["coverage_assigned"]["rate"], 1.)
        self.assertEqual(new["coverage_all_reported"]["rate"], .5)
        self.assertTrue(reported_coverage_issue(new["coverage_all_reported"], old["coverage_all_reported"]))

    def test_comparator_inputs_and_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp)/"teacher"
            f.write_bytes(b"first")
            args = ["--teacher-ref="+str(f), "--teacher-fragments", str(f)]
            hashes = teacher_files(args)
            methods = {k: dict(source=k, teacher_files=hashes,
                               build=dict(verified=True, caller=k, teacher="teacher"))
                       for k in ("mosaic", "baseline", "v031")}
            self.assertTrue(verify_comparators(methods))
            f.write_bytes(b"second")
            methods["baseline"]["teacher_files"] = teacher_files(args)
            with self.assertRaises(ValueError):
                verify_comparators(methods)
            methods["baseline"]["teacher_files"] = hashes
            methods["baseline"]["build"] = methods["v031"]["build"]
            with self.assertRaises(ValueError):
                verify_comparators(methods)
