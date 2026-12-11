"""Synthetic assembly pools. Run with the project Python and unittest discovery."""

from __future__ import annotations

from collections import Counter
from contextlib import redirect_stderr
import csv
from dataclasses import replace
import gzip
import importlib.util
from io import StringIO
import itertools
import json
import math
import os
from os.path import join
import random
import subprocess
import sys
import tempfile
from time import perf_counter
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from recomb_eval import plotting
from recomb_eval.cli import main, run
from recomb_eval.deconvolution import (
    EditMixture,
    _visits,
    bootstrap_confidence_intervals,
    deconvolve_base_error_free_rate,
    run_em_deconvolution,
)
from recomb_eval.error_model import (
    calibrate_from_control,
    default_error_model,
    load_error_model,
    poisson,
    save_error_model,
)
from recomb_eval.io_preprocess import FastqRead, iter_fastq, preprocess, revcomp
from recomb_eval.likelihood_hmm import (
    CandidateIndex,
    alignment_features,
    cache_evidence,
    forward_backward,
    transitions,
    valid_log_priors,
    weights,
)
from recomb_eval.reference import (
    build_reference_set,
    construct,
    discover_denovo_references,
    load_design_manifest,
)


def write_text(path, value):
    with open(path, "w", encoding="utf-8") as stream:
        stream.write(value)


def read_text(path):
    with open(path, encoding="utf-8") as stream:
        return stream.read()


def run_dashboard(*args):
    script = join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                  "scripts", "plot_assembly_dashboard.py")
    subprocess.run([sys.executable, "-B", script, *args], check=True)


def sequence(rng, n):
    return bytes(rng.choices(b"ACGT", k=n))


def read(name, seq):
    return FastqRead(str(name), seq, b":" * len(seq), 25.0, raw_length=len(seq))


def errors(seq, count, rng, indels=True):
    positions = rng.sample(range(len(seq)), count)
    data = bytearray(seq)
    for i in sorted(positions, reverse=True):
        draw = rng.random() if indels else 0.0
        if draw < 0.42:
            data[i] = rng.choice([b for b in b"ACGT" if b != data[i]])
        elif draw < 0.64:
            data.insert(i, rng.choice(b"ACGT"))
        else:
            del data[i]
    return bytes(data)


def fastq(path, records):
    with (gzip.open if os.fspath(path).endswith(".gz") else open)(path, "wb") as out:
        for r in records:
            out.write(
                b"@"
                + r.read_id.encode()
                + b" qs:f:25\n"
                + r.sequence
                + b"\n+\n"
                + r.quality
                + b"\n"
            )


def stratified_draw(pmf, n, rng):
    cdf = np.cumsum(pmf) / sum(pmf)
    draws = [int(np.searchsorted(cdf, (i + rng.random()) / n)) for i in range(n)]
    rng.shuffle(draws)
    return draws


class RecombEvalTests(unittest.TestCase):
    def test_all_candidate_emissions_match_direct_alignments(self):
        rng = random.Random(231)
        model = default_error_model()
        for length in (45, 300):
            with self.subTest(length=length):
                fragments = [sequence(rng, length) for _ in range(17)]
                pairs = list(itertools.product(fragments, fragments[:4]))
                pairs.append(pairs[0])  # Separate design ID, identical construct.
                refs = build_reference_set("design", [
                    construct(str(i), pair) for i, pair in enumerate(pairs)
                ])
                left, right = pairs[0]
                mid = length // 2
                seq = left[:mid] + b"GG" + left[mid:] + right[:mid] + right[mid + 2:]
                # Exercise Q-bin boundaries and, in long mode, a match count above 255.
                pattern = (42, 43, 48, 53, 58, 63)
                quality = bytes(pattern[i % 6] if i % length < 30 else 63 for i in range(len(seq)))
                record = replace(read("indels", seq), quality=quality)
                index = CandidateIndex(refs)
                with patch("recomb_eval.likelihood_hmm.alignment_features",
                           wraps=alignment_features) as align:
                    evidence = index.evaluate(record)
                self.assertEqual(align.call_count, 17 + 4)
                self.assertEqual(evidence.active, tuple(range(len(pairs))))
                actual, null = evidence.emissions(model)

                # Use the original manifest sequences in column order, independent
                # of the index's unique-fragment table and feature-row offsets.
                short = length < 80
                bins = np.array([sum(q >= edge for edge in (43, 48, 53, 58, 63))
                                 for q in quality])
                expected = np.empty((2, len(pairs)))
                for slot in range(2):
                    pad = 15 if short else 0
                    a = max(0, slot * length - pad)
                    b = min(len(seq), (slot + 1) * length + pad)
                    for i, pair in enumerate(pairs):
                        features = alignment_features(pair[slot], seq[a:b], bins[a:b], short)
                        expected[slot, i] = features @ weights(model)
                        if i == 0:
                            self.assertGreater(features[12:14].sum(), 0)
                np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10)
                p = model.total_error_rate
                expected_null = len(seq) * (.85 * math.log1p(-p) + .15 * math.log(p / 3))
                self.assertAlmostEqual(null, expected_null)

    def test_process_evidence_shares_parent_layout_and_preserves_read_order(self):
        rng = random.Random(232)
        parts = [sequence(rng, 40) for _ in range(3)]
        refs = build_reference_set("design", [construct(str(i), (part, parts[0]))
                                               for i, part in enumerate(parts)])
        records = [read(i, parts[i % 3] + parts[0][:40 - i]) for i in range(33)]
        serial = cache_evidence(records, refs)
        parallel = cache_evidence(records, refs, workers=2)
        for results in (serial, parallel):
            self.assertTrue(all(e.active is results[0].active for e in results))
            self.assertTrue(all(e.lookup is results[0].lookup for e in results))
            self.assertFalse(results[0].lookup.flags.writeable)
        for a, b in zip(serial, parallel, strict=True):
            self.assertEqual(a.length, b.length)
            self.assertEqual(a.active, b.active)
            np.testing.assert_array_equal(a.lookup, b.lookup)
            np.testing.assert_array_equal(a.features, b.features)

    def test_cli_posterior_read_scope(self):
        rng = random.Random(12)
        a, b = (sequence(rng, 80) for _ in range(2))
        records = [a, b, a, b, a[:40] + b[40:], a[:20]]
        cases = (
            ("default", [], "posterior", 20_000, 5),
            ("full", ["--analysis-mode", "full"], "full", 0, 5),
            ("legacy_full", ["--max-reads", "0"], "full", 0, 5),
            ("legacy_sample", ["--max-reads", "2"], "posterior", 2, 2),
            ("sample", ["--analysis-mode", "posterior", "--max-reads", "2"], "posterior", 2, 2),
            ("full_zero", ["--analysis-mode", "full", "--max-reads", "0"], "full", 0, 5),
        )
        with tempfile.TemporaryDirectory() as root:
            targets = join(root, "targets.fasta")
            reads = join(root, "reads.fastq")
            write_text(targets, f">a\n{a.decode()}\n>b\n{b.decode()}\n")
            fastq(reads, [read(i, seq) for i, seq in enumerate(records)])
            script = join(os.path.dirname(__file__), "..", "scripts", "run_recomb_eval.py")
            command = [
                sys.executable, "-B", script,
                "--mode", "design", "--design", targets, "--fastq", reads,
                "--split-points", "40", "--min-len", "60", "--max-len", "100",
                "--workers", "1", "--bootstrap", "3",
            ]
            summaries = {}
            calls = {}
            for label, options, mode, cap, analyzed in cases:
                with self.subTest(label=label):
                    out = join(root, label)
                    proc = subprocess.run(
                        [*command, "--out-dir", out, *options], capture_output=True, text=True
                    )
                    self.assertEqual(proc.returncode, 0, proc.stderr)
                    summary = json.loads(read_text(join(out, "recomb_eval_summary.json")))
                    summaries[label] = summary
                    self.assertEqual(summary["parameters"]["analysis_mode"], mode)
                    self.assertEqual(summary["parameters"]["max_reads"], cap)
                    self.assertEqual(summary["preprocessing"]["total_pass_reads"], 6)
                    self.assertEqual(summary["preprocessing"]["full_length_oriented_reads"], 5)
                    self.assertEqual(summary["preprocessing"]["sampled_reads"], analyzed)
                    report = read_text(join(out, "recomb_eval_report.md"))
                    self.assertIn(f"used {analyzed} of 5 eligible full-length reads", report)
                    if mode == "full":
                        method = "Full mode infers posterior probabilities"
                    else:
                        method = "sample stratified by FASTQ file"
                    self.assertIn(method, report)
                    with gzip.open(join(out, "per_read_calls.tsv.gz"), "rt") as stream:
                        calls[label] = stream.readlines()
                    self.assertEqual(len(calls[label]), analyzed + 1)

            self.assertEqual(summaries["full"]["metrics"], summaries["legacy_full"]["metrics"])
            self.assertEqual(calls["full"], calls["legacy_full"])

            # Old programmatic callers supply a cap without an analysis mode.
            legacy_args = SimpleNamespace(**summaries["legacy_full"]["parameters"])
            del legacy_args.analysis_mode
            legacy_args.out_dir = join(root, "programmatic")
            result = run(legacy_args)
            self.assertEqual(result["parameters"]["analysis_mode"], "full")
            self.assertEqual(result["parameters"]["max_reads"], 0)
            self.assertEqual(result["metrics"], summaries["full"]["metrics"])
            self.assertFalse(hasattr(legacy_args, "analysis_mode"))

    def test_cli_rejects_invalid_read_scope_before_io(self):
        cases = (
            (["--analysis-mode", "full", "--max-reads", "1"], "full requires --max-reads 0"),
            (
                ["--analysis-mode", "posterior", "--max-reads", "0"],
                "posterior requires a positive --max-reads",
            ),
            (["--max-reads", "-1"], "--max-reads must be zero or a positive integer"),
            (["--max-reads", "two"], "argument --max-reads: invalid int value"),
            (["--analysis-mode", "invalid"], "argument --analysis-mode: invalid choice"),
        )
        with tempfile.TemporaryDirectory() as root:
            out = join(root, "out")
            args = [
                "--mode", "design", "--design", join(root, "absent.fasta"),
                "--fastq", join(root, "absent.fastq"), "--out-dir", out,
            ]
            for options, message in cases:
                with self.subTest(options=options), redirect_stderr(StringIO()) as stderr:
                    with self.assertRaises(SystemExit) as raised:
                        main([*args, *options])
                    self.assertEqual(raised.exception.code, 2)
                    self.assertIn(message, stderr.getvalue())
                    self.assertFalse(os.path.exists(out))

    def test_short_15_fragment_design_mode(self):
        rng = random.Random(1052)
        lengths = [48, 49, 50, 51] * 3 + [49, 50, 51]
        # Vary the third base at 80% of fourfold-degenerate codons. Expected
        # pairwise DNA divergence is 0.8 * 0.75 / 3, with identical translation.
        codons = [rng.choice([b"GC", b"CC", b"AC", b"GG", b"GT"]) + sequence(rng, 1)
                  for _ in range(sum(lengths) // 3)]
        variable = set(rng.sample(range(len(codons)), round(0.8 * len(codons))))
        fragments = []
        edges = np.r_[0, np.cumsum(lengths)]
        for _ in range(10):
            seq = b"".join(c[:2] + sequence(rng, 1) if j in variable else c
                           for j, c in enumerate(codons))
            fragments.append([seq[a:b] for a, b in zip(edges, edges[1:])])

        ref = fragments[0][0]
        for segment, deletions in [(ref, 0), (ref[1:], 1)]:
            padded = b"N" * 15 + segment + b"N" * 15 if not deletions else segment
            features = alignment_features(ref, padded, np.zeros(len(padded), dtype=int), True)
            self.assertEqual(features[:6].sum(), len(segment))
            self.assertEqual(features[6:12].sum(), 0)
            self.assertEqual(features[12:14].sum(), deletions)
        mutated = ref[:20] + b"N" + ref[21:]
        padded = b"N" * 15 + mutated + b"N" * 15
        quality = np.full(len(padded), 5)
        quality[15:15 + len(ref)] = 2
        features = alignment_features(ref, padded, quality, semi_global=True)
        self.assertEqual(features[2], len(ref) - 1)
        self.assertEqual(features[6 + 2], 1)
        self.assertEqual(features.sum(), len(ref))

        records = []
        for i in range(700):
            a, b = rng.sample(range(10), 2)
            parts = fragments[a]
            if i >= 595:
                cut = (4, 10)[i % 2]
                parts = parts[:cut] + fragments[b][cut:]
            seq = errors(b"".join(parts), sum(rng.random() < 0.016 for _ in range(744)), rng)
            records.append(read(i, revcomp(seq) if i % 2 else seq))
        wt = b"".join(fragments[0])
        with tempfile.TemporaryDirectory() as root:
            manifest = join(root, "design.tsv")
            write_text(manifest, "construct_id\tfragment_index\tfragment_seq\n" + "".join(
                f"C{i}\t{j}\t{frag.decode()}\n" for i, parts in enumerate(fragments)
                for j, frag in enumerate(parts, 1)))
            fastq(join(root, "sample.fastq.gz"), records)
            fastq(join(root, "wt.fastq"), [read(i, errors(wt, sum(rng.random() < 0.016 for _ in wt), rng))
                                      for i in range(200)])
            write_text(join(root, "wt.fa"), ">wt\n" + wt.decode())
            out = join(root, "out")
            result = main(["--mode", "design", "--design", str(manifest),
                           "--fastq", join(root, "sample.fastq.gz"), "--workers", "1",
                           "--control-fastq", join(root, "wt.fastq"), "--control-ref", join(root, "wt.fa"),
                           "--bootstrap", "10", "--out-dir", str(out)])
            self.assertAlmostEqual(result["metrics"]["topology_success_rate_fl"], 0.85, delta=0.04)
            with open(join(out, "per_junction_metrics.tsv")) as handle:
                junctions = sorted(csv.DictReader(handle, delimiter="\t"),
                                   key=lambda r: -float(r["em_recombination_rate"]))
            self.assertEqual(len(junctions), 14)
            self.assertEqual({int(r["junction"]) for r in junctions[:2]}, {4, 10})

    def test_design_mode_simulation_accuracy(self):
        rng = random.Random(813)
        fragments = [[sequence(rng, n) for n in (149, 149, 148, 149, 149)] for _ in range(8)]
        fragments[1][0] = fragments[0][0]
        fragments[3][3] = errors(fragments[2][3], 2, rng, False)
        # Stratify noise counts to limit Monte Carlo error in this finite fixture.
        # Two sequencing-quality populations average 1.6% (reported Q25 for both).
        noise = 0.18 * poisson(1.2, 60) + 0.82 * poisson((744 * 0.016 - 0.18 * 1.2) / 0.82, 60)
        n, n_correct = 800, 680
        synthesis = stratified_draw(poisson(0.744, 15), n_correct, rng)
        synthesis.extend(stratified_draw(poisson(0.744, 15), n - n_correct, rng))
        seq_errors = np.empty(n, dtype=int)
        for count in set(synthesis):
            indices = [i for i in range(n_correct) if synthesis[i] == count]
            seq_errors[indices] = stratified_draw(noise, len(indices), rng)
        seq_errors[n_correct:] = stratified_draw(noise, n - n_correct, rng)
        reads = []
        for i in range(n):
            a = rng.randrange(8)
            frags = fragments[a]
            if i >= n_correct:
                cut = 1 + i % 2
                b = rng.choice(
                    [
                        j
                        for j in range(8)
                        if fragments[j][:cut] != frags[:cut] and fragments[j][cut:] != frags[cut:]
                    ]
                )
                frags = frags[:cut] + fragments[b][cut:]
            template = errors(b"".join(frags), synthesis[i], rng, False)
            s = errors(template, int(seq_errors[i]), rng)
            reads.append(read(i, revcomp(s) if i % 3 == 0 else s))
        rng.shuffle(reads)
        wt = b"".join(fragments[0])
        controls = [
            read(i, errors(wt, k, rng)) for i, k in enumerate(stratified_draw(noise, 1200, rng))
        ]
        with tempfile.TemporaryDirectory() as root:
            manifest = join(root, "design.csv")
            write_text(manifest,
                "construct_id,fragment_index,fragment_seq\n"
                + "".join(
                    f"C{i},{j},{frag.decode()}\n"
                    for i, fs in enumerate(fragments)
                    for j, frag in enumerate(fs)
                )
            )
            fastq(join(root, "sample.fastq.gz"), reads)
            fastq(join(root, "wt.fastq"), controls)
            write_text(join(root, "wt.fa"), ">wt\n" + wt.decode())
            out = join(root, "out")
            result = main(
                [
                    "--mode",
                    "design",
                    "--design",
                    str(manifest),
                    "--fastq",
                    join(root, "sample.fastq.gz"),
                    "--control-fastq",
                    join(root, "wt.fastq"),
                    "--control-ref",
                    join(root, "wt.fa"),
                    "--bootstrap",
                    "100",
                    "--workers",
                    "1",
                    "--out-dir",
                    str(out),
                ]
            )
            self.assertEqual(
                set(os.listdir(out)),
                {
                    "recomb_eval_summary.json",
                    "recomb_eval_report.md",
                    "per_construct_metrics.tsv",
                    "per_junction_metrics.tsv",
                    "breakpoints.tsv",
                    "design_identifiability.tsv",
                    "error_calibration.tsv",
                    "per_read_calls.tsv.gz",
                },
            )
            self.assertEqual(
                json.loads(read_text(join(out, "recomb_eval_summary.json")))["mode"], "design"
            )
            met = result["metrics"]
            self.assertAlmostEqual(met["topology_success_rate_fl"], 0.85, delta=0.035)
            ci = result["confidence_intervals"]["topology_success_rate_fl"]
            self.assertLessEqual(ci["ci_low"], 0.85)
            self.assertGreaterEqual(ci["ci_high"], 0.85)
            self.assertAlmostEqual(
                met["molecule_error_free_given_topology"], math.exp(-0.744), delta=0.10
            )
            self.assertLess(met["naive_zero_edit_fraction"], 0.05)
            flags = result["identifiability"]["high_risk_pairs"]
            self.assertIn(
                (1, "C0", "C1", 0),
                [(x["slot"], x["left"], x["right"], x["distance"]) for x in flags],
            )
            self.assertIn(
                (4, "C2", "C3", 2),
                [(x["slot"], x["left"], x["right"], x["distance"]) for x in flags],
            )
            self.assertAlmostEqual(result["error_model"]["total_error_rate"], 0.016, delta=0.001)

    def test_single_winner_trap_regression(self):
        rng = random.Random(82)
        a, b, c, d = [sequence(rng, 91) for _ in range(4)]
        refs = build_reference_set(
            "design", [construct("C1", (a, b)), construct("C2", (a, c)), construct("C3", (d, b))]
        )
        reads = [
            read(i, errors(s.full_seq, rng.randrange(4), rng, False))
            for s, n in zip(refs.constructs, (600, 40, 40))
            for i in range(n)
        ]
        em = run_em_deconvolution(cache_evidence(reads, refs), refs, default_error_model())
        self.assertTrue(all(c["delta_llr_chimera"] == 0.0 for c in em["calls"][:600]))
        self.assertLess(float(em["posteriors"][:600, 1].max()), 0.01)
        self.assertLessEqual(np.mean(em["posteriors"][:600, 1] >= 0.5), 0.005)

    def test_denovo_mode_with_chimeric_cluster(self):
        rng = random.Random(154)
        parents = [sequence(rng, 360) for _ in range(4)]
        chimera = parents[0][:180] + parents[2][180:]
        reads = [
            read(f"{j}_{i}", errors(seq, rng.randrange(3, 7), rng))
            for j, (seq, n) in enumerate(zip(parents + [chimera], (120, 119, 116, 115, 30)))
            for i in range(n)
        ]
        rng.shuffle(reads)
        refs = discover_denovo_references(reads, num_fragments=4)
        self.assertEqual(set(c.full_seq for c in refs.constructs), set(parents))
        self.assertEqual(
            [(f["status"], f["sequence"]) for f in refs.filtered_clusters],
            [("suspected_chimeric_cluster", chimera.decode())],
        )
        em = run_em_deconvolution(cache_evidence(reads, refs), refs, default_error_model())
        self.assertAlmostEqual(em["metrics"]["topology_success_rate_fl"], 0.94, delta=0.05)

    def test_manifest_formats(self):
        with tempfile.TemporaryDirectory() as p:
            write_text(join(p, "f.tsv"),
                "construct_id\tfragment_index\tfragment_seq\toverlap_bp\n"
                "a\t2\tGTGGG\t2\na\t1\tACGT\t0\nb\t1\tACGT\t0\nb\t2\tGTTTT\t2\n"
            )
            write_text(join(p, "full.csv"),
                "construct_id,full_seq,split_points\na,ACGTGGG,4\nb,ACGTTTT,4\n"
            )
            write_text(join(p, "full.fa"), ">a\nACGTGGG\n>b\nACGTTTT\n")
            ref = load_design_manifest(join(p, "f.tsv"))
            for other in [
                load_design_manifest(join(p, "full.fa"), "4"),
                load_design_manifest(join(p, "full.csv")),
            ]:
                self.assertEqual(ref.slot_unique_fragments, other.slot_unique_fragments)
                np.testing.assert_array_equal(
                    ref.construct_slot_frag_idx, other.construct_slot_frag_idx
                )
                for x, y in zip(ref.constructs, other.constructs):
                    self.assertEqual(
                        (x.full_seq, x.fragments, x.split_coords),
                        (y.full_seq, y.fragments, y.split_coords),
                    )
            self.assertEqual(ref.constructs[0].metadata["raw_fragment_seq"], ["ACGT", "GTGGG"])

    def test_denovo_cli_with_workers_and_inferred_control(self):
        rng = random.Random(411)
        parents = [sequence(rng, 120) for _ in range(2)]
        left, right = b"ACGCCAGGCTGC", b"GATCGGTACTCC"

        def flanked(i, seq):
            full = left + seq + right
            return read(i, revcomp(full) if i % 2 else full)

        with tempfile.TemporaryDirectory() as root:
            sample = join(root, "reads")
            os.mkdir(sample)
            for j, s in enumerate(parents):
                fastq(
                    join(sample, f"{j}.fastq"),
                    [flanked(i + 40 * j, errors(s, i % 3, rng)) for i in range(40)],
                )
            fastq(
                join(root, "wt.fastq"), [flanked(i, errors(parents[0], i % 3, rng)) for i in range(80)]
            )
            out = join(root, "out")
            summary = main(
                [
                    "--mode",
                    "denovo",
                    "--analysis-mode",
                    "full",
                    "--fastq",
                    str(sample),
                    "--control-fastq",
                    join(root, "wt.fastq"),
                    "--out-dir",
                    str(out),
                    "--workers",
                    "2",
                    "--num-fragments",
                    "2",
                    "--flank5",
                    left.decode(),
                    "--flank3",
                    right.decode(),
                    "--bootstrap",
                    "3",
                ]
            )
            self.assertEqual(
                {c["sequence"] for c in summary["constructs"]}, {s.decode() for s in parents}
            )
            self.assertEqual(summary["preprocessing"]["full_length_rate"], 1)
            self.assertEqual(summary["preprocessing"]["sampled_reads"], 80)
            self.assertEqual(summary["parameters"]["analysis_mode"], "full")
            self.assertEqual(summary["parameters"]["max_reads"], 0)
            self.assertEqual(summary["error_model"]["source"], "control")
            self.assertEqual(summary["error_model"]["control_reads_used"], 80)
            self.assertGreater(summary["metrics"]["topology_success_rate_fl"], 0.95)
            with gzip.open(join(out, "per_read_calls.tsv.gz"), "rt") as f:
                self.assertEqual(sum(1 for _ in f), 81)

    def test_preprocessing_and_sampling(self):
        rng = random.Random(132)
        seq = sequence(rng, 80)
        with tempfile.TemporaryDirectory() as p:
            for j, n in enumerate((10, 30)):
                fastq(
                    join(p, f"{j}.fastq.gz"),
                    [read(f"{j}_{i}", seq if i != 0 else seq[:20]) for i in range(n)],
                )
            reads, stats = preprocess(p, ref_sequences=[seq], max_reads=8)
            self.assertEqual(stats["full_length_oriented_reads"], 38)
            self.assertEqual(stats["total_pass_reads"], 40)
            self.assertEqual(Counter(r.read_id[0] for r in reads), {"0": 2, "1": 6})
            left, core, right = (sequence(rng, n) for n in (20, 190, 24))
            raw = left + core + right
            r = replace(
                read("rc", revcomp(raw)), quality=bytes(33 + i % 40 for i in range(len(raw)))
            )
            fastq(join(p, "anchored.fastq"), [r])
            selected, _ = preprocess(join(p, "anchored.fastq"), flank5=left, flank3=right)
            self.assertEqual(selected[0].sequence, core)
            self.assertEqual(selected[0].quality, r.quality[::-1][len(left) : len(left) + len(core)])
            self.assertTrue(selected[0].has_flank5 and selected[0].has_flank3)
            self.assertEqual(selected[0].strand, "-")
            self.assertFalse(reads[0].has_flank5 or reads[0].has_flank3)
            write_text(join(p, "broken.fastq"), "@r\nACGT\n+\n!!!\n")
            with self.assertRaisesRegex(ValueError, "record 1"):
                list(iter_fastq(join(p, "broken.fastq")))

    def test_hmm_against_exhaustive_paths(self):
        ids = np.array([[0, 0, 0], [0, 1, 1], [1, 1, 0]])
        prior = np.array([0.5, 0.2, 0.3])
        trans = transitions(prior, [0.1, 0.15])
        emit = np.array([[[0, 0, -5], [-4, 0, 0], [0, -8, 0]]], dtype=float)
        valid = valid_log_priors(ids, prior, trans)
        probs, _, _, jumps, _, _ = forward_backward(
            emit, np.array([-10.0]), prior, trans, valid, 0.04
        )
        mass = np.zeros(3)
        changes = np.zeros(2)
        patterns = set(map(tuple, ids))
        for path in itertools.product(range(3), repeat=3):
            w = (
                0.96
                * prior[path[0]]
                * np.exp(
                    sum(emit[0, j, i] for j, i in enumerate(path))
                    + sum(trans[j, i, k] for j, (i, k) in enumerate(zip(path, path[1:])))
                )
            )
            pattern = tuple(ids[i, j] for j, i in enumerate(path))
            mass[int(pattern not in patterns)] += w
            changes += w * np.array([i != k for i, k in zip(path, path[1:])])
        mass[2] = 0.04 * np.exp(-10)
        np.testing.assert_allclose(probs[0], mass / mass.sum())
        np.testing.assert_allclose(jumps[0], changes / sum(mass[:2]))

    def test_visits_linear_matches_quadratic_and_fast_52x15_em(self):
        def naive_visits(emit, prior, trans, ids, probs, null, defect):
            lse = np.logaddexp.reduce
            visits = np.zeros_like(probs, shape=(len(emit), len(prior)))
            selected = probs[:, 1] > 1e-12
            e = emit[selected]
            alpha = np.log(prior) + e[:, 0]
            for j, t in enumerate(trans, 1):
                alpha = lse(alpha[:, :, None] + t, axis=1) + e[:, j]
            norm = np.logaddexp(
                lse(alpha, axis=1) + np.log1p(-defect), null[selected] + np.log(defect)
            )
            patterns, indices = np.unique(ids, axis=0, return_index=True)
            pattern_emit = e.sum(axis=1)[:, indices]
            for i in range(len(prior)):
                keep = np.arange(len(prior)) != i
                a = np.log(prior[keep]) + e[:, 0, keep]
                v = np.where(patterns[:, 0, None] == ids[keep, 0], np.log(prior[keep]), -np.inf)
                for j, t in enumerate(trans, 1):
                    restricted = t[keep][:, keep]
                    a = lse(a[:, :, None] + restricted, axis=1) + e[:, j, keep]
                    v = lse(v[:, :, None] + restricted, axis=1)
                    v = np.where(patterns[:, j, None] == ids[keep, j], v, -np.inf)
                ll_avoid = lse(a, axis=1)
                valid_avoid = lse(pattern_emit + lse(v, axis=1), axis=1)
                avoid_chimera = np.exp(ll_avoid + np.log1p(-defect) - norm) * (
                    -np.expm1(np.minimum(0.0, valid_avoid - ll_avoid))
                )
                visits[selected, i] = np.maximum(0.0, probs[selected, 1] - avoid_chimera)
            return visits

        rng = np.random.default_rng(612)
        n, m, b = 12, 6, 8
        for defect, fragments in [(0.01, 2), (0.21, 4), (0.75, 6)]:
            with self.subTest(defect=defect, fragments=fragments):
                ids = rng.integers(fragments, size=(n, m))
                ids[1] = ids[0]
                prior = rng.dirichlet(np.full(n, 0.8))
                trans = transitions(prior, rng.uniform(0.02, 0.5, m - 1))
                scores = rng.normal(-2, 2, (b, m, fragments))
                emit = scores[:, np.arange(m)[:, None], ids.T]
                null = rng.uniform(-18, -4, b)
                valid = valid_log_priors(ids, prior, trans)
                probs, *_ = forward_backward(emit, null, prior, trans, valid, defect)
                expected = naive_visits(emit, prior, trans, ids, probs, null, defect)
                actual = _visits(emit, prior, trans, ids, probs, null, defect)
                self.assertGreater(expected.max(), 0.0)
                self.assertTrue(np.allclose(actual, expected, rtol=1e-10, atol=1e-12))

        n, m, r = 52, 15, 1000
        active = tuple(range(n))
        refs = SimpleNamespace(construct_slot_frag_idx=np.tile(np.arange(n)[:, None], (1, m)))
        parents = np.tile(np.arange(r)[:, None] % n, (1, m))
        parents[::8, 7:] = (parents[::8, 7:] + 1) % n
        emit = rng.normal(-20, 0.5, (r, m, n))
        emit[np.arange(r)[:, None], np.arange(m), parents] = rng.uniform(-1.5, -0.5, (r, m))
        null = np.full(r, -60.0)
        null[1::20] = 0.0
        evidence = [
            SimpleNamespace(active=active, emissions=lambda _, e=e, q=q: (e, q))
            for e, q in zip(emit, null)
        ]
        model = default_error_model()
        start = perf_counter()
        em = run_em_deconvolution(evidence, refs, model)
        elapsed = perf_counter() - start
        self.assertLess(elapsed, 5.0, f"52x15 EM took {elapsed:.3f} s")
        posteriors = em["posteriors"]
        self.assertEqual(posteriors.shape, (r, 3))
        self.assertTrue(np.all(np.isfinite(posteriors) & (posteriors >= 0)))
        np.testing.assert_allclose(posteriors.sum(axis=1), 1.0, rtol=0, atol=1e-12)
        self.assertTrue(np.all(np.isfinite(em["pi"]) & (em["pi"] >= 0)))
        self.assertAlmostEqual(em["pi"].sum(), 1.0, places=12)
        expected_calls = np.zeros(r, dtype=int)
        expected_calls[::8] = 1
        expected_calls[1::20] = 2
        np.testing.assert_array_equal(posteriors.argmax(axis=1), expected_calls)

    def test_pure_control_boundary(self):
        pmf = np.array([0.1, 0.3, 0.4, 0.2])
        fit = EditMixture([100], {100: pmf}, 3)
        self.assertEqual(fit.fit((pmf * 100)[None, :])["molecule_error_free_given_topology"], 1.0)

    def test_q_stratified_control_matching_and_tail_smoothing(self):
        rng = random.Random(659)
        parent = construct("wt", [sequence(rng, 90) for _ in range(3)])
        refs = build_reference_set("design", [parent])
        wt = parent.full_seq

        def noisy_read(name, edits, q):
            seq = errors(wt, edits, rng, indels=False)
            return replace(read(name, seq), q_mean=q, quality=bytes([33 + round(q)]) * len(seq))

        strata = [(15.5, 10, 150), (17.0, 7, 300), (19.0, 4, 450), (21.0, 2, 1100)]
        controls = [
            noisy_read(f"control_{q}_{i}", k, q)
            for q, mean, n in strata
            for i, k in enumerate(stratified_draw(poisson(mean, 30), n, rng))
        ]
        samples = [
            noisy_read(f"sample_{q}_{i}", k, q)
            for q, mean, n in strata[:2]
            for i, k in enumerate(stratified_draw(poisson(mean, 30), 2 * n, rng))
        ]
        samples.append(noisy_read("rare_in_bound", 35, 17.0))
        samples.extend(noisy_read(f"outlier_{k}", k, 17.0) for k in (55, 70))
        # Fix topology assignments to isolate the edit-mixture fit from the HMM.
        em = dict(
            posteriors=np.tile([1.0, 0.0, 0.0], (len(samples), 1)),
            calls=[{"assigned": 0}] * len(samples),
            metrics=dict(topology_success_rate_fl=1.0, topology_success_rate_total_yield=1.0),
        )
        model = calibrate_from_control(controls, wt, workers=1)
        self.assertTrue(all(model.control_error_pmf_by_q))
        result = deconvolve_base_error_free_rate(samples, refs, model, em, detailed=False)
        self.assertGreaterEqual(result["metrics"]["molecule_error_free_given_topology"], 0.92)
        self.assertEqual(result["metrics"]["tail_outlier_reads"], 2)
        self.assertEqual(result["metrics"]["tail_outlier_fraction"], 2 / len(samples))
        np.testing.assert_array_equal(result["in_bound_indices"], np.arange(len(samples) - 2))
        self.assertEqual(set(result["keys"]), {(len(wt), 0), (len(wt), 1)})
        self.assertGreater(result["pmfs"][(len(wt), 1)][35], 0)
        intervals = bootstrap_confidence_intervals(
            em["posteriors"],
            result["counts"],
            result["pmfs"],
            1.0,
            n_boot=3,
            indices=result["in_bound_indices"],
            keys=result["keys"],
        )
        self.assertIn("molecule_error_free_given_topology", intervals)
        with tempfile.TemporaryDirectory() as tmp:
            path = join(tmp, "error_model.json")
            save_error_model(model, path)
            self.assertEqual(load_error_model(path), model)

    def test_defect_yield_and_calibration_scale(self):
        rng = random.Random(763)
        c = construct("parent", [sequence(rng, 90) for _ in range(3)])
        refs = build_reference_set("design", [c])
        reads = [read("clean", c.full_seq), read("novel", sequence(rng, 270))]
        model = default_error_model()
        result = run_em_deconvolution(cache_evidence(reads, refs), refs, model, 0.8)
        self.assertGreater(result["posteriors"][1, 2], 0.99)
        self.assertAlmostEqual(
            result["metrics"]["topology_success_rate_total_yield"], 0.4, places=4
        )
        self.assertEqual(result["metrics"]["topology_success_rate_fl"], 1.0)
        empirical = replace(model, control_ref_len=270, control_error_pmf=(0.1, 0.4, 0.5))
        for factor in (0.75, 1.0, 1.35):
            pmf = empirical.scale(factor).pmf(360)
            self.assertAlmostEqual(pmf.sum(), 1.0)
            self.assertAlmostEqual(np.dot(np.arange(len(pmf)), pmf), 1.4 * factor * 360 / 270)

    def test_all_pass_topology_cli_pooling_and_missing_estimates(self):
        with tempfile.TemporaryDirectory() as root:
            target = sequence(random.Random(15), 50)
            write_text(join(root, "ref.fa"), ">target\n" + target.decode() + "\n")
            manifest = ["sample_id\tgroup\tfastq_path\treference_fasta\teval_dir"]
            for name, group, total, full, design_yield in [
                ("all", "all", 10, 8, .25), ("second", "all", 30, 18, .4),
                ("third", "solo", 5, 4, math.nextafter(.6, 1)),
            ]:
                folder = join(root, name)
                os.mkdir(folder)
                manifest.append(f"{name}\t{group}\t{name}.fastq\tref.fa\t{name}")
                records = [read(i, target if i < full else b"N" * 50) for i in range(total)]
                fastq(join(root, name + ".fastq"), records)
                summary = dict(preprocessing=dict(total_pass_reads=total, sampled_reads=2,
                                                  full_length_oriented_reads=full),
                               constructs=[dict(fragments=["target"])], confidence_intervals={},
                               metrics=dict(topology_success_rate_total_yield=design_yield,
                                            defect_fraction_fl=.25, topology_success_rate_fl=None,
                                            overall_perfect_yield_total=None,
                                            molecule_error_free_given_topology=None))
                write_text(join(folder, "recomb_eval_summary.json"), json.dumps(summary))
                write_text(join(folder, "per_junction_metrics.tsv"), "junction\tem_recombination_rate\n")
                write_text(join(folder, "breakpoints.tsv"), "query_offset\n")
            write_text(join(root, "samples.tsv"), "\n".join(manifest) + "\n")
            out = join(root, "tables")
            command = ["--samples-tsv", join(root, "samples.tsv"),
                       "--out-dir", out, "--ed-sample-reads", "3", "--summary-only"]
            run_dashboard(*command)
            path = join(out, "all_pass_topology.tsv")
            rows = plotting.read_table(path)
            self.assertEqual([(r["scope"], r["sample_id"], r["group"]) for r in rows], [
                ("sample", "all", "all"), ("sample", "second", "all"), ("sample", "third", "solo"),
                ("group", "", "all"), ("group", "", "solo"), ("all", "", ""),
            ])
            categories = ("design", "recombination", "other", "design_plus_recombination")
            for row, total, counts in zip(rows, [10, 30, 5, 40, 5, 45], [
                (2.5, 3.5, 4, 6), (12, 1.5, 16.5, 13.5), (3, 0, 2, 3),
                (14.5, 5, 20.5, 19.5), (3, 0, 2, 3), (17.5, 5, 22.5, 22.5),
            ]):
                self.assertEqual(row["status"], "available")
                self.assertEqual(int(row["total_pass_reads"]), total)
                for category, count in zip(categories, counts):
                    self.assertAlmostEqual(float(row[category + "_expected_reads"]), count)
                    self.assertAlmostEqual(float(row[category + "_fraction"]), count / total)

            self.assertFalse(any(f.endswith((".png", ".pdf")) for f in os.listdir(out)))

            summary_path = join(root, "second", "recomb_eval_summary.json")
            original = read_text(summary_path)
            for section, field, value in [
                ("metrics", "defect_fraction_fl", None),
                ("preprocessing", "full_length_oriented_reads", 31),
                ("metrics", "defect_fraction_fl", float("nan")),
                ("metrics", "defect_fraction_fl", -0.1),
                ("metrics", "defect_fraction_fl", True),
                ("metrics", "topology_success_rate_total_yield", .5),  # More than V/T.
            ]:
                with self.subTest(field=field, value=value):
                    summary = json.loads(original)
                    if value is None:
                        del summary[section][field]
                    else:
                        summary[section][field] = value
                    write_text(summary_path, json.dumps(summary))
                    run_dashboard(*command)
                    updated = plotting.read_table(path)
                    self.assertEqual(len(updated), len(rows))
                    for i, (before, after) in enumerate(zip(rows, updated)):
                        if i in (1, 3, 5):  # Second sample, its group, and the all-samples pool.
                            self.assertEqual(after["total_pass_reads"], before["total_pass_reads"])
                            self.assertEqual(after["status"], "unavailable")
                            for category in categories:
                                self.assertEqual(after[category + "_fraction"], "")
                                self.assertEqual(after[category + "_expected_reads"], "")
                        else:
                            self.assertEqual(after, before)

    def test_synthetic_demo_and_summary_pipeline(self):
        script = join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples", "generate_synthetic_demo.py")
        with tempfile.TemporaryDirectory() as root:
            subprocess.run([sys.executable, "-B", str(script), "--out-dir", root, "--seed", "42"],
                           check=True)
            samples = plotting.load_samples(join(root, "samples.tsv"))
            self.assertEqual(len(samples), 3)
            design = load_design_manifest(join(root, "design_manifest.tsv"))
            self.assertEqual(design.construct_slot_frag_idx.shape, (8, 6))
            self.assertTrue(all(len(f) == 100 for c in design.constructs for f in c.fragments))
            model = join(root, "model.json")
            for i, s in enumerate(samples):
                calibration = (["--control-fastq", join(root, "control.fastq"), "--control-ref",
                                join(root, "control_ref.fasta"), "--save-error-model", str(model)]
                               if i == 0 else ["--load-error-model", str(model)])
                result = main(["--mode", "design", "--fastq", str(s.reads), "--design",
                                   join(root, "design_manifest.tsv"), "--out-dir", str(s.evaluation),
                                   "--flank5", s.flank5.decode(), "--flank3", s.flank3.decode(),
                                   "--workers", "1", "--bootstrap", "4", "--max-reads", "48",
                                   *calibration])
                self.assertEqual(result["error_model"]["source"], "control")
                self.assertEqual(result["preprocessing"]["total_pass_reads"], 400)
                if i:
                    self.assertGreater(result["preprocessing"]["truncated_short_reads"], 0)
                    self.assertGreater(result["preprocessing"]["unoriented_other_reads"], 0)
                with gzip.open(join(s.evaluation, "per_read_calls.tsv.gz"), "rt") as handle:
                    calls = list(csv.DictReader(handle, delimiter="\t"))
                self.assertEqual(len(calls), 48)
                self.assertTrue(all(r["has_flank5"] == r["has_flank3"] == "True" for r in calls))
            out = join(root, "dashboard")
            figures = join(root, "figures")
            render = importlib.util.find_spec("matplotlib") is not None
            run_dashboard("--samples-tsv", join(root, "samples.tsv"), "--core-fasta",
                          join(root, "targets_core.fasta"), "--out-dir", str(out),
                          "--fig-dir", figures, "--ed-sample-reads", "100",
                          *([] if render else ["--summary-only"]))
            counts = plotting.read_table(join(out, "per_target_counts_all_samples.tsv"))
            ed = plotting.read_table(join(out, "edit_distance_distribution.tsv"))
            rows = plotting.read_table(join(out, "assembly_summary.tsv"))
            topology = plotting.read_table(join(out, "all_pass_topology.tsv"))
            self.assertTrue(all(r["status"] == "available" for r in topology))
            self.assertEqual(int(topology[-1]["total_pass_reads"]), 400 * len(samples))
            self.assertEqual([r["sample_id"] for r in rows], [s.name for s in samples])
            md = read_text(join(out, "assembly_summary.md"))
            for s, row in zip(samples, rows):
                self.assertIn(f"| {s.name} |", md)
                self.assertEqual(int(row["fragment_count"]), 6)
                self.assertIn("junction_5_rate", row)
                self.assertLessEqual(float(row["topology_success_rate_fl_ci_high"]), 1)
                values = [r for r in counts if r["sample_id"] == s.name]
                self.assertEqual(len(values), 9)
                self.assertEqual(sum(int(r["reads"]) for r in values), 400)
                self.assertAlmostEqual(sum(float(r["ratio_pct"]) for r in values), 100)
                for basis in ("core", "target"):
                    subset = [r for r in ed if r["sample_id"] == s.name and r["basis"] == basis]
                    self.assertEqual([int(r["threshold"]) for r in subset], [0, 2, 10, 20, 50, 100])
                    hits = [int(r["cumulative_reads"]) for r in subset]
                    self.assertEqual(hits, sorted(hits))
                    self.assertGreater(hits[-1], 0)
                    for r in subset:
                        self.assertEqual(int(r["sample_reads"]), 100)
                        self.assertLessEqual(int(r["cumulative_reads"]), int(r["mapped_sample_reads"]))
                        self.assertEqual(float(r["cumulative_fraction"]), int(r["cumulative_reads"])/100)
            # Both flanked and core target FASTAs retain their own ED coordinate system.
            s = samples[0]
            core_refs = plotting.references(join(root, "targets_core.fasta"))
            for catalog in (core_refs, plotting.references(s.fasta)):
                mapper = plotting.Mapper(catalog, s.flank5, s.flank3)
                name = mapper.names[0]
                full = s.flank5 + core_refs[name] + s.flank3
                target, oriented = mapper.assign(revcomp(full))
                self.assertEqual(target, 0)
                self.assertEqual(mapper.views(target, oriented), (catalog[name], core_refs[name]))
            if render:
                stems = [f"fig1_{s.name}_dashboard" for s in samples]
                for stem in stems + ["fig2_all_samples_overview", "fig3_recombination_junctions",
                                     "fig4_all_pass_topology"]:
                    for ext, magic in [(".png", b"\x89PNG"), (".pdf", b"%PDF")]:
                        self.assertFalse(os.path.exists(join(out, stem + ext)))
                        with open(join(figures, stem + ext), "rb") as stream:
                            self.assertEqual(stream.read(len(magic)), magic)
