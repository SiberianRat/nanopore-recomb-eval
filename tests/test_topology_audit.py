import csv
import gzip
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from recomb_eval import topology_audit as audit
from recomb_eval.cli import main
from recomb_eval.io_preprocess import revcomp
from recomb_eval.reference import build_reference_set, construct


def catalog(*parents):
    return build_reference_set("design", [construct(str(i), p) for i, p in enumerate(parents)])


def classify(refs, sequence, posterior=(0.5, 0.5, 0)):
    read = SimpleNamespace(sequence=sequence, read_id="one")
    return next(audit.audit_rows([read], refs, [posterior]))


class SlotAuditTests(unittest.TestCase):
    def test_shared_fragments_and_equal_scoring_distinct_fragments(self):
        refs = catalog((b"AAAA", b"CCCC", b"GGGG"), (b"AAAA", b"TTTT", b"GGGG"),
                       (b"TTTT", b"TTTT", b"ACAC"))
        # The third slot selects two parents sharing a fragment. Both other slots
        # admit all three parents via distinct fragments that align equally well.
        row = classify(refs, b"AAAACCCCTTTTGGGG")
        self.assertEqual(row, dict(
            read_id="one", main_model_class="correct", slot_call="compatible",
            compatible_parent_count=2, tied_parent_slots=3, tied_distinct_fragment_slots=2,
        ))

    def test_compatible_mosaic_and_missing_evidence(self):
        refs = catalog((b"AAAA", b"CCCC"), (b"TTTT", b"GGGG"))
        # Both fragments can be found even if they occur in reverse slot order.
        for seq, call, count in [(b"CCCCAAAA", "compatible", 1), (b"AAAAGGGG", "mosaic", 0),
                                 (b"AAAA", "uninformative", 1), (b"NNNN", "uninformative", 2),
                                 (b"AAAACCCCGGGGTTTT", "uninformative", 2)]:
            with self.subTest(seq=seq):
                row = classify(refs, seq, (0.2, 0.1, 0.7))
                self.assertEqual(row["main_model_class"], "defect")
                self.assertEqual((row["slot_call"], row["compatible_parent_count"]), (call, count))

    def test_single_parent_requires_positive_evidence_in_every_slot(self):
        refs = catalog((b"AAAA", b"CCCC"))
        row = classify(refs, b"AC", (0.1, 0.8, 0.1))
        self.assertEqual(row["main_model_class"], "chimera")
        self.assertEqual((row["slot_call"], row["compatible_parent_count"]), ("compatible", 1))
        self.assertEqual(classify(refs, b"AAAA")["slot_call"], "uninformative")

    def test_biopython_scores_and_reuse_across_slots(self):
        frag = b"AAAAAACCCCCC"
        refs = catalog((frag, frag), (b"NRYN", b"NRYN"))
        with patch.object(audit, "sw_scan_profile_32", None):
            scorer = audit.FragmentScorer(refs.slot_unique_fragments)
        self.assertEqual(scorer.fragments, (frag, b"NRYN"))
        self.assertEqual(scorer.scores(b"TTAAAAAAGGCCCCCCTT")[frag], 60 - 8 - 4)
        self.assertEqual(scorer.scores(b"AAAAAAGCCCCC")[frag], 55 - 4)
        self.assertEqual(scorer.scores(b"NRYN")[b"NRYN"], 20)
        self.assertEqual(scorer.scores(b"TTTT"), {frag: 0, b"NRYN": 0})

    @unittest.skipUnless(audit.sw_scan_profile_32, "optional parasail unavailable")
    def test_simd_scores_match_biopython_and_saturation_falls_back(self):
        rng = random.Random(23)
        seqs = [bytes(rng.choices(b"ACGTN", k=k)) for k in (1, 5, 16, 35, 48, 65)]
        refs = catalog((*seqs, b"N", b"RRR"))
        scorer = audit.FragmentScorer(refs.slot_unique_fragments)
        with patch.object(audit, "sw_scan_profile_32", None):
            reference = audit.FragmentScorer(refs.slot_unique_fragments)
        self.assertEqual(set(scorer.profiles), {*seqs, b"N"})
        for seq in [*seqs, b"R", b"ANRY", b"NNNN", b"T" * 101, b"".join(seqs)]:
            self.assertEqual(scorer.scores(seq), reference.scores(seq))
        with patch.object(audit, "sw_scan_profile_32", return_value=SimpleNamespace(saturated=True)) as scan:
            self.assertEqual(scorer.scores(b"ACGTN"), reference.scores(b"ACGTN"))
            self.assertEqual(scan.call_count, len(scorer.profiles))
            scan.reset_mock()
            self.assertEqual(scorer.scores(b"RRR"), reference.scores(b"RRR"))
            scan.assert_not_called()

    def test_partial_audit_is_never_published(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            design, fastq, out = root / "design.fa", root / "reads.fastq", root / "out"
            seq = b"ACGTTACCGATCGGATCTAGGCTA"
            design.write_bytes(b">parent\n" + seq + b"\n")
            fastq.write_bytes((b"@read\n" + seq + b"\n+\n" + b"I" * len(seq) + b"\n") * 2)
            args = ["--mode", "design", "--fastq", str(fastq), "--design", str(design),
                    "--out-dir", str(out), "--num-fragments", "2", "--workers", "1", "--bootstrap", "0"]
            audit_file = out / "topology_audit.tsv.gz"
            original_rows = audit.audit_rows
            for rerun in (False, True):
                with self.subTest(rerun=rerun):
                    main([*args, "--audit-topology"] if rerun else args)
                    before = set(out.iterdir())
                    previous = audit_file.read_bytes() if rerun else None

                    def fail_after_one(*inputs):
                        yield next(original_rows(*inputs))
                        self.assertEqual(audit_file.read_bytes() if audit_file.exists() else None, previous)
                        raise RuntimeError("injected failure after first row")

                    with patch.object(audit, "audit_rows", fail_after_one):
                        with self.assertRaisesRegex(RuntimeError, "injected failure after first row"):
                            main([*args, "--audit-topology"])
                    self.assertEqual(set(out.iterdir()), before)
                    if rerun:
                        self.assertEqual(audit_file.read_bytes(), previous)

    def test_cli_preserves_reads_outputs_and_cleans_up_on_rerun(self):
        rng = random.Random(12)
        a, b, c, d = [bytes(rng.choices(b"ACGT", k=48)) for _ in range(4)]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            design, fastq, out = root / "parents.fa", root / "reads.fastq", root / "out"
            design.write_bytes(b">p\n" + a + b + b"\n>q\n" + c + d + b"\n")
            records = [(b"dup", a + b), (b"short", a[:20]), (b"dup", revcomp(a + d)), (b"q", c + d)]
            fastq.write_bytes(b"".join(
                b"@" + name + b"\n" + seq + b"\n+\n" + b"I" * len(seq) + b"\n"
                for name, seq in records
            ))
            args = ["--mode", "design", "--fastq", str(fastq), "--design", str(design),
                    "--out-dir", str(out), "--num-fragments", "2", "--workers", "1", "--bootstrap", "0"]
            audit_file = out / "topology_audit.tsv.gz"
            calls_file = out / "per_read_calls.tsv.gz"
            baseline = main(args)
            files = set(out.iterdir())
            self.assertNotIn(audit_file, files)
            self.assertNotIn("audit_topology", baseline["parameters"])
            self.assertNotIn("topology_audit", baseline)
            calls_text = gzip.decompress(calls_file.read_bytes())

            enabled = main([*args, "--audit-topology"])
            with gzip.open(audit_file, "rt") as stream:
                rows = list(csv.DictReader(stream, delimiter="\t"))
            self.assertEqual([r["read_id"] for r in rows], ["dup", "dup", "q"])
            self.assertEqual([r["slot_call"] for r in rows], ["compatible", "mosaic", "compatible"])
            self.assertEqual(gzip.decompress(calls_file.read_bytes()), calls_text)
            calls = list(csv.DictReader(calls_text.decode().splitlines(), delimiter="\t"))
            for row, model in zip(rows, calls, strict=True):
                expected = max(("correct", "chimera", "defect"), key=lambda key: float(model["p_" + key]))
                self.assertEqual(row["main_model_class"], expected)
            self.assertEqual(calls[1]["strand"], "-")
            self.assertEqual(enabled["topology_audit"], dict(compatible=2, mosaic=1, uninformative=0))
            self.assertEqual(enabled["metrics"], baseline["metrics"])
            self.assertIn("Among 3 analyzed", (out / "recomb_eval_report.md").read_text(encoding="utf-8"))

            with patch.object(audit, "audit_rows", side_effect=AssertionError("unexpected audit")):
                self.assertEqual(main(args), baseline)
            self.assertEqual(set(out.iterdir()), files)
            self.assertNotIn("Independent slot audit", (out / "recomb_eval_report.md").read_text(encoding="utf-8"))
