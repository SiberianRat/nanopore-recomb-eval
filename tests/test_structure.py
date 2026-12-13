"""Independent random synthetic fixtures for the optional structural caller."""

import csv
import gzip
import importlib.util
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

from recomb_eval.io_preprocess import revcomp
from recomb_eval.reference import build_reference_set, construct
from recomb_eval.structure import StructureCaller, main


def catalog(*rows):
    return build_reference_set("design", [construct(f"p{i}", row) for i, row in enumerate(rows)])


@unittest.skipUnless(importlib.util.find_spec("edlib"), "requires the structure extra")
class StructureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = random.Random(125)
        cls.a, cls.b = [[bytes(rng.choices(b"ACGT", k=54)) for _ in range(7)] for _ in range(2)]
        cls.caller = StructureCaller(catalog(cls.a, cls.b))

    def test_four_classes_with_flanks_noise_and_both_strands(self):
        for switch in (False, True):
            parts = self.a[:4] + (self.b if switch else self.a)[4:]
            template = b"".join(parts)
            for size in (0, 20, 31, 108):
                seq = template[:76] + template[76 + size:]
                # A substitution, insertion and deletion away from the junction.
                seq = seq[:45] + (b"A" if seq[45] != 65 else b"C") + seq[46:]
                seq = seq[:55] + b"G" + seq[55:-44] + seq[-43:]
                raw = b"CAGTAGT" + seq + b"ATTGCA"
                for strand, read in (("+", raw), ("-", revcomp(raw))):
                    with self.subTest(switch=switch, size=size, strand=strand):
                        call = self.caller.classify(read)
                        expected = (("deletion_recombination" if size else "recombination_only")
                                    if switch else ("deletion_only" if size else "intact"))
                        self.assertEqual(call.label, expected, call)
                        self.assertEqual(call.strand, strand)
                        self.assertEqual(call.deletion_bp, size)
                        self.assertEqual(call.parents, ("p0", "p1") if switch else ("p0",))
                        self.assertEqual(read[call.core_start:call.core_end], seq if strand == "+" else revcomp(seq))
                        self.assertEqual(call.residual_edits, 3)
                        if size:
                            a, b = call.deletion_start, call.deletion_end
                            self.assertEqual(template[:a] + template[b:], template[:76] + template[76 + size:])
                        if switch:
                            self.assertEqual(call.switch_slot, 5)
                            self.assertEqual(call.switch_slots, (5,))
                            self.assertGreaterEqual(call.single_score or call.single_search_limit + 1,
                                                    call.fit_score + 5)

    def test_large_internal_loss_and_hidden_parent_identity(self):
        # The two parents differ only within the missing slots.
        refs = catalog(self.a, self.a[:2] + self.b[2:5] + self.a[5:], self.a)
        caller = StructureCaller(refs)
        call = caller.classify(b"".join(self.a[:2] + self.a[5:]))
        self.assertEqual(call.label, "deletion_only", call)
        self.assertEqual(call.deletion_bp, 162)
        ends_only = self.caller.classify(self.a[0] + self.a[-1])
        self.assertEqual(ends_only.label, "deletion_only")
        self.assertEqual(ends_only.deletion_bp, 270)

    def test_skip_at_switch_and_variable_missing_slot_length(self):
        parts = self.b.copy()
        parts[3] += self.b[1][:13]
        read = b"".join(self.a[:3] + parts[4:])
        call = StructureCaller(catalog(self.a, parts)).classify(read)
        self.assertEqual(call.label, "deletion_recombination", call)
        self.assertIsNone(call.deletion_bp)
        self.assertIsNone(call.deletion_start)

    def test_unobservable_deletion_status_abstains(self):
        short = self.a.copy()
        short[2] = short[2][24:]
        for rows in ((short, self.a), (self.a, short)):
            call = StructureCaller(catalog(*rows)).classify(b"".join(short))
            self.assertEqual(call.label, "unresolved", call)
            self.assertEqual(call.reason, "competing_deletion_status")
        intermediate = self.a.copy()
        intermediate[2] = intermediate[2][9:]
        # Identical retained bases admit both a 24-base and a 15-base loss.
        call = StructureCaller(catalog(self.a, intermediate)).classify(b"".join(short))
        self.assertEqual(call.label, "unresolved", call)

    def test_small_indels_and_borderline_deletions(self):
        seq = b"".join(self.a)
        for pos in (84, 150, 192):
            for size, expected in ((2, "intact"), (15, "unresolved"), (19, "unresolved"), (20, "deletion_only")):
                call = self.caller.classify(seq[:pos] + seq[pos + size:])
                self.assertEqual(call.label, expected, (pos, size, call))

    def test_unsupported_structures(self):
        seq = b"".join(self.a)
        multi = b"".join(self.a[:2] + self.b[2:4] + self.a[4:6] + self.b[6:])
        for read in (seq[20:], seq[:-20], seq[35:-35], seq + seq, seq + revcomp(seq),
                     seq + b"".join(self.b), seq + self.b[2], revcomp(self.a[2]) + seq,
                     b"T" * len(seq), b"N" * len(seq), multi,
                     seq[:90] + b"T" * 24 + seq[90:]):
            self.assertEqual(self.caller.classify(read).label, "unresolved")
        self.assertEqual(self.caller.classify(b"TTGGA" * 24 + seq + b"CGATA" * 25).label, "intact")
        for read in (b"", b"ACGT?"):
            with self.assertRaises(ValueError):
                self.caller.classify(read)

    def test_two_switches_with_recurrent_or_third_parent(self):
        rng = random.Random(73)
        c = [bytes(rng.choices(b"ACGT", k=54)) for _ in self.a]
        caller = StructureCaller(catalog(self.a, self.b, c))
        for right, last_name in ((self.a, "p0"), (c, "p2")):
            template = b"".join(self.a[:2] + self.b[2:5] + right[5:])
            for loss in (0, 26):
                seq = template[:143] + template[143 + loss:]
                for read in (seq, revcomp(seq)):
                    with self.subTest(last=last_name, loss=loss):
                        call = caller.classify(read)
                        self.assertEqual(call.label, "deletion_recombination" if loss else "recombination_only", call)
                        self.assertEqual(call.parents, ("p0", "p1", last_name))
                        self.assertEqual(call.distinct_parent_count, len(set(call.parents)))
                        self.assertEqual(call.switch_slots, (3, 6))
                        self.assertEqual(call.switch_slot, 3)
                        self.assertEqual(call.segment_specific_words, (2, 2, 2))
                        self.assertEqual(call.deletion_bp, loss)
                        self.assertGreaterEqual(call.one_switch_search_limit, call.fit_score + 5)

    def test_deleted_boundary_is_unknown_but_second_boundary_is_localized(self):
        read = b"".join(self.a[:2] + self.b[3:5] + self.a[5:])
        call = self.caller.classify(read)
        self.assertEqual(call.label, "deletion_recombination", call)
        self.assertEqual(call.switch_slots, (None, 6))
        self.assertIsNone(call.switch_slot)
        self.assertEqual(call.deletion_bp, 54)

    def test_deletion_cannot_supply_the_middle_segments_words(self):
        rng = random.Random(74)
        c = [bytes(rng.choices(b"ACGT", k=54)) for _ in self.a]
        caller = StructureCaller(catalog(self.a, self.b, c))
        read = b"".join(self.a[:3] + [self.b[3][:17]] + c[4:])
        call = caller.classify(read)
        self.assertEqual(call.label, "unresolved", call)
        self.assertEqual(call.reason, "weak_switch_flank")
        self.assertEqual(call.segment_specific_words, (2, 1, 2))

    def test_double_switch_must_beat_other_one_switch_donors_with_loss(self):
        rng = random.Random(75)
        c = [bytes(rng.choices(b"ACGT", k=54)) for _ in self.a]
        d = self.a[:2] + self.b[2:5] + self.a[5:]
        part = bytearray(d[3])
        for j in (10, 33):
            part[j] = 65 if part[j] != 65 else 67
        d[3] = bytes(part)
        caller = StructureCaller(catalog(self.a, self.b, c, d))
        template = b"".join(self.a[:2] + self.b[2:5] + c[5:])
        call = caller.classify(template[:71] + template[95:])
        self.assertEqual(call.label, "unresolved", call)
        self.assertEqual(call.reason, "weak_second_switch_gain")
        self.assertEqual(call.one_switch_residual_edits, 2)
        self.assertEqual(call.one_switch_score, 5)

    def test_each_collapsed_subpath_can_veto_a_second_switch(self):
        rng = random.Random(76)
        c = [bytes(rng.choices(b"ACGT", k=54)) for _ in self.a]
        for collapse_left in (False, True):
            # Either B>C or A>B can explain the short outer donor for two edits.
            middle = self.b.copy()
            if collapse_left:
                middle[:2] = self.a[:2]
                slot = 1
            else:
                middle[5:] = c[5:]
                slot = 5
            part = bytearray(middle[slot])
            for j in (11, 37):
                part[j] = 65 if part[j] != 65 else 67
            middle[slot] = bytes(part)
            seq = b"".join(self.a[:2] + middle[2:5] + c[5:])
            caller = StructureCaller(catalog(self.a, middle, c))
            call = caller.classify(seq[:144] + seq[168:])
            self.assertEqual(call.label, "unresolved", call)
            self.assertEqual(call.reason, "weak_second_switch_gain")
            self.assertEqual(call.one_switch_score, 5)

    def test_weak_switch_abstains(self):
        # An otherwise exact mosaic improves on a credible single by two edits.
        b = self.b.copy()
        b[-2:] = self.a[-2:].copy()
        part = bytearray(b[-1])
        for j in (10, 29):
            part[j] = 65 if part[j] != 65 else 67
        b[-1] = bytes(part)
        call = StructureCaller(catalog(self.a, b)).classify(b"".join(self.a[:-1] + b[-1:]))
        self.assertEqual(call.label, "unresolved", call)

    def test_cli_overlap_batches_and_atomic_failure(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            design = root / "design.tsv"
            with design.open("w", encoding="utf-8", newline="") as dest:
                writer = csv.writer(dest, delimiter="\t")
                writer.writerow(("construct_id", "fragment_index", "fragment_seq", "overlap_bp"))
                for i, parts in enumerate((self.a, self.b)):
                    for j, seq in enumerate(parts):
                        overlap = parts[j - 1][-7:] if j else b""
                        writer.writerow((f"p{i}", j + 1, (overlap + seq).decode(), len(overlap)))
            fastq = root / "reads.fastq.gz"
            with gzip.open(fastq, "wb") as dest:
                for i in range(151):
                    seq = b"".join(self.a if i % 2 else self.a[:2] + self.b[2:])
                    if i == 150:
                        seq = b"".join(self.a[:2] + self.b[3:5] + self.a[5:])
                    dest.write(f"@r{i} comment\n".encode() + seq + b"\n+\n" + b"I" * len(seq) + b"\n")
            env = os.environ.copy()
            env["PYTHONPATH"] = os.pathsep.join((str(Path(__file__).resolve().parents[1] / "src"),
                                                 env.get("PYTHONPATH", "")))
            out = root / "calls.tsv.gz"
            cmd = [sys.executable, "-m", "recomb_eval.structure", "--design", str(design),
                   "--fastq", str(root), "--out", str(out), "--workers", "2"]
            subprocess.run(cmd, check=True, env=env, capture_output=True)
            with gzip.open(out, "rt", encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream, delimiter="\t"))
            self.assertEqual([r["id"] for r in rows], [f"r{i}" for i in range(151)])
            for i, row in enumerate(rows):
                if i == 150:
                    self.assertEqual(row["class"], "unknown")
                    self.assertEqual(row["raw_class"], "deletion_recombination")
                    self.assertEqual(json.loads(row["parents"]), ["p0", "p1", "p0"])
                    self.assertEqual(json.loads(row["switch_slots"]), [None, 6])
                    self.assertEqual(row["switch_slot"], "")
                    self.assertEqual(row["distinct_parent_count"], "2")
                    continue
                self.assertEqual(row["class"], "intact" if i % 2 else "recombination_only")
                if not i % 2:
                    proof, = json.loads(row["junction_evidence"])
                    self.assertEqual((proof["index"], proof["junction_before_slot"],
                                      proof["certified_read_cut"], proof["reason"]),
                                     (1, 3, 108, "unique_exact_split"))
                self.assertEqual(row["raw_class"], "intact" if i % 2 else "recombination_only")
                self.assertEqual(json.loads(row["parents"]), ["p0"] if i % 2 else ["p0", "p1"])
            serial = root / "serial.tsv"
            main(["--design", str(design), "--fastq", str(fastq), "--out", str(serial), "--workers", "1"])
            with serial.open(encoding="utf-8", newline="") as stream:
                self.assertEqual(list(csv.DictReader(stream, delimiter="\t")), rows)

            original = out.read_bytes()
            with gzip.open(fastq, "ab") as dest:
                dest.write(b"@bad\nACGT\n+\nI\n")
            failed = subprocess.run(cmd, env=env, capture_output=True)
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn(b"malformed FASTQ record 152", failed.stderr)
            self.assertEqual(out.read_bytes(), original)
            self.assertEqual(list(root.glob("*.tmp")), [])

            # Fail inside the spawned worker initializer on a valid FASTQ input.
            with gzip.open(fastq, "wb") as dest:
                dest.write(b"@ok\nACGT\n+\nIIII\n")
            design.write_text("construct_id\tfragment_index\tfragment_seq\np\t1\tACGT\n", encoding="utf-8")
            failed = subprocess.run(cmd, env=env, capture_output=True)
            self.assertNotEqual(failed.returncode, 0)
            self.assertEqual(out.read_bytes(), original)
            self.assertEqual(list(root.glob("*.tmp")), [])


if __name__ == "__main__":
    unittest.main()
