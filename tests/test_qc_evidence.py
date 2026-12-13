import json
import random
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from recomb_eval.io_preprocess import revcomp
from recomb_eval.qc_evidence import EvidencePanel, _weighted


class WeightedPathTests(unittest.TestCase):
    def test_quality_selects_insertion_path(self):
        query = b"ACCGT"
        for noisy, expected in ((1, "=I==="), (2, "==I==")):
            p = np.full(len(query), 0.001)
            p[noisy] = 0.6
            _, fit = _weighted((b"ACGT",), query, p)
            self.assertEqual((fit["start"], fit["end"], fit["ops"]), (0, 5, expected))


@unittest.skipUnless(find_spec("edlib"), "edlib is required for HW proposals")
class EvidenceTests(unittest.TestCase):
    def setUp(self):
        rng = random.Random(371)
        self.a = [bytes(rng.choices(b"ACGT", k=32)) for _ in range(15)]
        self.b = []
        for seq in self.a:
            allele = bytearray(seq)
            for pos in (7, 15, 23):
                allele[pos] = b"CGTA"[b"ACGT".index(allele[pos])]
            self.b.append(bytes(allele))
        self.names = ["parent-" + str(rng.getrandbits(32)) for _ in range(2)]

    def assess(self, parts, quality=None, strand="+"):
        refs = [SimpleNamespace(construct_id=n, fragments=tuple(f))
                for n, f in zip(self.names, (self.a, self.b))]
        seq = b"TT" + b"".join(parts) + b"CCC"
        q = b"II" + (quality if quality is not None else b"I" * (len(seq) - 5)) + b"III"
        if strand == "-":
            seq, q = revcomp(seq), q[::-1]
        read = SimpleNamespace(sequence=seq, quality=q, read_id="unused", q_mean=40.)
        qc = dict(lo=2, hi=len(seq) - 3, strand=strand, route="loss")
        answer = EvidencePanel(SimpleNamespace(constructs=tuple(refs))).assess(read, qc, object())
        json.dumps(answer, allow_nan=False)
        return answer

    def test_clean_single_and_gapped_single(self):
        for parts in (self.a, self.a[:5] + self.a[8:10] + self.a[12:]):
            ans = self.assess(parts)
            self.assertEqual((ans["state"], ans["parents"]), ("single", self.names[:1]))

    def test_gapped_return_switch_and_orientation(self):
        parts = self.a[:4] + self.b[6:10] + self.a[12:]
        for strand in ("+", "-"):
            ans = self.assess(parts, strand=strand)
            self.assertEqual((ans["state"], ans["parents"]), ("switch", self.names + self.names[:1]))
            self.assertEqual(ans["tiles"][6]["interval"], [130, 162])
            self.assertGreater(ans["single_cost_gap"], 0)

    def test_one_vote_and_uninformative_bases(self):
        parts = self.a[:7] + self.b[7:8] + self.a[8:]
        self.assertEqual(self.assess(parts)["state"], "unknown")
        parts = self.a[:7] + self.b[7:]
        qual = (b"I" * 7 + b"!" + b"I" * 7 + b"!" + b"I" * 7 + b"!" + b"I" * 8) * 15
        self.assertEqual(self.assess(parts, qual)["state"], "unknown")
        masked = [bytes(78 if i in (7, 15, 23) else b for i, b in enumerate(s)) for s in parts]
        self.assertEqual(self.assess(masked)["state"], "unknown")

    def test_repeats_scrambling_and_shared_alleles(self):
        parts = self.a[:5] + self.b[5:]
        self.assertEqual(self.assess(parts[:7] + parts[6:])["state"], "unknown")
        parts[2], parts[3] = parts[3], parts[2]
        self.assertEqual(self.assess(parts)["state"], "unknown")
        self.b = list(self.a)
        self.assertEqual(self.assess(self.a)["state"], "unknown")

    def test_overlap_selection_preserves_each_donor_run(self):
        for alleles in (self.a, self.b):
            for i in range(len(alleles) - 1):
                alleles[i] = alleles[i][:-2] + alleles[i + 1][:2]
        cases = (
            (self.a, "single", self.names[:1]),
            (self.a[:6] + self.b[6:], "switch", self.names),
            (self.a[:3] + self.b[3:4] + self.a[4:8] + self.b[8:], "unknown", []),
            (self.a[:5] + self.b[5:7] + self.a[7:], "unknown", []),
        )
        for index, (parts, state, parents) in enumerate(cases):
            with self.subTest(case=index):
                ans = self.assess([s[:-2] for s in parts[:-1]] + parts[-1:])
                self.assertEqual((ans["state"], ans["parents"]), (state, parents))
                self.assertEqual(ans["dropped_slots"], list(range(2, 15, 2)))
                self.assertTrue(all(t["reason"] == "supported" for t in ans["tiles"]))

    def test_four_base_overlap_is_still_rejected(self):
        self.a[3] = self.a[3][:-4] + self.a[4][:4]
        parts = self.a.copy()
        parts[3] = parts[3][:-4]
        ans = self.assess(parts)
        self.assertEqual((ans["state"], ans["reason"]), ("unknown", "unordered_or_overlapping"))

    def test_single_requires_supported_endpoints(self):
        for parts in (self.a[1:], self.a[:-1], self.a[1:5] + self.a[8:]):
            ans = self.assess(parts)
            self.assertEqual((ans["state"], ans["reason"]), ("unknown", "unsupported_endpoint"))

    def test_missing_slots_require_a_deletion_in_the_read(self):
        for gap, state in ((0, "single"), (6, "single"), (7, "unknown"), (64, "unknown")):
            with self.subTest(gap=gap):
                ans = self.assess(self.a[:5] + [b"N" * gap] + self.a[8:])
                self.assertEqual(ans["state"], state)
                if state == "unknown":
                    self.assertEqual(ans["reason"], "unexplained_read_gap")

    def test_switch_with_mismatches_and_indels(self):
        parts, quals = [], []
        for s in self.a[:6] + self.b[6:]:
            noisy = bytearray(s)
            noisy[4] = b"CGTA"[b"ACGT".index(noisy[4])]
            parts.append(bytes(noisy[:12]) + b"T" + bytes(noisy[12:26]) + bytes(noisy[27:]))
            q = bytearray(b"I" * len(s))
            for pos in (4, 12, 26, 27):
                q[pos] = ord("+")
            quals.append(bytes(q))
        ans = self.assess(parts, b"".join(quals))
        self.assertEqual((ans["state"], ans["parents"]), ("switch", self.names))
