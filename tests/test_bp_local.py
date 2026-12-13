import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from recomb_eval.bp_local import _hpd, raw_ranges, refine, refine_read
from recomb_eval.io_preprocess import revcomp


class LocalTests(unittest.TestCase):
    def setUp(self):
        self.parents = {}
        for name, unit in (("a", b"AG"), ("b", b"CT")):
            full = unit * 24
            self.parents[name] = SimpleNamespace(full_seq=full, fragments=(full[:24], full[24:]),
                                                 split_coords=((0, 24), (24, 48)))
        self.seq = self.parents["a"].full_seq[:24] + self.parents["b"].full_seq[24:]
        self.q = bytes(range(45, 93))
        self.votes = [dict(slot=1, parent="a", lo=0, hi=24, d=0, second=24),
                      dict(slot=2, parent="b", lo=24, hi=48, d=0, second=24)]

    def test_disjoint_ties(self):
        p = np.array([0.45, 0.01, 0.09, 0.45])
        self.assertEqual(_hpd(p, 0.40), [[0, 0], [3, 3]])
        self.assertEqual(_hpd(p, 0.95), [[0, 0], [2, 3]])

    def test_exact(self):
        event = refine(self.seq, self.q, self.parents, *self.votes, [])
        self.assertEqual(event["point"], 24)
        self.assertTrue(any(a <= 24 <= b for a, b in event["ranges"]))
        self.assertAlmostEqual(sum(p for _, p in event["details"]["mass"]), 1)
        self.assertGreater(event["local_score"], 0.95)
        self.assertGreater(event["junction_score"], 0.5)
        json.dumps(event, allow_nan=False)

    def test_reverse(self):
        history = {"diagnostics": {"evidence": {"votes": self.votes},
                                   "qc": {"strand": "-", "lo": 0, "hi": 48}}}
        read = SimpleNamespace(sequence=revcomp(self.seq), quality=self.q[::-1], read_id="r")
        record = refine_read(read, self.parents, history, {"switch_detection": "detected"})
        self.assertEqual((record["state"], record["strand"]), ("D", "-"))
        self.assertEqual(record["events"], [refine(self.seq, self.q, self.parents, *self.votes, [])])
        self.assertEqual(raw_ranges([[0, 3], [15, 18]], 48, "-"), [[30, 33], [45, 48]])

    def test_deletion_visibility(self):
        def score(join):
            return refine(self.seq, self.q, self.parents, *self.votes, [dict(join=join, length=12)])

        event = score(24)
        self.assertEqual(event["ranges"], [])
        self.assertIsNone(event["point"])
        self.assertIsNone(event["local_score"])
        self.assertIsNone(event["junction_score"])
        self.assertEqual(event["details"]["reason"], "deletion_obscures_crossing")
        self.assertEqual(score(0)["point"], 24)

    def test_skipped_slot(self):
        for ref in self.parents.values():
            ref.fragments = (ref.full_seq[:16], ref.full_seq[16:32], ref.full_seq[32:])
            ref.split_coords = ((0, 16), (16, 32), (32, 48))
        left = dict(self.votes[0], hi=16)
        right = dict(self.votes[1], slot=3, lo=32)
        event = refine(self.seq, self.q, self.parents, left, right, [])
        self.assertEqual(event["point"], 24)
        self.assertEqual(event["details"]["classification"], "only_interior")

    def test_unanchored(self):
        event = refine(b"N" * 48, self.q, self.parents, *self.votes, [])
        self.assertEqual((event["point"], event["ranges"]), (None, []))
