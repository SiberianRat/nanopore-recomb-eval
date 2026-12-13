"""Regression tests for noisy mosaic nomination and feasible upper bounds."""

import json
import random
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from recomb_eval.mosaic import _Panel, _aligned_hint, _config
from recomb_eval.mosaic_candidates import propose
from recomb_eval.reference import build_reference_set, construct


def fixture(n=6, alias=False):
    rng = random.Random(271)
    parts = [[bytes(rng.choices(b"ACGT", k=35+2*p+j)) for j in range(n)] for p in range(2)]
    refs = [construct(name, row) for name, row in zip(("A", "B"), parts)]
    if alias:
        refs.append(construct("C", parts[1]))
    return _Panel(build_reference_set("design", refs))


def run(panel, core, s=None, t=None):
    rows, diag = propose(panel, core, np.ones(len(core)), _config({}), s, t, 3, "-", len(core)+8)
    json.dumps(diag, allow_nan=False)
    return rows, {tuple(r["parents"]): r for r in diag["paths"]}, diag["reasons"]


class CandidateTests(unittest.TestCase):
    def test_partial_slots_keep_all_legal_boundaries_and_gap_variants(self):
        p = fixture()
        path = (1, 0, 1)
        a, b = p.seqs
        known = 5
        x, y = p.starts[1][2], p.starts[0][2]
        u, v = p.starts[0][known-1], p.starts[1][known-1]
        template = b[:x]+a[y:u]+b[v:]
        core = template[:14]+template[28:]
        s = SimpleNamespace(parents=("B", "A", "B"), switch_slots=(None, known),
                            deletion_start=14, deletion_end=28)
        with patch("recomb_eval.mosaic._aligned_hint", wraps=_aligned_hint) as aligned:
            rows, reports, _ = run(p, core, s)
        attempts = {(call.args[5], call.args[6]) for call in aligned.call_args_list
                    if call.args[4] == path}
        for j in range(1, known-1):
            seams = ((p.starts[1][j], p.starts[0][j]), (u, v))
            for gap in ((), (14, 28)):
                self.assertIn((seams, gap), attempts)
        self.assertEqual(reports[s.parents]["tried"], len(attempts))
        self.assertIn("structure", reports[s.parents]["sources"])
        hits = [r for r in rows if r["parents"] == list(s.parents) and
                [(e["native_left"], e["native_right"]) for e in r["events"]] == [(x, y), (u, v)]]
        self.assertTrue(hits)
        self.assertAlmostEqual(min(r["score"] for r in hits), 8+3+14*.08)
        event = hits[0]["events"][0]
        self.assertEqual(event["raw_read_cut"], len(core)+8-event["read_cut"])

    def test_single_interior_without_slot_or_read_range(self):
        p = fixture()
        a, b = p.seqs
        x = p.starts[0][2]+17
        y = p.pair_targets(0, x, 1)[0]
        core = a[:x]+b[y:]
        hint = SimpleNamespace(parents=("A", "B"))
        rows, reports, _ = run(p, core, hint)
        self.assertLessEqual(reports[hint.parents]["best"], 5.)
        self.assertTrue(any(r["events"][0]["native_left"] not in p.starts[0]
                            for r in rows if r["parents"] == list(hint.parents)))

    def test_ordered_votes_and_private_markers_nominate_noisy_return_paths(self):
        p = fixture()
        order = (1, 0, 1, 0, 0, 1)
        votes = [(j+1, p.names[i], 12, 14) for j, i in enumerate(order)]
        t = SimpleNamespace(slot_dists=list(reversed(votes)) + [(2, "B", 10, 11),
                            (4, "B", 13, 20), (False, "B", 0, 8), ("3", "B", 0, 9)])
        core = bytearray(b"".join(p.parents[i].fragments[j] for j, i in enumerate(order)))
        core[20] = next(b for b in b"ACGT" if b != core[20])
        with patch.object(p, "seed_paths", return_value=[]):
            rows, reports, _ = run(p, bytes(core), t=t)
        path = ("B", "A", "B", "A", "B")
        self.assertEqual(set(reports[path]["sources"]), {"votes", "marker"})
        self.assertAlmostEqual(reports[path]["best"], 17.)
        self.assertTrue(any(tuple(row["parents"]) == path for row in rows))
        with patch.object(p, "seed_paths", return_value=[(1, 0, 1, 0, 1)]), \
                patch("recomb_eval.mosaic_candidates._markers", return_value=((), ())):
            _, reports, _ = run(p, bytes(core))
        self.assertEqual(reports[path]["sources"], ["seed"])
        self.assertLessEqual(reports[path]["best"], 18.)

    def test_seed_aliases_keep_distinct_scored_paths(self):
        p = fixture(alias=True)
        a, b, _ = p.seqs
        core = a[:p.starts[0][2]]+b[p.starts[1][2]:]
        with patch.object(p, "seed_paths", return_value=[(0, 1), (0, 2), (0, 1)]):
            rows, reports, _ = run(p, core)
        for path in (("A", "B"), ("A", "C")):
            self.assertIn("seed", reports[path]["sources"])
            self.assertAlmostEqual(reports[path]["best"], 4.)
        self.assertEqual({tuple(r["parents"]) for r in rows if r["score"] == 4.},
                         {("A", "B"), ("A", "C")})

    def test_erased_donor_truncation_and_empty_nominations(self):
        p = fixture()
        a = p.seqs[0]
        x, y = p.starts[0][1:3]
        stop = x + len(p.parents[1].fragments[1])
        s = SimpleNamespace(parents=("A", "B", "A"), switch_slots=(2, 3),
                            deletion_start=x, deletion_end=stop)
        with patch.object(p, "seed_paths", return_value=[]):
            for core in (a[:x]+a[y:], a[:x]):
                rows, reports, reasons = run(p, core, s)
                self.assertEqual(rows, [])
                self.assertGreater(reports[s.parents]["tried"], 0)
                self.assertIsNone(reports[s.parents]["best"])
                self.assertGreater(reasons["no_feasible_alignment"], 0)
            rows, reports, reasons = run(p, b"N"*40)
            self.assertEqual((rows, reports), ([], {}))
            self.assertEqual(reasons["no_nominations"], 1)
