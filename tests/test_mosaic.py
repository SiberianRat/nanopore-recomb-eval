"""Independent finite oracles and public mosaic-contract regressions.

Worker shell unavailable at handoff. Run python -m unittest discover -s tests.
"""

import itertools
import json
import random
import unittest

import numpy as np

from recomb_eval.io_preprocess import FastqRead, revcomp
from recomb_eval.mosaic import (
    MosaicCaller, _Panel, _config, _events, _history, _search, _singles, fixed_splits,
)
from recomb_eval.reference import build_reference_set, construct


def panel(*rows):
    return build_reference_set("design", [construct(str(i), parts) for i, parts in enumerate(rows)])


def read(seq):
    return FastqRead("fixture", seq, b"I"*len(seq), 40.)


def single_oracle(query, ref, weights, cfg):
    """Full rectangular table with explicit enumeration of every deletion length."""
    d = [[float("inf")] * (len(ref)+1) for _ in range(len(query)+1)]
    d[0][0] = 0.
    for q in range(len(query)+1):
        for x in range(len(ref)+1):
            if q:
                d[q][x] = min(d[q][x], d[q-1][x] + 1.)
            if q and x:
                sub = weights[q-1] if query[q-1] != ref[x-1] else 0.
                d[q][x] = min(d[q][x], d[q-1][x-1] + sub)
            for k in range(1, x+1):
                gap = float(k)
                if 0 < q < len(query):
                    gap = min(gap, cfg["gap_open"] + k*cfg["gap_extend"])
                d[q][x] = min(d[q][x], d[q][x-k] + gap)
    return d[-1][-1]


class MosaicTests(unittest.TestCase):
    def test_fixed_splits_all_offsets(self):
        for a, b in [(b"ACCC", b"CCCCGA"), (b"ACGT", b"TTA"), (b"ATA", b"AATA")]:
            left, right = panel((a,), (b,)).constructs
            oracle = {}
            for x in range(1, len(a)+1):
                for y in range(len(b)):
                    oracle.setdefault(a[:x] + b[y:], set()).add((x, x, y))
            for query, truth in oracle.items():
                self.assertEqual(set(fixed_splits(query, left, right)), truth)
            self.assertEqual(fixed_splits(b"N", left, right), [])

    def test_weighted_affine_scores(self):
        rng = random.Random(41)
        cfg = _config(dict(gap_open=.6, gap_extend=.12))
        for _ in range(25):
            dna = lambda n: bytes(rng.choices(b"ACGT", k=n))
            query = dna(rng.randrange(3, 11))
            donor = dna(rng.randrange(4, 12))
            p = _Panel(panel((donor,),))
            w = np.array(rng.choices([.35, .7, 1.], k=len(query)))
            self.assertAlmostEqual(_singles(p, query, w, cfg)[0],
                                   single_oracle(query, donor, w, cfg))

    def test_joint_oracle_with_returns_and_aliases(self):
        seqs = (b"AAAAA", b"ACACA", b"AGAGA")
        p = _Panel(panel(*[(s,) for s in seqs]))
        cfg = _config(dict(switch_cost=.125, tolerance=0.))
        oracle = {}
        for path in itertools.product(range(3), repeat=5):
            cuts = tuple((i, path[i-1], i, path[i], i)
                         for i in range(1, 5) if path[i-1] != path[i])
            if cuts:
                query = bytes(seqs[j][i] for i, j in enumerate(path))
                oracle.setdefault(query, []).append((path[0], cuts, ()))
        for query, options in oracle.items():
            switches = min(len(h[1]) for h in options)
            truth = {h for h in options if len(h[1]) == switches}
            w = np.ones(len(query))
            score, hits, stats = _search(p, query, w, cfg, p.lower_bounds(query, w, cfg),
                                         range(3), True, .9)
            self.assertEqual(stats["status"], "complete")
            self.assertAlmostEqual(score, switches*.125)
            self.assertEqual({h for h, _ in hits}, truth)

    def test_public_oriented_joint_ranges(self):
        rng = random.Random(824)
        dna = lambda n: bytes(rng.choices(b"ACGT", k=n))
        a, b, c, d = dna(40), dna(40), dna(40), dna(40)
        # One shared base immediately after the junction, then distinct bases.
        c = b"G" + c[1:]
        d = b"G" + (b"C" if c[1:2] != b"C" else b"T") + d[2:]
        b = b[:-1] + (b"A" if a[-1:] != b"A" else b"C")
        caller = MosaicCaller(panel((a, c), (b, d)))
        core = a + d
        oriented = b"NNN" + core + b"NNNNNN"
        for raw, strand in [(oriented, "+"), (revcomp(oriented), "-")]:
            row = caller.infer(read(raw), None, None)
            json.dumps(row, allow_nan=False)
            self.assertEqual((row["switch_detection"], row["strand"]), ("detected", strand))
            event, = row["events"]
            self.assertEqual(event["candidate_junction_ranges"], [[43, 43]])
            self.assertEqual(event["candidate_interior_ranges"], [[44, 44]])
            self.assertEqual(event["location_class"], "junction_or_interior")
            for hist in row["hypotheses"]:
                e, = hist["events"]
                self.assertEqual(e["raw_read_cut"], e["read_cut"] if strand == "+"
                                 else len(raw)-e["read_cut"])

        for q in (36, 43):
            bad = bytearray(core)
            bad[q] = next(base for base in b"ACGT" if base != bad[q])
            noisy = caller.infer(read(bytes(bad)))
            self.assertTrue(all(e["location_class"] != "interior_only" for e in noisy["events"]))

    def test_four_switches_no_teacher_seed(self):
        rng = random.Random(29)
        a = [bytes(rng.choices(b"ACGT", k=32)) for _ in range(5)]
        other = bytes.maketrans(b"ACGT", b"CGTA")
        b = [s.translate(other) for s in a]
        caller = MosaicCaller(panel(a, b), {"switch_cost": 1.5, "tolerance": 0.})
        query = b"".join((a, b)[i % 2][i] for i in range(5))
        row = caller.infer(read(query), None, None)
        self.assertEqual(row["switch_detection"], "detected", row["switch_basis"])
        self.assertEqual((row["event_count_min"], row["event_count_max"]), (4, 4))
        self.assertEqual(row["parents"], ["0", "1", "0", "1", "0"])

    def test_single_deletion_and_tied_native_origins(self):
        p = _Panel(panel((b"ACCTTTTTGGCA",),))
        core = b"ACCTTGGCA"
        cfg = _config(dict(gap_open=.5, gap_extend=.1, tolerance=0.))
        w = np.ones(len(core))
        best, hits, stats = _search(p, core, w, cfg, p.lower_bounds(core, w, cfg),
                                    [0], False, 1.)
        self.assertEqual(stats["status"], "complete")
        self.assertAlmostEqual(best, .8)
        self.assertEqual({h[2] for h, _ in hits},
                         {((q, 0, q, q+3),) for q in (3, 4, 5)})

    def test_loss_only_masks_adjacent_event_and_noise_abstains(self):
        p = _Panel(panel((b"AAAA", b"CCCC", b"TTTT"), (b"GGGG", b"TTTT", b"CCCC")))
        cfg = _config({})
        h = (0, ((2, 0, 4, 1, 4), (6, 1, 8, 0, 8)), ((2, 0, 2, 4),))
        score = 2*cfg["switch_cost"] + cfg["gap_open"] + 2*cfg["gap_extend"]
        row, retained = _history(p, b"AATTTTTTTT", cfg, h, score, 5, "+")
        self.assertEqual(retained, b"AATTTTTTTT")
        events = _events([row], "+")
        self.assertEqual([e["location_class"] for e in events],
                         ["insufficient_evidence", "junction_only"])
        noisy, _ = _history(p, b"AATTTTTATT", cfg, h, score+1, 5, "+")
        self.assertEqual(_events([noisy], "+")[1]["location_class"], "insufficient_evidence")

    def test_identical_parents_and_missing_ends(self):
        rng = random.Random(92)
        seq = bytes(rng.choices(b"ACGT", k=80))
        caller = MosaicCaller(panel((seq,), (seq,)))
        row = caller.infer(read(seq))
        self.assertEqual(row["switch_detection"], "insufficient_evidence")
        self.assertTrue(row["hypotheses"])
        self.assertEqual(caller.infer(read(seq[30:]))["events"], [])
        self.assertEqual(caller.infer(read(seq+seq))["switch_detection"], "insufficient_evidence")

    def test_exact_variable_slot_uses_both_native_offsets(self):
        rng = random.Random(56)
        dna = lambda: bytes(rng.choices(b"ACGT", k=38))
        a, b, c, d = (dna() for _ in range(4))
        caller = MosaicCaller(panel((a, b"A"*30, b), (c, b"C"*32, d)))
        row = caller.infer(read(a + b"A"*8 + b"C"*14 + d))
        self.assertEqual(row["switch_detection"], "detected")
        event, = row["events"]
        self.assertEqual(event["location_class"], "interior_only")
        self.assertEqual(event["candidate_interior_ranges"], [[46, 46]])
        hit = row["hypotheses"][0]["events"][0]
        self.assertEqual((hit["native_left"], hit["native_right"]), (46, 56))

    def test_invisible_and_identifiable_exact_alternatives(self):
        rng = random.Random(57)
        a, b, c, d = (bytes(rng.choices(b"ACGT", k=48)) for _ in range(4))
        query = a+b
        hidden = MosaicCaller(panel((a, b), (c, b))).infer(read(query))
        self.assertEqual(hidden["switch_detection"], "not_detected")
        self.assertEqual(hidden["switch_basis"], "no_observable_switch")
        self.assertGreater(hidden["search"]["unobservable_exact_one_switch_histories"], 0)
        competing = MosaicCaller(panel((a, b), (c, b), (a, d))).infer(read(query))
        self.assertEqual(competing["switch_basis"], "indistinguishable_retained_template")

    def test_loss_witnesses_and_censored_count(self):
        from unittest.mock import patch

        rng = random.Random(58)
        slots = [bytes(rng.choices(b"ACGT", k=40)) for _ in range(8)]
        other = [s.translate(bytes.maketrans(b"ACGT", b"CGTA")) for s in slots]
        caller = MosaicCaller(panel(slots, other))
        a, b = caller.panel.seqs
        with patch("recomb_eval.mosaic.STATE_LIMIT", 1):
            pure = caller.infer(read(a[:66]+a[141:]))
            self.assertNotEqual(pure["switch_detection"], "detected")
            self.assertEqual(pure["loss_status"], "present")
            template = a[:160] + b[160:240] + a[240:]
            for start, stop in ((66, 141), (138, 186)):
                core = template[:start]+template[stop:]
                row = caller.infer(read(core))
                self.assertEqual(row["switch_detection"], "detected", row["switch_basis"])
                self.assertIsNone(row["c1"])
                self.assertGreater(row["delta_lower_bound"], 0)
                self.assertLessEqual(row["event_count_min"], 2)
                self.assertGreaterEqual(row["event_count_max"], 2)
                if row["event_count_min"] != row["event_count_max"]:
                    self.assertEqual(row["events"], [])
                witnesses = [h for h in row["hypotheses"] if h["parents"] == ["0", "1", "0"]]
                self.assertTrue(witnesses)
                for hist in witnesses:
                    self.assertAlmostEqual(hist["observation_cost"], 0.)
                    for event in hist["events"]:
                        if event["read_cut_role"] == "loss_join_only":
                            self.assertEqual(event["kind"], "unknown")

    def test_graph_noise_locality(self):
        rng = random.Random(59)
        slots = [bytes(rng.choices(b"ACGT", k=40)) for _ in range(6)]
        other = [s.translate(bytes.maketrans(b"ACGT", b"CGTA")) for s in slots]
        caller = MosaicCaller(panel(slots, other))
        a, b = caller.panel.seqs
        for error, expected in ((50, "junction_only"), (114, "insufficient_evidence")):
            seq = bytearray(a[:120]+b[120:])
            seq[error] = next(x for x in b"ACGT" if x not in (a[error], b[error]))
            result = caller.infer(read(bytes(seq)))
            self.assertEqual(result["switch_detection"], "detected")
            event, = result["events"]
            self.assertEqual(event["location_class"], expected)

    def test_capped_noisy_hint_realigns_in_oriented_coordinates(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        rng = random.Random(61)
        a = [bytes(rng.choices(b"ACGT", k=40)), b"A"*40, bytes(rng.choices(b"ACGT", k=80))]
        b = [bytes(rng.choices(b"ACGT", k=40)), b"C"*40, bytes(rng.choices(b"ACGT", k=80))]
        caller = MosaicCaller(panel(a, b))
        left, right = caller.panel.seqs
        for cut, slots, errors in ((80, (3,), (34, 118)), (60, (None,), (34, 118)),
                                   (80, (3,), (34, 42, 50, 100, 110, 118))):
            core = bytearray(left[:cut] + right[cut:])
            for j in errors:
                core[j] = next(v for v in b"ACGT" if v not in (left[j], right[j]))
            raw = revcomp(b"NNN"+bytes(core)+b"NNNNN")
            hint = SimpleNamespace(parents=("0", "1"), switch_slots=slots,
                                   switch_core_ranges=((cut, cut),), strand="-",
                                   fit_score=-1000)
            with patch("recomb_eval.mosaic.STATE_LIMIT", 1):
                row = caller.infer(read(raw), None, hint)
            self.assertEqual(row["switch_detection"], "detected", row["switch_basis"])
            self.assertEqual(row["search_status"], "censored_state_or_edge_limit")
            self.assertIsNone(row["c1"])
            self.assertIsNone(row["delta"])
            self.assertAlmostEqual(row["c1_upper_bound"], caller.cfg["switch_cost"]+len(errors))
            self.assertAlmostEqual(row["delta_lower_bound"], row["c0"]-row["c1_upper_bound"])
            self.assertEqual(row["event_count_min"], 1)
            if len(errors) == 2:
                self.assertEqual(row["event_count_max"], 1)
                event, = row["events"]
                self.assertTrue(event["position_source"].startswith("censored_"))
                self.assertEqual(event["candidate_read_cut_ranges"], [])
            else:
                self.assertGreater(row["event_count_max"], 1)
                self.assertEqual(row["events"], [])
            for hist in row["hypotheses"]:
                e, = hist["events"]
                self.assertEqual((e["native_left"], e["native_right"]), (cut, cut))
                self.assertEqual((hist["strand"], e["read_cut"], e["raw_read_cut"]),
                                 ("-", cut+3, len(raw)-cut-3))

    def test_hint_loss_script_and_erased_donor(self):
        from recomb_eval.mosaic import _aligned_hint

        rng = random.Random(62)
        seqs = [bytes(rng.choices(b"ACGT", k=160)) for _ in range(2)]
        caller = MosaicCaller(panel(*[(seq[:40], seq[40:80], seq[80:]) for seq in seqs]))
        a, b = seqs
        core = a[:65]+b[95:]
        row = _aligned_hint(caller.panel, core, np.ones(len(core)), caller.cfg, (0, 1),
                            ((80, 80),), (65, 95), 0, "+", len(core))
        self.assertAlmostEqual(row["score"], 4+2*(3+15*.08))
        self.assertEqual([(g["native_start"], g["native_end"]) for g in row["losses"]],
                         [(65, 80), (80, 95)])
        self.assertEqual(row["events"][0]["position_source"], "censored_loss_at_switch")
        core = a[:40]+a[80:]
        self.assertIsNone(_aligned_hint(caller.panel, core, np.ones(len(core)), caller.cfg,
                          (0, 1, 0), ((40, 40), (80, 80)), (40, 80), 0, "+", len(core)))

    def test_shared_fuzzy_window_and_capped_negative(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        rng = random.Random(63)
        a, b = (bytes(rng.choices(b"ACGT", k=120)) for _ in range(2))
        caller = MosaicCaller(panel((a,), (b,)))
        core = bytearray(a)
        for i in (4, 114):
            core[i] = next(v for v in b"ACGT" if v not in (a[i], b[i]))
        raw = revcomp(b"NNNN"+bytes(core)+b"NNNNNN")
        ends = ("-", 6, len(raw)-4)
        hint = SimpleNamespace(strand="-", core_start=6, core_end=len(raw)-4)
        with patch.object(caller.ends, "locate", return_value=(ends, "")):
            self.assertIsNone(caller._window(raw)[0])
            with patch("recomb_eval.mosaic.STATE_LIMIT", 1):
                row = caller.infer(read(raw), None, hint)
        self.assertEqual(row["window_basis"], "shared_approximate_clipped_ends")
        self.assertEqual(row["oriented_core"], [4, 124])
        self.assertEqual(row["switch_detection"], "not_detected")
        self.assertEqual(row["event_count_max"], 0)
        self.assertEqual(row["c1_lower_bound"], caller.cfg["switch_cost"])

    def test_proposal_precedes_search_and_survives_edge_cap(self):
        from unittest.mock import patch
        from recomb_eval.mosaic import _aligned_hint

        rng = random.Random(83)
        parts = [[bytes(rng.choices(b"ACGT", k=48)) for _ in range(2)] for _ in range(2)]
        caller = MosaicCaller(panel(*parts))
        core = bytearray(parts[0][0]+parts[1][1])
        core[38] = next(x for x in b"ACGT" if x != core[38])
        core = bytes(core)
        diag = {"paths": [dict(parents=["0", "1"], sources=["seed", "marker"],
                               tried=1, feasible=1, best=5.)]}

        def proposal(p, query, weights, cfg, s, t, lo, strand, size):
            self.assertIsNone(s)
            self.assertIsNone(t)
            row = _aligned_hint(p, query, weights, cfg, (0, 1), ((48, 48),),
                                (), lo, strand, size)
            self.assertIsNotNone(row)
            return [row], diag

        with patch("recomb_eval.mosaic_candidates.propose", side_effect=proposal) as propose, \
                patch("recomb_eval.mosaic.EDGE_LIMIT", 0):
            row = caller.infer(read(core))
        propose.assert_called_once()
        self.assertEqual(row["proposals"], diag)
        self.assertEqual(row["search"]["switch"]["limit_resource"], "edges")
        self.assertAlmostEqual(row["search"]["switch"]["ceiling"], 5.+caller.cfg["tolerance"])
        self.assertEqual(row["switch_detection"], "detected")
        self.assertIsNone(row["c1"])
        self.assertAlmostEqual(row["delta_lower_bound"], row["c0"]-5.)
        json.dumps(row, allow_nan=False)

    def test_multiple_native_losses_and_ambiguous_windows(self):
        rng = random.Random(84)
        seq = bytes(rng.choices(b"ACGT", k=120))
        caller = MosaicCaller(panel((seq,),))
        retained = seq[:32]+seq[44:70]+seq[84:]
        self.assertTrue(caller.panel.single_template(retained))
        self.assertFalse(caller.panel.single_template(retained[:35]+b"N"+retained[36:]))
        raw = seq+seq
        row = caller.infer(read(raw))
        self.assertEqual(row["switch_detection"], "insufficient_evidence")
        windows = row["window_alternatives"]
        self.assertGreater(len(windows), 1)
        for window in windows:
            lo, hi = window["oriented_core"]
            self.assertEqual(window["terminal_cost"], len(raw)-(hi-lo))

    def test_invalid_calibration(self):
        for config in [dict(switch_cost=0), dict(gap_extend=-1),
                       dict(tolerance=float("nan")), dict(extra=1)]:
            with self.assertRaises(ValueError):
                _config(config)
