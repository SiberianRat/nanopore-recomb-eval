"""Independent synthetic origins and direct parity with the installed teacher."""

import contextlib
import csv
from dataclasses import asdict, replace
import importlib.util
import io
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from recomb_eval.breakmap import (_MosaicLoss, _PanelWords, _anchored_cuts, _closed_ranges, _diagnostics,
                                  _independent, _observations, _retained_pair_cuts,
                                  _homologous_cuts, _mosaic_loss, _read_brackets, _single_loss_cost,
                                  integrate, load_panel, main, refine)
from recomb_eval.breakmap_plot import plot_page
from recomb_eval.io_preprocess import FastqRead, revcomp
from recomb_eval.reference import construct
from recomb_eval.structure import StructureCall, StructureCaller


def make_parents():
    rng = random.Random(2138)
    a = bytes(rng.choices(b"ACGT", k=750))
    b = bytearray(a)
    for i in range(len(b)):
        if i % 3 == 0 or i in (249, 250, 349, 350, 499, 500):
            b[i] = rng.choice([x for x in b"ACGT" if x != a[i]])
    return a, bytes(b)


def parent(name, seq):
    return construct(name, [seq[i:i + 50] for i in range(0, len(seq), 50)])


def inputs(root, reads, overlap=False, sequences=None):
    a, b = sequences or make_parents()
    with (root / "panel.fa").open("w") as fa, (root / "tiles.tsv").open("w") as tiles:
        tiles.write("gene\tfrag\tseq\tis_long\n")
        for g, seq in (("A", a), ("B", b)):
            fa.write(f">{g}\n{seq.decode()}\n")
            for i in range(15):
                start = max(0, i * 50 - (4 if overlap else 0))
                tile = seq[start:(i + 1) * 50]
                if overlap and i == 0:
                    tile = b"G" * 34 + tile
                if overlap and i == 14:
                    tile += b"C" * 35
                tiles.write(f"{g}\tf{i + 1}\t{tile.decode()}\t{int(overlap)}\n")
    directory = root / "reads"
    directory.mkdir()
    with (directory / "synthetic.fastq").open("w") as fq:
        for name, seq in reads:
            fq.write(f"@{name} synthetic\n{seq.decode()}\n+\n{'I' * len(seq)}\n")
    return ["--fastq", str(directory), "--design", str(root / "panel.fa"), "--teacher-ref",
            str(root / "panel.fa"), "--teacher-fragments", str(root / "tiles.tsv"),
            "--out", str(root / "out")]


def table(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


class RefinementTests(unittest.TestCase):
    def test_disconnected_optimal_cuts_and_competition(self):
        a, b = b"CATATGGTCTATCTCTTACTCAAC", b"CGGAAATATGCTTTTCATAACCGA"
        query = b"CATATGGTCTCTCTTCATAACCGA"
        panel = {"A": parent("A", a), "B": parent("B", b)}
        # Minimum one edit at 10, 13 and 14. 11 and 12 cannot join the components.
        self.assertEqual(_retained_pair_cuts(query, ("A", "B"), panel, 1, (9, 16), [10])[2],
                         "competitive_retained_partner")
        panel = {"A": parent("A", b"G"*20 + a + b"A"*20),
                 "B": parent("B", b"C"*20 + b + b"T"*20)}
        for nominal, cost, expected in (([30, 31], 1, ((30, 30), (33, 34))),
                                        ([31, 32], 1, None), ([30], 2, None)):
            cuts, _, reason = _retained_pair_cuts(b"G"*20 + query + b"T"*20, ("A", "B"),
                                                  panel, cost, (29, 36), nominal)
            self.assertEqual(None if cuts is None else _closed_ranges(cuts), expected, reason)

    def test_exact_loss_class_includes_both_boundaries(self):
        for seq in (b"ACACACAC", b"AGCTTACAACT", b"AAAAAAAA"):
            for size in range(1, len(seq) + 1):
                for a in range(len(seq) - size + 1):
                    retained = seq[:a] + seq[a + size:]
                    expected = [i for i in range(len(seq) - size + 1)
                                if seq[:i] + seq[i + size:] == retained]
                    loss = _MosaicLoss(seq, (), (), (), (a, a + size))
                    self.assertEqual(list(loss.starts), expected)
                    self.assertEqual(loss.envelope, (expected[0], expected[-1] + size))

    def test_intrinsic_panel_counts_and_exact_allele_groups(self):
        word = b"AACTGTGAC"
        unique_slot = b"ACTCGATATTGACCTGTGCGATCTGCA"
        panel = {p.construct_id: p for p in (
            construct("A", (word, unique_slot, b"CCCCCCCCCCCC", b"GTTTTAGAC")),
            construct("B", (b"CCAAAACT", b"GTGAC", b"CCCCCCCCCCCC", b"AAAAAAAAA")),
            construct("C", (b"TGTGTGTGT", b"TTT", b"TTTTTTTTTT", b"CCCCCTTTC")))}
        # A's first word occurs across a different parent's slot boundary.
        # Its third slot is exactly shared; its second allows three disjoint words.
        rows = {(r["parent"], r["slot"]): r for r in _PanelWords(panel).rows}
        for (g, slot), row in rows.items():
            fragment = panel[g].fragments[slot - 1]
            best = [0] * (len(fragment) + 1)
            for end in range(1, len(best)):
                best[end] = best[end - 1]
                if end >= 9:
                    w = fragment[end - 9:end]
                    occurrences = sum(p.full_seq.startswith(w, i) for p in panel.values()
                                      for i in range(len(p.full_seq) - 8))
                    if occurrences == 1:
                        best[end] = max(best[end], best[end - 9] + 1)
            self.assertEqual(row["panel_unique_9mers"], best[-1])
            members = {key for key, r in rows.items() if r["allele_group"] == row["allele_group"]}
            self.assertEqual(members, {(name, slot) for name, p in panel.items()
                                       if p.fragments[slot - 1] == fragment})
        self.assertEqual([rows["A", i]["panel_unique_9mers"] for i in (1, 2, 3)], [0, 3, 0])

    def test_partial_loss_slot_projection_and_ambiguous_homology(self):
        a, _ = make_parents()
        call = StructureCall("deletion_recombination", "supported", parents=("A", "B"),
                             switch_slots=(8,), deletion_start=120, deletion_end=180)
        for ambiguous in (False, True):
            source = a[:115] + b"A" * 11 + a[126:] if ambiguous else a
            pa = parent("A", source)
            parts = list(pa.fragments)
            pos, insert = (20, b"A") if ambiguous else (10, b"GTCAT")
            parts[2] = parts[2][:pos] + insert + parts[2][pos:]
            pb = construct("B", parts)
            panel = {"A": pa, "B": pb}
            loss = _mosaic_loss(call, panel)
            self.assertEqual(loss.project(pa, panel), (120, 180))
            self.assertEqual(loss.project(pb, panel), None if ambiguous else (125, 185))

    def test_tied_indel_placements_and_single_parent_loss(self):
        x, y = _homologous_cuts(b"CAAAAG", b"CAAAG")
        cells = set(zip(x, y))
        self.assertTrue({(2, 1), (2, 2), (4, 3), (4, 4)} <= cells)
        self.assertEqual(_single_loss_cost(b"ACGTTT", b"ACGACGACTTT"), 0)
        self.assertEqual(_single_loss_cost(b"ACGTTG", b"ACGACGACTTT"), 1)

    def test_known_single_double_and_off_boundary(self):
        a, b = make_parents()
        pa, pb = parent("A", a), parent("B", b)
        for cut in (250, 317, 350):
            windows, reason = refine(a[:cut] + b[cut:], [pa, pb])
            self.assertIsNotNone(windows, reason)
            lo, hi = windows[0]
            self.assertLessEqual(lo, cut)
            self.assertGreaterEqual(hi, cut)
            self.assertLessEqual(hi - lo, 2)
        self.assertEqual(refine(a[:250] + b[250:500] + a[500:], [pa, pb, pa])[0],
                         [(250, 250), (500, 500)])

    def test_shared_interval_and_no_evidence(self):
        a, b = make_parents()
        b = b[:325] + a[325:375] + b[375:]
        pa, pb = parent("A", a), parent("B", b)
        self.assertEqual(refine(a[:350] + b[350:], [pa, pb])[0], [(325, 375)])
        for read, path in ((a, [pa, pb]), (a, [pa, pa]), (a[:350] + b[351:], [pa, pb]),
                           (a[:250] + b[250:254] + a[254:], [pa, pb, pa])):
            self.assertIsNone(refine(read, path)[0])
        changed_layout = construct("B", [b[:49], b[49:100], *pb.fragments[2:]])
        self.assertEqual(refine(a[:350] + b[350:], [pa, changed_layout])[1],
                         "unequal_design_coordinates")

    def test_balanced_indels_and_off_target(self):
        a, b = make_parents()
        pa, pb = parent("A", a), parent("B", b)
        mosaic = a[:350] + b[350:]
        seq = mosaic[:86] + mosaic[87:130] + b"A" + mosaic[130:]
        self.assertIsNone(refine(seq, [pa, pb])[0])
        self.assertIsNone(refine(b"N" * len(seq), [pa, pb])[0])
        shifted = b[:310] + a[313:343] + b[340:]
        self.assertEqual(refine(a[:350] + shifted[350:], [pa, parent("B", shifted)])[1],
                         "ambiguous_or_gapped_donor_alignment")


REAL = all(importlib.util.find_spec(pkg) for pkg in ("edlib", "scfvrecomb"))
PLOT = importlib.util.find_spec("matplotlib") is not None


@unittest.skipUnless(REAL, "requires the external teacher and structure extra")
class IntegrationTests(unittest.TestCase):
    @unittest.skipUnless(PLOT, "requires the plot extra")
    def test_cli_disconnected_components_on_both_strands(self):
        from matplotlib.figure import Figure
        a, b = make_parents()
        a = a[:340] + b"CATATGGTCTATCTCTTACTCAAC" + a[364:]
        b = b[:340] + b"CGGAAATATGCTTTTCATAACCGA" + b[364:]
        raw = b"GGC" + a[:100] + a[160:340] + b"CATATGGTCTCTCTTCATAACCGA" + b[364:] + b"CA"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = inputs(root, [("plus", raw), ("minus", revcomp(raw))], sequences=(a, b))
            subprocess.run([sys.executable, "-B", "-m", "recomb_eval.breakmap", *args, "--plot"],
                           check=True, capture_output=True, text=True)
            out = root / "out"
            rows = table(out / "events.tsv")
            self.assertEqual(len(rows), 2)
            for e, strand in zip(rows, "+-"):
                self.assertEqual((e["resolution"], e["index"], e["left_parent"], e["right_parent"],
                                  e["strand"]), ("cut_set", "1", "A", "B", strand))
                for key in ("read_cut_lo", "read_cut_hi", "cut_lo", "cut_hi", "left_design_bound"):
                    self.assertEqual(e[key], "")
                ranges = json.loads(e["read_cut_ranges"])
                self.assertEqual(ranges, [[293, 293], [296, 297]])
                self.assertEqual(json.loads(e["nominal_read_cut_ranges"]), [[293, 293]])
                self.assertFalse(any(lo <= 295 <= hi for lo, hi in ranges))
                self.assertEqual(sum(hi-lo for lo, hi in ranges), 1)
                self.assertEqual(sum(hi-lo+1 for lo, hi in ranges), 3)
            self.assertIn("[293, 293] ∪ [296, 297]", (out / "fragments.svg").read_text("utf-8"))

            # Component geometry takes precedence even if a product also supplies
            # normalized-design scalar bounds. Inspect the actual matplotlib artists.
            rows[0].update(resolution="bracket", coordinate_system="normalized_design",
                           cut_lo="100", cut_hi="400", slot_first="3", slot_last="9")
            with (out / "events.tsv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, rows[0], delimiter="\t")
                writer.writeheader()
                writer.writerows(rows)
            def inspect(fig, *args, **kwargs):
                lines = fig.axes[0].lines
                positions = [[round(x*len(raw)/15) for x in line.get_xdata()]
                             for line in lines if line.get_color() == "#134c66"]
                self.assertEqual(positions, [[293], [296, 297]])
                self.assertFalse(any(line.get_color() == "black" for line in lines))
            with patch.object(Figure, "savefig", inspect):
                plot_page(out, root / "geometry.svg", read_ids=["plus"])

    def test_double_switch_multiple_global_projections(self):
        a, b = make_parents()
        raw = b"GGC" + a[:100] + a[160:250] + b"N" + b[250:500] + b"N" + a[500:] + b"CA"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            main(inputs(root, [("plus", raw), ("minus", revcomp(raw))]))
            events = table(root / "out/events.tsv")
            for name in ("plus", "minus"):
                rows = [e for e in events if e["id"] == name]
                self.assertEqual([(e["index"], e["left_parent"], e["right_parent"])
                                  for e in rows], [("1", "A", "B"), ("2", "B", "A")])
                self.assertEqual([json.loads(e["read_cut_ranges"]) for e in rows],
                                 [[[193, 194]], [[444, 445]]])
                self.assertTrue(all(e["read_cut_ranges"] == e["nominal_read_cut_ranges"] for e in rows))
                # Independently check every exported combination on a single
                # end-to-end alignment, including the intervening retained run.
                from edlib import align
                target = a[:100] + a[160:250] + b[250:500] + a[500:]
                for first in (193, 194):
                    for second in (444, 445):
                        parts = ((raw[3:first], target[:190]), (raw[first:second], target[190:440]),
                                 (raw[second:-2], target[440:]))
                        self.assertEqual(sum(align(q, t)["editDistance"] for q, t in parts), 2)

    def test_double_switch_cannot_combine_incompatible_tracebacks(self):
        from edlib import align
        from scfvrecomb.detect import Call
        a, b = make_parents()
        a = a[:238] + b"A"*74 + a[312:]
        b = b[:238] + b"A"*74 + b[312:]
        panel = {"A": parent("A", a), "B": parent("B", b)}
        retained = a[:100] + a[160:250] + b[250:300] + a[300:]
        core = retained[:200] + retained[201:]
        x, y = _homologous_cuts(retained, core)
        self.assertEqual(list(y[x == 190]), [189, 190])
        self.assertEqual(list(y[x == 240]), [239, 240])
        parts = ((core[:189], retained[:190]), (core[189:240], retained[190:240]),
                 (core[240:], retained[240:]))
        self.assertGreater(sum(align(q, t)["editDistance"] for q, t in parts), 1)
        t = Call("full_length", "+", len(core), "A", 0, 0, 0, False, None, None, None)
        s = StructureCall("deletion_recombination", "supported", "+", 0, len(core),
                          ("A", "B", "A"), switch_slots=(6, 7), deletion_start=100,
                          deletion_end=160, deletion_bp=60, residual_edits=1)
        _, events = integrate(FastqRead("repeat", core, b"I"*len(core), 40), t, s, panel,
                              {g: p.split_coords for g, p in panel.items()})
        self.assertEqual([e.read_cut_ranges for e in events], [(), ()])

    def test_independent_distal_switch_and_masked_exteriors(self):
        from scfvrecomb.detect import Call
        a, b = make_parents()
        core = a[:118] + b"N" + a[119:120] + a[180:350] + b[350:]
        raw = b"GGC" + core + b"CA"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            main(inputs(root, [("plus", raw), ("minus", revcomp(raw))]))
            for r, e in zip(table(root / "out/reads.tsv"), table(root / "out/events.tsv")):
                self.assertEqual(json.loads(r["loss_exterior_support"]), [False, False])
                self.assertEqual((r["loss_join_status"], r["forward_loss_join"]),
                                 ("weak_or_ambiguous_loss_join", ""))
                self.assertEqual(json.loads(r["loss_join_ranges"]), [[123, 123]])
                self.assertEqual((e["reason"], json.loads(e["read_cut_ranges"])),
                                 ("independent_distal_switch", [[293, 293]]))

        panel = {"A": parent("A", a), "B": parent("B", b)}
        s = StructureCall("deletion_recombination", "supported", "+", 0, len(core),
                          ("A", "B"), switch_slots=(8,), deletion_start=120,
                          deletion_end=180, deletion_bp=60, residual_edits=1)
        t = Call("full_length", "+", len(core), "A", 0, 0, 0, False, None, None, None,
                 missing_slots=[3])
        def locate(seq=core, call=s, teacher=t):
            return integrate(FastqRead("distal", seq, b"I"*len(seq), 40), teacher, call, panel,
                             {g: p.split_coords for g, p in panel.items()})
        row, (event,) = locate()
        self.assertEqual(row["loss_exterior_support"], [False, True])
        self.assertEqual(event.read_cut_ranges, ((290, 290),))
        self.assertEqual(row["loss_join_status"], "weak_or_ambiguous_loss_join")
        for args in (dict(teacher=replace(t, strand="-")), dict(call=replace(s, residual_edits=0)),
                     dict(teacher=replace(t, missing_slots=[3, 7]))):
            self.assertFalse(locate(**args)[1][0].read_cut_ranges)
        # This short contrary allele supplies only one independent observation.
        isolated = core[:500] + a[560:570] + core[510:]
        isolated_cost = 1 + sum(x != y for x, y in zip(a[560:570], b[560:570]))
        self.assertEqual(locate(isolated, replace(s, residual_edits=isolated_cost))[1][0].read_cut_ranges,
                         ((290, 290),))
        panel["C"] = parent("C", b)
        self.assertFalse(locate()[1][0].read_cut_ranges)

    def test_distal_rival_requires_position_mask_and_a_disjoint_block(self):
        from edlib import align
        from scfvrecomb.detect import Call
        a, b = make_parents()
        template = a[:350] + b[350:]
        retained = template[:120] + template[180:]
        def change(base):
            return b"ACGT"[(b"ACGT".index(base) + 1) % 4]

        # Exercise both the retained switch crop and the other side of the loss.
        for locus, base in ((560, b), (60, a)):
            for size, shift, masked, expected in (
                    (9, 0, False, True), (18, 0, False, False), (18, 0, True, True),
                    (18, 22, False, True), (18, 100, False, True)):
                with self.subTest(locus=locus, size=size, shift=shift, masked=masked):
                    allele = bytearray(base[locus:locus + size])
                    for j in range(4, size, 9):
                        allele[j] = change(allele[j])
                    mosaic = template[:locus] + allele + template[locus + size:]
                    core = mosaic[:118] + b"N" + mosaic[119:120] + mosaic[180:]
                    rival = bytearray(base)
                    for j in range(0, len(rival), 4):
                        rival[j] = change(rival[j])
                    slot = locus // 50 * 50
                    rival[slot:slot + 50] = base[slot:slot + 50]
                    start = locus + shift
                    rival[start:start + size] = allele
                    panel = {g: parent(g, seq) for g, seq in (("A", a), ("B", b), ("C", bytes(rival)))}
                    tiles = {g: list(p.split_coords) for g, p in panel.items()}
                    if masked:
                        tiles["C"][2] = (start, start + size)
                    teacher = Call("full_length", "+", len(core), "A", 0, 0, 0, False, None, None,
                                   None, missing_slots=[3])
                    call = StructureCall("deletion_recombination", "supported", "+", 0, len(core),
                                         ("A", "B"), switch_slots=(8,), deletion_start=120, deletion_end=180,
                                         deletion_bp=60, residual_edits=align(core, retained)["editDistance"])
                    q = locus if locus < 120 else locus - 60
                    words = _PanelWords(panel)
                    raw_hits = [(i, i) for i in range(q - 8, q + size)
                                if words.specific.get(core[i:i + 9]) == "C"]
                    self.assertGreaterEqual(len(list(_independent(raw_hits))), size // 9)
                    trace = _observations(core, core, 0, ["C"], panel, {})
                    aligned = [(i, d) for i, d in trace["C"] if (i, i) in raw_hits]
                    self.assertEqual(len(list(_independent(aligned))), 0 if shift else size // 9)
                    _, (event,) = integrate(FastqRead("rival", core, b"I"*len(core), 40), teacher,
                                            call, panel, tiles, panel_words=words)
                    self.assertEqual(event.read_cut_ranges, ((290, 290),) if expected else ())
                    if not expected:
                        self.assertEqual(event.reason, "opposing_retained_markers")

    def test_improved_split_requires_the_best_compatible_global_projection(self):
        import numpy as np
        from edlib import align
        from scfvrecomb.detect import Call
        a, b = make_parents()
        b = b[:349] + b"T" + b[350:]
        retained = a[:120] + a[180:350] + b[350:]
        core = retained[:290] + a[350:351] + retained[290:]
        raw = b"GGC" + core + b"CA"
        self.assertEqual(align(core, retained)["editDistance"], 1)
        # Direct edit scores at the two global projections. The extra base
        # extends A; only the second cut can join perfect anchored flanks.
        crop = core[200:400]
        def split_cost(q):
            left = align(crop[:q], a[260:], mode="SHW")["editDistance"]
            right = align(crop[q:][::-1], b[:459][::-1], mode="SHW")["editDistance"]
            return left + right
        self.assertEqual([split_cost(q) for q in (90, 91)], [1, 0])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            main(inputs(root, [("plus", raw), ("minus", revcomp(raw))], sequences=(a, b)))
            rows = table(root / "out/reads.tsv")
            events = table(root / "out/events.tsv")
            self.assertEqual(len(events), 2)
            for r, e in zip(rows, events):
                self.assertEqual((r["forward_loss_join"], json.loads(r["loss_join_ranges"])),
                                 ("123", [[123, 123]]))
                self.assertEqual((e["resolution"], e["split_edit_gain"]), ("cut_set", "1"))
                self.assertEqual(json.loads(e["nominal_read_cut_ranges"]), [[293, 294]])
                self.assertEqual(json.loads(e["read_cut_ranges"]), [[294, 294]])

        teacher = Call("full_length", "+", len(core), "A", 0, 0, 0, False, None, None, None)
        call = StructureCall("deletion_recombination", "supported", "+", 0, len(core),
                             ("A", "B"), switch_slots=(8,), deletion_start=120, deletion_end=180,
                             deletion_bp=60, residual_edits=1)
        panel = {"A": parent("A", a), "B": parent("B", b)}
        # An improvement from crossing a native mask cannot be spliced into
        # this crop. Equally, scoring the worse nominal placement at gain zero
        # must fail when there is a cheaper compatible placement.
        for masks, gain, expected in (([], 1, [291]), ([(350, 351)], 1, []), ([], 0, [])):
            cuts = _anchored_cuts(core, retained, ("A", "B"), panel, (200, 260, 260, 200),
                                  (391, 450, 450, 390), np.array([290, 291]), None, 0,
                                  {"A": masks, "B": []}, gain)
            self.assertEqual(cuts.tolist(), expected)
        def locate(t=teacher, s=call):
            return integrate(FastqRead("cost", core, b"I"*len(core), 40), t, s, panel,
                             {g: p.split_coords for g, p in panel.items()})[1][0]
        for t, s in ((replace(teacher, strand="-"), call), (replace(teacher, missing_slots=[8]), call),
                     (teacher, replace(call, parents=("B", "A")))):
            self.assertFalse(locate(t, s).read_cut_ranges)
        c = bytearray(b)
        for d in (398, 458, 514, 623, 681):
            c[d] = next(base for base in b"ACGT" if base != c[d])
        panel["C"] = parent("C", bytes(c))
        self.assertEqual(locate().read_cut_ranges, ((291, 291),))
        c[681] = b[681]
        panel["C"] = parent("C", bytes(c))
        self.assertEqual(locate().reason, "competitive_retained_partner")

    def test_improved_double_split_has_one_compatible_zero_edit_path(self):
        a, b = make_parents()
        first, middle, last = a[:100] + a[160:251], b[250:501], a[500:]
        core = first + middle + last
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            main(inputs(root, [("double", core)]))
            row, = table(root / "out/reads.tsv")
            events = table(root / "out/events.tsv")
            self.assertEqual(row["structure_residual_edits"], "2")
            self.assertEqual([e["split_edit_gain"] for e in events], ["1", "1"])
            self.assertEqual([json.loads(e["nominal_read_cut_ranges"]) for e in events],
                             [[[190, 191]], [[441, 442]]])
            cuts = [len(first), len(first) + len(middle)]
            self.assertEqual([json.loads(e["read_cut_ranges"]) for e in events],
                             [[[cut, cut]] for cut in cuts])
            self.assertEqual(core[cuts[0]:cuts[1]], b[250:501])

    def test_distal_switch_challenged_by_single_parent_with_internal_loss(self):
        from scfvrecomb.detect import Call
        a, b = make_parents()
        core = bytearray(a[:120] + a[180:350] + b[350:])
        for q in range(101, 122, 2):
            core[q] = next(nt for nt in b"ACGT" if nt != core[q])
        core = bytes(core)
        # C matches the errors near the masked seam and has six substitutions
        # on each distal flank. A local two-donor fit beats each local challenger.
        c = bytearray(core[:120] + a[120:180] + core[120:])
        for d in (*range(216, 317, 20), *range(376, 477, 20)):
            c[d] = next(nt for nt in b"ACGT" if nt != c[d])
        panel = {"A": parent("A", a), "B": parent("B", b)}
        t = Call("full_length", "+", len(core), "A", 0, 0, 0, False, None, None, None,
                 missing_slots=[3, 4])
        s = StructureCall("deletion_recombination", "supported", "+", 0, len(core),
                          ("A", "B"), switch_slots=(8,), deletion_start=120,
                          deletion_end=180, deletion_bp=60, residual_edits=11)
        def event():
            return integrate(FastqRead("switch", core, b"I"*len(core), 40), t, s, panel,
                             {g: p.split_coords for g, p in panel.items()})[1][0]
        self.assertEqual(event().read_cut_ranges, ((290, 290),))
        panel["C"] = parent("C", bytes(c))
        self.assertEqual(_single_loss_cost(core, bytes(c)), 12)
        rejected = event()
        self.assertEqual((rejected.reason, rejected.read_cut_ranges),
                         ("competitive_single_parent_with_loss", ()))

    def test_shared_retained_alignment_two_sides_and_alternate_partner(self):
        from scfvrecomb.detect import Call
        a, b = make_parents()
        pa = parent("A", a)
        parts = list(parent("B", b).fragments)
        parts[1] += b"AGT"
        parts[7] += b"GTCAT"
        pb = construct("B", parts)
        panel = {"A": pa, "B": pb}
        template = b"".join(pa.fragments[:5] + pb.fragments[5:10] + pa.fragments[10:])
        # Fixed loss starts at 330, 331 or 332. A two-base read insertion
        # and unequal end adapters shift both read windows on the forward axis.
        raw = b"GCACCTA" + template[:82] + b"TC" + template[82:331] + template[391:] + b"TTGCA"
        for direction, seq, lo, hi in (("+", raw, 7, len(raw) - 5),
                                       ("-", revcomp(raw), 5, len(raw) - 7)):
            t = Call("full_length", direction, len(seq), "A", 0, 0, 0, False, None, None, None)
            s = StructureCall("deletion_recombination", "supported", direction, lo, hi,
                              ("A", "B", "A"), switch_slots=(6, 11), deletion_start=331,
                              deletion_end=391, deletion_bp=60, residual_edits=2)
            read = FastqRead("ambiguous", seq, b"I" * len(seq), 40)
            for start in (330, 331, 332):
                r, events = integrate(read, t, replace(s, deletion_start=start, deletion_end=start+60),
                                      panel, {g: p.split_coords for g, p in panel.items()})
                self.assertEqual(r["loss_start_range"], (330, 332))
                self.assertEqual(r["loss_join_ranges"], [(339, 341)])
                self.assertEqual(r["loss_join_count"], 3)
                self.assertIsNone(r["forward_loss_join"])
                self.assertEqual(r["deletion_projections"], [("A", 330, 392), ("B", 333, 395)])
                for e, cut in zip(events, (259, 454)):
                    self.assertEqual(e.strand, direction)
                    self.assertLessEqual(e.cut_lo, cut)
                    self.assertGreaterEqual(e.cut_hi, cut)
                self.assertLess(events[0].cut_hi, 339)
                self.assertGreater(events[1].cut_lo, 341)
        # C can replace B before the loss, but diverges from the second retained B flank.
        panel["C"] = construct("C", pb.fragments[:8] + pa.fragments[8:12] + pb.fragments[12:])
        r, (first, second) = integrate(read, t, s, panel, {g: p.split_coords for g, p in panel.items()})
        self.assertEqual(first.reason, "competitive_retained_partner")
        self.assertIsNone(first.cut_lo)
        self.assertEqual(second.resolution, "bracket")
        pair = next(v for v in r["donor_slot_evidence"] if v["parent"] == "B")
        measured = next(v for v in r["panel_slot_evidence"] if v["parent"] == "B")
        self.assertGreater(pair["counts"][5], 0)
        self.assertGreater(measured["usable"][5], 0)
        self.assertEqual(measured["counts"][5], 0)

    def test_shift_occludes_one_switch_and_requires_external_witnesses(self):
        from scfvrecomb.detect import Call
        a, b = make_parents()
        template = a[:250] + b[250:500] + a[500:]
        a = a[:180] + template[240:253] + a[193:]
        original_b = b
        b = a[:250] + b[250:]
        template = a[:250] + b[250:500] + a[500:]
        core = template[:184] + template[244:]
        panel = {"A": parent("A", a), "B": parent("B", b)}
        s = StructureCall("deletion_recombination", "supported", "+", 0, len(core),
                          ("A", "B", "A"), switch_slots=(6, 11), deletion_start=184,
                          deletion_end=244, deletion_bp=60, residual_edits=0)
        t = Call("full_length", "+", len(core), "A", 0, 0, 0, False, None, None, None)
        def locate(seq, call):
            return integrate(FastqRead("read", seq, b"I" * len(seq), 40), t, call, panel,
                             {g: p.split_coords for g, p in panel.items()})
        row, (first, second) = locate(core, s)
        self.assertEqual(row["loss_start_range"], (179, 194))
        self.assertEqual(first.resolution, "unknown")
        self.assertIsNone(first.read_cut_lo)
        self.assertEqual(second.resolution, "bracket")
        inserted = core[:185] + b"N" + core[185:]
        row, _ = locate(inserted, replace(s, core_end=len(inserted), residual_edits=1))
        self.assertEqual(row["loss_join_status"], "supported")
        self.assertEqual(row["loss_join_ranges"], [(179, 195)])
        self.assertEqual(row["loss_join_count"], 17)
        # Representative starts at 190, so neither immediate flank contains bp 174.
        row, events = locate(core[:174] + b"N" + core[175:],
                             replace(s, deletion_start=190, deletion_end=250, residual_edits=1))
        self.assertEqual(row["loss_placement_count"], 16)
        self.assertEqual(row["loss_join_status"], "weak_or_ambiguous_loss_join")
        self.assertTrue(all(e.cut_lo is None for e in events))
        # Alternative within-slot alignments on B make some transferred endpoints ambiguous.
        panel["B"] = parent("B", original_b)
        row, events = locate(core, s)
        self.assertNotIn("B", [g for g, _, _ in row["deletion_projections"]])
        self.assertIsNone(events[0].cut_lo)
        self.assertEqual(events[1].reason, "conditional_retained_slot_mask_flanks")
        self.assertLessEqual(events[1].cut_lo, 440)
        self.assertGreaterEqual(events[1].cut_hi, 440)

    def test_inexact_transfer_and_bounded_loss_flanks_on_both_strands(self):
        from scfvrecomb.detect import Call
        a, b = make_parents()
        c = bytes(random.Random(716).choices(b"ACGT", k=750))
        c = c[:300] + b[300:400] + c[400:]
        parts = list(parent("A", a).fragments)
        # Duplicating the base at B's loss end gives A two optimal transfers.
        parts[6] = b[300:331] + b[330:350]
        panel = {"A": construct("A", parts), "B": parent("B", b), "C": parent("C", c)}
        footprints = {g: p.split_coords for g, p in panel.items()}
        core = a[:250] + b[250:331] + b[391:500] + c[500:]
        for direction in ("+", "-"):
            for damaged in (False, True):
                with self.subTest(direction=direction, damaged=damaged):
                    raw = b"GGC" + (core[:329] + b"N" + core[330:] if damaged else core) + b"CA"
                    lo, hi = 3, len(raw) - 2
                    if direction == "-":
                        raw, lo, hi = revcomp(raw), 2, len(raw) - 3
                    read = FastqRead("local", raw, b"I" * len(raw), 40)
                    t = Call("full_length", direction, len(raw), "A", 0, 0, 0, False, None, None, None)
                    s = StructureCall("deletion_recombination", "supported", direction, lo, hi,
                                      ("A", "B", "C"), switch_slots=(6, 11), deletion_start=331,
                                      deletion_end=391, deletion_bp=60, residual_edits=int(damaged))
                    row, (left, right) = integrate(read, t, s, panel, footprints)
                    self.assertEqual(row["mapped_deletion"], ())
                    self.assertEqual(row["deletion_projections"], [("B", 330, 392), ("C", 330, 392)])
                    self.assertEqual(row["loss_join_ranges"], [(333, 335)])
                    self.assertIsNone(row["forward_loss_join"])
                    self.assertEqual(row["loss_join_status"], "supported_bounded_flanks" if damaged
                                     else "supported")
                    self.assertEqual((left.reason, right.reason),
                                     ("conditional_retained_slot_mask_and_bounded_loss_flanks",
                                      "conditional_retained_bounded_loss_flanks") if damaged else
                                     ("conditional_retained_slot_mask_flanks", "conditional_retained_mosaic_flanks"))
                    for e, pair, bounds in ((left, ("A", "B"), (236, 270, 233, 267)),
                                            (right, ("B", "C"), (426, 460, 483, 517))):
                        self.assertEqual((e.left_parent, e.right_parent), pair)
                        self.assertEqual((e.strand, e.coordinate_system, e.resolution),
                                         (direction, "forward_read", "bracket"))
                        self.assertEqual((e.read_cut_lo, e.read_cut_hi, e.left_design_bound,
                                          e.right_design_bound), bounds)

    def test_bounded_seam_abstentions_and_independent_switches(self):
        from scfvrecomb.detect import Call
        a, b = make_parents()
        panel = {"A": parent("A", a), "B": parent("B", b)}
        core = a[:250] + b[250:331] + b[391:500] + a[500:]
        damaged = core[:329] + b"N" + core[330:]
        t = Call("full_length", "+", len(core), "A", 0, 0, 0, False, None, None, None)
        s = StructureCall("deletion_recombination", "supported", "+", 0, len(core),
                          ("A", "B", "A"), switch_slots=(6, 11), deletion_start=331,
                          deletion_end=391, deletion_bp=60, residual_edits=1)
        def locate(seq=damaged, call=s, teacher=t, footprints=None):
            return integrate(FastqRead("test", seq, b"I" * len(seq), 40), teacher, call, panel,
                             footprints or {g: p.split_coords for g, p in panel.items()})

        # In the 27-base search region one remaining exact word does not suffice.
        one_word = core[:315] + b"N" + core[316:324] + b"N" + core[325:]
        # Duplicating all outside left windows in an adapter defeats raw uniqueness.
        for seq, call, teacher in ((one_word, replace(s, residual_edits=2), t),
                                   (damaged + core[303:330], s, t),
                                   (damaged, replace(s, residual_edits=0), t),
                                   (damaged, s, replace(t, strand="-")),
                                   (damaged, replace(s, reason="conditional_switch"), t)):
            row, events = locate(seq, call, teacher)
            self.assertTrue(all(e.cut_lo is None for e in events))
            self.assertIsNone(row["forward_loss_join"])

        # Raw tile 2 touches the first switch only on A. On B it is far away.
        tiles = {g: list(p.split_coords) for g, p in panel.items()}
        tiles["A"][1] = (248, 251)
        masked = replace(t, missing_slots=[2])
        _, (left, right) = locate(teacher=masked, footprints=tiles)
        self.assertIsNone(left.cut_lo)
        self.assertEqual(right.resolution, "bracket")
        # Another owner's raw footprint cuts off the outside left seam witnesses.
        tiles["B"][1] = (312, 318)
        row, events = locate(teacher=masked, footprints=tiles)
        self.assertEqual(row["loss_join_status"], "weak_or_ambiguous_loss_join")
        self.assertTrue(all(e.cut_lo is None for e in events))

        # A third donor fits one retained crop equally well.
        panel["C"] = construct("C", panel["B"].fragments[:8] + panel["A"].fragments[8:12]
                               + panel["B"].fragments[12:])
        _, (left, right) = locate()
        self.assertEqual(left.reason, "competitive_retained_partner")
        self.assertIsNone(left.cut_lo)
        self.assertEqual(right.resolution, "bracket")

    def test_retained_switches_are_individual_and_distal(self):
        a, b = make_parents()
        single = a[:350] + b[350:]
        double = a[:250] + b[250:500] + a[500:]
        records = [(name, b"GCACCTA" + seq[:lo] + seq[hi:] + b"TTGCA")
                   for name, seq, lo, hi in [
                       ("single", single, 120, 180), ("double", double, 120, 180),
                       ("near", double, 254, 314), ("within", double, 230, 290),
                       ("repeat", single, 100, 160)]]
        self.assertEqual(single[:100] + single[160:], single[:99] + single[159:])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            main(inputs(root, records))
            calls = {r["id"]: r for r in table(root / "out/reads.tsv")}
            events = table(root / "out/events.tsv")
            for name, truth in (("single", [297]), ("double", [197, 447]), ("near", [447])):
                with self.subTest(name=name):
                    join = int(calls[name]["forward_loss_join"])
                    located = [e for e in events if e["id"] == name and e["read_cut_lo"]]
                    self.assertEqual(len(located), len(truth))
                    for e, cut in zip(located, truth):
                        lo, hi = int(e["read_cut_lo"]), int(e["read_cut_hi"])
                        self.assertEqual(e["reason"], "conditional_retained_mosaic_flanks")
                        self.assertEqual(e["coordinate_system"], "forward_read")
                        self.assertLessEqual(lo, cut)
                        self.assertGreaterEqual(hi, cut)
                        self.assertLessEqual(hi - lo, 48)
                        self.assertTrue(hi < join or lo > join)
            for name in ("near", "within"):
                first = next(e for e in events if e["id"] == name)
                self.assertEqual(first["read_cut_lo"], "")
                self.assertEqual(first["cut_hi"], "")
            self.assertEqual(calls["repeat"]["forward_loss_join"], "")
            repeat = calls["repeat"]
            first, last = json.loads(repeat["loss_start_range"])
            self.assertLessEqual(first, 99)
            self.assertGreaterEqual(last, 100)
            self.assertEqual(int(repeat["loss_placement_count"]), last - first + 1)
            self.assertEqual(json.loads(repeat["loss_join_ranges"]), [[first + 7, last + 7]])
            rescued = next(e for e in events if e["id"] == "repeat")
            self.assertLessEqual(int(rescued["cut_lo"]), 297)
            self.assertGreaterEqual(int(rescued["cut_hi"]), 297)
            self.assertGreater(int(rescued["cut_lo"]), last + 7)
            self.assertEqual(calls["single"]["loss_placement_count"], "1")
            self.assertEqual([e["index"] for e in events if e["id"] == "near" and e["cut_lo"]], ["2"])

    def test_loss_on_unequal_mosaic_both_strands_and_rendered_audit(self):
        a, b = make_parents()
        parts = {"A": [a[i:i+50] for i in range(0, 750, 50)],
                 "B": [b[i:i+50] for i in range(0, 750, 50)]}
        q = parts["B"]
        q[1] = q[1][:15] + b"TCG" + q[1][15:]
        q[7] = q[7][:18] + b"GTCAT" + q[7][18:]
        # Only the five-base insertion is inherited. The distal loss has three
        # distinct coordinate intervals on the mosaic, A and B respectively.
        seq = b"".join(parts["A"][:5] + q[5:10] + parts["A"][10:])
        core = seq[:571] + seq[631:]
        raw = b"GCACCTA" + core[:81] + b"TG" + core[81:] + b"TTGCAAAACA"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = inputs(root, [("plus", raw), ("minus", revcomp(raw))])
            (root / "panel.fa").write_text("".join(
                f">{g}\n{b''.join(frags).decode()}\n" for g, frags in parts.items()))
            manifest = root / "panel.tsv"
            args[3] = str(manifest)
            manifest.write_text("construct_id\tfragment_index\tfragment_seq\n" + "".join(
                f"{g}\t{j}\t{part.decode()}\n" for g, frags in parts.items()
                for j, part in enumerate(frags, 1)))
            (root / "tiles.tsv").write_text("gene\tfrag\tseq\tis_long\n" + "".join(
                f"{g}\tf{j+1}\t{((frags[j-1][-4:] if j else b'') + part).decode()}\t0\n"
                for g, frags in parts.items() for j, part in enumerate(frags)))
            main(args)
            out = root / "out"
            events = table(out / "events.tsv")
            for r in table(out / "reads.tsv"):
                self.assertEqual(int(r["forward_loss_join"]), 580)
                self.assertEqual(r["structure_deletion_start"], "571")
                self.assertEqual(json.loads(r["mapped_deletion"]), [566, 626])
                self.assertEqual(json.loads(r["deletion_projections"]),
                                 [["A", 566, 626], ["B", 574, 634]])
                self.assertEqual(json.loads(r["teacher_missing_slots"]), [12, 13])
                for v in json.loads(r["donor_slot_evidence"]):
                    delta = 8 if v["parent"] == "B" else 0
                    self.assertEqual([span[:2] for span in v["excluded"]],
                                     [[546+delta, 600+delta], [596+delta, 650+delta],
                                      [566+delta, 626+delta]])
                sub = [e for e in events if e["id"] == r["id"]]
                self.assertEqual(len(sub), 2)
                for e, truth, dl, dr in zip(sub, (259, 514), (-9, -6), (-6, -14)):
                    lo, hi = int(e["cut_lo"]), int(e["cut_hi"])
                    self.assertEqual(e["strand"], "+" if r["id"] == "plus" else "-")
                    self.assertTrue(lo <= truth <= hi < 580)
                    self.assertLessEqual(hi - lo, 48)
                    self.assertEqual(int(e["left_design_bound"]), lo + dl)
                    self.assertEqual(int(e["right_design_bound"]), hi + dr)
            if PLOT:
                from matplotlib.figure import Figure
                save = Figure.savefig
                def inspect(fig, *args, **kwargs):
                    fig.canvas.draw()
                    texts = fig.axes[0].texts
                    audit, = [t for t in texts if "Rank order / reverse" in t.get_text()]
                    interval, = [t for t in texts if "× loss join 580" in t.get_text()]
                    self.assertGreater(audit.get_window_extent().y0, interval.get_window_extent().y1)
                    return save(fig, *args, **kwargs)
                with patch.object(Figure, "savefig", inspect):
                    plot_page(out, root / "qa.svg", read_ids=["minus"])
                self.assertIn("conditional on retained flanks", (root / "qa.svg").read_text("utf-8"))

    def test_teacher_only_variable_lengths_both_strands_normal_entry(self):
        a, b = make_parents()
        parts = [b[i:i + 50] for i in range(0, len(b), 50)]
        parts[2] = parts[2][:15] + b"GTCAT" + parts[2][15:]
        extended = b"".join(parts)
        records, truth = [], {}
        for cut in (250, 317, 350, 500):
            seq = bytearray(a[:cut] + extended[cut + 5:])
            # Terminal substitutions disrupt the structure anchors. The teacher
            # still sees its two end tiles. The internal TT is a read insertion.
            for i in (3, 6, 9, 15):
                seq[i] = next(base for base in b"ACGT" if base != seq[i])
            seq = b"GGCCAT" + seq[:94] + b"TT" + seq[94:] + b"ACGGTATTGCT"
            for sign, raw in (("+", seq), ("-", revcomp(seq))):
                key = f"synthetic-{cut}{sign}"
                records.append((key, raw))
                truth[key] = cut + 8
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = inputs(root, records)
            (root / "panel.fa").write_text(f">A\n{a.decode()}\n>B\n{extended.decode()}\n")
            f = root / "tiles.tsv"
            lines = f.read_text().splitlines()[:16]
            lines.extend(f"B\tf{i}\t{part.decode()}\t0" for i, part in enumerate(parts, 1))
            f.write_text("\n".join(lines) + "\n")
            main(args + (["--plot"] if PLOT else []))
            out = root / "out"
            reads = table(out / "reads.tsv")
            events = table(out / "events.tsv")
            self.assertEqual(len(events), len(records))
            for r, e in zip(reads, events):
                key = r["id"]
                self.assertEqual((r["comparison"], r["structure_eligible"]), ("teacher_only", "0"))
                self.assertEqual((r["anchor_source"], e["coordinate_ref"], e["coordinate_system"]),
                                 ("teacher", key, "forward_read"))
                self.assertEqual(e["strand"], key[-1])
                lo, hi = int(e["cut_lo"]), int(e["cut_hi"])
                self.assertLessEqual(lo, truth[key])
                self.assertGreaterEqual(hi, truth[key])
                self.assertLessEqual(hi - lo, 48)
                self.assertEqual(int(e["left_design_bound"]), lo - 8)
                self.assertEqual(int(e["right_design_bound"]), hi - 8 + 5)
                # Convert to the original sequenced molecule, including unequal adapters.
                if key.endswith("-"):
                    n = int(r["read_length"])
                    self.assertLessEqual(n - hi, n - truth[key])
                    self.assertGreaterEqual(n - lo, n - truth[key])
            if PLOT:
                svg = (out / "fragments.svg").read_text(encoding="utf-8")
                self.assertIn("raw J", svg)
                self.assertIn("F - [", svg)

    def test_indel_double_shared_sequence_and_ambiguous_control(self):
        a, b = make_parents()
        b = b[:326] + a[326:375] + b[375:]
        parts = [b[i:i + 50] for i in range(0, len(b), 50)]
        parts[2] += b"TCG"
        p, q = parent("A", a), construct("B", parts)
        panel = {"A": p, "B": q}
        def locate(core, path):
            hits, _ = _diagnostics(core, core, 0, ("A", "B"), panel, {})
            return _read_brackets(core, path, panel, hits)

        core = a[:350] + q.full_seq[353:503] + a[500:]
        core = core[:85] + b"G" + core[85:]
        spans, reason = locate(core, ("A", "B", "A"))
        self.assertIsNotNone(spans, reason)
        self.assertLessEqual(spans[0][0], 327)
        self.assertGreaterEqual(spans[0][1], 376)
        self.assertLessEqual(spans[0][1] - spans[0][0], 100)
        self.assertLess(spans[0][1], spans[1][0])
        self.assertLessEqual(spans[1][0], 501)
        self.assertGreaterEqual(spans[1][1], 501)
        self.assertLessEqual(spans[1][1] - spans[1][0], 48)
        # A single foreign word, an unobserved middle, and a parental deletion.
        for seq, path in ((a[:350] + b[350:359] + a[359:], ("A", "B")),
                          (a[:350] + b[350:355] + a[355:], ("A", "B", "A")),
                          (a[:280] + a[380:], ("A", "B"))):
            self.assertIsNone(locate(seq, path)[0])
        self.assertEqual(locate(a[:250] + q.full_seq[303:], ("A", "B"))[1],
                         "possible_loss_between_flanks")

    def test_gapped_rank_is_an_audit_not_a_location(self):
        a, b = make_parents()
        seq = bytearray(a[:180] + b[280:])
        for i in (3, 6, 9, 15):
            seq[i] = next(base for base in b"ACGT" if base != seq[i])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            main(inputs(root, [("gap", revcomp(bytes(seq)))]) + (["--plot"] if PLOT else []))
            r, = table(root / "out/reads.tsv")
            e, = table(root / "out/events.tsv")
            self.assertEqual((r["teacher_geneA"], r["teacher_geneB"]), ("B", "A"))
            self.assertEqual(r["comparison"], "teacher_only")
            self.assertEqual((e["resolution"], e["read_cut_lo"], e["left_parent"]),
                             ("unknown", "", ""))
            ranked, reversed_order = json.loads(r["gapped_order_audit"])
            self.assertEqual(reversed_order["order"], ["A", "B"])
            self.assertEqual(reversed_order["discordant"], 0)
            self.assertGreaterEqual(reversed_order["balanced_disjoint"], 2)
            self.assertGreater(ranked["discordant"], 0)
            self.assertTrue(json.loads(r["teacher_raw_slot_votes"]))
            for d in json.loads(r["donor_slot_evidence"]):
                self.assertEqual(len(d["counts"]), 15)
                self.assertTrue(d["excluded"])
                self.assertGreater(d["single_loss_edits"], 0)
                for j in json.loads(r["teacher_missing_slots"]):
                    self.assertEqual(d["counts"][j - 1], 0)
            if PLOT:
                svg = (root / "out/fragments.svg").read_text(encoding="utf-8")
                self.assertIn("markers  B / A", svg)
                self.assertIn("Rank order / reverse", svg)

    def test_end_to_end_parity_and_truth(self):
        from scfvrecomb.detect import Detector
        a, b = make_parents()
        single = a[:350] + b[350:]
        records = [("single", single), ("reverse", revcomp(b"GGGTT" + single + b"CG")),
                   ("double", a[:250] + b[250:500] + a[500:]), ("parent", a),
                   ("deleted", a[:300] + b[400:]), ("parent_loss", a[:100] + a[160:]),
                   ("short", b[:130])]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = inputs(root, records)
            main(args)
            out = root / "out"
            rows = table(out / "reads.tsv")
            self.assertEqual([r["id"] for r in rows], [k for k, _ in records])
            teacher = Detector(str(root / "panel.fa"), str(root / "tiles.tsv"))
            _, refs, _ = load_panel(root / "panel.fa", root / "panel.fa", root / "tiles.tsv")
            structure = StructureCaller(refs)
            for r, (_, raw) in zip(rows, records):
                for key, value in asdict(structure.classify(raw)).items():
                    expected = "" if value is None else json.dumps(value) if isinstance(value, tuple) else str(value)
                    self.assertEqual(r["structure_" + key], expected)
                prior = teacher.classify(raw.decode())
                for k in ("status", "junction", "strand", "best_gene", "geneA", "geneB",
                          "E_single", "E_split", "improvement", "insert_len"):
                    value = getattr(prior, k)
                    self.assertEqual(r["teacher_" + k], "" if value is None else str(value))
                self.assertEqual(int(r["teacher_chimeric"]), int(prior.chimeric))
                self.assertEqual(json.loads(r["teacher_missing_slots"] or "null"), prior.missing_slots)
            events = table(out / "events.tsv")
            for name, cuts in (("single", [350]), ("reverse", [350]), ("double", [250, 500])):
                sub = [e for e in events if e["id"] == name]
                self.assertEqual([int(e["cut_lo"]) for e in sub], cuts)
                self.assertEqual([int(e["cut_hi"]) for e in sub], cuts)
                self.assertTrue(all(e["coordinate_ref"] == "A" for e in sub))
            self.assertEqual(rows[0]["comparison"], "intersection")
            self.assertEqual(rows[0]["teacher_junction"], "7")
            self.assertEqual(json.loads(rows[0]["structure_switch_slots"]), [8])
            self.assertEqual(rows[1]["structure_strand"], "-")
            self.assertEqual(json.loads(rows[2]["event_path"]), ["A", "B", "A"])
            self.assertEqual({e["id"] for e in events}, {"single", "reverse", "double", "deleted"})
            self.assertTrue(all(not e["cut_lo"] for e in events if e["id"] == "deleted"))
            self.assertEqual(rows[-1]["teacher_eligible"], "0")
            self.assertEqual(rows[-1]["structure_eligible"], "0")
            ctrl, = json.loads(rows[3]["panel_slot_evidence"])
            self.assertEqual(ctrl["parent"], "A")
            ref_counts = [int(r["panel_unique_9mers"]) for r in table(out / "panel_slots.tsv")
                          if r["parent"] == "A"]
            self.assertEqual(ctrl["counts"], ref_counts)
            self.assertTrue(all(n >= k for n, k in zip(ctrl["usable"], ctrl["counts"])))
            self.assertEqual(json.loads(rows[-1]["panel_slot_evidence"]), [])
            parent_loss = rows[-2]
            self.assertEqual(parent_loss["comparison"], "neither")
            self.assertEqual(json.loads(parent_loss["loss_start_range"]), [99, 100])
            self.assertEqual(parent_loss["forward_loss_join"], "")
            self.assertEqual(json.loads(parent_loss["panel_slot_evidence"])[0]["usable"][2], 0)

    @unittest.skipUnless(PLOT, "requires the plot extra")
    def test_native_plot_distinguishes_shared_and_uninformative_distinct_slots(self):
        a, b = make_parents()
        # B shares f5 exactly and carries the entire A f6 allele elsewhere (f8).
        b = b[:200] + a[200:250] + b[250:350] + a[250:300] + b[400:]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = inputs(root, [("loss", a[:100] + a[160:])])
            (root / "panel.fa").write_text(f">A\n{a.decode()}\n>B\n{b.decode()}\n")
            (root / "tiles.tsv").write_text("gene\tfrag\tseq\tis_long\n" + "".join(
                f"{g}\tf{j + 1}\t{seq[j*50:(j+1)*50].decode()}\t0\n"
                for g, seq in (("A", a), ("B", b)) for j in range(15)))
            main(args + ["--plot"])
            out = root / "out"
            r, = table(out / "reads.tsv")
            self.assertEqual(r["comparison"], "neither")
            observed, = json.loads(r["panel_slot_evidence"])
            self.assertTrue(all(observed["usable"][4:6]))
            self.assertEqual(observed["counts"][4:6], [0, 0])
            panel = {(r["parent"], int(r["slot"])): r for r in table(out / "panel_slots.tsv")}
            self.assertEqual(panel["A", 5]["allele_group"], panel["B", 5]["allele_group"])
            self.assertNotEqual(panel["A", 6]["allele_group"], panel["B", 6]["allele_group"])
            svg = (out / "fragments.svg").read_text("utf-8")
            for label in ("=/0", "0/0", "/×", "possible loss joins 99–100"):
                self.assertIn(label, svg)

    @unittest.skipUnless(PLOT, "requires the plot extra")
    def test_plot_selection_and_paging(self):
        a, b = make_parents()
        records = [("single", a[:350] + b[350:]), ("reverse", revcomp(a[:350] + b[350:])),
                   ("double", a[:250] + b[250:500] + a[500:]), ("parent", a)]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            main(inputs(root, records) + ["--plot", "--rows", "3"])
            out = root / "out"
            self.assertIn("Page 1 of 2", (out / "fragments.svg").read_text(encoding="utf-8"))
            plot_page(out, root / "page.svg", page=2, rows=3)
            plot_page(out, root / "selected.svg", read_ids=["reverse", "double"])
            self.assertIn("[500, 500]", (root / "selected.svg").read_text(encoding="utf-8"))
            with self.assertRaisesRegex(ValueError, "absent"):
                plot_page(out, root / "unused.svg", read_ids=["single", "absent"])
            with self.assertRaisesRegex(ValueError, "exceeds"):
                plot_page(out, root / "unused.svg", page=3, rows=3)
            svg = (root / "page.svg").read_text("utf-8")
            self.assertIn("Panel band", svg)
            self.assertIn("panel  A", svg)
            self.assertIn("no usable exact word", svg)
            self.assertIn("allele_group", (out / "evidence_legend.txt").read_text("utf-8"))
            # Recreate the legacy schema with neither panel file nor additive read fields.
            legacy = root / "legacy"
            legacy.mkdir()
            records = table(out / "reads.tsv")
            fields = [k for k in records[0] if not k.startswith("loss_") and k != "panel_slot_evidence"]
            with (legacy / "reads.tsv").open("w", newline="", encoding="utf-8") as stream:
                w = csv.DictWriter(stream, fields, delimiter="\t", extrasaction="ignore")
                w.writeheader()
                w.writerows(records)
            records = table(out / "events.tsv")
            fields = [k for k in records[0] if k not in {"read_cut_ranges", "nominal_read_cut_ranges"}]
            with (legacy / "events.tsv").open("w", newline="", encoding="utf-8") as stream:
                w = csv.DictWriter(stream, fields, delimiter="\t", extrasaction="ignore")
                w.writeheader()
                w.writerows(records)
            plot_page(legacy, root / "legacy.svg", read_ids=["parent", "reverse"])
            old = (root / "legacy.svg").read_text("utf-8")
            self.assertIn("Explicit selection · 2 of 4", old)
            self.assertIn("F - [350, 350]", old)
            self.assertNotIn("Panel band", old)

    def test_conflicts_gapped_order_and_unmapped_raw_boundary(self):
        from scfvrecomb.detect import Call
        a, b = make_parents()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs(root, [], overlap=True)
            _, refs, tiles = load_panel(root / "panel.fa", root / "panel.fa", root / "tiles.tsv")
            panel = {p.construct_id: p for p in refs.constructs}
            raw = a[:250] + b[250:500] + a[500:]
            read = FastqRead("example", raw, b"I" * len(raw), 40)
            t = Call("full_length", "+", len(raw), "A", 23, 1, 22, True, "B", "A", 10)
            s = StructureCall("recombination_only", "supported", "+", 0, len(raw),
                              ("A", "B", "A"), switch_slot=6, switch_slots=(6, 11))
            row, events = integrate(read, t, s, panel, tiles)
            self.assertEqual(row["path_relation"], "competing_ordered_paths")
            self.assertEqual(row["teacher_junction_edges"], [("B", 500, 10.0), ("A", 496, 9.92)])
            self.assertEqual([e.cut_lo for e in events], [250, 500])
            self.assertTrue(all(e.path_relation == "competing_ordered_paths" for e in events))
            unresolved = StructureCall("unresolved", "poor_global_fit")
            _, events = integrate(read, t, unresolved, panel, tiles)
            self.assertEqual(events[0].resolution, "unknown")
            self.assertIsNone(events[0].candidate_before_slot)
            gapped = replace(t, status="gapped_chimera", junction=None, missing_slots=[5])
            row, events = integrate(read, gapped, unresolved, panel, tiles)
            self.assertEqual(row["event_path"], ())
            self.assertEqual(row["missing_tile_spans"], [(5, 196, 250)])
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0].reason, "unordered_gapped_parents")
            self.assertFalse(events[0].left_parent)
            self.assertIsNone(events[0].cut_lo)
            single_loss = replace(s, label="deletion_only", parents=("A",),
                                  switch_slots=(), deletion_start=190, deletion_end=245)
            row, events = integrate(read, gapped, single_loss, panel, tiles)
            self.assertEqual(row["gapped_competition"], "structure_supports_single_parent_deletion")
            self.assertEqual(events[0].resolution, "unknown")
            _, events = integrate(read, gapped, s, panel, tiles)
            self.assertEqual([e.resolution for e in events], ["unknown", "unknown"])
            deletion_call = replace(s, label="deletion_recombination", deletion_start=245,
                                    deletion_end=270, deletion_bp=25)
            _, events = integrate(read, gapped, deletion_call, panel, tiles)
            self.assertEqual([e.resolution for e in events], ["unknown", "slot_candidate"])
            self.assertEqual(events[1].candidate_before_slot, 11)

    def test_nonuniform_normalized_slot_coordinates(self):
        a, b = make_parents()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = inputs(root, [("single", a[:350] + b[350:])])
            # Raw J7 is at 350. In this manifest f8 begins at 346.
            edges = [*range(50, 350, 50), 346, *range(400, 750, 50)]
            points = ",".join(map(str, edges))
            manifest = root / "design.tsv"
            manifest.write_text("construct_id\tfull_seq\tsplit_points\n" + "".join(
                f"{g}\t{s.decode()}\t{points}\n" for g, s in [("A", a), ("B", b)]))
            args[3] = str(manifest)
            main(args)
            row, = table(root / "out/reads.tsv")
            event, = table(root / "out/events.tsv")
            self.assertEqual(row["teacher_junction"], "7")
            self.assertEqual(row["teacher_candidate_before_slot"], "")
            self.assertEqual(row["candidate_relation"], "unassessed")
            self.assertEqual((event["slot_first"], event["slot_last"]), ("8", "8"))
            self.assertEqual((event["cut_lo"], event["cut_hi"]), ("350", "350"))

    def test_validation_no_clobber_and_empty_page(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stderr(io.StringIO()):
            root = Path(tmp)
            args = inputs(root, [])
            main(args + (["--plot"] if PLOT else []))
            out = root / "out"
            header = (out / "reads.tsv").read_bytes()
            if PLOT:
                self.assertIn(b"Empty FASTQ", (out / "fragments.svg").read_bytes())
            with self.assertRaises(SystemExit):
                main(args)
            self.assertEqual((out / "reads.tsv").read_bytes(), header)
            args[-1] = str(root / "new")
            seq = make_parents()[0].decode()
            fq = root / "reads" / "synthetic.fastq"
            record = f"@dup\n{seq}\n+\n{'I' * len(seq)}\n"
            for content in (record * 2, record + "@bad\nACGT\n+\nI\n"):
                fq.write_text(content)
                with self.assertRaises(SystemExit):
                    main(args)
                self.assertFalse(Path(args[-1]).exists())
            ref = root / "panel.fa"
            alternate = root / "other.fa"
            for swapped in (ref.read_text() + ">A\nACGT\n",
                            ref.read_text().replace(">A", ">C"),
                            ref.read_text().replace(seq, seq.translate(str.maketrans("AC", "CA")))):
                alternate.write_text(swapped)
                with self.assertRaises(ValueError):
                    load_panel(ref, alternate, root / "tiles.tsv")
            tiles = root / "tiles.tsv"
            tiles.write_text(tiles.read_text() + tiles.read_text().splitlines()[1] + "\n")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                load_panel(ref, ref, tiles)


if __name__ == "__main__":
    unittest.main()
