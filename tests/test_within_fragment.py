"""Read-level checks for switches inside normalized donor fragments."""

import csv
import importlib.util
import json
from dataclasses import replace
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from recomb_eval.io_preprocess import revcomp
from recomb_eval.reference import build_reference_set, construct
from recomb_eval.structure import StructureCaller, _Fit, _closed_ranges, _core_cut_sites, _homologous_cuts, main


LEFT = b"AAG" * 8 + b"TGCTGA" + b"GAA" * 8
RIGHT = b"CCG" * 8 + b"TGCTGA" + b"GCC" * 8
MIXED = LEFT[:27] + RIGHT[27:]


def catalog(*rows):
    return build_reference_set("design", [construct(f"p{i}", row) for i, row in enumerate(rows)])


class HomologyTests(unittest.TestCase):
    def test_identical_alleles_keep_each_candidate(self):
        self.assertEqual(_homologous_cuts(b"ACGT", b"ACGT"),
                         tuple((i, i) for i in range(5)))

    def test_indel_in_one_donor_offsets_the_corresponding_cuts(self):
        right = b"TTTTT" + RIGHT
        exact = [(i, j) for i, j in _homologous_cuts(LEFT, right)
                 if LEFT[:i] + right[j:] == MIXED]
        self.assertEqual(exact, [(i, i + 5) for i in range(23, 32)])


@unittest.skipUnless(importlib.util.find_spec("edlib"), "requires the structure extra")
class WithinFragmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = random.Random(781)
        cls.a, cls.b = [[bytes(rng.choices(b"ACGT", k=54)) for _ in range(15)] for _ in range(2)]
        cls.a[7], cls.b[7] = LEFT, RIGHT
        cls.refs = catalog(cls.a, cls.b)
        cls.caller = StructureCaller(cls.refs)
        cls.mixed = cls.a[:7] + [MIXED] + cls.b[8:]

    def test_only_compatible_optimal_splits_survive(self):
        template = b"ACGTACGTACGT"
        core = b"TCGTACGTACGA"
        fit = _Fit(2, 2, None, "")
        sites = _core_cut_sites(self.caller.align, core, template, fit, {4, 8}, (0, 12))
        self.assertEqual(_closed_ranges(sorted(sites)), ((4, 4), (8, 8)))

        # The extra A can align on either side of this template cut.
        fit = _Fit(1, 1, None, "")
        sites = _core_cut_sites(self.caller.align, b"CGAAAATGC", b"CGAAATGC", fit, {3}, (0, 8))
        self.assertEqual(sites, {3, 4})

        # An ordinary alignment deletes the base between cut and search edge.
        sites = _core_cut_sites(self.caller.align, b"ACGTA", b"ACGGTA", fit, {3}, (2, 6))
        self.assertEqual(sites, set())

    def test_loss_projection_requires_all_cuts_outside_all_placements(self):
        template = b"CC" + b"A" * 24 + b"GGTT"
        core = template[:4] + template[24:]
        fit = _Fit(3, 0, (4, 24), "")
        window = (0, len(template))
        self.assertEqual(_core_cut_sites(self.caller.align, core, template, fit, {1, 27}, window),
                         {1, 7})
        # 25 is retained at the nominal placement but lost after a repeat shift.
        self.assertFalse(_core_cut_sites(self.caller.align, core, template, fit, {1, 25}, window))
        self.assertFalse(_core_cut_sites(self.caller.align, core, template, fit, {0, 27}, window))
        noisy = b"T" + core[1:]
        self.assertFalse(_core_cut_sites(self.caller.align, noisy, template,
                                         _Fit(4, 1, (4, 24), ""), {1, 27}, window))

    def test_clustered_seed_rescued_with_and_without_separate_loss(self):
        template = b"".join(self.mixed)
        for loss in (0, 24):
            core = template[:80] + template[80 + loss:]
            with patch.object(self.caller, "_refine_switch", return_value=None):
                seed = self.caller.classify(core)
            self.assertEqual((seed.label, seed.reason), ("unresolved", "clustered_residual_edits"))
            expected = (7 * 54 + 23 - loss, 7 * 54 + 31 - loss)
            for strand, raw in (("+", core), ("-", revcomp(core))):
                with self.subTest(loss=loss, strand=strand):
                    call = self.caller.classify(raw)
                    self.assertEqual(call.label, "deletion_recombination" if loss else "recombination_only")
                    self.assertEqual(call.reason, "within_fragment_switch")
                    self.assertEqual(call.parents, ("p0", "p1"))
                    self.assertEqual(call.strand, strand)
                    self.assertEqual(call.switch_slots, (None,))
                    self.assertIsNone(call.switch_slot)
                    self.assertEqual(call.switch_core_range, expected)
                    self.assertEqual(call.switch_core_ranges, (expected,))
                    self.assertEqual(call.residual_edits, 0)
                    self.assertEqual(call.deletion_bp, loss)
                    self.assertIsNone(call.deletion_start)
                    self.assertIsNone(call.deletion_end)

    def test_single_parent_with_best_deletion_and_tied_donor(self):
        # The identical observation has a single-parent explanation in this panel.
        single = StructureCaller(catalog(self.a, self.b, self.mixed))
        template = b"".join(self.mixed)
        for loss in (0, 24):
            call = single.classify(template[:80] + template[80 + loss:])
            self.assertEqual(call.label, "deletion_only" if loss else "intact")
            self.assertEqual(call.parents, ("p2",))
            self.assertEqual(call.switch_core_range, ())

        tied = self.a[:-1] + [self.a[-1][::-1]]
        ambiguous = StructureCaller(catalog(self.a, self.b, tied))
        self.assertEqual(ambiguous.classify(template).label, "unresolved")

    def test_structure_cli_serializes_the_refined_call(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            design, fq, out = (root / s for s in ("design.tsv", "input.fastq", "calls.tsv"))
            with design.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream, delimiter="\t")
                writer.writerow(("construct_id", "fragment_index", "fragment_seq", "overlap_bp"))
                for i, parts in enumerate((self.a, self.b)):
                    for j, part in enumerate(parts, 1):
                        writer.writerow((f"p{i}", j, part.decode(), 0))
            seq = b"".join(self.mixed)
            fq.write_bytes(b"@test\n" + seq + b"\n+\n" + b"I" * len(seq) + b"\n")
            main(["--design", str(design), "--fastq", str(fq), "--out", str(out)])
            with out.open(encoding="utf-8") as stream:
                row, = csv.DictReader(stream, delimiter="\t")
            self.assertEqual(row["class"], "unknown")
            self.assertEqual(row["raw_class"], "recombination_only")
            self.assertEqual(row["switch_slot"], "")
            self.assertEqual(row["switch_core_range"], "[401, 409]")
            self.assertEqual(row["switch_core_ranges"], "[[401, 409]]")

    @staticmethod
    def _junction_parents(two_junctions=False):
        rng = random.Random(97)
        a = [bytearray(rng.choices(b"ACGT", k=54)) for _ in range(15)]
        b = [seq.copy() for seq in a]
        for seq in b:
            for j in (4, 18, 32, 46):
                seq[j] = 65 if seq[j] != 65 else 67
        # The first junction has adjacent diagnostic bases. The second
        # has shared sequence on both sides, even on a perfect read.
        a[4][-12:] = b[4][-12:] = b"GTACGTTGACTA"
        a[5][:12] = b[5][:12] = b"AGTCGACCTGCA"
        a[4][-1] = a[5][0] = 65
        b[4][-1] = b[5][0] = 67
        if two_junctions:
            a[10][-12:] = b[10][-12:] = b"CGATACACTAGT"
            a[11][:12] = b[11][:12] = b"TCAAGTGCAGGT"
            b[10][-1] = b[11][0] = ord("G")
        return list(map(bytes, a)), list(map(bytes, b))

    def test_exact_junction_and_mixed_path(self):
        from recomb_eval import breakmap

        a, b = self._junction_parents()
        refs = catalog(a, b)
        parents = {p.construct_id: p for p in refs.constructs}
        footprints = {g: p.split_coords for g, p in parents.items()}
        caller = StructureCaller(refs)
        fields = dict.fromkeys(breakmap.TEACHER_FIELDS)
        fields.update(status="unclassified", chimeric=False, missing_slots=())
        for parts, official in ((a[:5] + b[5:], "recombination_only"),
                                (a[:5] + b[5:10] + a[10:], "unknown")):
            sequence = revcomp(b"TTCAG" + b"".join(parts))
            read = SimpleNamespace(read_id="observed", sequence=sequence)
            call = caller.classify(sequence)
            detection = dict(fields)
            if official == "recombination_only":
                detection.update(status="full_length", chimeric=True, strand="-",
                                 geneA="p0", geneB="p1", junction=5)
            row, events = breakmap.integrate(read, SimpleNamespace(**detection), call, parents, footprints)
            self.assertEqual(row["structure_raw_class"], "recombination_only")
            self.assertEqual(row["class"], official)
            self.assertEqual(events[0].junction_before_slot, 6)
            self.assertEqual(events[0].read_cut_ranges, ((275, 275),))
            if len(events) == 1:
                rival = dict(parents, duplicate=parents["p0"])
                self.assertIsNone(breakmap._junction(events[0], revcomp(sequence), rival,
                                                    breakmap._PanelWords(rival))[0])
                conflict = dict(fields, status="full_length", chimeric=True, strand="-",
                                geneA="p1", geneB="p0", junction=5)
                disputed, _ = breakmap.integrate(read, SimpleNamespace(**conflict), call, parents, footprints)
                self.assertEqual(disputed["class"], "unknown")
                self.assertEqual(disputed["class_reason"], "discordant_callers")
            if len(events) == 2:
                self.assertEqual(events[1].junction_status, "multiple_possible_cuts")

    def test_structure_cli_certifies_every_switch_on_both_strands(self):
        a, b = self._junction_parents(two_junctions=True)
        paths = (
            (a[:5] + b[5:], "recombination_only", "[6]"),
            (a[:5] + b[5:11] + a[11:], "recombination_only", "[6, 12]"),
            (a[:5] + b[5:10] + a[10:], "unknown", "[6, 11]"),
            (a[:10] + b[10:], "unknown", "[11]"),
        )
        with TemporaryDirectory() as folder:
            root = Path(folder)
            design, fq = root / "manifest.tsv", root / "reads.fastq"
            with design.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream, delimiter="\t")
                writer.writerow(("construct_id", "fragment_index", "fragment_seq", "overlap_bp"))
                for i, parent in enumerate((a, b)):
                    for slot, fragment in enumerate(parent, 1):
                        writer.writerow((f"p{i}", slot, fragment.decode(), 0))
            expected = []
            with fq.open("wb") as stream:
                for i, (parts, official, slots) in enumerate(paths):
                    forward = b"TTCAG" + b"".join(parts) + b"GAT"
                    for strand, seq in (("+", forward), ("-", revcomp(forward))):
                        name = f"r{i}{strand}"
                        stream.write(b"@" + name.encode() + b"\n" + seq + b"\n+\n" + b"I" * len(seq) + b"\n")
                        expected.append((name, official, "recombination_only", strand, slots))
            outputs = []
            for workers in (1, 2):
                out = root / f"calls-{workers}.tsv"
                main(["--design", str(design), "--fastq", str(fq), "--out", str(out),
                      "--workers", str(workers)])
                with out.open(encoding="utf-8", newline="") as stream:
                    reader = csv.DictReader(stream, delimiter="\t")
                    self.assertEqual(reader.fieldnames[:3], ["id", "class", "raw_class"])
                    keys = ("id", "class", "raw_class", "strand", "switch_slots")
                    self.assertEqual([tuple(row[k] for k in keys) for row in reader], expected)
                outputs.append(out.read_bytes())
            self.assertEqual(outputs[0], outputs[1])

    def test_single_split_negative_on_two_certified_events(self):
        from recomb_eval import breakmap

        a, b = self._junction_parents(two_junctions=True)
        refs = catalog(a, b)
        parents = {p.construct_id: p for p in refs.constructs}
        footprints = {g: p.split_coords for g, p in parents.items()}
        caller = StructureCaller(refs)
        fields = dict.fromkeys(breakmap.TEACHER_FIELDS)
        fields.update(status="full_length", chimeric=False, strand="+", best_gene="p0", missing_slots=())
        for parts, official in ((a[:5] + b[5:11] + a[11:], "recombination_only"),
                                (a[:5] + b[5:10] + a[10:], "unknown"),
                                (a[:5] + b[5:], "unknown")):
            read = SimpleNamespace(read_id="observed", sequence=b"".join(parts))
            call = caller.classify(read.sequence)
            row, events = breakmap.integrate(read, SimpleNamespace(**fields), call, parents, footprints)
            self.assertEqual((call.label, row["path_relation"]), ("recombination_only", "single_parent_vs_switch"))
            self.assertEqual(row["class"], official)
            if official == "recombination_only":
                self.assertEqual([e.junction_before_slot for e in events], [6, 12])
                positive = dict(fields, chimeric=True, geneA="p0", geneB="p1", junction=5)
                disputed, _ = breakmap.integrate(read, SimpleNamespace(**positive), call, parents, footprints)
                self.assertEqual((disputed["class"], disputed["path_relation"]),
                                 ("recombination_only", "ordered_subpath"))
                mismatch = dict(positive, junction=8)
                wrong, _ = breakmap.integrate(read, SimpleNamespace(**mismatch), call, parents, footprints)
                self.assertEqual(wrong["class"], "unknown")
                gapped = dict(positive, status="gapped_chimera", slot_dists=[])
                compatible, _ = breakmap.integrate(read, SimpleNamespace(**gapped), call, parents, footprints)
                self.assertEqual(compatible["class"], "recombination_only")

    def test_breakmap_cli_counts_reads_and_ordered_events(self):
        from recomb_eval import breakmap

        rng = random.Random(424)
        a = [bytearray(rng.choices(b"ACGT", k=50)) for _ in range(15)]
        b = [part.copy() for part in a]
        for part in b:
            for i in range(4, 50, 8):
                part[i] = 65 if part[i] != 65 else 67
        for slot, pos in ((5, -1), (6, 0), (7, -1), (8, 1), (8, 2)):
            a[slot][pos], b[slot][pos] = 65, 67
        a[8][0] = b[8][0] = ord("G")
        a, b = list(map(bytes, a)), list(map(bytes, b))
        mixed = b"".join(a[:6] + b[6:8] + a[8:])
        silent = dict.fromkeys(breakmap.TEACHER_FIELDS)
        silent.update(status="unclassified", chimeric=False, missing_slots=())
        single = dict(silent, status="full_length", strand="+", best_gene="p0")
        positive = dict(single, chimeric=True, geneA="p0", geneB="p1", junction=6)

        def run_cli(root, parts, records):
            refs = catalog(*parts)
            footprints = {p.construct_id: p.split_coords for p in refs.constructs}
            responses = iter(SimpleNamespace(**fields) for _, _, fields in records)
            detector = SimpleNamespace(classify=lambda _: next(responses), anchor_ed=2,
                                       _anchor=lambda _: (0, 0, 99, 99))
            fq, out = root / "reads.fastq", root / "products"
            with fq.open("wb") as stream:
                for name, seq, _ in records:
                    stream.write(b"@" + name.encode() + b"\n" + seq + b"\n+\n" + b"I"*len(seq) + b"\n")
            with patch.object(breakmap, "load_panel", return_value=(detector, refs, footprints)):
                breakmap.main(["--design", "manifest", "--teacher-ref", "panel",
                               "--teacher-fragments", "tiles", "--fastq", str(fq), "--out", str(out)])
            def rows(name):
                with (out / (name + ".tsv")).open(encoding="utf-8", newline="") as stream:
                    return list(csv.DictReader(stream, delimiter="\t"))
            return rows("reads"), rows("events"), rows("summary")

        left, right = b"".join(b), b"".join(a)
        clean = left[:400] + right[400:]
        self.assertEqual(clean, left[:401] + right[401:])
        p0, p1 = catalog(a, b).constructs
        self.assertEqual(breakmap.split_candidate_types(clean, ((400, 401),), 0, p1, p0, 0, 0),
                         (((400, 400),), ((401, 401),)))
        # One substitution makes a displaced split fit better than either clean explanation.
        noisy = clean[:401] + left[401:402] + clean[402:]
        records = [("mixed", mixed, single), ("reverse", revcomp(b"TTCAG" + mixed), silent),
                   ("noisy", noisy, silent),
                   ("conflict", mixed, dict(positive, strand="-")),
                   ("single", b"".join(a), single), ("teacher_only", b"N"*160, positive),
                   ("unordered", b"N"*160, dict(positive, status="gapped_chimera", slot_dists=[]))]
        with TemporaryDirectory() as folder:
            reads, events, totals = run_cli(Path(folder), (a, b), records)
        self.assertEqual([r["switch_detection"] for r in reads],
                         ["detected"]*4 + ["not_detected"] + ["insufficient_evidence"]*2)
        self.assertEqual(reads[0]["class"], "unknown")
        for name, offset, strand in (("mixed", 0, "+"), ("reverse", 5, "-")):
            first, second = [e for e in events if e["id"] == name]
            self.assertEqual([first["index"], second["index"]], ["1", "2"])
            self.assertEqual([first["location_class"], second["location_class"]],
                             ["junction_only", "junction_or_interior"])
            self.assertEqual(first["certified_read_cut"], str(300+offset))
            self.assertEqual(json.loads(first["candidate_read_cut_ranges"]), [[300+offset, 300+offset]])
            self.assertEqual(json.loads(second["candidate_read_cut_ranges"]), [[400+offset, 401+offset]])
            self.assertEqual(json.loads(first["candidate_junction_ranges"]), [[300+offset, 300+offset]])
            self.assertEqual(json.loads(first["candidate_interior_ranges"]), [])
            self.assertEqual(json.loads(second["candidate_junction_ranges"]), [[400+offset, 400+offset]])
            self.assertEqual(json.loads(second["candidate_interior_ranges"]), [[401+offset, 401+offset]])
            self.assertEqual(second["position_source"], "exact_mosaic_equivalence")
            self.assertEqual(second["position_strand"], strand)
            self.assertEqual(second["position_system"], "full_oriented_read_0based_interbase_inclusive")
        for event in events:
            if event["id"] == "conflict":
                self.assertEqual((event["location_class"], event["candidate_read_cut_ranges"]),
                                 ("insufficient_evidence", "[]"))
        diagnostic, = [e for e in events if e["id"] == "teacher_only"]
        self.assertEqual((diagnostic["counted"], diagnostic["position_source"]), ("0", "diagnostic_only"))
        unordered, = [e for e in events if e["id"] == "unordered"]
        self.assertEqual((unordered["counted"], unordered["index"]), ("0", ""))
        noisy_event, = [e for e in events if e["id"] == "noisy"]
        self.assertEqual((noisy_event["observed_reason"], noisy_event["position_source"]),
                         ("movable_junction", "anchored_alignment_minimizers"))
        self.assertEqual(json.loads(noisy_event["candidate_read_cut_ranges"]), [[402, 402]])
        self.assertEqual((noisy_event["location_class"], noisy_event["candidate_junction_ranges"],
                          noisy_event["candidate_interior_ranges"]), ("insufficient_evidence", "[]", "[]"))
        self.assertEqual([(r["unit"], int(r["count"]), int(r["denominator"])) for r in totals],
                         [("read", n, 7) for n in (4, 1, 2)] + [("event", n, 7) for n in (2, 0, 2, 3)])

        template = b"".join(self.mixed)
        with TemporaryDirectory() as folder:
            reads, events, totals = run_cli(Path(folder), (self.a, self.b), [
                ("internal", revcomp(b"TTCAG" + template[:80] + template[104:]), silent)])
        self.assertEqual((reads[0]["switch_detection"], events[0]["location_class"]),
                         ("detected", "interior_only"))
        self.assertEqual(json.loads(events[0]["candidate_read_cut_ranges"]), [[382, 390]])
        self.assertEqual(events[0]["position_source"], "refined_alignment_minimizers")
        self.assertEqual(next(r["count"] for r in totals if r["category"] == "interior_only"), "1")

    def test_dispute_clears_typed_positions_and_marker_bounds_stay_weak(self):
        from recomb_eval import breakmap

        call = breakmap.StructureCall("deletion_recombination", "supported", strand="+",
                                      parents=("p0", "p1"), switch_slots=(8,))
        parents = {p.construct_id: p for p in self.refs.constructs}
        row = dict(strand_relation="conflict", candidate_relation="unassessed", path_relation="other_abstains",
                   evidence_strand="+", anchor_source="structure", forward_core_start=0, forward_core_end=20)
        teacher = SimpleNamespace(chimeric=False, missing_slots=())
        event = breakmap.Event("r", 1, "structure", "", *call.parents, resolution="bracket",
                               read_cut_ranges=((8, 12),), split_edit_gain=0, location_class="junction_only",
                               candidate_junction_ranges=((10, 10),), candidate_read_cut_ranges=((10, 10),))
        for strand, source in (("conflict", "conflicting_evidence"), ("agree", "marker_bracket_only")):
            row["strand_relation"] = strand
            breakmap._report_switches(row, [event], call, teacher, b"A"*20, parents)
            self.assertEqual((event.position_source, event.location_class), (source, "insufficient_evidence"))
            self.assertEqual((event.candidate_read_cut_ranges, event.candidate_junction_ranges,
                              event.candidate_interior_ranges, event.marker_bound_ranges), ((), (), (), ((8, 12),)))

    def test_right_arm_uses_end_of_right_donor_run(self):
        from recomb_eval import breakmap

        a, b = self._junction_parents()
        b[1] = a[4][-9:] + b[1][9:]
        a[13] = b[5][:9] + a[13][9:]
        caller = StructureCaller(catalog(a, b))
        parents, panel = caller._reporting_panel
        core = b"".join(a[:5] + b[5:])
        prefix = b"TGACT"
        read = SimpleNamespace(read_id="crossing", sequence=revcomp(prefix + core + b"TAG"))
        cut = len(prefix) + sum(map(len, a[:5]))
        call = caller.classify(read.sequence)
        self.assertEqual((call.parents, call.switch_slots, call.strand), (("p0", "p1"), (6,), "-"))
        evidence = []
        self.assertEqual(caller._reported_class(read.read_id, read.sequence, call, evidence), "recombination_only")
        self.assertEqual((evidence[0]["junction_before_slot"], evidence[0]["certified_read_cut"]), (6, cut))

        fields = dict.fromkeys(breakmap.TEACHER_FIELDS)
        fields.update(status="full_length", chimeric=True, strand="-", geneA="p0", geneB="p1",
                      junction=5, missing_slots=())
        row, (event,) = breakmap.integrate(read, SimpleNamespace(**fields), call, parents,
                                           {g: p.split_coords for g, p in parents.items()}, panel_words=panel)
        self.assertEqual(row["class"], "recombination_only")
        self.assertEqual((event.junction_method, event.junction_before_slot, event.certified_read_cut),
                         ("observed_native_arms", 6, cut))

    def test_observed_native_arms(self):
        from recomb_eval import breakmap

        a, b = self._junction_parents()
        # Place both edge 9-mers in the opposing donor, away from the join.
        b[1] = a[4][-9:] + b[1][9:]
        a[13] = b[5][:9] + a[13][9:]
        for unequal in (False, True):
            right = list(b)
            if unequal:
                right[2] += b"AGT"
            refs = catalog(a, right)
            caller = StructureCaller(refs)
            parents, panel = caller._reporting_panel
            footprints = {g: p.split_coords for g, p in parents.items()}
            fields = dict.fromkeys(breakmap.TEACHER_FIELDS)
            fields.update(status="unclassified", chimeric=False, missing_slots=())
            teacher = SimpleNamespace(**fields)
            x = parents["p0"].split_coords[5][0]
            y = parents["p1"].split_coords[5][0]
            left_seq, right_seq = parents["p0"].full_seq, parents["p1"].full_seq
            for delta, loss in ((0, 0), (0, 24), (-1, 0), (1, 0)):
                core = left_seq[:x+delta] + right_seq[y+delta:]
                if not unequal and not delta and not loss:
                    old, _ = breakmap.refine(core, list(parents.values()))
                    self.assertIsNotNone(old)
                    self.assertLess(old[0][0], old[0][1])
                # A distant substitution and optional distant deletion.
                core = core[:88] + core[88+loss:]
                core = core[:144] + (b"A" if core[144] != 65 else b"C") + core[145:]
                forward = b"TGACT" + core + b"TAG"
                for sequence in (forward, revcomp(forward)):
                    read = SimpleNamespace(read_id="read", sequence=sequence)
                    call = caller.classify(sequence)
                    expected = "deletion_recombination" if loss else "recombination_only"
                    self.assertEqual(call.label, expected)
                    row, (event,) = breakmap.integrate(read, teacher, call, parents, footprints,
                                                      panel_words=panel)
                    self.assertEqual(caller._reported_class("read", sequence, call), row["class"])
                    self.assertEqual(row["class"], "unknown" if delta else expected)
                    if not delta:
                        self.assertEqual((event.certified_read_cut, event.junction_before_slot,
                                          event.junction_method), (5 + x - loss, 6, "observed_native_arms"))
                        masked = SimpleNamespace(**dict(fields, missing_slots=(6,)))
                        masked_row, _ = breakmap.integrate(read, masked, call, parents, footprints,
                                                           panel_words=panel)
                        self.assertEqual(masked_row["class"], "unknown")

    def test_spanning_repeat_and_disjoint_prior(self):
        from recomb_eval import breakmap

        a, b = self._junction_parents()
        caller = StructureCaller(catalog(a, b))
        parents, panel = caller._reporting_panel
        core = b"".join(a[:5] + b[5:])
        cut = sum(map(len, a[:5]))
        call = caller.classify(core)
        for raw, ranges, reason in (
                (core + core[cut-20:cut+20], (), "absent_or_repeated_read_context"),
                (core, ((cut-3, cut-1), (cut+1, cut+3)), "discordant_localizations")):
            event = breakmap.Event("r", 1, "structure", "", *call.parents,
                                   candidate_before_slot=6, read_cut_ranges=ranges)
            breakmap._certify_read(raw, 0, len(core), call, parents, panel, [event], {})
            self.assertEqual(event.observed_reason, reason)
            self.assertIsNone(event.certified_read_cut)
            self.assertEqual(event.read_cut_ranges, ranges)

    def test_identical_one_base_displacements(self):
        from recomb_eval import breakmap

        for delta in (-1, 1):
            a, b = self._junction_parents()
            slot, base = (4, -1) if delta == -1 else (5, 0)
            allele = bytearray(b[slot])
            allele[base] = a[slot][base]
            b[slot] = bytes(allele)
            caller = StructureCaller(catalog(a, b))
            parents, panel = caller._reporting_panel
            x = sum(map(len, a[:5]))
            core = b"".join(a[:5] + b[5:])
            self.assertEqual(core, b"".join(a)[:x+delta] + b"".join(b)[x+delta:])
            call = caller.classify(core)
            self.assertEqual(call.label, "recombination_only")
            self.assertEqual(caller._reported_class("read", core, call), "unknown")
            fields = dict.fromkeys(breakmap.TEACHER_FIELDS)
            fields.update(status="unclassified", chimeric=False, missing_slots=())
            row, (event,) = breakmap.integrate(
                SimpleNamespace(read_id="read", sequence=core), SimpleNamespace(**fields), call,
                parents, {g: p.split_coords for g, p in parents.items()}, panel_words=panel)
            self.assertEqual(row["class"], "unknown")
            self.assertIsNone(event.certified_read_cut)

    def test_fusion_preserves_holes_and_flags_disagreement(self):
        from recomb_eval.breakmap import Event, _fuse_marker

        event = Event("read", 1, "structure", "same_ordered_path",
                      read_cut_ranges=((3, 3), (7, 8), (12, 12)))
        marker = replace(event, source="teacher", resolution="bracket", read_cut_ranges=((6, 9),))
        fused = _fuse_marker(event, marker)
        self.assertEqual(fused.read_cut_ranges, ((3, 3), (6, 9), (12, 12)))
        self.assertEqual(fused.structure_read_cut_ranges, event.read_cut_ranges)
        self.assertEqual(fused.teacher_read_cut_ranges, marker.read_cut_ranges)
        conflicting = _fuse_marker(event, replace(marker, read_cut_ranges=((4, 5),)))
        self.assertEqual((conflicting.read_cut_ranges, conflicting.reason),
                         ((), "discordant_localizations"))

    def test_independent_marker_with_different_trimming(self):
        from recomb_eval import breakmap

        parents = {p.construct_id: p for p in self.refs.constructs}
        footprints = {g: p.split_coords for g, p in parents.items()}
        fields = dict.fromkeys(breakmap.TEACHER_FIELDS)
        fields.update(status="full_length", chimeric=True, strand="-", missing_slots=(),
                      geneA="p0", geneB="p1", junction=7)
        t = SimpleNamespace(**fields)
        core = b"".join(self.mixed)
        raw = revcomp(b"GCTGA" + core + b"CCATA")
        read = SimpleNamespace(read_id="shifted", sequence=raw)
        teacher = SimpleNamespace(anchor_ed=2, _anchor=lambda seq: (6, len(seq)-5, 0, 0))
        call = self.caller.classify(raw)
        neutral = type(call)("unresolved", "")
        independent, (marker,) = breakmap.integrate(read, t, neutral, parents, footprints, teacher)
        row, (event,) = breakmap.integrate(read, t, call, parents, footprints, teacher)
        self.assertNotEqual(independent["forward_core_start"], row["forward_core_start"])
        self.assertTrue(marker.read_cut_ranges)
        self.assertEqual(event.teacher_read_cut_ranges, marker.read_cut_ranges)
        self.assertEqual(event.read_cut_ranges, marker.read_cut_ranges)
        self.assertTrue(event.structure_read_cut_ranges)
        self.assertEqual(row["class"], "unknown")

    def test_breakmap_uses_refined_core_in_forward_read_coordinates(self):
        from recomb_eval import breakmap

        parents = {p.construct_id: p for p in self.refs.constructs}
        footprints = {g: p.split_coords for g, p in parents.items()}
        fields = dict.fromkeys(breakmap.TEACHER_FIELDS)
        fields.update(status="unclassified", chimeric=False, missing_slots=())
        teacher_call = SimpleNamespace(**fields)
        seq = b"".join(self.mixed)
        forward = b"TCAGT" + seq[:80] + seq[104:] + b"GATCAGTAC"
        for raw in (forward, revcomp(forward)):
            read = SimpleNamespace(read_id="synthetic", sequence=raw)
            call = self.caller.classify(raw)
            with patch.object(breakmap, "_mosaic_loss", side_effect=AssertionError("stale slot path")):
                row, (event,) = breakmap.integrate(read, teacher_call, call, parents, footprints)
            self.assertEqual(row["class"], "unknown")
            self.assertEqual(row["mapped_deletion"], ())
            self.assertEqual(row["loss_length"], 24)
            self.assertIsNone(row["forward_loss_join"])
            self.assertEqual(event.resolution, "bracket")
            self.assertEqual(event.coordinate_system, "forward_read")
            self.assertEqual(event.read_cut_ranges, ((382, 390),))
            self.assertIsNone(event.candidate_before_slot)

            lo, hi = call.switch_core_range
            divided = replace(call, switch_core_range=(), switch_core_ranges=((lo, lo), (hi, hi)))
            _, (event,) = breakmap.integrate(read, teacher_call, divided, parents, footprints)
            self.assertEqual(event.resolution, "cut_set")
            self.assertEqual(event.read_cut_ranges, ((382, 382), (390, 390)))
            self.assertEqual(event.candidate_read_cut_ranges, ((382, 382), (390, 390)))
            self.assertEqual(event.candidate_interior_ranges, event.candidate_read_cut_ranges)
            self.assertEqual(event.candidate_junction_ranges, ())
            self.assertEqual(event.location_class, "interior_only")
            self.assertIsNone(event.read_cut_lo)
            self.assertIsNone(event.read_cut_hi)

            unavailable = replace(call, switch_core_range=(), switch_core_ranges=())
            _, (event,) = breakmap.integrate(read, teacher_call, unavailable, parents, footprints)
            self.assertEqual(event.resolution, "unknown")
            self.assertEqual(event.read_cut_ranges, ())
            self.assertEqual(event.junction_status, "unlocated")
            self.assertTrue(event.counted)
            self.assertEqual((event.location_class, event.candidate_read_cut_ranges),
                             ("insufficient_evidence", ()))

            masked = SimpleNamespace(**{**fields, "missing_slots": (8,)})
            _, (event,) = breakmap.integrate(read, masked, divided, parents, footprints)
            self.assertEqual(event.resolution, "unknown")
            self.assertEqual(event.reason, "unassessed_missing_tile_overlap")
            self.assertEqual(event.read_cut_ranges, ())
