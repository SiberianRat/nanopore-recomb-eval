"""Output and process orchestration for the opt-in mosaic breakpoint caller."""

from __future__ import annotations

from collections import Counter, deque
from colorsys import hls_to_rgb
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, closing
import csv
from hashlib import sha256
from itertools import chain, islice
import json
import math
from multiprocessing import get_context
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory
from textwrap import wrap
from xml.etree import ElementTree as ET

import numpy as np

from . import breakmap as bm
from .mosaic_local import LOCAL_FIELDS, LocalPanel


METRICS = ("event_count_min", "event_count_max", "c0", "c1", "delta", "loss_status", "search_status")
READ_FIELDS = ("id", "switch_detection", "switch_basis", "mosaic_strand", "mosaic_parents",
               *METRICS, "class", "class_reason", "legacy_switch_detection", "legacy_switch_basis",
               "teacher_raw_class", "structure_raw_class", "read_length")
RANGES = ("candidate_read_cut_ranges", "candidate_junction_ranges", "candidate_interior_ranges")
EVENT_FIELDS = ("id", "index", "counted", "position_strand", "left_parent", "right_parent",
                "location_class", *RANGES, "position_source")
CHAIN_RANGES = ("candidate_read_cut_ranges", "raw_cut_ranges",
                "review_cut_ranges", "raw_review_cut_ranges")
CHAIN_FIELDS = ("id", "index", "position_strand", "left_parent", "right_parent", "reason",
                "gap", *CHAIN_RANGES, "review_reason", "chain_path")
LOCATIONS = {"junction_only", "interior_only", "junction_or_interior", "insufficient_evidence"}
CONFIG_KEYS = {"switch_cost", "delta_positive", "delta_negative", "tolerance",
               "gap_open", "gap_extend", "quality_scale"}


def _native(value):
    """Keep diagnostic structure while converting NumPy values for JSON and TSV validation."""
    if isinstance(value, np.ndarray):
        return _native(value.tolist())
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, dict):
        return {_native(k): _native(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_native(v) for v in value]
    return value


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _finite(value):
    return type(value) in (int, float) and -sys.float_info.max <= value <= sys.float_info.max


def _config(path):
    if path is None:
        return {}

    def unique(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError(f"Duplicate calibration key {key!r}")
            obj[key] = value
        return obj

    with Path(path).open(encoding="utf-8") as stream:
        config = json.load(stream, object_pairs_hook=unique)
    if not isinstance(config, dict) or config.keys() - CONFIG_KEYS:
        raise ValueError("Expected a calibration object with recognized keys")
    for key, value in config.items():
        if not _finite(value):
            raise ValueError(f"Expected a finite number for {key}")
        if key not in {"delta_positive", "delta_negative"} and value < 0:
            raise ValueError(f"Negative cost, tolerance or scale for {key}")
    if ("delta_negative" in config and "delta_positive" in config
            and config["delta_negative"] >= config["delta_positive"]):
        raise ValueError("delta_negative must be less than delta_positive")
    return {key: float(value) for key, value in config.items()}


def _caller(refs, config):
    from .mosaic import MosaicCaller
    return MosaicCaller(refs, config=config)


class _Analysis:
    def __init__(self, panel, config):
        self.teacher, refs, self.footprints = panel
        self.parents = {parent.construct_id: parent for parent in refs.constructs}
        self.words = bm._PanelWords(self.parents)
        self.structure = bm.StructureCaller(refs)
        self.mosaic = _caller(refs, config)
        self.local = LocalPanel(self.parents.values())

    def analyze(self, read):
        t = self.teacher.classify(read.sequence.decode("ascii"))
        s = self.structure.classify(read.sequence)
        legacy, _ = bm.integrate(read, t, s, self.parents, self.footprints, self.teacher, self.words)
        result = self.mosaic.infer(read, t, s)
        return _records(read, result, legacy, self.local)


def _intervals(value, length):
    if not isinstance(value, list):
        raise ValueError("Expected a list of closed read intervals")
    for interval in value:
        if (not isinstance(interval, (tuple, list)) or len(interval) != 2
                or any(type(x) is not int for x in interval)
                or not 0 <= interval[0] <= interval[1] <= length):
            raise ValueError("Invalid full oriented read interval")
    return value


def _records(read, result, legacy, local=None):
    length = len(read.sequence)
    required = {"switch_detection", "switch_basis", "strand", "parents", "events", "hypotheses", *METRICS}
    if not isinstance(result, dict) or required - result.keys():
        raise ValueError("Incomplete mosaic result")
    result = _native(result)
    if result.get("id", read.read_id) != read.read_id:
        raise ValueError("Mosaic result ID disagrees with FASTQ ID")
    state, strand, parents = result["switch_detection"], result["strand"], result["parents"]
    if (state not in ("detected", "not_detected", "insufficient_evidence") or strand not in ("+", "-", "")
            or not isinstance(parents, list) or any(not isinstance(p, str) or not p for p in parents)):
        raise ValueError("Invalid mosaic detection, strand or parents")
    for field in ("switch_basis", "loss_status", "search_status"):
        if not isinstance(result[field], str):
            raise ValueError(f"Invalid mosaic {field}")
    for field in ("c0", "c1", "delta"):
        if result[field] is not None and not _finite(result[field]):
            raise ValueError(f"Invalid mosaic {field}")
    c0, c1, delta = (result[key] for key in ("c0", "c1", "delta"))
    if c0 is not None and c1 is not None and delta is not None:
        if not math.isclose(float(c0) - float(c1), delta, rel_tol=1e-7, abs_tol=1e-9):
            raise ValueError("Mosaic delta disagrees with c0 minus c1")
    low, high = result["event_count_min"], result["event_count_max"]
    if (any(n is not None and (type(n) is not int or n < 0) for n in (low, high))
            or (low is not None and high is not None and low > high)):
        raise ValueError("Invalid mosaic count bounds")
    positive = state == "detected"
    known = positive and low is not None and low == high
    events = result["events"]
    if (not isinstance(events, list) or len(events) != (low if known else 0)
            or (positive and (low == 0 or high == 0))):
        raise ValueError("Mosaic events disagree with detection or count bounds")
    hypotheses = result["hypotheses"]
    if not isinstance(hypotheses, list) or any(not isinstance(h, dict) for h in hypotheses):
        raise ValueError("Invalid mosaic joint histories")
    row = dict(id=read.read_id, switch_detection=state, switch_basis=result["switch_basis"],
               mosaic_strand=strand, mosaic_parents=_json(parents), read_length=length,
               legacy_switch_detection=legacy["switch_detection"], legacy_switch_basis=legacy["switch_basis"])
    row.update((key, result[key]) for key in METRICS)
    row.update((key, legacy[key]) for key in ("class", "class_reason", "teacher_raw_class", "structure_raw_class"))
    locations = []
    event_diagnostics = []
    for i, event in enumerate(events, 1):
        fields = {"index", "left_parent", "right_parent", "location_class", "position_source", *RANGES}
        if (not isinstance(event, dict) or fields - event.keys() or type(event["index"]) is not int
                or event["index"] != i or event["location_class"] not in LOCATIONS
                or any(not isinstance(event[k], str) for k in ("left_parent", "right_parent", "position_source"))):
            raise ValueError("Invalid ordered mosaic event")
        direction = event.get("position_strand", strand)
        if direction not in ("+", "-") or (strand and direction != strand):
            raise ValueError("Inconsistent mosaic event orientation")
        ranges = [_intervals(event[k], length) for k in RANGES]
        all_cuts, junction, interior = ranges
        kind = event["location_class"]
        if kind != "insufficient_evidence":
            expected = {"junction_only": (True, False), "interior_only": (False, True),
                        "junction_or_interior": (True, True)}
            if (bool(junction), bool(interior)) != expected[kind]:
                raise ValueError("Location class disagrees with typed intervals")
        union = bm._union_ranges(all_cuts, ())
        typed = bm._union_ranges(junction, interior)
        if (bm._union_ranges(union, typed) != union
                or (kind != "insufficient_evidence" and union != typed)):
            raise ValueError("Typed intervals disagree with the full cut set")
        item = {k: event[k] for k in fields}
        item.update(id=read.read_id, counted=1, position_strand=direction)
        item.update((k, _json(event[k])) for k in RANGES)
        locations.append(item)
        extra = {k: v for k, v in event.items() if k not in EVENT_FIELDS}
        if extra:
            event_diagnostics.append({"index": i, "diagnostics": extra})
    history = {"id": read.read_id, "hypotheses": hypotheses,
               "diagnostics": {k: v for k, v in result.items() if k not in required and k != "id"}}
    if event_diagnostics:
        history["event_diagnostics"] = event_diagnostics
    if local is not None and (evidence := local.rows(read, result)):
        history["local_evidence"] = evidence
    return row, locations, _json(history)


_worker = None


def _load(paths, options):
    if options and options["only"]:
        return None, bm.load_design_manifest(paths[0], num_fragments=bm.SLOTS), {}
    return bm.load_panel(*paths)


def _analysis(panel, config, options):
    if options:
        from .qc_engine import Analysis
        return Analysis(panel, config, options)
    return _Analysis(panel, config)


def _initialize(paths, config, options=None):
    global _worker
    _worker = _analysis(_load(paths, options), config, options)


def _batch(reads):
    return [_worker.analyze(read) for read in reads]


def _parallel(reads, workers, paths, config, options=None):
    initargs = (paths, config, options) if options else (paths, config)
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn"), initializer=_initialize,
                             initargs=initargs) as pool:
        pending = deque()
        while chunk := tuple(islice(reads, 4)):
            pending.append(pool.submit(_batch, chunk))
            if len(pending) >= 2 * workers:
                yield from pending.popleft().result()
        while pending:
            yield from pending.popleft().result()


def _table(stack, stage, name, fields):
    stream = stack.enter_context((stage / name).open("w", encoding="utf-8", newline=""))
    writer = csv.DictWriter(stream, fields, delimiter="\t", lineterminator="\n")
    writer.writeheader()
    return writer


def _unique(reads, db):
    db.execute("CREATE TABLE ids (id TEXT PRIMARY KEY) WITHOUT ROWID")
    for read in reads:
        try:
            db.execute("INSERT INTO ids VALUES (?)", (read.read_id,))
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"Duplicate FASTQ ID: {read.read_id}") from exc
        yield read


def _chain_candidates(read_id, diagnostics):
    evidence = diagnostics["evidence"]
    for ordinal, item in enumerate(evidence.get("candidate_intervals", ()), 1):
        strand = item.get("position_strand") or diagnostics["inference_window"]["strand"]
        ranges = {key: _json(item.get(key, [])) for key in CHAIN_RANGES}
        yield dict(id=read_id, index=item.get("index", ordinal), position_strand=strand,
                   left_parent=item["left_parent"], right_parent=item["right_parent"],
                   reason=item["reason"], gap=item.get("gap"), **ranges,
                   review_reason=item.get("review_reason", "unavailable"),
                   chain_path=_json(evidence["parents"]))


def _orders(row, history):
    """Keep only distinct reported parent orders for the selected plot page."""
    hypotheses = json.loads(history)["hypotheses"]
    paths = (h.get("parents", h.get("path")) for h in hypotheses)
    orders = {}
    for path in chain([json.loads(row["mosaic_parents"])], paths):
        if isinstance(path, list) and path and all(isinstance(g, str) for g in path):
            orders[tuple(path)] = None
    return tuple(orders)


def run(args):
    out = Path(args.out)
    workers = getattr(args, "workers", 1)
    if type(workers) is not int or workers < 1:
        raise ValueError("--workers must be a positive integer")
    if out.is_symlink() or (out.exists() and (not out.is_dir() or any(out.iterdir()))):
        raise ValueError("--out must be a new or empty directory")
    config = _config(getattr(args, "calibration", None))
    paths = (args.design, args.teacher_ref, args.teacher_fragments)
    options = None
    fields = READ_FIELDS
    if getattr(args, "engine", None) == "qc":
        from . import qc_engine
        from .read_qc import QC_FIELDS
        options = qc_engine.options(args)
        fields += qc_engine.EXTRA
    only = bool(options and options["only"])
    panel = _load(paths, options)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".mosaic-") as tmp:
        stage = Path(tmp) / "products"
        stage.mkdir()
        counts, classes = Counter(), Counter()
        unknown = total = 0
        page = []
        with ExitStack() as stack:
            db = stack.enter_context(closing(sqlite3.connect(Path(tmp) / "ids.sqlite")))
            reads = _unique(bm.iter_fastq(args.fastq), db)
            if options:
                (stage / "provenance.json").write_text(
                    _json(options["provenance"]) + "\n", encoding="utf-8")
                qf = _table(stack, stage, "qc.tsv", ("id", *QC_FIELDS))
                routes, decisions = Counter(), Counter()
            if not only:
                rf = _table(stack, stage, "reads.tsv", fields)
                ef = _table(stack, stage, "events.tsv", EVENT_FIELDS)
                lf = _table(stack, stage, "local_evidence.tsv", LOCAL_FIELDS)
                cf = (_table(stack, stage, "chain_candidates.tsv", CHAIN_FIELDS)
                      if options and options["stage"] == "chain" else None)
                hf = stack.enter_context((stage / "hypotheses.jsonl").open("w", encoding="utf-8", newline="\n"))
            if workers == 1:
                records = map(_analysis(panel, config, options).analyze, reads)
            else:
                # Constructor validation must reach the CLI even if no read starts a worker.
                if options:
                    _analysis(panel, config, options)
                else:
                    _caller(panel[1], config)
                records = stack.enter_context(closing(_parallel(reads, workers, paths, config, options)))
            for record in records:
                total += 1
                if options:
                    row, events, history, qc = record
                    qf.writerow(qc)
                    routes[qc["route"]] += 1
                    if only:
                        continue
                    decisions[qc["route"], row["switch_detection"]] += 1
                else:
                    row, events, history = record
                rf.writerow(row)
                ef.writerows(events)
                hf.write(history + "\n")
                raw_positive = row.get("mosaic_detection", row["switch_detection"]) == "detected"
                chain_positive = cf is not None and row["switch_detection"] == "detected"
                if raw_positive or chain_positive:
                    data = json.loads(history)
                    if chain_positive:
                        cf.writerows(_chain_candidates(row["id"], data["diagnostics"]))
                    if raw_positive:
                        for item in data.get("local_evidence", ()):
                            lf.writerow({k: _json(v) if isinstance(v, (list, dict)) else v
                                         for k, v in item.items()})
                counts[row["switch_detection"]] += 1
                classes.update(e["location_class"] for e in events)
                unknown += row["switch_detection"] == "detected" and not events
                if args.plot and (args.page - 1) * args.rows < total <= args.page * args.rows:
                    page.append((row, events, _orders(row, history)))
                if total % 1000 == 0:
                    print(f"Mosaic: {total} reads processed", file=sys.stderr, flush=True)
            if options:
                with (stage / "qc_summary.tsv").open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
                    writer.writerow(("unit", "category", "count", "denominator"))
                    writer.writerows(qc_engine.summary(routes, decisions, only))
        if not only:
            summary = list(bm.summary_rows(counts, classes))
            summary.append(("detected_read", "event_count_uncertain", unknown, counts["detected"]))
            with (stage / "summary.tsv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
                writer.writerow(("unit", "category", "count", "denominator"))
                writer.writerows(summary)
            if args.plot:
                _plot(stage / "fragments.svg", page, panel[1], summary, args.page)
        if out.exists():
            out.rmdir()
        stage.rename(out)


def _plot(path, page, refs, summary, number):
    """Panel strips are in design-slot coordinates. Cut tracks use a separate read axis."""
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", role="img")
    ET.SubElement(svg, "title").text = "Mosaic parent paths and oriented read cut candidates"
    width, y = 920, 24

    def label(value, x=18):
        nonlocal y
        for line in wrap(value, width=max(1, (width - x - 12) // 14), break_on_hyphens=False) or [""]:
            ET.SubElement(svg, "text", x=str(x), y=str(y), fill="#182d39",
                          attrib={"font-family": "monospace", "font-size": "13"}).text = line
            y += 21

    def rect(x, top, w, h, fill, title):
        shape = ET.SubElement(svg, "rect", x=str(x), y=str(top), width=str(w),
                              height=str(h), fill=fill)
        ET.SubElement(shape, "title").text = title

    def line(x1, x2, y1, y2, color, weight, title):
        mark = ET.SubElement(svg, "line", x1=str(x1), x2=str(x2), y1=str(y1), y2=str(y2),
                             stroke=color, attrib={"stroke-width": str(weight), "stroke-linecap": "butt"})
        ET.SubElement(mark, "title").text = title

    axis_left, axis_right = 30, 570
    catalog = {p.construct_id: p.fragments for p in refs.constructs}
    label(f"Mosaic breakpoint map | page {number}")
    for unit, category, count, denominator in summary:
        label(f"{unit}  {category}  {count}/{denominator}")
    label("Parent strips: design slots left to right. Shared slot alleles share a hue.")
    label("Cut tracks: J = junction, I = interior, All includes untyped cuts. Each interval is closed.")
    if not page:
        label("No reads on this page.")
    for row, events, paths in page:
        y += 12
        label(f"{row['id']} | {row['switch_detection']} | strand {row['mosaic_strand'] or '?'}")
        label(f"{row['switch_basis']} | loss {row['loss_status']} | search {row['search_status']}")
        primary = json.loads(row["mosaic_parents"])
        if not primary:
            label("Parent order unresolved")
        for order in paths:
            primary_switch = row["switch_detection"] == "detected" and len(order) > 1 and list(order) == primary
            prefix = "Reported order (detected read)" if primary_switch else "Evaluated order"
            label(f"{prefix}: " + " > ".join(order))
        for gene in dict.fromkeys(g for order in paths for g in order):
            fragments = catalog.get(gene, ())
            span = 540 / max(1, len(fragments))
            shade = 39 + sha256(gene.encode()).digest()[0] % 22
            for slot, fragment in enumerate(fragments, 1):
                digest = sha256(str(slot).encode() + b":" + fragment).digest()
                hue = int.from_bytes(digest[:2], "big") % 360
                rgb = hls_to_rgb(hue / 360, shade / 100, 0.52)
                color = "#" + "".join(f"{round(v * 255):02x}" for v in rgb)
                rect(30 + (slot - 1) * span, y - 13, max(0.5, span - 1), 13,
                     color, f"{gene} slot {slot}")
            label(gene, 585)
        if not events:
            if row["switch_detection"] == "detected":
                label(f"Event count uncertain ({row['event_count_min']} .. {row['event_count_max']})")
            else:
                label("No counted events")
        length = row["read_length"]
        for event in events:
            label(f"#{event['index']}  {event['left_parent'] or '?'} > {event['right_parent'] or '?'}"
                  f" | {event['location_class']} | {event['position_source']}")
            label(f"Oriented interbases 0 .. {length} | strand {event['position_strand'] or '?'}")
            tracks = [("J", RANGES[1], "#2071a1"), ("I", RANGES[2], "#be6025")]
            if event["location_class"] == "insufficient_evidence":
                tracks.append(("All", RANGES[0], "#68717c"))
                label("?  Position type unresolved")
            for name, key, color in tracks:
                cuts = json.loads(event[key])
                if not cuts:
                    continue
                label(f"{name}  {_json(cuts)}", axis_left)
                for x, coordinate, anchor in ((axis_left, 0, "start"), (axis_right, length, "end")):
                    ET.SubElement(svg, "text", x=str(x), y=str(y), fill="#405463",
                                  attrib={"font-size": "12", "text-anchor": anchor}).text = str(coordinate)
                y += 12
                line(axis_left, axis_right, y, y, "#ccd3d8", 1, "full oriented read")
                for lo, hi in cuts:
                    left = axis_left + (axis_right - axis_left) * lo / length
                    right = axis_left + (axis_right - axis_left) * hi / length
                    title = f"{name} [{lo},{hi}]"
                    if lo != hi:
                        line(left, right, y, y, color, 3, title)
                    for x in dict.fromkeys((left, right)):
                        line(x, x, y - 5, y + 5, color, 1, title)
                y += 23
    svg.set("width", str(width))
    svg.set("height", str(y + 8))
    ET.ElementTree(svg).write(path, encoding="utf-8", xml_declaration=True)
