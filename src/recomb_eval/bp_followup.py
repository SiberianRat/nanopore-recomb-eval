"""Run rescue, short-panel expansion and localization on synchronized read records."""

import argparse
import csv
import gzip
import json
import multiprocessing
from collections import Counter
from contextlib import ExitStack
from copy import deepcopy
from itertools import zip_longest
from pathlib import Path


def _init(constructs):
    global _engines
    try:
        from .bp_rescue import Rescue
        from .bp_short_panel import ShortPanel
        from .bp_dual import DualLocal
        _engines = Rescue(constructs), ShortPanel(constructs), DualLocal(constructs)
    except Exception as exc:
        _engines = exc  # Propagate through imap instead of repeatedly respawning workers.


def _table(stream, required):
    rows = csv.DictReader(stream, delimiter="\t", strict=True)
    fields = rows.fieldnames or []
    if set(required.split()).difference(fields) or len(fields) != len(set(fields)):
        raise ValueError(f"invalid header in {stream.name}: expected {required}")
    return rows


def _records(base, reads, professor, qc):
    seen = set()
    for line, read, p, q in zip_longest(base, reads, professor, qc):
        if any(item is None for item in (line, read, p, q)):
            raise ValueError("FASTQ, base, professor and QC record counts differ")
        if None in p or None in q or None in p.values() or None in q.values():
            raise ValueError("TSV row has a different field count from its header")
        row = json.loads(line)
        rid = read.read_id.decode() if isinstance(read.read_id, bytes) else read.read_id
        if not isinstance(rid, str) or not rid.strip() or not rid == row["id"] == p["read"] == q["id"]:
            raise ValueError(f"read ID mismatch: {rid!r}, {row['id']!r}, {p['read']!r}, {q['id']!r}")
        if rid in seen:
            raise ValueError(f"duplicate read ID {rid!r}")
        seen.add(rid)
        q["read_length"] = int(q["read_length"])
        if q["read_length"] != len(read.sequence):
            raise ValueError(f"QC length mismatch for {rid!r}")
        if len(read.quality) != len(read.sequence) or any(score < 33 or score > 126 for score in read.quality):
            raise ValueError(f"invalid FASTQ quality for {rid!r}")
        for key in ("lo", "hi"):
            try:
                q[key] = None if q[key] == "" else int(q[key])
            except ValueError:
                q[key] = -1  # Outside the valid bounds and distinct from a blank endpoint.
        flag = q["allow_location"].strip().lower()
        if flag not in ("1", "true", "yes", "0", "false", "no"):
            raise ValueError(f"invalid allow_location for {rid!r}: {flag!r}")
        q["allow_location"] = flag in ("1", "true", "yes")
        yield row, read, p, q


def _has_location(event):
    return event.get("point") is not None or event.get("native") is not None or bool(event.get("ranges"))


def _validate(stage, old, new, prof):
    def require(ok, reason):
        if not ok:
            raise ValueError(f"stage {stage}, read {old['id']!r}: {reason}")

    require(old["id"] == new["id"], "changed ID")
    before, after = old["events"], new["events"]
    rescue = stage == "A" and (old["state"], new["state"]) == ("U", "D")
    if rescue:
        require(prof["status"] == "gapped_chimera" and prof["chimeric"] == "1", "unsupported rescue")
        require(new["strand"] in ("+", "-") and new["strand"] == prof["strand"]
                and (old.get("strand") not in ("+", "-") or old["strand"] == new["strand"]), "rescue strand")
        require(after, "rescued D path has no events")
        require(not any(_has_location(e) for e in after), "rescue issued a location")
    else:
        require(old["state"] == new["state"] and old.get("strand") == new.get("strand"), "state or strand")
    if before == after and not rescue:
        if stage == "B" and new.get("short_panel") != old.get("short_panel"):
            require(not (new.get("short_panel") or {}).get("superseded"), "spurious superseded events")
        return
    if stage == "B" or rescue:
        require(rescue or (old["state"] == "D" and len(after) > len(before)), "path did not expand")
        remaining = list(before)
        for event in after:
            if event in remaining:
                remaining.remove(event)
            else:
                require(event["call"] == "U" and not _has_location(event), "issued or altered location")
        require(all(e["call"] != "J" for e in remaining), "lost J event")
        missing = [e for e in remaining if e.get("point") is not None]
        reported = (new.get("short_panel") or {}).get("superseded", []) if stage == "B" else []
        for event in reported:
            require(event in missing, "spurious superseded event")
            missing.remove(event)
        require(not missing, "unreported superseded event")
        return
    require(stage == "C" and old["state"] == "D" and len(before) == len(after), "changed path")
    for prior, event in zip(before, after):
        if prior == event:
            continue
        require((prior["left"], prior["right"]) == (event["left"], event["right"]),
                "changed donor transition")
        require(prior["call"] == event["call"] == "U" and not _has_location(prior), "changed existing call")
        point, spans = event["point"], event["ranges"]
        require(type(point) is int and spans and all(type(a) is type(b) is int and a <= b for a, b in spans)
                and all(left[1] < right[0] for left, right in zip(spans, spans[1:]))
                and any(a <= point <= b for a, b in spans)
                and sum(b - a + 1 for a, b in spans) <= 5, "invalid localization")


def _single_end_rescue(row, qc, route):
    lo, hi = qc["lo"], qc["hi"]
    if (lo is None) == (hi is None):
        return False
    overhang = qc["read_length"] - hi if lo is None else lo
    return (row["state"] == "U" and route == "rescue" and qc.get("reason") == "uncertain_panel_end"
            and not qc["allow_location"] and 0 <= overhang <= 8 and overhang < qc["read_length"])


def _work(item):
    row, read, prof, qc = item
    route = qc["route"].strip().lower()
    if route in ("exclude", "excluded"):
        return (row, row, row), ("excluded",)
    if route not in ("standard", "loss", "rescue"):
        return (row, row, row), ("unknown_route",)
    single_end = _single_end_rescue(row, qc, route)
    if not single_end and (qc["lo"] is None or qc["hi"] is None
                           or not 0 <= qc["lo"] < qc["hi"] <= qc["read_length"]):
        return (row, row, row), ("invalid_window",)
    if read.sequence.translate(None, b"ACGTN"):
        return (row, row, row), ("invalid_sequence",)
    if isinstance(_engines, Exception):
        raise _engines
    a, b, c = _engines
    first = a.rescue(deepcopy(row), read, prof.copy(), qc.copy())
    _validate("A", row, first, prof)
    if single_end:
        counts = Counter(single_end_attempts=1, location_disabled=1, rescued=int(first["state"] == "D"))
        return (first, first, first), counts
    second = b.expand(deepcopy(first), read)
    _validate("B", first, second, prof)
    third = c.localize(deepcopy(second), read) if qc["allow_location"] else second
    _validate("C", second, third, prof)
    counts = Counter(rescued=int(row["state"] != first["state"]), expanded=int(first["events"] != second["events"]),
                     location_disabled=int(not qc["allow_location"]))
    counts["localized_events"] = sum(p.get("point") is None and e.get("point") is not None
                                     for p, e in zip(second["events"], third["events"]))
    return (first, second, third), counts


def run(args):
    from .io_preprocess import iter_fastq
    from .reference import load_design_manifest

    if args.workers < 1:
        raise ValueError("workers must be positive")
    design = load_design_manifest(args.manifest, num_fragments=15, split_points=None)
    owned = []
    counts = Counter(rows=0, rescued=0, expanded=0, localized_events=0, location_disabled=0, excluded=0,
                     invalid_window=0, unknown_route=0, invalid_sequence=0, single_end_attempts=0)
    args.out.mkdir()
    try:
        with ExitStack() as stack:
            def output(name):
                path = args.out / name
                opener = gzip.open if path.suffix == ".gz" else open
                dst = stack.enter_context(opener(path, "xt", encoding="utf-8", newline="\n"))
                owned.append(path)
                return dst

            opener = gzip.open if args.base.suffix == ".gz" else open
            base = stack.enter_context(opener(args.base, "rb"))
            prof = stack.enter_context(args.professor.open(encoding="utf-8-sig", newline=""))
            qc = stack.enter_context(args.qc.open(encoding="utf-8-sig", newline=""))
            items = _records(base, iter_fastq(args.fastq), _table(prof, "read status strand chimeric geneA geneB"),
                             _table(qc, "id route strand lo hi read_length allow_location"))
            streams = [output(f"{stage}.jsonl.gz") for stage in "ABC"]
            if args.workers == 1:
                _init(design.constructs)
                rows = map(_work, items)
            else:
                pool = stack.enter_context(multiprocessing.Pool(args.workers, initializer=_init,
                                                                initargs=(design.constructs,)))
                rows = pool.imap(_work, items, chunksize=4)
            for result, delta in rows:
                for dst, row in zip(streams, result):
                    dst.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
                counts.update(delta)
                counts["rows"] += 1
            json.dump(counts, output("summary.json"), sort_keys=True)
    except BaseException:
        for path in owned:
            path.unlink(missing_ok=True)
        if not any(args.out.iterdir()):
            args.out.rmdir()
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("manifest", "fastq", "base", "professor", "qc", "out"):
        parser.add_argument("--" + flag, required=True, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
