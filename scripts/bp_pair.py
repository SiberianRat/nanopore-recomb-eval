"""Join FASTQ reads to four switch calls, historical labels and calibrated events.

Run: python scripts/bp_pair.py --root DIR --barcode SAMPLE --prof PROF --historic OLD --expected N --out OUT
Memory scales with two compact barcode indexes and one shard of sidecars.
Breakpoint confidence and coverage depend on the supplied calibration.
"""

import argparse
import csv
import gzip
import io
import json
import math
import os
import re
from collections import Counter
from contextlib import ExitStack
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory


PAIRED = (
    "id chain strict updated prof historical teacher_status qc_route qc_reason length core_q strand "
    "chain_basis evidence_reason reason rescue single_gain best_single teacher_A teacher_B "
    "teacher_improvement teacher_missing marker_path winning_path losses n_loss n_events n_located "
    "n_high n_obscured p_read top_joint5 relation both_resolved"
).split()
EVENTS = (
    "id index strand left right left_slot right_slot position_class reason point raw_point "
    "sets95 raw_sets95 width p_event p_visible_given_event p_within5 p_joint5 p_junction "
    "path_support high relation has_loss"
).split()
STATES = {"detected": "D", "not_detected": "N",
          "insufficient_evidence": "U"}
ELIGIBLE = {"full_length", "gapped_chimera", "internal_deletion"}
HISTORICAL = {"intact", "deletion_only", "recombination_only", "deletion_recombination", "unresolved"}
CLASSES = {"only_junction", "only_interior", "both", "obscured", "insufficient"}
PROBS = "p_event p_visible_given_event p_within5 p_joint5 p_junction path_support".split()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def compact(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def relation(updated, prof):
    return {("D", "D"): "both", ("D", "N"): "updated_only",
            ("N", "D"): "prof_only", ("D", "U"): "updated_vs_U",
            ("U", "D"): "prof_vs_U"}.get((updated, prof), "neither")


def tsv(path, fields):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        names = reader.fieldnames or []
        check(len(names) == len(set(names)) and set(fields) <= set(names), f"invalid header in {path}")
        for row in reader:
            check(None not in row and None not in row.values(), f"ragged row {reader.line_num} in {path}")
            yield {k: row[k] for k in fields}


def jsonl(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def index(rows, path, project):
    result = {}
    for row in rows:
        key = row["id"]
        check(isinstance(key, str) and key.split() == [key] and key not in result, f"invalid or duplicate ID {key!r} in {path}")
        result[key] = project(row)
    return result


def fastq(path):
    with path.open("rb") as stream:
        while True:
            header = stream.readline()
            if not header:
                return
            seq = stream.readline().rstrip(b"\r\n")
            plus = stream.readline()
            qual = stream.readline().rstrip(b"\r\n")
            tokens = header[1:].split(maxsplit=1)
            check(header.startswith(b"@") and tokens and plus.startswith(b"+"), f"invalid FASTQ record in {path}")
            check(seq and len(seq) == len(qual) and min(qual) >= 33 and max(qual) <= 126, f"invalid FASTQ lengths/quality at {header!r}")
            yield tokens[0].decode("utf-8"), len(seq)


def shards(root, barcode):
    pattern = re.compile(re.escape(barcode) + r"_(\d+)\.fastq")
    parts = {}
    for name in (root / "parts.txt").read_text(encoding="utf-8").splitlines():
        name = name.strip()
        if not name.startswith(barcode + "_"):
            continue
        match = pattern.fullmatch(name)
        check(match, f"invalid shard name {name!r}")
        number = int(match[1])
        check(number not in parts, f"duplicate shard number in {name}")
        parts[number] = name
    check(parts, f"no shards for {barcode}")
    return [parts[i] for i in sorted(parts)]


def score(value):
    if value is not None:
        check(type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1, f"invalid score {value!r}")
    return value


def coordinate(value, n):
    check(type(value) is int and 0 <= value <= n, f"invalid interbase coordinate {value!r} for length {n}")
    return value


def intervals(value, n):
    if value is None:
        return None
    check(isinstance(value, list), "expected an interval list")
    last = -1
    for pair in value:
        check(isinstance(pair, list) and len(pair) == 2, f"invalid interval {pair!r}")
        lo, hi = (coordinate(x, n) for x in pair)
        check(last < lo <= hi, f"reversed, unordered or overlapping interval {pair!r}")
        last = hi
    return value


def projected(value, n, strand):
    if value is None or strand == "+":
        return value
    return [[n - hi, n - lo] for lo, hi in reversed(value)]


def event_row(e, n, strand):
    check(strand in ("+", "-"), "event lacks orientation")
    details = e.get("details") or {}
    kind = details.get("classification") or e.get("classification") or "insufficient"
    if e.get("obscured"):
        kind = "obscured"
    check(kind in CLASSES, f"invalid position class {kind!r}")
    point = e["point"]
    raw_point = None
    if point is not None:
        coordinate(point, n)
        raw_point = point if strand == "+" else n - point
    check(e.get("raw_point", raw_point) == raw_point, "raw point mismatch")
    sets = intervals(e["cut_sets_95"], n)
    raw = intervals(e["raw_cut_sets_95"], n)
    check(raw == projected(sets, n, strand), "raw 95% intervals mismatch")
    if "raw_ranges" in e:
        ranges = intervals(sorted(e["ranges"]), n)
        check(intervals(sorted(e["raw_ranges"]), n) == projected(ranges, n, strand), "raw event ranges mismatch")
    if kind == "obscured":
        check(point is None and not sets and not e.get("ranges"), "localized obscured event")
    prob = {k: score(e.get(k)) for k in PROBS}
    if point is None:
        check(prob["p_joint5"] is None and prob["p_within5"] is None, "local confidence without a point")
    width = sum(hi - lo + 1 for lo, hi in (sets or []))
    for field in ("event_score", "visible_score", "local_score", "junction_score"):
        score(e.get(field))
    if sets is None and point is not None:
        width = None
    left, right = e["left"], e["right"]
    check(all(isinstance(x, str) and x for x in (left, right)) and left != right, "invalid directed parents")
    a, b = e["left_slot"], e["right_slot"]
    check(type(a) is int and type(b) is int and 1 <= a < b, "invalid directed slots")
    return dict(left=left, right=right, left_slot=a, right_slot=b, point=point,
                raw_point=raw_point, sets95=compact(sets), raw_sets95=compact(raw),
                width=width, position_class=kind,
                reason=e.get("location_reason") or details.get("reason"),
                high=int(point is not None and prob["p_joint5"] is not None and prob["p_joint5"] >= .90), **prob)


def losses(items, n):
    result = []
    for loss in items:
        join = coordinate(loss["join"], n)
        lo, hi, length = (loss[k] for k in ("template_lo", "template_hi", "length"))
        check(all(type(x) is int for x in (lo, hi, length)) and 0 <= lo < hi
              and length == hi - lo, f"invalid template loss {loss!r}")
        result.append(dict(join=join, length=length, template_lo=lo, template_hi=hi))
    return result


def path_json(values):
    check(values is None or isinstance(values, list) and all(isinstance(v, str) and v for v in values), "invalid donor path")
    return compact([name for name, _ in groupby(values or [])])


def teacher_bit(value):
    if value in ("1", "0"):
        return value
    check(value.lower() in ("true", "false"), f"invalid teacher chimeric flag {value!r}")
    return str(int(value.lower() == "true"))


def write_read(key, n, inputs, prof, historical, writers, audit):
    base, qc, diag, (strict, strict_strand), final = inputs
    status, bit = prof
    chain = STATES[base["switch_detection"]]
    updated = final["state"]
    for a, b in ((chain, strict), (strict, updated)):
        check(a == b or (a, b) == ("U", "D"), f"invalid transition {a!r} -> {b!r}")
    check(historical in HISTORICAL and status and bit in ("1", "0"), "invalid historical or teacher call")
    prof_state = ("D" if bit == "1" else "N") if status in ELIGIBLE else "U"
    rel = relation(updated, prof_state)
    for source in (base, qc):
        check(int(source["read_length"]) == n, "FASTQ and TSV read lengths differ")
    checks = audit["checked"]
    for field, expected in (("teacher_raw_class", status), ("teacher_chimeric", bit)):
        if base[field] != "":
            observed = teacher_bit(base[field]) if field == "teacher_chimeric" else base[field]
            check(observed == expected, f"{field} differs from independent teacher file")
            checks[field] += 1
        else:
            checks[field + "_blank"] += 1
    if not base["teacher_raw_class"] and not base["teacher_chimeric"]:
        checks["teacher_skipped"] += 1
    checks["qc_excluded"] += int(qc["route"] == "excluded")
    strand = final["strand"]
    check(strand in (None, "+", "-") and strand == strict_strand, "invalid or inconsistent strand")
    for source in ("inference_window", "qc", "teacher"):
        window = diag.get(source) or {}
        lo, hi = window.get("lo"), window.get("hi")
        if window.get("strand") in ("+", "-") and type(lo) is int and type(hi) is int and 0 <= lo < hi <= n:
            check(final.get("reason") == "ineligible" or strand == window["strand"], "window strand mismatch")
            break
    evidence, teacher = diag.get("evidence") or {}, diag.get("teacher") or {}
    loss = losses(final["deletions"], n)
    check(not loss or strand is not None, "loss lacks orientation")
    rows = [event_row(e, n, strand) for e in final["events"]]
    located = sum(e["point"] is not None for e in rows)
    high = sum(e["high"] for e in rows)
    obscured = sum(e["position_class"] == "obscured" for e in rows)
    check(high <= located <= len(rows) - obscured and (not rows or updated == "D"), "inconsistent event counts/state")
    score(final.get("read_score"))
    p_read = score(final["p_read"])
    best = max((e["p_joint5"] for e in rows if e["p_joint5"] is not None), default=None)
    missing = teacher.get("missing_slots")
    check(missing is None or isinstance(missing, list), "invalid teacher missing_slots")
    row = dict(id=key, chain=chain, strict=strict, updated=updated, prof=prof_state, historical=historical,
               teacher_status=status, qc_route=qc["route"], qc_reason=qc["reason"], length=n,
               core_q=qc["core_q"], strand=strand, chain_basis=base["switch_basis"],
               evidence_reason=evidence.get("reason"), reason=final["reason"],
               rescue=final.get("rescue_reason"), single_gain=final.get("single_gain"),
               best_single=final.get("best_single"), teacher_A=teacher.get("geneA"),
               teacher_B=teacher.get("geneB"), teacher_improvement=teacher.get("improvement"),
               teacher_missing=compact(missing or []), marker_path=path_json(evidence.get("parents")),
               winning_path=path_json(final.get("template_path")), losses=compact(loss),
               n_loss=len(loss), n_events=len(rows), n_located=located, n_high=high,
               n_obscured=obscured, p_read=p_read, top_joint5=best, relation=rel,
               both_resolved=int("U" not in (updated, prof_state)))
    paired, differences, events = writers
    paired.writerow(row)
    checks["paired"] += 1
    if updated != prof_state or updated != chain:
        differences.writerow(row)
        checks["disagreements"] += 1
    for i, e in enumerate(rows, 1):
        events.writerow(dict(e, id=key, index=i, strand=strand,
                             relation=rel, has_loss=int(bool(loss))))
    checks["events"] += len(rows)
    checks["located"] += located
    checks["high"] += high
    checks["obscured"] += obscured
    checks["fastq_length_verified"] += 1
    audit["strand"][strand or "missing"] += 1
    for field in audit["states"]:
        audit["states"][field][row[field]] += 1
    audit["relations"][rel] += 1
    if updated != prof_state or updated != chain:
        audit["discordance"]["/".join((chain, strict, updated, prof_state))] += 1


def writer(stack, path, fields):
    raw = stack.enter_context(path.open("xb"))
    gz = stack.enter_context(gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=2, mtime=0))
    stream = stack.enter_context(io.TextIOWrapper(gz, encoding="utf-8", newline=""))
    result = csv.DictWriter(stream, fields, delimiter="\t", lineterminator="\n")
    result.writeheader()
    return result


def process(args, dest):
    prof = index(tsv(args.prof, ("id", "status", "chimeric")), args.prof,
                 lambda r: (r["status"], r["chimeric"]))
    old = index(tsv(args.historic, ("id", "class")), args.historic, lambda r: r["class"])
    check(prof.keys() == old.keys(), "teacher and historical ID sets differ")
    check(len(prof) == args.expected, "barcode reference count differs from --expected")
    audit = dict(barcode=args.barcode, expected=args.expected, checked=Counter(dict.fromkeys(
        "paired disagreements teacher_raw_class teacher_chimeric teacher_raw_class_blank teacher_chimeric_blank teacher_skipped".split(), 0)),
        states={k: Counter() for k in ("chain", "strict", "updated", "prof", "historical")}, strand=Counter(), relations=Counter(), discordance=Counter(), shards={})
    counts = audit["checked"]
    counts.update(prof=len(prof), historical=len(old))
    with ExitStack() as stack:
        writers = (writer(stack, dest / "paired.tsv.gz", PAIRED),
                   writer(stack, dest / "disagreements.tsv.gz", PAIRED),
                   writer(stack, dest / "events.tsv.gz", EVENTS))
        for name in shards(args.root, args.barcode):
            tag = Path(name).stem
            base = args.root / "base" / tag
            new = args.root / "new" / tag
            read_fields = "id switch_detection switch_basis teacher_raw_class teacher_chimeric read_length".split()
            qc_fields = "id route reason core_q read_length".split()
            files = [base / "reads.tsv", base / "qc.tsv", base / "hypotheses.jsonl",
                     new / "joint.jsonl", new / "final.jsonl"]
            indices = [index(tsv(files[0], read_fields), files[0], lambda r: r),
                       index(tsv(files[1], qc_fields), files[1], lambda r: r),
                       index(jsonl(files[2]), files[2], lambda r: r["diagnostics"]),
                       index(jsonl(files[3]), files[3], lambda r: (r["state"], r["strand"])),
                       index(jsonl(files[4]), files[4], lambda r: r)]
            count = 0
            for key, n in fastq(args.root / "shards" / name):
                try:
                    check(key in prof, "duplicate FASTQ ID or missing barcode reference")
                    records = [table.pop(key) for table in indices]
                    write_read(key, n, records, prof.pop(key), old.pop(key), writers, audit)
                except (KeyError, ValueError, TypeError) as exc:
                    raise ValueError(f"{name} read {key!r}: {exc}") from exc
                count += 1
            for path, table in zip(files, indices):
                check(not table, f"{len(table)} extra IDs in {path}")
                counts[path.name] += count
            audit["shards"][tag] = count
    check(not prof and not old and counts["paired"] == args.expected, "incomplete barcode")
    check(sum(audit["discordance"].values()) == counts["disagreements"], "discordance total mismatch")
    check(sum(audit["strand"].values()) == sum(audit["relations"].values()) == args.expected, "read accounting mismatch")
    return audit


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("root", "prof", "historic", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--barcode", required=True)
    parser.add_argument("--expected", type=int, required=True)
    args = parser.parse_args(argv)
    try:
        check(re.fullmatch(r"[\w-]+", args.barcode), "invalid barcode directory name")
        check(args.expected >= 0, "--expected must be nonnegative")
        check(not os.path.lexists(args.out), f"output already exists: {args.out}")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.out.parent) as tmp:
            stage = Path(tmp) / "output"
            dest = stage if args.out.name == args.barcode else stage / args.barcode
            dest.mkdir(parents=True)
            audit = process(args, dest)
            report = json.dumps(audit, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
            (dest / "audit.json").write_text(report, encoding="utf-8", newline="\n")
            if dest != stage:
                (stage / "audit.json").write_text(report, encoding="utf-8", newline="\n")
            check(not os.path.lexists(args.out), f"output already exists: {args.out}")
            stage.rename(args.out)
    except (OSError, ValueError, KeyError, TypeError, csv.Error, EOFError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
