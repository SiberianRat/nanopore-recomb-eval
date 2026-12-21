"""Generate independent short-arm stress reads and score cumulative predictions."""

import argparse
import csv
import gzip
import hashlib
import json
import random
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path

import benchmark_structure as bs


GROUPS = ("variable_gap", "narrow_aba", "near_gap_snv", "near_gap_burst", "repeat_snv")
VIEWS = ("high", "low")
FIELDS = (
    "n", "X", "U", "failed", "promoted", "paths", "correct_path", "true_events",
    "path_events", "located_events", "covered_events", "sum_width",
    "wrong_paths", "additional_fp",
)
EVENT_FIELDS = ("path_events", "located_events", "covered_events", "sum_width")


def json_rows(stream):
    number = 0
    for number, line in enumerate(stream, 1):
        try:
            yield json.loads(line)
        except ValueError as exc:
            raise ValueError(f"{stream.name}, line {number}: invalid JSON") from exc
    if number == 0:
        raise ValueError(f"{stream.name}: empty input")


def dna(length):
    return "".join(random.choices("ACGT", k=length))


def template(group, refs, labels):
    a = random.choice(labels)
    seq = refs[a]
    if group == "repeat_snv":
        width = random.randint(60, 170)
        if len(seq) < 320 + width:
            return None
        x = random.randint(160, len(seq) - 160 - width)
        y = x + width
        copy = bs.substitute(seq[x:y], random.sample(range(width), random.randint(1, 4)))
        return seq[:y] + copy + seq[y:], [a], [], width, None

    if group == "narrow_aba":
        b = random.choice(labels)
        width = random.randint(55, 140)
        last = min(len(seq) - 155, len(refs[b])) - width
        if a == b or last < 155:
            return None
        x = random.randint(155, last)
        y = x + width
        return seq[:x] + refs[b][x:y] + seq[y:], [a, b, a], [x, y], width, None

    positive = group == "variable_gap"
    b = random.choice(labels) if positive else a
    if positive and b == a:
        return None
    delta = random.randint(20, 125)
    arm = random.randint(25, 100)
    left_short = bool(random.getrandbits(1))
    x = arm if left_short else len(refs[b]) - delta - arm
    if not (0 < x <= len(seq) and x + delta < len(refs[b])):
        return None
    clean = seq[:x] + refs[b][x + delta:]
    if len(clean) - arm <= arm:
        return None
    if positive:
        return clean, [a, b], [x], arm, delta
    start = 0 if left_short else x
    if group == "near_gap_burst":
        size = random.randint(5, 12)
        first = random.randint(start, start + arm - size)
        positions = range(first, first + size)
    else:
        positions = random.sample(range(start, start + arm), random.randint(1, 4))
    return bs.substitute(clean, positions), [a], [], arm, delta


def make_read(clean, path, cuts, group, view, arm, delta, read_id):
    prefix = dna(random.randint(7, 42))
    padded = prefix + clean + dna(random.randint(7, 42))
    boundaries = [len(prefix) + x for x in cuts]
    reverse = bool(random.getrandbits(1))
    if reverse:
        boundaries = [len(padded) - x for x in reversed(boundaries)]
        padded = bs.rc(padded)
    read, quality, observed = bs.noisy(padded, view, boundaries)
    if len(read) != len(quality) or len(observed) != len(cuts):
        raise ValueError(f"{read_id}: inconsistent noise output")
    if reverse:
        observed = [len(read) - x for x in reversed(observed)]
    truth = dict(
        id=read_id, group=group, view=view,
        hash=hashlib.sha256(clean.encode("ascii")).hexdigest(),
        path=path, cross=len(path) > 1, cuts=list(observed),
        reverse=reverse, arm=arm, delta=delta,
    )
    return read, quality, truth


def stress(args):
    if args.n <= 0 or args.n % 2:
        raise ValueError("N must be positive and even")
    random.seed(args.newseed)
    refs = bs.panel(args.manifest)
    if len(refs) != 52:
        raise ValueError(f"expected 52 panel references, got {len(refs)}")
    labels = sorted(refs)
    with args.excludes.open(encoding="utf-8") as handle:
        excluded = {line.strip().lower() for line in handle if line.strip()}
    if not excluded:
        raise ValueError(f"{args.excludes}: empty exclusion list")
    with args.previous_truth.open(encoding="utf-8") as handle:
        excluded.update(row["hash"].lower() for row in json_rows(handle))
    for seq in refs.values():
        excluded.update(bs.hashes(seq))

    reads = []
    ids = set()
    for group in GROUPS:
        for i in range(args.n):
            for _ in range(1000):
                item = template(group, refs, labels)
                if item is None:
                    continue
                clean, path, cuts, arm, delta = item
                hashes = bs.hashes(clean)
                if hashes.isdisjoint(excluded):
                    excluded.update(hashes)
                    break
            else:
                raise ValueError(f"{group} template {i + 1}: exhausted 1000 attempts")
            read_id = f"{random.getrandbits(128):032x}"
            while read_id in ids:
                read_id = f"{random.getrandbits(128):032x}"
            ids.add(read_id)
            reads.append(make_read(clean, path, cuts, group, VIEWS[i % 2], arm, delta, read_id))

    random.shuffle(reads)
    args.out.mkdir(parents=True, exist_ok=False)
    fastq = args.out / "reads.fastq"
    with fastq.open("w", encoding="ascii", newline="\n") as fq, (
        args.out / "truth.jsonl"
    ).open("w", encoding="utf-8", newline="\n") as truth_file:
        for seq, qual, truth in reads:
            fq.write(f"@{truth['id']}\n{seq}\n+\n{qual}\n")
            truth_file.write(json.dumps(truth) + "\n")
    with fastq.open("rb") as handle:
        lines = 0
        for line in handle:
            if b"\r" in line or not line.endswith(b"\n"):
                raise ValueError("invalid FASTQ line ending")
            lines += 1
        if lines != 4 * len(reads):
            raise ValueError("invalid FASTQ line count")
    print(f"Wrote {len(reads)} reads ({args.n} per group) to {args.out}")


def raw_path(row):
    return row.get("path") or row.get("parents") or []


def bit(value, field):
    if value not in (0, 1):
        raise ValueError(f"invalid {field}: {value!r}")
    return int(value)


def repeated_panel(row):
    return row["qc_reason"] == "repeated_panel_structure"


def validate_stages(rows):
    first = None
    history = bit(rows[0]["failed"], "failed")
    for stage, row in enumerate(rows):
        source = row["source"]
        if source not in ("cross", "uncertain", "single"):
            raise ValueError(f"invalid source {source!r}")
        if bit(row["failed"], "failed") != history:
            raise ValueError("historical failed changed")
        effective = bit(row["effective_failed"], "effective_failed") if stage else history
        reinstated = bit(row.get("qc_reinstated", 0), "qc_reinstated")
        if source == "cross" and effective != 0:
            raise ValueError(f"stage {stage}: cross call has effective failure")
        if effective != history and not reinstated:
            raise ValueError(f"stage {stage}: unexplained effective_failed change")
        if stage:
            prev = rows[stage - 1]
            if prev["source"] != source:
                if (prev["source"], source) != ("uncertain", "cross"):
                    raise ValueError(f"stage {stage}: invalid source transition")
                first = stage
            elif prev["source"] != "uncertain" or raw_path(prev):
                if raw_path(prev) != raw_path(row) or (
                    prev.get("candidate_read_ranges", []) != row.get("candidate_read_ranges", [])
                ):
                    raise ValueError(f"stage {stage}: resolved path or intervals changed")
        if reinstated and not (
            stage == 3 and first == stage and history and repeated_panel(row)
        ):
            raise ValueError(f"stage {stage}: invalid QC reinstatement")
        if stage:
            expected = first or 0
            if type(row["rescue_stage"]) is not int or row["rescue_stage"] != expected:
                raise ValueError(f"stage {stage}: expected rescue_stage {expected}")
    return first


def count_read(truth, row, stage, first):
    source = row["source"]
    positive = truth["cross"]
    path = raw_path(row)
    collapsed = bs.collapsed(path)
    explicit = source == "cross" and len(collapsed) >= 2
    correct = explicit and positive and collapsed == bs.collapsed(truth["path"])
    wrong = positive and explicit and not correct
    fp = source == "cross" and not positive
    promoted = first is not None and stage >= first
    counts = Counter(
        n=1, X=int(source == "cross"), U=int(source == "uncertain"),
        failed=row["effective_failed"] if stage else row["failed"],
        promoted=int(promoted), paths=int(positive and explicit),
        correct_path=int(correct), wrong_paths=int(wrong),
        true_events=len(truth["cuts"]) if positive else 0,
        additional_fp=int(fp and promoted),
    )
    if correct:
        events = bs.event_counts(path, truth["cuts"], row.get("candidate_read_ranges", []))
        for key in EVENT_FIELDS:
            counts[key] = events[key]
    error = None
    if fp or wrong:
        error = dict(
            id=truth["id"], stage=stage, group=truth["group"], view=truth["view"],
            error="FP" if fp else "wrong_path", path=path, truth_path=truth["path"],
        )
    return counts, error


def ratio(counts, num, den):
    return counts[num] / counts[den] if counts[den] else ""


def score(args):
    totals = defaultdict(Counter)
    seen = set()
    errors = []
    groups = set()
    with ExitStack() as stack:
        streams = [stack.enter_context((args.root / "truth.jsonl").open(encoding="utf-8"))]
        for directory in ("new", "s1", "s2", "s3"):
            file = args.root / directory / "reads.jsonl.gz"
            streams.append(stack.enter_context(gzip.open(file, "rt", encoding="utf-8")))
        for truth, *rows in zip(*(json_rows(stream) for stream in streams), strict=True):
            read_id = truth["id"]
            if read_id in seen or any(row["id"] != read_id for row in rows):
                raise ValueError(f"{read_id}: duplicate or unaligned id")
            seen.add(read_id)
            if truth["view"] not in VIEWS or not isinstance(truth["cross"], bool):
                raise ValueError(f"{read_id}: invalid truth view or cross flag")
            groups.add(truth["group"])
            try:
                first = validate_stages(rows)
            except (KeyError, ValueError) as exc:
                raise ValueError(f"{read_id}: {exc}") from exc
            strata = (
                ("group", truth["group"]),
                ("class", "positives" if truth["cross"] else "negatives"),
                ("total", "total"),
            )
            for stage, row in enumerate(rows):
                counts, error = count_read(truth, row, stage, first)
                if error:
                    errors.append(error)
                for kind, name in strata:
                    for view in ("all", truth["view"]):
                        totals[stage, kind, name, view].update(counts)

    args.outdir.mkdir(parents=True, exist_ok=False)
    strata = [("group", name) for name in sorted(groups)]
    strata.extend([("class", "positives"), ("class", "negatives"), ("total", "total")])
    with (args.outdir / "metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow((
            "stage", "stratum_type", "stratum", "view", *FIELDS,
            "coverage_given_located", "coverage_given_correct_path", "coverage_all_truth",
        ))
        for stage in range(4):
            for kind, name in strata:
                for view in ("all", *VIEWS):
                    counts = totals[stage, kind, name, view]
                    writer.writerow((
                        stage, kind, name, view, *(counts[key] for key in FIELDS),
                        ratio(counts, "covered_events", "located_events"),
                        ratio(counts, "covered_events", "path_events"),
                        ratio(counts, "covered_events", "true_events"),
                    ))
    with (args.outdir / "errors.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for error in errors:
            handle.write(json.dumps(error) + "\n")
    for stage in range(4):
        counts = totals[stage, "total", "total", "all"]
        print(
            f"stage {stage}: n={counts['n']} X={counts['X']} promoted={counts['promoted']} "
            f"additional_fp={counts['additional_fp']} "
            f"covered/true_events={counts['covered_events']}/{counts['true_events']}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("stress")
    for name in ("manifest", "excludes", "previous_truth", "out"):
        generate.add_argument(name, type=Path)
    generate.add_argument("newseed", type=int)
    generate.add_argument("n", type=int)
    generate.set_defaults(run=stress)
    evaluate = commands.add_parser("score")
    evaluate.add_argument("root", type=Path)
    evaluate.add_argument("outdir", type=Path)
    evaluate.set_defaults(run=score)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
