"""Generate independent ordered-fragment truth or score aligned inference outputs."""

import argparse
import csv
import gzip
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from contextlib import ExitStack
from itertools import zip_longest
from pathlib import Path

import benchmark_structure as bs


GROUPS = ("ordinary", "ordered_ab", "ordered_aba", "ordered_abc")
STAGES = ("baseline", "ordered", "final")
SLOTS = 15
HEX256 = re.compile(r"[0-9a-fA-F]{64}")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def integer(value):
    return type(value) is int


def label(value):
    return isinstance(value, str) and bool(value.strip())


def switches(labels):
    return [i for i in range(1, len(labels)) if labels[i] != labels[i - 1]]


def panel_from(path):
    donors = defaultdict(dict)
    fields = {"construct_id", "fragment_index", "fragment_seq"}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream, delimiter="\t")
        header = rows.fieldnames or []
        require(fields <= set(header) and len(set(header)) == len(header),
                "invalid manifest header")
        for row in rows:
            donor = (row["construct_id"] or "").strip()
            index = int(row["fragment_index"] or "0")
            seq = (row["fragment_seq"] or "").strip().upper()
            require(donor and 1 <= index <= SLOTS and re.fullmatch("[ACGT]+", seq),
                    f"invalid manifest row at line {rows.line_num}")
            require(index not in donors[donor], f"duplicate slot {donor}/{index}")
            donors[donor][index] = seq
    require(len(donors) >= 3, "at least three donors required")
    for donor, fragments in donors.items():
        require(len(fragments) == SLOTS, f"incomplete donor {donor}")
    return {d: [donors[d][i] for i in range(1, SLOTS + 1)] for d in sorted(donors)}


def draw_labels(group, donors, index):
    if group == "ordinary":
        return [donors[(index // 2) % len(donors)]] * SLOTS
    if group == "ordered_ab":
        a, b = random.sample(donors, 2)
        cut = random.randint(1, SLOTS - 1)
        return [a] * cut + [b] * (SLOTS - cut)
    if group == "ordered_aba":
        a, b = random.sample(donors, 2)
        length = random.randint(1, 4)
        left = random.randint(1, SLOTS - length - 1)
        return [a] * left + [b] * length + [a] * (SLOTS - left - length)
    a, b, c = random.sample(donors, 3)
    left, right = sorted(random.sample(range(1, SLOTS), 2))
    return [a] * left + [b] * (right - left) + [c] * (SLOTS - right)


def flank():
    return "".join(random.choices("ACGT", k=random.randint(7, 42)))


def generate(args):
    require(args.n > 0, "N must be positive")
    require(not args.outdir.exists(), f"output exists: {args.outdir}")
    panel = panel_from(args.manifest)
    donors = list(panel)
    forbidden = set()
    with args.exclude.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            digest = line.strip()
            require(HEX256.fullmatch(digest), f"invalid exclusion at line {number}")
            forbidden.add(digest.lower())
    for fragments in panel.values():
        forbidden.update(bs.hashes("".join(fragments)))

    random.seed(args.seed)
    records = []
    ids = set()
    for group in GROUPS:
        for index in range(args.n):
            for _ in range(3000):
                labels = draw_labels(group, donors, index)
                fragments = [panel[d][i] for i, d in enumerate(labels)]
                core = "".join(fragments)
                if group == "ordinary":
                    break
                digests = bs.hashes(core)
                if forbidden.isdisjoint(digests):
                    forbidden.update(digests)
                    break
            else:
                raise ValueError(f"{group} read {index + 1}: exhausted 3000 templates")

            left = flank()
            padded = left + core + flank()
            boundaries = [len(left)]
            for fragment in fragments:
                boundaries.append(boundaries[-1] + len(fragment))
            reverse = bool(random.getrandbits(1))
            if reverse:
                boundaries = [len(padded) - x for x in boundaries]
                padded = bs.rc(padded)
            view = ("high", "low")[index % 2]
            read, quality, edges = bs.noisy(padded, view, boundaries)
            if reverse:
                edges = [len(read) - x for x in edges]
            require(len(read) == len(quality) and len(edges) == SLOTS + 1
                    and all(0 <= x <= len(read) for x in edges)
                    and all(a <= b for a, b in zip(edges, edges[1:])),
                    "invalid noise output")
            rid = f"{random.getrandbits(128):032x}"
            while rid in ids:
                rid = f"{random.getrandbits(128):032x}"
            ids.add(rid)
            changes = switches(labels)
            truth = dict(id=rid, group=group, view=view,
                         hash=hashlib.sha256(core.encode("ascii")).hexdigest(),
                         path=[labels[i] for i in [0, *changes]], cross=bool(changes),
                         cuts=[edges[i] for i in changes], reverse=reverse,
                         labels=labels, edges=edges)
            records.append((truth, read, quality))
    random.shuffle(records)
    args.outdir.mkdir(parents=True, exist_ok=False)
    with ExitStack() as stack:
        fastq, truths = [stack.enter_context((args.outdir / name).open(
            "x", encoding="utf-8", newline="\n")) for name in ("reads.fastq", "truth.jsonl")]
        for truth, read, quality in records:
            fastq.write(f"@{truth['id']}\n{read}\n+\n{quality}\n")
            truths.write(json.dumps(truth, separators=(",", ":")) + "\n")


def dimensions(group, view, read_level=False):
    groups = [group, "all"]
    if read_level:
        groups.append("negatives" if group == "ordinary" else "positives")
    return [(g, v) for g in groups for v in (view, "all")]


def truth_check(t):
    labels, edges = t["labels"], t["edges"]
    require(t["group"] in GROUPS and t["view"] in ("high", "low")
            and type(t["reverse"]) is bool, "invalid truth metadata")
    require(isinstance(labels, list) and len(labels) == SLOTS and all(map(label, labels)),
            "invalid truth labels")
    require(isinstance(edges, list) and len(edges) == SLOTS + 1 and all(map(integer, edges))
            and edges[0] >= 0 and all(a < b for a, b in zip(edges, edges[1:])),
            "invalid truth edges")
    changes = switches(labels)
    require(t["path"] == [labels[i] for i in [0, *changes]]
            and t["cuts"] == [edges[i] for i in changes]
            and t["cross"] is bool(changes)
            and t["cross"] == (t["group"] != "ordinary"), "inconsistent truth")


def score_slots(t, calls, result, strand_ok, table):
    blocks, slots = calls["blocks"], result["slots"]
    require(isinstance(blocks, list) and isinstance(slots, list)
            and len(slots) == SLOTS, "invalid blocks or slot count")
    for b in blocks:
        require(integer(b["start"]) and integer(b["end"]) and 0 <= b["start"] <= b["end"]
                and label(b["donor"]), "invalid block")
    dims = dimensions(t["group"], t["view"])
    for i, (expected, slot) in enumerate(zip(t["labels"], slots)):
        lo, hi = t["edges"][i:i + 2]
        if hi == lo:
            continue
        twice_mid = lo + hi
        hits = {b["donor"] for b in blocks if 2 * b["start"] <= twice_mid < 2 * b["end"]}
        previous = hits.pop() if len(hits) == 1 else None
        donor = slot["donor"]
        placed = False
        if donor is not None:
            require(label(donor), "invalid slot donor")
            start, stop = slot["start"], slot["stop"]
            if start is not None and stop is not None:
                require(integer(start) and integer(stop) and 0 <= start <= stop,
                        "invalid slot placement")
                placed = 2 * max(0, min(hi, stop) - max(lo, start)) >= hi - lo
        for method, call, placement in (("previous", previous, True),
                                        ("fragment", donor, placed)):
            outcome = "undecided"
            if call is not None:
                outcome = "correct" if strand_ok and call == expected and placement else "wrong"
            for group, view in dims:
                for position in (i + 1, "all"):
                    counts = table[method, position, group, view]
                    counts["n"] += 1
                    counts[outcome] += 1


def stage_counts(stage, t, strand_ok):
    source, path = stage["source"], stage["path"]
    require(source in ("cross", "single", "uncertain") and isinstance(path, list)
            and all(map(label, path)), "invalid stage call")
    cross = source == "cross"
    explicit = source != "uncertain" and bool(path)
    changes = switches(path)
    collapsed = path[:1] + [path[i] for i in changes]
    event_map = {i - 1: event for event, i in enumerate(changes)}
    expected_source = "cross" if t["cross"] else "single"
    correct = strand_ok and source == expected_source and collapsed == t["path"]
    counts = Counter(n=1, cross_calls=int(cross), explicit_path=int(explicit),
                     correct_path=int(correct), wrong_explicit_path=int(explicit and not correct),
                     n_events=len(t["cuts"]))
    seen = set()
    events = stage["candidate_read_ranges"]
    require(isinstance(events, list), "invalid candidate events")
    for entry in events:
        event, ranges = entry["event"], entry["ranges"]
        require(integer(event) and event >= 0 and event not in seen and isinstance(ranges, list),
                "invalid or repeated candidate event")
        seen.add(event)
        for pair in ranges:
            require(isinstance(pair, list) and len(pair) == 2 and all(map(integer, pair))
                    and 0 <= pair[0] <= pair[1], "invalid inclusive range")
        ordered = sorted(ranges)
        require(all(a[1] < b[0] for a, b in zip(ordered, ordered[1:])),
                "overlapping ranges for one event")
        if correct and cross and ranges:
            require(event < len(path) - 1, "candidate event outside correct path")
            if event not in event_map:
                continue
            cut = t["cuts"][event_map[event]]
            counts["located"] += 1
            counts["covered"] += any(lo <= cut <= hi for lo, hi in ranges)
            counts["width_sum"] += sum(hi - lo + 1 for lo, hi in ranges)
    return counts


def write_table(path, table, keys, metrics):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([*keys, *metrics])
        for key, counts in table.items():
            writer.writerow([*key, *(counts[m] for m in metrics)])


def score(args):
    require(not args.outdir.exists(), f"output exists: {args.outdir}")
    slots, scores = defaultdict(Counter), defaultdict(Counter)
    seen = set()
    with ExitStack() as stack:
        truths = stack.enter_context(args.truth.open(encoding="utf-8"))
        calls, results = [stack.enter_context(gzip.open(p, "rt", encoding="utf-8"))
                          for p in (args.calls, args.results)]
        for number, lines in enumerate(zip_longest(truths, calls, results), 1):
            try:
                require(None not in lines, "input counts differ")
                t, c, r = map(json.loads, lines)
                rid = t["id"]
                require(label(rid) and rid == c["id"] == r["id"] and rid not in seen,
                        "unaligned or duplicate id")
                seen.add(rid)
                truth_check(t)
                require(c["strand"] in ("+", "-") and integer(r["qc_failed"]),
                        "invalid strand or QC flag")
                strand_ok = c["strand"] == ("-" if t["reverse"] else "+")
                score_slots(t, c, r, strand_ok, slots)
                by_stage = {s: stage_counts(r[s], t, strand_ok) for s in STAGES}
                baseline = by_stage["baseline"]
                for stage, counts in by_stage.items():
                    counts["qcfail"] = int(bool(r["qc_failed"]))
                    counts["new_FP"] = int(not t["cross"] and counts["cross_calls"]
                                           and not baseline["cross_calls"])
                    counts["lost_correct"] = int(baseline["correct_path"]
                                                 and not counts["correct_path"])
                    for group, view in dimensions(t["group"], t["view"], True):
                        scores[stage, group, view].update(counts)
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"input row {number}: {exc}") from exc
    args.outdir.mkdir(parents=True, exist_ok=False)
    write_table(args.outdir / "slots.csv", slots, ("method", "slot", "group", "view"),
                ("n", "correct", "wrong", "undecided"))
    write_table(args.outdir / "scores.csv", scores, ("stage", "group", "view"),
                ("n", "cross_calls", "explicit_path", "correct_path", "wrong_explicit_path",
                 "n_events", "located", "covered", "width_sum", "new_FP", "lost_correct",
                 "qcfail"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    gen = commands.add_parser("generate")
    for name in ("manifest", "exclude", "outdir"):
        gen.add_argument(name, type=Path)
    gen.add_argument("seed", type=int)
    gen.add_argument("n", type=int)
    scoring = commands.add_parser("score")
    for name in ("truth", "calls", "results", "outdir"):
        scoring.add_argument(name, type=Path)
    args = parser.parse_args()
    try:
        (generate if args.command == "generate" else score)(args)
    except (ValueError, OSError, EOFError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
