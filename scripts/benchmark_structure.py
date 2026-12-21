"""Generate blind synthetic FASTQ controls or score a separate CLI's JSONL output."""

import argparse
import csv
import gzip
import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from contextlib import ExitStack
from itertools import groupby, zip_longest
from pathlib import Path


DNA = "ACGT"
COMPLEMENT = str.maketrans(DNA, "TGCA")
NEG = ("ordinary", "single_snv", "single_gap", "single_repeat", "single_end", "single_burst")
POS = ("skip_cross", "reverse_jump", "multi_abc", "multi_aba", "end_cross", "short_cross")
VIEWS = ("high", "low")
SOURCES = {"S": "single", "U": "uncertain", "X": "cross"}
POSITIONS = ("point", "interval", "partial", "unknown", "not_applicable")
FIELDS = "stage group view n U X failed new resolved_path correct_path partial point L END".split()
FIELDS += "path_events located_events covered_events sum_width".split()
ARM = 145


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rc(seq):
    return seq.translate(COMPLEMENT)[::-1]


def hashes(seq):
    return {hashlib.sha256(s.encode("ascii")).hexdigest() for s in (seq, rc(seq))}


def panel(path):
    parts = defaultdict(dict)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream, delimiter="\t")
        required = {"construct_id", "fragment_index", "fragment_seq"}
        require(required <= set(rows.fieldnames or ()), "missing manifest columns")
        for row in rows:
            name = (row["construct_id"] or "").strip()
            index = int(row["fragment_index"])
            seq = (row["fragment_seq"] or "").strip().upper()
            require(name and re.fullmatch("[ACGT]+", seq), f"bad manifest line {rows.line_num}")
            require(1 <= index <= 15 and index not in parts[name], f"bad index for {name}")
            parts[name][index] = seq
    require(len(parts) >= 3, "at least three construct IDs required")
    for name, pieces in parts.items():
        require(len(pieces) == 15, f"incomplete construct {name}")
    return {name: "".join(parts[name][i] for i in range(1, 16)) for name in sorted(parts)}


class NoRoom(Exception):
    """This sampled parent or geometry cannot fit the requested arms."""


def draw(lo, hi):
    if hi < lo:
        raise NoRoom
    return random.randint(lo, hi)


def substitute(seq, positions):
    bases = list(seq)
    for i in positions:
        bases[i] = random.choice(DNA.replace(bases[i], ""))
    return "".join(bases)


def single(group, a):
    size = len(a)
    if group == "ordinary":
        return a
    if group == "single_end":
        cut = draw(10, min(95, size - ARM))
        kept = random.choice((a[cut:], a[:-cut]))
        return substitute(kept, random.sample(range(len(kept)), draw(1, 2)))
    if group in ("single_gap", "single_repeat"):
        lo, hi = (30, 200) if group == "single_gap" else (40, 160)
        width = draw(lo, min(hi, size - 2 * ARM))
        i = draw(ARM, size - ARM - width)
        if group == "single_gap":
            return a[:i] + a[i + width:]
        return a[:i] + a[i:i + width] + a[i:]
    if group == "single_burst":
        width = draw(4, min(14, size))
        start = draw(0, size - width)
        return substitute(a, range(start, start + width))
    width = min(30, size)
    start = draw(0, size - width)
    return substitute(a, random.sample(range(start, start + width), draw(3, min(6, width))))


def recombinant(group, parents):
    a, b = parents[:2]
    if group.startswith("multi_"):
        c = parents[-1]
        last = min(len(b), len(c) - ARM)
        x = draw(ARM, min(len(a), last - ARM))
        y = draw(x + ARM, last)
        return a[:x] + b[x:y] + c[y:], [x, y]
    if group == "short_cross":
        if random.getrandbits(1):
            x = draw(25, min(100, len(a), len(b) - ARM - 50))
        else:
            short = draw(max(25, len(b) - 50 - len(a)), min(100, len(b) - 50 - ARM))
            x = len(b) - short - 50
        return a[:x] + b[x + 50:], [x]
    if group == "end_cross":
        trim = draw(14, 95)
        left = bool(random.getrandbits(1))
        x = draw(ARM + (trim if left else 0), min(len(a), len(b) - ARM - (0 if left else trim)))
        seq = a[:x] + b[x:]
        if left:
            return seq[trim:], [x - trim]
        return seq[:-trim], [x]
    delta = draw(41, 175) if group == "skip_cross" else -draw(51, 160)
    x = draw(max(ARM, -delta), min(len(a), len(b) - ARM - delta))
    return a[:x] + b[x + delta:], [x]


def noisy(seq, view, cuts):
    low = view == "low"
    base_rate = random.uniform(0.035, 0.08) if low else random.uniform(0.005, 0.016)
    width = min(len(seq), draw(25, 55)) if low else 0
    start = draw(0, len(seq) - width)
    calls, qualities = [], []
    # Boundary i follows all calls emitted by the first i input bases.
    boundaries = dict.fromkeys(cuts)
    for i, base in enumerate(seq):
        if i in boundaries:
            boundaries[i] = len(qualities)
        rate = 0.14 if start <= i < start + width else base_rate
        emitted = base
        if random.random() < rate:
            event = random.random()
            if event < 0.24:
                emitted = random.choice(DNA) + base
            elif event < 0.50:
                emitted = ""
            else:
                emitted = random.choice(DNA.replace(base, ""))
        calls.append(emitted)
        q = -10 * math.log10(rate)
        for _ in emitted:
            qualities.append(chr(33 + max(2, min(40, round(q + random.uniform(-3, 3))))))
    boundaries[len(seq)] = len(qualities)
    return "".join(calls), "".join(qualities), [boundaries[cut] for cut in cuts]


def generate(args):
    require(args.N > 0, "N must be positive")
    random.seed(args.seed)
    refs = panel(args.manifest)
    with args.excludes.open(encoding="utf-8-sig") as stream:
        seen = {line.strip().lower() for line in stream if line.strip()}
    require(all(re.fullmatch("[a-f0-9]{64}", h) for h in seen), "invalid exclusion digest")
    for seq in refs.values():
        seen.update(hashes(seq))
    names = list(refs)
    require(3 * args.N >= len(names), "3*N ordinary controls must cover every donor")
    ordinary = names.copy()
    random.shuffle(ordinary)
    records = []
    ids = set()
    for group in NEG + POS:
        count = args.N * (3 if group == "ordinary" else 1)
        offset = len(records)
        for j in range(count):
            cuts = []
            for _ in range(2000):
                if group == "ordinary":
                    path = [ordinary[j % len(ordinary)]]
                    seq = refs[path[0]]
                    break
                nparents = 1 if group in NEG else (3 if group == "multi_abc" else 2)
                path = random.sample(names, nparents)
                if group == "multi_aba":
                    path.append(path[0])
                try:
                    if group in NEG:
                        seq = single(group, refs[path[0]])
                    else:
                        seq, cuts = recombinant(group, [refs[k] for k in path])
                except NoRoom:
                    continue
                keys = hashes(seq)
                if keys.isdisjoint(seen):
                    seen.update(keys)
                    break
            else:
                raise ValueError(f"{group} template {j + 1}: retry limit reached")
            rid = f"{random.getrandbits(128):032x}"
            require(rid not in ids, "blind ID collision")
            ids.add(rid)
            view = VIEWS[(offset + j) % 2]
            flank = lambda: "".join(random.choices(DNA, k=20))
            molecule = flank() + seq + flank()
            reverse = bool(random.getrandbits(1))
            # Keep event order fixed while converting each boundary individually.
            cuts = [20 + cut for cut in cuts]
            if reverse:
                cuts = [len(molecule) - cut for cut in cuts]
                molecule = rc(molecule)
            read, qual, observed = noisy(molecule, view, cuts)
            if reverse:
                observed = [len(read) - cut for cut in observed]
            truth = dict(id=rid, group=group, view=view, cross=group in POS,
                         path=path, cuts=observed, reverse=reverse,
                         hash=hashlib.sha256(seq.encode("ascii")).hexdigest(), seed=args.seed)
            records.append((truth, read, qual))
    random.shuffle(records)
    args.outdir.mkdir(parents=True, exist_ok=False)
    with ExitStack() as stack:
        out = stack.enter_context((args.outdir / "truth.jsonl").open("x", encoding="utf-8"))
        fq = stack.enter_context((args.outdir / "reads.fastq").open("x", encoding="ascii"))
        for truth, read, qual in records:
            print(json.dumps(truth), file=out)
            print(f"@{truth['id']}\n{read}\n+\n{qual}", file=fq)
    print(f"Generated {len(records)} reads, seed {args.seed}")


def flag(value):
    return isinstance(value, int) and value in (0, 1)


def collapsed(path):
    require(isinstance(path, list) and all(isinstance(x, str) and x for x in path),
            "path must be a list of nonempty IDs")
    return [key for key, _ in groupby(path)]


def event_counts(raw_path, cuts, candidates):
    # Raw pair i joins labels i and i+1. Equal neighbors have no truth event.
    transitions = [i for i, (a, b) in enumerate(zip(raw_path, raw_path[1:])) if a != b]
    require(isinstance(cuts, list) and len(cuts) == len(transitions)
            and all(type(cut) is int and cut >= 0 for cut in cuts), "invalid truth cuts")
    require(isinstance(candidates, list), "candidate_read_ranges must be a list")
    by_pair = defaultdict(list)
    for candidate in candidates:
        pair, ranges = candidate["event"], candidate["ranges"]
        require(type(pair) is int and 0 <= pair < len(raw_path) - 1, "invalid raw pair index")
        require(isinstance(ranges, list), "ranges must be a list")
        for span in ranges:
            require(isinstance(span, list) and len(span) == 2
                    and all(type(v) is int for v in span)
                    and 0 <= span[0] <= span[1], "invalid inclusive read range")
            by_pair[pair].append(span)

    located = covered = width = 0
    for pair, cut in zip(transitions, cuts):
        spans = sorted(by_pair[pair])
        if not spans:
            continue
        located += 1
        covered += any(lo <= cut <= hi for lo, hi in spans)
        # Count the inclusive union, even if the same support is reported twice.
        previous_hi = -1
        for lo, hi in spans:
            width += max(0, hi - max(lo, previous_hi + 1) + 1)
            previous_hi = max(previous_hi, hi)
    return dict(path_events=len(cuts), located_events=located,
                covered_events=covered, sum_width=width)


def tally(truth, read, scores):
    group, view, cross = truth["group"], truth["view"], truth["cross"]
    require(group in NEG + POS and view in VIEWS and cross is (group in POS), "invalid truth")
    expected = collapsed(truth["path"])
    require(len(expected) >= (2 if cross else 1), "missing truth path")
    old, stage, failed = read["old"], read["stage"], read["failed"]
    require(old in SOURCES and type(stage) is int and 0 <= stage <= 3, "invalid old or stage")
    require(type(failed) is int and flag(failed), "invalid failed flag")
    require(read["source"] == ("cross" if stage else SOURCES[old]), "inconsistent source")
    require(not stage or old == "U", "only U may promote")
    require(not failed or (old == "U" and not stage), "failure requires unchanged U")
    require(stage or read.get("path", []) == [], "nonempty or invalid path on unchanged read")
    path = collapsed(read["path"]) if stage else []
    position = read["position"]
    require(position in POSITIONS and flag(read["L"]) and flag(read["END"]), "invalid localization")
    partial = position == "partial"
    resolved = len(path) >= 2
    correct = resolved and path == expected
    events = {}
    if stage and cross and correct:
        events = event_counts(read["path"], truth["cuts"], read.get("candidate_read_ranges", []))
    for s in range(4):
        new = bool(stage and stage <= s)
        state = "X" if new else old
        counts = dict(n=1, U=state == "U", X=state == "X", failed=failed, new=new,
                      resolved_path=new and resolved, correct_path=new and correct,
                      partial=new and partial, point=state == "X" and position == "point",
                      L=read["L"], END=read["END"])
        if new:
            counts.update(events)
        for category in (group, "positives" if cross else "negatives", "total"):
            for quality in (view, "all"):
                scores[s, category, quality].update(counts)
    reasons = []
    if stage and not cross:
        reasons.append("new_FP")
    if resolved and not correct:
        reasons.append("wrong_path")
    if reasons:
        return dict(id=truth["id"], stage=stage, group=group, view=view, reasons=reasons,
                    expected=expected, reported=path)


def score(args):
    scores = defaultdict(Counter)
    seen = set()
    errors = []
    with args.truth.open(encoding="utf-8") as ts, gzip.open(args.reads, "rt", encoding="utf-8") as rs:
        for line, (a, b) in enumerate(zip_longest(ts, rs), 1):
            try:
                require(a is not None and b is not None, "unequal line counts")
                truth, read = json.loads(a), json.loads(b)
                rid = truth["id"]
                require(isinstance(rid, str) and rid and rid == read["id"], "ID mismatch")
                require(rid not in seen, "duplicate ID")
                seen.add(rid)
                error = tally(truth, read, scores)
                if error:
                    errors.append(error)
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"line {line}: {exc}") from exc
    require(seen, "empty input")
    args.outdir.mkdir(parents=True, exist_ok=False)
    with (args.outdir / "metrics.csv").open("x", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(FIELDS)
        for stage in range(4):
            for group in NEG + POS + ("positives", "negatives", "total"):
                for view in (*VIEWS, "all"):
                    counts = scores[stage, group, view]
                    writer.writerow([stage, group, view, *(counts[k] for k in FIELDS[3:])])
    with (args.outdir / "errors.jsonl").open("x", encoding="utf-8") as out:
        for error in errors:
            print(json.dumps(error), file=out)
    tp = scores[3, "positives", "all"]["X"]
    fp = scores[3, "negatives", "all"]["X"]
    print(f"Scored {len(seen)} reads; stage 3 TP={tp} FP={fp}; logged {len(errors)} reads")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    gen = commands.add_parser("generate")
    for name in ("manifest", "excludes", "outdir"):
        gen.add_argument(name, type=Path)
    gen.add_argument("seed", type=int)
    gen.add_argument("N", type=int)
    sc = commands.add_parser("score")
    for name in ("truth", "reads", "outdir"):
        sc.add_argument(name, type=Path)
    args = parser.parse_args()
    try:
        (generate if args.command == "generate" else score)(args)
    except (ValueError, OSError, EOFError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
