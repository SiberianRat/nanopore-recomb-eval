"""Blind benchmark on oriented core reads. See --help for the noise model."""
import argparse
import bisect
import csv
import hashlib
import itertools
import json
import random
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

BASES = b"ACGT"
STAGES = ("edit", "quality", "full")
STRATA = ("single", "variant", "deletion", "junction", "junction_variant", "near", "equivalent", "internal", "offset_stress")
NOISE = ("Clean uses Q40 and no errors. High draws Q25..35 per base. Low draws Q12..22 "
         "with one randomly positioned burst of up to 24 bases at Q5..10. At Q=q an "
         "error occurs with probability 10**(-q/10), split 60% substitution, 20% "
         "deletion, 20% insertion after the base. Insertions inherit local Q.")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def panel(path):
    slots = defaultdict(dict)
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            name, i = row["construct_id"], int(row["fragment_index"])
            seq = row["fragment_seq"].strip().upper().encode("ascii")
            if not name or i in slots[name] or not re.fullmatch(b"[ACGT]+", seq):
                raise ValueError("Invalid or duplicate manifest fragment")
            slots[name][i] = seq
    if not slots or any(sorted(s) != list(range(1, len(s) + 1)) for s in slots.values()):
        raise ValueError("Expected contiguous fragment indices starting at 1 for every parent")
    if len({len(s) for s in slots.values()}) != 1:
        raise ValueError("All parents must have the same number of slots")
    return {k: tuple(s[i] for i in sorted(s)) for k, s in sorted(slots.items())}


def noise(seq, view, rng):
    if view == "clean":
        return seq, b"I" * len(seq)
    burst = rng.randint(0, max(0, len(seq) - 24))
    read, qual = bytearray(), bytearray()
    for i, b in enumerate(seq):
        bounds = (25, 35) if view == "high" else (5, 10) if burst <= i < burst + 24 else (12, 22)
        q = rng.randint(*bounds)
        chunk = bytes([b])
        if rng.random() < 10 ** (-q / 10):
            u = rng.random()
            if u < .6:
                chunk = bytes([rng.choice(BASES.replace(chunk, b""))])
            else:
                chunk = b"" if u < .8 else chunk + bytes([rng.choice(BASES)])
        read.extend(chunk)
        qual.extend(bytes([q + 33]) * len(chunk))
    return bytes(read), bytes(qual)


def shifts(a, b, x, y, ca, cb):
    lo = hi = 0
    while x + lo > 0 and y + lo > 0 and a[x + lo - 1] == b[y + lo - 1]:
        lo -= 1
    while x + hi < len(a) and y + hi < len(b) and a[x + hi] == b[y + hi]:
        hi += 1
    kinds = set()
    for d in range(lo, hi + 1):
        l, r = x + d, y + d
        i, j = bisect.bisect_right(ca, l) - 1, bisect.bisect_right(cb, r) - 1
        if i == j and 0 < l < len(a) and 0 < r < len(b):
            if l == ca[i] and r == cb[j]:
                kinds.add("junction")
            elif l > ca[i] and r > cb[j]:
                kinds.add("internal")
    return [x + lo, x + hi, y + lo, y + hi], len(kinds) == 2


def candidate(k, names, full, cuts, rng):
    p = rng.choice(names)
    a = full[p]
    if k == "variant":
        x = rng.randrange(len(a))
        return a[:x] + bytes([rng.choice(BASES.replace(a[x:x+1], b""))]) + a[x+1:], k, [p], None, None, [], False
    if k == "deletion":
        if len(a) < 35:
            return
        size = rng.randint(15, min(125, len(a) - 20))
        x = rng.randint(10, len(a) - size - 10)
        return a[:x] + a[x+size:], k, [p], x, x + size, [], False
    p, q = rng.sample(names, 2)
    a, b, ca, cb = full[p], full[q], cuts[p], cuts[q]
    slots = min(len(ca), len(cb)) - 1
    if k in ("internal", "offset_stress"):
        i = rng.randrange(slots)
        if min(ca[i+1]-ca[i], cb[i+1]-cb[i]) < 2:
            return
        if k == "offset_stress":
            x, y = rng.randrange(ca[i]+1, ca[i+1]), rng.randrange(cb[i]+1, cb[i+1])
        else:
            d = rng.randrange(1, min(ca[i+1]-ca[i], cb[i+1]-cb[i]))
            x, y = ca[i] + d, cb[i] + d
    else:
        if slots < 2:
            return
        i = rng.randrange(1, slots)
        d = rng.choice((-1, 1)) if k == "near" else 0
        x, y = ca[i] + d, cb[i] + d
        if d and (x in ca or y in cb):
            return
        if k == "junction_variant":
            if min(ca[i+1]-x, cb[i+1]-y) < 2 or a[x] == b[y]:
                return
            boundary = a[:x] + b[y:]
            seq = boundary[:x] + a[x:x+1] + boundary[x+1:]
            span, _ = shifts(a, b, x, y, ca, cb)
            return seq, k, [p, q], x, y, [span], True
    span, both = shifts(a, b, x, y, ca, cb)
    if k == "equivalent" and not both:
        return
    kind = "internal" if k in ("near", "internal", "offset_stress") else "junction"
    return a[:x] + b[y:], kind, [p, q], x, y, [span], both


def generate(args, refs):
    rng = random.Random(args.seed)
    seen = set(args.exclude.read_text().lower().split()) if args.exclude else set()
    if any(not re.fullmatch("[0-9a-f]{64}", h) for h in seen):
        raise ValueError("Invalid exclusion digest")
    full = {p: b"".join(s) for p, s in refs.items()}
    cuts = {p: list(itertools.accumulate(map(len, s), initial=0)) for p, s in refs.items()}
    excluded = sorted(seen)
    if args.split == "test" and not excluded:
        raise ValueError("Test generation requires nonempty development hashes via --exclude")
    unique = {}
    for p, seq in full.items():
        h = digest(seq)
        if h not in seen:
            unique.setdefault(h, p)
    singles = list(unique.values())
    rng.shuffle(singles)
    rows, hashes = [], []
    for k in STRATA:
        available = len({digest(s) for s in full.values()} - seen)
        target = min(args.n, available) if k == "single" else args.n
        if len(refs) < 2:
            raise ValueError(f"Insufficient eligible panel controls for {k}")
        for index in range(target):
            for _ in range(max(5000, 50 * target)):
                if k == "single":
                    p = singles.pop()
                    result = full[p], k, [p], None, None, [], False
                else:
                    result = candidate(k, tuple(refs), full, cuts, rng)
                if result and (h := digest(result[0])) not in seen:
                    break
            else:
                raise ValueError(f"{k} saturated or retry budget exhausted at {index}/{target} unique templates")
            seq, truth, parents, left, right, ranges, both = result
            seen.add(h)
            hashes.append(h)
            for view in ("clean", "high", "low"):
                ident = f"{rng.getrandbits(128):032x}"
                record = dict(id=ident, stratum=k, view=view, hash=h, truth=truth, parents=parents,
                              left=left, right=right, ranges=ranges, both_possible=both)
                rows.append((record, *noise(seq, view, rng)))
    rng.shuffle(rows)
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out/"truth.jsonl").open("w", encoding="utf8") as t, (args.out/"reads.fastq").open("wb") as f:
        for row, read, qual in rows:
            print(json.dumps(row), file=t)
            f.write(b"@" + row["id"].encode() + b"\n" + read + b"\n+\n" + qual + b"\n")
    (args.out/"clean_sha256.txt").write_text("\n".join(sorted(hashes)) + "\n")
    meta = dict(split=args.split or ("test" if args.exclude else "dev"),
                exclusion_sha256=digest("\n".join(excluded).encode("ascii")),
                inputs={name: digest((args.out/name).read_bytes())
                        for name in ("reads.fastq", "truth.jsonl")},
                seed=args.seed, n=args.n, manifest=digest(args.manifest.read_bytes()), noise=NOISE,
                counts=dict(Counter(r["stratum"] for r, _, _ in rows if r["view"] == "clean")))
    (args.out/"design.json").write_text(json.dumps(meta, indent=2))


def init(refs):
    global PANEL, INFER
    from recomb_eval.bp_compete import infer_stages
    PANEL, INFER = refs, infer_stages


def predict(pair):
    return INFER(*pair, PANEL)


def score(args, refs):
    out = args.out
    design = json.loads((out/"design.json").read_text(encoding="utf-8"))
    for name in ("reads.fastq", "truth.jsonl"):
        if digest((out/name).read_bytes()) != design.get("inputs", {}).get(name):
            raise ValueError(f"Missing or mismatched frozen input digest: {name}")
    if design["manifest"] != digest(args.manifest.read_bytes()):
        raise ValueError("Manifest differs from frozen design")
    reads = {}
    with (out/"reads.fastq").open("rb") as f:
        for header in f:
            ident = header.rstrip().decode()[1:]
            seq, plus, qual = (f.readline().rstrip(b"\r\n") for _ in range(3))
            if not header.startswith(b"@") or ident in reads or plus != b"+" or len(seq) != len(qual):
                raise ValueError("Malformed or duplicate FASTQ record")
            reads[ident] = seq, qual
    start = time.perf_counter()
    pool = ProcessPoolExecutor(args.workers, initializer=init, initargs=(refs,)) if args.workers > 1 else None
    try:
        if not pool:
            init(refs)
        results = pool.map(predict, reads.values()) if pool else map(predict, reads.values())
        with (out/"predictions.jsonl").open("w", encoding="utf8") as f:
            for ident, pred in zip(reads, results, strict=True):
                print(json.dumps(dict(id=ident, stages={s: pred[s] for s in STAGES})), file=f)
    finally:
        if pool:
            pool.shutdown()
    elapsed = time.perf_counter() - start
    labels = [json.loads(s) for s in (out/"truth.jsonl").read_text(encoding="utf8").splitlines()]
    truth = {r["id"]: r for r in labels}
    if len(labels) != len(truth) or truth.keys() != reads.keys():
        raise ValueError("FASTQ and truth IDs must match one-to-one")
    counts, stress, paired = defaultdict(Counter), defaultdict(Counter), defaultdict(dict)
    with (out/"audit.tsv").open("w", newline="", encoding="utf8") as f, (out/"predictions.jsonl").open(encoding="utf8") as preds:
        writer = None
        for line in preds:
            pred = json.loads(line)
            r = truth[pred["id"]]
            for stage, p in pred["stages"].items():
                row = dict(r, stage=stage, **{"pred_"+k: p[k] for k in ("call","source","possible","reason","parents","left","right","ranges")})
                call = p["call"]
                hard = r["truth"] == "junction_variant"
                cross = hard or r["truth"] in ("junction", "internal")
                group = ("junction_variant" if hard else "ambiguous_JI" if r["both_possible"]
                         else "not_exact_JI_tie" if cross else "one_parent")
                mechanisms = ({"junction+variant", "internal"} if hard
                              else {"junction", "internal"} if r["both_possible"]
                              else {r["truth"]})
                called = call not in ("unknown", "ambiguous")
                plausible = set(p["possible"])
                row.update(forced_label=called and r["both_possible"],
                           label_compatible=bool(mechanisms & plausible) and call != "unknown",
                           all_labels_retained=mechanisms <= plausible and call != "unknown",
                           forced_label_compatible=called and call in mechanisms)
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=row, delimiter="\t")
                    writer.writeheader()
                writer.writerow({k: json.dumps(v) if isinstance(v, list) else v for k,v in row.items()})
                primary = r["stratum"] != "offset_stress"
                bucket = counts if primary else stress
                c = bucket[stage, r["view"], r["stratum"], group]
                for field in ("forced_label", "label_compatible", "all_labels_retained",
                              "forced_label_compatible"):
                    c[field] += row[field]
                c.update(["total", "call_"+call])
                c["source_correct"] += p["source"] == ("cross" if cross else "single")
                outcome = "abstain" if call in ("unknown","ambiguous") else "other"
                if cross and call in ("junction","internal"):
                    outcome = "forced" if r["both_possible"] else "correct" if call == r["truth"] else "wrong"
                c[outcome] += 1
                if primary:
                    paired[stage,r["stratum"],group,r["hash"]][r["view"]] = outcome
    transitions = Counter((s,k,g,v["clean"],v["high"],v["low"]) for (s,k,g,_),v in paired.items())
    (out/"summary.json").write_text(json.dumps(dict(seconds=elapsed, workers=args.workers,
        offset_stress_counts={"|".join(k):v for k,v in stress.items()},
        counts={"|".join(k):v for k,v in counts.items()}, paired_clean_high_low={"|".join(k):v for k,v in transitions.items()}), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, epilog=NOISE + " Supply prior clean hashes with --exclude across runs. Singles cap at available unique controls.")
    parser.add_argument("--split", choices=("dev", "test"),
                        help="Use test with --exclude DEV/clean_sha256.txt for held-out generation")
    for flag in ("manifest", "out", "exclude"):
        parser.add_argument("--"+flag, type=Path, required=flag != "exclude")
    for flag, default in (("seed", 1), ("n", 10), ("workers", 1)):
        parser.add_argument("--"+flag, type=int, default=default)
    mode = parser.add_mutually_exclusive_group()
    for flag in ("generate-only", "score-only"):
        mode.add_argument("--"+flag, action="store_true")
    args = parser.parse_args()
    if min(args.n, args.workers) < 1:
        parser.error("--n and --workers must be positive")
    refs = panel(args.manifest)
    if not args.score_only:
        generate(args, refs)
    if not args.generate_only:
        score(args, refs)
