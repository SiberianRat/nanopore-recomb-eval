"""Generate a reproducible breakpoint benchmark with disjoint donor panels.

Run from the repository root, for example:
    python scripts/bp_generate.py --manifest design.json --exclude hashes.txt --out fresh --seed 1 --per 30 --neg 20

Each split contains 7 * per + neg unique templates. Add --modes low high clean
for matched reads. An odd negative count gives each split one extra of opposite kinds.
Sampling stops on an infeasible quota. A failed run may leave a partial output directory.
"""

import argparse
import gzip
import json
import random
from pathlib import Path

from mosaic_generate import (
    canonical, clusters, corrupt, dump, file_hash, intervals, is_excluded, template,
)
from qc_negatives import draw_loss, loss_limits, read_exclusions
from recomb_eval.io_preprocess import revcomp
from recomb_eval.reference import load_design_manifest


CONDITIONS = ("none", "hidden", "touch", "close", "mid", "far", "double")
MAX_DRAWS = 1024


def shuffle_panel(groups, rng, panel_seed):
    panel_rng = rng if panel_seed is None else random.Random(panel_seed)
    panel_rng.shuffle(groups)


def distance_bucket(cuts, spans):
    """Use signed cut-to-span distance so strict interiors take priority over endpoints."""
    if not spans:
        return "none"
    distance = min(max(a - cut, cut - b) for a, b in spans for cut in cuts)
    if distance < 0:
        return "hidden"
    if distance == 0:
        return "touch"
    if distance <= 5:
        return "close"
    return "mid" if distance <= 20 else "far"


def after_losses(cut, spans):
    """Map an interbase coordinate past disjoint losses in original coordinates."""
    return cut - sum(min(max(cut - a, 0), b - a) for a, b in spans)


def event_truth(event, spans, projection, length, flip):
    cut = event["clean_cut"]
    lo, hi = event["equivalent_clean"]
    oriented = projection[after_losses(cut, spans)]
    valid = intervals(projection[after_losses(i, spans)] for i in range(lo, hi + 1))
    result = dict(event, cut=oriented, raw_cut=length - oriented if flip else oriented,
                  hidden=any(a <= cut <= b for a, b in spans), equivalent_oriented=valid)
    if any(a <= hi and lo <= b for a, b in spans):
        result["location"] = "insufficient_evidence"
    return result


def positive_losses(n, cuts, condition, rng):
    if n < 451:
        return None
    if condition == "none":
        return []
    count = 2 if condition == "double" else 1
    budget = min(n - 451, n - 80 - (count - 1))
    if budget < 21 * count:
        return None
    size = rng.randint(21, min(110, budget - 21 * (count - 1)))
    if count == 2:
        second = rng.randint(21, min(110, budget - size))
        a = rng.randint(40, n - 40 - size - second - 1)
        b = rng.randint(a + size + 1, n - 40 - second)
        return [(a, a + size), (b, b + second)]
    if condition == "far":
        a = rng.randint(40, n - 40 - size)
    else:
        cut = rng.choice(cuts)
        if condition == "hidden":
            a = cut - rng.randint(1, size - 1)
        else:
            low, high = {"touch": (0, 0), "close": (1, 5), "mid": (6, 20)}[condition]
            delta = rng.randint(low, high)
            a = cut + delta if rng.getrandbits(1) else cut - delta - size
    spans = [(a, a + size)]
    if 40 <= a and a + size <= n - 40 and distance_bucket(cuts, spans) == condition:
        return spans
    return None


def draw_switch(groups, count, index, condition, rng):
    first, second = rng.sample(groups, 2)
    a, b = rng.choice(first), rng.choice(second)
    donors = [a, b]
    others = [g for g in groups if g is not first and g is not second]
    if count >= 2:
        c = rng.choice(rng.choice(others)) if others and index % 2 else a
        donors.append(c)
    if count == 3:
        donors.append(b if donors[-1] is a else rng.choice((a, b)))
    pattern = "".join(rng.choice("JI") for _ in range(count))
    if count == 1:
        pattern = "JI"[index % 2]
    result = template(donors, pattern, "switch", "none", rng)
    if result is None:
        return None
    seq, events, _ = result
    spans = positive_losses(len(seq), [e["clean_cut"] for e in events], condition, rng)
    if spans is None:
        return None
    for start, end in reversed(spans):
        seq = seq[:start] + seq[end:]
    return seq, donors, events, spans, "switch"


def draw_negative(eligible, count, rng):
    if not eligible:
        raise ValueError(f"No single parent supports {count} internal losses")
    ref = rng.choice(eligible)
    seq, spans = draw_loss(ref, count, rng)
    if spans[0][0] < 40 or len(ref.full_seq) - spans[-1][1] < 40:
        return None
    if any(b - a > 110 for a, b in spans):
        return None
    kind = "deletion" if count == 1 else "multi_deletion"
    return seq, [ref], [], spans, kind


def token(rng, ids):
    for _ in range(16):
        value = f"r{rng.getrandbits(128):032x}"
        if value not in ids:
            ids.add(value)
            return value
    raise RuntimeError("Opaque ID collision limit reached")


def make_rows(candidate, split, condition, clean_hash, modes, rng, ids):
    seq, donors, events, spans, kind = candidate
    template_id = token(rng, ids)
    for mode in modes:
        query, quality, projection, edits = corrupt(seq, mode, {}, rng)
        if not query:
            raise ValueError("Noise removed the entire template")
        flip = bool(rng.getrandbits(1))
        truth = dict(
            id=token(rng, ids), template_id=template_id, split=split, block=split,
            kind=kind, donors=[r.construct_id for r in donors],
            pattern="".join(e["generating_type"] for e in events), error=mode, edits=edits,
            clean_hash=clean_hash, loss=condition, deletions=spans,
            deletion=spans[0] if len(spans) == 1 else None,
            strand="-" if flip else "+", length=len(query), equals_panel_parent=False,
            reused_intact_control=False,
            joins=[projection[after_losses(a, spans)] for a, _ in spans],
            events=[event_truth(e, spans, projection, len(query), flip) for e in events],
        )
        if flip:
            query, quality = revcomp(query), quality[::-1]
        yield truth, query, quality


def write_split(folder, rows, rng):
    folder.mkdir()
    rng.shuffle(rows)
    fastq, truth = folder / "reads.fastq.gz", folder / "truth.jsonl"
    with fastq.open("xb") as raw, gzip.GzipFile(
        filename="", mode="wb", fileobj=raw, mtime=0
    ) as reads, truth.open("x", encoding="utf-8", newline="\n") as labels:
        for row, seq, qual in rows:
            reads.write(b"@" + row["id"].encode("ascii") + b"\n" + seq + b"\n+\n" + qual + b"\n")
            labels.write(json.dumps(row, allow_nan=False) + "\n")
    return dict(reads=len(rows), fastq=file_hash(fastq), truth=file_hash(truth))


def generate(args):
    modes = args.modes
    if args.per < 1 or args.neg < 0 or len(set(modes)) != len(modes):
        raise ValueError("Require positive --per, nonnegative --neg and distinct modes")
    refs = load_design_manifest(args.manifest, num_fragments=15).constructs
    if len(refs) != 52 or len({r.construct_id for r in refs}) != 52:
        raise ValueError("Expected 52 uniquely named constructs")
    if any(len(r.fragments) != 15 or len(r.split_coords) != 15 for r in refs):
        raise ValueError("Expected 15 ordered fragments and coordinate pairs per construct")
    rng = random.Random(args.seed)
    groups = clusters(refs, 0.03)
    panel_seed = getattr(args, "panel_seed", None)
    shuffle_panel(groups, rng, panel_seed)
    if len(groups) < 4:
        raise ValueError("Each split needs at least two donor clusters")
    deny = read_exclusions(args.exclude)
    used = {canonical(r.full_seq) for r in refs}
    ids = set()
    meta = dict(seed=args.seed, per=args.per, neg=args.neg, modes=modes,
                manifest=file_hash(args.manifest), exclude=file_hash(args.exclude),
                cluster_distance=0.03, splits={})
    if panel_seed is not None:
        meta["panel_seed"] = panel_seed
    root = args.out
    root.mkdir(parents=True, exist_ok=False)
    for side, split in enumerate(("calibration", "blind")):
        half = groups[side::2]
        refs_half = [ref for group in half for ref in group]
        eligible = {n: [r for r in refs_half if loss_limits(r, n)[2] >= 21 * n]
                    for n in (1, 2)}
        noise_rng = random.Random(f"{args.seed}/{split}/reads")
        rows = []
        schedule = [(c, 1 + (i + k) % 3, i // 3) for k, c in enumerate(CONDITIONS)
                    for i in range(args.per)]
        for i in range(args.neg):
            n = 1 + (i + side) % 2
            schedule.append(("single" if n == 1 else "double", -n, i))
        for condition, count, index in schedule:
            for _ in range(MAX_DRAWS):
                if count > 0:
                    candidate = draw_switch(half, count, index, condition, rng)
                else:
                    candidate = draw_negative(eligible[-count], -count, rng)
                if candidate is None:
                    continue
                seq = candidate[0]
                h = canonical(seq)
                if h in used or is_excluded(seq, deny):
                    continue
                used.add(h)
                rows.extend(make_rows(candidate, split, condition, h, modes,
                                      noise_rng, ids))
                break
            else:
                raise ValueError(f"{split}: exhausted {MAX_DRAWS} draws for {condition}, count={count}")
        info = write_split(root / split, rows, noise_rng)
        info.update(donors=[r.construct_id for r in refs_half],
                    clusters=[[r.construct_id for r in g] for g in half], unique_clean=len(schedule))
        meta["splits"][split] = info
    dump(root / "metadata.json", meta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--exclude", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--panel-seed", type=int,
                        help="Use a separate seed to shuffle donor clusters before splitting")
    parser.add_argument("--per", required=True, type=int)
    parser.add_argument("--neg", required=True, type=int)
    parser.add_argument("--modes", nargs="+", choices=("low", "high", "clean"), default=["low"])
    generate(parser.parse_args())


if __name__ == "__main__":
    main()
