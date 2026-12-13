"""Generate a seeded, paired-view holdout for designed antibody read QC."""

import argparse
import gzip
import hashlib
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from recomb_eval.reference import load_design_manifest

KINDS = ("pure", "loss", "switch", "multi", "backjump", "repeat", "reorder", "mixed")
SHIFTED = {"switch", "multi", "backjump", "repeat", "mixed"}
COMPLEMENT = str.maketrans("ACGTRYMKBDHV", "TGCAYRKMVHDB")


def layout(kind, parents, rng):
    a, b, c = rng.sample(parents, 3)
    pick = rng.randint
    if kind == "pure":
        width = pick(10, 15)
        x = pick(0, 15 - width)
        return [(a, x, x + width)]
    if kind == "loss":
        gap = pick(1, 4)
        x = pick(1, 14 - gap)
        return [(a, 0, x), (a, x + gap, 15)]
    if kind == "switch":
        x = pick(2, 12)
        return [(a, 0, x), (b, x, 15)]
    if kind == "multi":
        x = pick(2, 9)
        y = pick(x + 3, 12)
        return [(a, 0, x), (b, x, y), (c, y, 15)]
    if kind == "backjump":
        gap = pick(2, 5)
        x = pick(gap + 1, 14)
        return [(a, 0, x), (b, x - gap, 15)]
    if kind == "repeat":
        width = pick(1, 4)
        x = pick(1, 14 - width)
        return [(a, 0, x + width), (a, x, 15)]
    if kind == "reorder":
        x = pick(1, 10)
        y = pick(x + 2, 12)
        z = pick(y + 2, 14)
        return [(a, 0, x), (a, y, z), (a, x, y), (a, z, 15)]
    width = pick(2, 4)
    x = pick(2, 12 - width)
    y = pick(x + 2, 14 - width)
    return [(a, 0, x), (b, y, y + width), (c, pick(x, y - 2), 15)]


def template(kind, shifted, parents, seen, rng):
    for attempt in range(4096):
        slots = layout(kind, parents, rng)
        blocks = [[d.split_coords[i][0], d.split_coords[j - 1][1]] for d, i, j in slots]
        joins = zip(slots, slots[1:]) if shifted else ()
        for k, ((left, _, j), (right, i, _)) in enumerate(joins):
            cap = min(20, left.split_coords[j][1] - blocks[k][1] - 1,
                      right.split_coords[i][1] - blocks[k + 1][0] - 1)
            if cap < 5:
                break
            step = rng.randint(5, cap)
            blocks[k][1] += step
            blocks[k + 1][0] += step
        else:
            pieces = [d.full_seq[lo:hi] for (d, _, _), (lo, hi) in zip(slots, blocks)]
            seq = b"".join(pieces).upper()
            digest = hashlib.sha256(seq).hexdigest()
            if digest not in seen:
                seen.add(digest)
                native = [dict(donor=d.construct_id, lo=lo, hi=hi)
                          for (d, _, _), (lo, hi) in zip(slots, blocks)]
                return seq.decode("ascii"), digest, native
    raise ValueError(f"Could not sample a distinct {kind} template in {attempt + 1} attempts")


def noise(seq, rate, rng):
    """Map each clean boundary after its preceding base and any insertion attached to it."""
    bases, scores, boundary = [], [], [0]
    burst = edits = 0
    for base in seq:
        if burst == 0 and rng.random() < 0.012:
            burst = rng.randint(2, 5)
        p = rate * (3 if burst else 0.92)
        burst = max(0, burst - 1)
        piece = base
        if rng.random() < p:
            edits += 1
            draw = rng.random()
            if draw < 0.55:
                piece = rng.choice("ACGT".replace(base, ""))
            elif draw < 0.78:
                piece = base + rng.choice("ACGT")
            else:
                piece = ""
        bases.append(piece)
        q = round(-10 * math.log10(p)) + rng.randint(-3, 3)
        scores.append(chr(33 + min(41, max(2, q))) * len(piece))
        boundary.append(boundary[-1] + len(piece))
    return "".join(bases), "".join(scores), boundary, edits


def identifier(rng):
    return f"{rng.getrandbits(128):032x}"


def generate(parents, seen, count, rng):
    reads = []
    for kind in KINDS:
        for i in range(count):
            seq, digest, blocks = template(kind, kind in SHIFTED and i % 2 == 1, parents, seen, rng)
            tid = identifier(rng)
            for quality, limits in (("high", (0.003, 0.015)), ("low", (0.04, 0.11))):
                bases, scores, boundary, edits = noise(seq, rng.uniform(*limits), rng)
                strand = rng.choice("+-")
                if strand == "-":
                    bases, scores = bases.translate(COMPLEMENT)[::-1], scores[::-1]
                events = []
                pos = 0
                for left, right in zip(blocks, blocks[1:]):
                    pos += left["hi"] - left["lo"]
                    cut = boundary[pos]
                    events.append(dict(left=left["donor"], right=right["donor"],
                                       native=[left["hi"], right["lo"]], cut=cut,
                                       raw_cut=cut if strand == "+" else len(bases) - cut))
                row = dict(id=identifier(rng), template_id=tid, kind=kind, quality=quality,
                           strand=strand, length=len(bases), clean_hash=digest,
                           blocks=blocks, events=events, edits=edits)
                reads.append((row, bases, scores))
    rng.shuffle(reads)
    return reads


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--per-kind", type=int, required=True)
    parser.add_argument("--exclude", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.per_kind < 1:
        parser.error("--per-kind must be positive")
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        parser.error("--out must be a new or empty directory")
    seen = {line.strip().lower() for line in args.exclude.read_text(encoding="utf-8-sig").splitlines()}
    design = load_design_manifest(args.manifest, num_fragments=15, split_points=None)
    reads = generate(list(design.constructs), seen, args.per_kind, random.Random(args.seed))
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "truth.jsonl").open("x", encoding="utf-8", newline="\n") as truth:
        with (args.out / "reads.fastq.gz").open("xb") as raw:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=6) as fastq:
                for row, bases, scores in reads:
                    truth.write(json.dumps(row, separators=(",", ":")) + "\n")
                    fastq.write(f"@{row['id']}\n{bases}\n+\n{scores}\n".encode("ascii"))


if __name__ == "__main__":
    main()
