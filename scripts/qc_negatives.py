"""Generate synthetic single-parent QC negatives and matched noise replicates."""

import argparse
import gzip
import hashlib
import json
import random
from pathlib import Path

from mosaic_generate import corrupt
from recomb_eval.io_preprocess import revcomp
from recomb_eval.reference import load_design_manifest


def hashes(seq):
    return tuple(hashlib.sha256(s).hexdigest() for s in (seq, revcomp(seq)))


def read_exclusions(path):
    if path is None:
        return set()
    result = set()
    for number, line in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), 1):
        value = line.strip().lower()
        if not value:
            continue
        if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError(f"Invalid SHA256 digest on exclusion line {number}")
        result.add(value)
    return result


def loss_limits(ref, count):
    left = ref.split_coords[0][1]
    right = ref.split_coords[-1][0]
    # A retained base separates two losses, and at least 451 bases survive.
    return left, right, min(right - left - (count - 1), len(ref.full_seq) - 451)


def draw_loss(ref, count, rng):
    left, right, budget = loss_limits(ref, count)
    cap = 155 if count == 1 else 85
    first = rng.randint(21, min(cap, budget - 21 * (count - 1)))
    second = rng.randint(21, min(cap, budget - first)) if count == 2 else 0
    a = rng.randint(left, right - first - second - (count - 1))
    spans = [(a, a + first)]
    if second:
        b = rng.randint(a + first + 1, right - second)
        spans.append((b, b + second))
    seq = ref.full_seq
    for start, end in reversed(spans):
        seq = seq[:start] + seq[end:]
    return seq, spans


def generate(constructs, seed, rounds, out, exclude=None):
    """Generate one deletion and one double deletion per panel per round."""
    root = Path(out)
    if root.exists():
        raise FileExistsError(root)
    refs = sorted(constructs, key=lambda ref: ref.construct_id)
    if rounds < 1 or not refs:
        raise ValueError("Expected a nonempty panel and at least one round")
    for ref in refs:
        if len(ref.fragments) != 15 or len(ref.split_coords) != 15:
            raise ValueError("Expected exactly 15 ordered fragments and coordinate pairs")
    eligible = {n: [r for r in refs if loss_limits(r, n)[2] >= 21 * n] for n in (1, 2)}
    if not all(eligible.values()):
        raise ValueError("Panel cannot support the required internal deletion lengths")
    rng = random.Random(seed)
    used = read_exclusions(exclude)
    for ref in refs:
        used.update(hashes(ref.full_seq))
    ids = set()
    records = []

    def opaque_id():
        while True:
            token = f"{rng.getrandbits(128):032x}"
            if token not in ids:
                ids.add(token)
                return token

    def add(ref, seq, spans, kind, round_no):
        template_id = opaque_id()
        clean_hash = hashlib.sha256(min(seq, revcomp(seq))).hexdigest()
        for mode in ("clean", "high", "low"):
            query, quality, _, edits = corrupt(seq, mode, {}, rng)
            flip = bool(rng.getrandbits(1))
            if flip:
                query, quality = revcomp(query), quality[::-1]
            truth = dict(id=opaque_id(), template_id=template_id, round=round_no,
                         kind=kind, strand="-" if flip else "+", clean_hash=clean_hash,
                         error=mode, events=[], loss=spans, donors=[ref.construct_id],
                         edits=edits, reused_intact_control=(kind == "intact"))
            records.append((truth, query, quality))

    for ref in refs:
        add(ref, ref.full_seq, [], "intact", 1)
    for round_no in range(1, rounds + 1):
        for count, kind in ((1, "deletion"), (2, "multi_deletion")):
            for _ in range(1024):
                ref = rng.choice(eligible[count])
                seq, spans = draw_loss(ref, count, rng)
                pair = hashes(seq)
                if used.isdisjoint(pair):
                    used.update(pair)
                    add(ref, seq, spans, kind, round_no)
                    break
            else:
                raise ValueError(f"No unused {kind} found in 1024 draws for round {round_no}")

    rng.shuffle(records)
    root.mkdir(parents=True, exist_ok=False)
    with (root / "reads.fastq.gz").open("xb") as raw, gzip.GzipFile(
        filename="", mode="wb", fileobj=raw, mtime=0
    ) as fastq, (root / "truth.jsonl").open("x", encoding="utf-8", newline="\n") as labels:
        for truth, query, quality in records:
            fastq.write(b"@" + truth["id"].encode("ascii") + b"\n" + query + b"\n+\n" + quality + b"\n")
            labels.write(json.dumps(truth, allow_nan=False) + "\n")
    with (root / "exclude.txt").open("x", encoding="ascii", newline="\n") as handle:
        for value in sorted(used):
            handle.write(value + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--rounds", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--exclude", type=Path)
    args = parser.parse_args()
    refs = load_design_manifest(args.manifest, num_fragments=15)
    generate(refs.constructs, args.seed, args.rounds, args.out, args.exclude)


if __name__ == "__main__":
    main()
