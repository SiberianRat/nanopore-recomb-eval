"""Generate matched QC stress panels from the blind split of mosaic_generate.py."""

import argparse
import gzip
import json
import math
import random
from collections import Counter
from pathlib import Path

MODES = ("clean", "dispersed", "terminal", "internal", "junction",
         "homopolymer", "miscalibrated")
DNA = b"ACGT"
COMPLEMENT = bytes.maketrans(b"ACGTN", b"TGCAN")


def orient(seq, qual, strand):
    return (seq.translate(COMPLEMENT)[::-1], qual[::-1]) if strand == "-" else (seq, qual)


def fastq(path):
    with path.open("rb") as handle:
        while True:
            header = handle.readline()
            if not header:
                return
            seq = handle.readline().rstrip(b"\r\n")
            plus = handle.readline()
            qual = handle.readline().rstrip(b"\r\n")
            if not header.startswith(b"@") or not plus.startswith(b"+") or not seq or len(seq) != len(qual):
                raise ValueError("Invalid four-line FASTQ record")
            yield header[1:].split()[0].decode("ascii"), seq, qual


def load_clean(source):
    templates = {}
    all_ids = set()
    with (source / "truth.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            rid, key = row["id"], row["clean_hash"]
            if row["split"] != "blind":
                raise ValueError("Supply the independent blind split")
            if rid in all_ids:
                raise ValueError(f"Duplicate truth ID {rid}")
            all_ids.add(rid)
            templates.setdefault(key, None)
            if row["error"] == "clean":
                if templates[key] is not None:
                    raise ValueError(f"Multiple clean rows for template {key}")
                templates[key] = row
    if not templates or any(row is None for row in templates.values()):
        raise ValueError("Expected one clean row per template")
    by_id = {row["id"]: row for row in templates.values()}
    reads = {}
    for rid, seq, qual in fastq(source / "reads.fastq"):
        if rid in by_id:
            row = by_id[rid]
            if rid in reads or len(seq) != row["length"]:
                raise ValueError(f"Duplicate or length-mismatched clean FASTQ record {rid}")
            if row["strand"] not in ("+", "-"):
                raise ValueError(f"Invalid strand for {rid}")
            reads[rid] = orient(seq, qual, row["strand"])
    if reads.keys() != by_id.keys():
        raise ValueError("Missing clean FASTQ record")
    return [templates[key] for key in sorted(templates)], reads, all_ids


def regions(n, mode, k, events, rng):
    """Return eligible source-base intervals in forward orientation."""
    if mode in ("junction", "internal"):
        width = min(n, k * rng.randint(3, 5))
        last = n - width
        if mode == "junction":
            cut = rng.choice(events)["cut"] if events else n // 2
            start = max(0, min(last, cut - rng.randint(width // 4, 3 * width // 4)))
        else:
            start = rng.randint(0, last)
        return [(start, start + width)]
    if mode == "terminal":
        width = min(max(1, n // 2), 2 * k)
        return [(0, width), (n - width, n)]
    return [(0, n)]


def corrupt(seq, mode, operations, events, rng):
    n, k = len(seq), len(operations)
    spans = regions(n, mode, k, events, rng)
    candidates = sorted({i for lo, hi in spans for i in range(lo, hi)})
    hp = [(i > 0 and seq[i] == seq[i - 1]) or
          (i + 1 < n and seq[i] == seq[i + 1]) for i in range(n)]
    weights = {i: 6 if mode == "homopolymer" and hp[i] else 1 for i in candidates}
    ranked = sorted(candidates, key=lambda i: rng.expovariate(weights[i]))
    sites = ranked[:k]
    if mode == "terminal" and k >= 2:
        left = next(i for i in ranked if i < spans[0][1])
        right = next(i for i in ranked if i >= spans[1][0])
        sites = [left, right] + [i for i in ranked if i not in (left, right)][:k - 2]
    rng.shuffle(sites)
    ops = list(operations)
    rng.shuffle(ops)
    if mode == "homopolymer":
        sites.sort(key=lambda i: not hp[i])
        ops.sort(key=lambda op: op == "X")
    plan = dict(zip(sites, ops))
    total = sum(weights.values())
    out, quality, cuts = bytearray(), bytearray(), [0]
    edits = Counter()
    for i, base in enumerate(seq):
        op = plan.get(i, "M")
        if op != "M":
            edits[op] += 1
            edits["homopolymer_edits"] += int(hp[i])
        emitted = seq[i:i + 1]
        if op == "X":
            emitted = bytes([rng.choice(DNA.replace(emitted, b""))])
        elif op == "I":
            inserted = base if hp[i] else rng.choice(DNA)
            emitted = bytes([inserted, base])
        elif op == "D":
            emitted = b""
        p = min(0.75, 0.0003 + k * weights.get(i, 0) / total)
        mean_q = -10 * math.log10(p)
        out.extend(emitted)
        quality.extend(33 + max(2, min(45, round(rng.gauss(mean_q, 2.5))))
                       for _ in emitted)
        cuts.append(len(out))
    return bytes(out), bytes(quality), cuts, dict(edits)


def project(event, cuts, strand):
    def at(v):
        if not 0 <= v < len(cuts):
            raise ValueError("Event outside the clean read")
        return cuts[v]

    cut = at(event["cut"])
    runs = []
    for lo, hi in sorted(event["equivalent_oriented"]):
        if hi < lo:
            raise ValueError("Invalid closed cut interval")
        for v in range(lo, hi + 1):
            x = at(v)
            if runs and x <= runs[-1][1] + 1:
                runs[-1][1] = max(runs[-1][1], x)
            else:
                runs.append([x, x])
    return dict(event, cut=cut, raw_cut=cuts[-1] - cut if strand == "-" else cut,
                equivalent_oriented=runs)


def generate(source, out_dir, seed):
    templates, reads, used = load_clean(Path(source))
    rng = random.Random(seed)
    records = []
    counts = Counter()
    for row in templates:
        rid, strand = row["id"], row["strand"]
        seq, original_q = reads[rid]
        cap = min(30, max(1, len(seq) // 3))
        k = rng.randint(min(8, cap), cap)
        ops = list("XID"[:k]) + rng.choices("XXXIID", k=max(0, k - 3))
        dispersed = None
        for mode in MODES:
            if mode == "clean":
                out, qual, cuts, edits = seq, original_q, range(len(seq) + 1), row["edits"]
            elif mode == "miscalibrated":
                out, base_q, cuts, edits = dispersed
                qual = bytes(q + 9 for q in base_q)
            else:
                out, qual, cuts, edits = corrupt(seq, mode, ops, row["events"], rng)
                if mode == "dispersed":
                    dispersed = out, qual, cuts, edits
            uid = f"r{rng.getrandbits(128):032x}"
            while uid in used:
                uid = f"r{rng.getrandbits(128):032x}"
            used.add(uid)
            events = [project(e, cuts, strand) for e in row["events"]]
            truth = dict(row, id=uid, source_id=rid, error=mode, length=len(out),
                         edits=edits, events=events)
            raw, raw_q = orient(out, qual, strand)
            records.append((truth, raw, raw_q))
            counts[mode] += 1
    rng.shuffle(records)
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=False)
    with ((dest / "reads.fastq.gz").open("wb") as stream,
          gzip.GzipFile(filename="", mode="wb", fileobj=stream, mtime=0) as fq,
          (dest / "truth.jsonl").open("w", encoding="utf-8", newline="\n") as labels):
        for truth, seq, qual in records:
            fq.write(b"@" + truth["id"].encode("ascii") + b"\n" + seq + b"\n+\n" + qual + b"\n")
            labels.write(json.dumps(truth, sort_keys=True, allow_nan=False) + "\n")
    meta = dict(seed=seed, split="blind", templates=len(templates), reads=len(records), counts=counts)
    (dest / "metadata.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n",
                                        encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=61313)
    args = parser.parse_args()
    generate(args.source, args.out, args.seed)
