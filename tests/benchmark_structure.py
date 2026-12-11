"""Time the public structural CLI on a synthetic 52-parent, 15-slot FASTQ."""

import argparse
import csv
from collections import Counter
import gzip
from pathlib import Path
import random
import tempfile
import time

from recomb_eval.io_preprocess import revcomp
from recomb_eval.structure import main


def generate(root, n, panel):
    rng = random.Random(74)

    def dna(size):
        return bytes(rng.choices(b"ACGT", k=size))

    def substitute(base):
        return rng.choice(b"ACGT".replace(bytes([base]), b""))

    alleles = [[dna(40) for _ in range(4)] for _ in range(15)]
    if panel == "shared":
        parents = [[rng.choice(slot) for slot in alleles] for _ in range(52)]
    else:
        parents = [[bytes(substitute(b) if rng.random() < 0.055 else b for b in slot[0])
                    for slot in alleles] for _ in range(52)]
    design = root / "panel.tsv"
    with design.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(("construct_id", "fragment_index", "fragment_seq"))
        for i, parent in enumerate(parents):
            writer.writerows((f"p{i}", j, seq.decode()) for j, seq in enumerate(parent))
    fastq = root / "reads.fastq.gz"
    with gzip.open(fastq, "wb") as stream:
        for i in range(n):
            left, right = rng.sample(parents, 2)
            cut = rng.randrange(3, 12)
            seq = b"".join(left[:cut] + (right if i % 2 else left)[cut:])
            if i % 4 >= 2:
                pos = rng.randrange(60, 440)
                seq = seq[:pos] + seq[pos + rng.choice((20, 31, 40, 80)):]
            read = bytearray(dna(17))
            for base in seq:
                draw = rng.random()
                if draw < 0.004:
                    continue
                if draw < 0.008:
                    read.append(rng.choice(b"ACGT"))
                read.append(substitute(base) if 0.008 <= draw < 0.015 else base)
            read.extend(dna(22))
            raw = revcomp(bytes(read)) if rng.randrange(2) else bytes(read)
            stream.write(f"@r{i}\n".encode() + raw + b"\n+\n" + b"I" * len(raw) + b"\n")
    return design, fastq


def benchmark():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reads", type=int, default=4096)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--panel", choices=("shared", "homologous"), default="shared")
    args = parser.parse_args()
    if min(args.reads, args.workers) < 1:
        parser.error("reads and workers must be positive")
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        design, fastq = generate(root, args.reads, args.panel)
        out = root / "calls.tsv.gz"
        start, cpu = time.perf_counter(), time.process_time()
        main(["--design", str(design), "--fastq", str(fastq), "--out", str(out),
              "--workers", str(args.workers)])
        elapsed = time.perf_counter() - start
        if args.workers == 1:
            print(f"CPU seconds {time.process_time() - cpu:.3f}")
        print(f"{args.panel}, {args.workers} workers, {args.reads} reads, "
              f"{elapsed:.3f} seconds, {args.reads / elapsed:.1f} reads/s")
        truth = ("intact", "recombination_only", "deletion_only", "deletion_recombination")
        counts = Counter()
        with gzip.open(out, "rt", encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                counts[truth[int(row["id"][1:]) % 4], row["class"]] += 1
        assert sum(counts.values()) == args.reads
        for (introduced, called), count in sorted(counts.items()):
            print(introduced, called, count, sep="\t")


if __name__ == "__main__":
    benchmark()
