"""Generate a reproducible, entirely random DNA assembly experiment."""

import argparse
import csv
import os
from os.path import join
import random

BASES = "ACGT"
COMPLEMENT = str.maketrans(BASES, "TGCA")


def dna(rng, length):
    return "".join(rng.choices(BASES, k=length))


def noisy(seq, rng):
    result = []
    for base in seq:
        draw = rng.random()
        if draw < 0.006:
            result.append(rng.choice(BASES.replace(base, "")))
        elif draw < 0.010:
            result.extend((rng.choice(BASES), base))
        elif draw >= 0.015:
            result.append(base)
    return "".join(result)


def table(path, header, rows):
    with open(path, "w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def generate(out, seed=42, reads=400):
    rng = random.Random(seed)
    os.makedirs(out, exist_ok=True)
    left, right = dna(rng, 20), dna(rng, 20)
    constructs = [[dna(rng, 100) for _ in range(6)] for _ in range(8)]
    names = [f"target_{i + 1:02}" for i in range(len(constructs))]
    table(join(out, "design_manifest.tsv"), ("construct_id", "fragment_index", "fragment_seq"),
          ((name, j, part) for name, parts in zip(names, constructs)
           for j, part in enumerate(parts, 1)))
    for filename, prefix, suffix in [
        ("targets_flanked.fasta", left, right), ("targets_core.fasta", "", "")
    ]:
        with open(join(out, filename), "w", encoding="ascii", newline="\n") as handle:
            for name, parts in zip(names, constructs):
                handle.write(f">{name}\n{prefix}{''.join(parts)}{suffix}\n")
    with open(join(out, "control_ref.fasta"), "w", encoding="ascii", newline="\n") as handle:
        handle.write(f">{names[0]}\n{''.join(constructs[0])}\n")
    samples = []
    for sample, group, peak in [
        ("control", "control", 0), ("sample_a", "experimental", 0.10),
        ("sample_b", "experimental", 0.16)
    ]:
        filename = sample + ".fastq"
        samples.append((sample, group, filename, "targets_flanked.fasta",
                        f"results/{sample}", left, right))
        with open(join(out, filename), "w", encoding="ascii", newline="\n") as handle:
            for i in range(reads):
                parent = rng.randrange(8) if peak else 0
                parts = []
                for slot in range(6):
                    if peak and slot and rng.random() < (peak if slot in (2, 4) else 0.008):
                        parent = (parent + rng.randrange(1, 8)) % 8
                    parts.append(constructs[parent][slot])
                core = "".join(parts)
                rejection = rng.random() if peak else 1
                if rejection < 0.05:
                    seq = dna(rng, len(core))
                else:
                    if rejection < 0.10:
                        core = core[:rng.randint(100, 250)]
                    seq = left + noisy(core, rng) + right
                if rng.randrange(2):
                    seq = seq.translate(COMPLEMENT)[::-1]
                quality = chr(33 + rng.choice((16, 18, 20))) * len(seq)
                handle.write(f"@{sample}_{i+1}\n{seq}\n+\n{quality}\n")
    table(join(out, "samples.tsv"), ("sample_id", "group", "fastq_path", "reference_fasta",
                                "eval_dir", "flank5", "flank3"), samples)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="demo_data")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reads", type=int, default=400, help="reads per sample")
    args = parser.parse_args(argv)
    if args.reads < 1:
        parser.error("--reads must be positive")
    generate(args.out_dir, args.seed, args.reads)


if __name__ == "__main__":
    main()
