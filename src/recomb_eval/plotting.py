"""Map all reads, sample edit distances and draw assembly dashboards."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass
import json
from os.path import dirname, join
import os
import random

import numpy as np
from Bio import SeqIO

from . import audit
from .io_preprocess import iter_fastq, kmers, revcomp
from .reference import dna
from .report import tsv

CUTS = (0, 2, 10, 20, 50, 100)
METRICS = {
    "topology_success_rate_fl": "Topology success",
    "molecule_error_free_given_topology": "Base perfection given topology",
    "overall_perfect_yield_total": "End-to-end perfect yield",
}


def read_table(path):
    with open(path, encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def references(path):
    result = {}
    with open(path, encoding="utf-8-sig") as stream:
        for record in SeqIO.parse(stream, "fasta"):
            if record.id in result:
                raise ValueError(f"{path}: duplicate reference {record.id}")
            result[record.id] = dna(str(record.seq))
    if not result:
        raise ValueError(f"{path}: empty reference catalog")
    return result


@dataclass(frozen=True)
class Sample:
    name: str
    group: str
    reads: str
    fasta: str
    evaluation: str
    flank5: bytes
    flank3: bytes


def load_samples(path):
    samples = []
    seen = set()
    fields = ("sample_id", "group", "fastq_path", "reference_fasta", "eval_dir")
    for row in read_table(path):
        if any(not (row.get(field) or "").strip() for field in fields):
            raise ValueError(f"{path}: every sample requires {', '.join(fields)}")
        name, group, reads, fasta, evaluation = (row[f].strip() for f in fields)
        if (name.casefold() in seen or name in (".", "..") or
                any(c in '<>:"/\\|?*' or ord(c) < 32 for c in name) or
                name.endswith((".", " "))):
            raise ValueError(f"{path}: duplicate or unsafe sample ID {name!r}")
        seen.add(name.casefold())
        flanks = [dna(row[key]) if (row.get(key) or "").strip() else b""
                  for key in ("flank5", "flank3")]
        samples.append(Sample(name, group, join(dirname(path), reads), join(dirname(path), fasta),
                              join(dirname(path), evaluation), *flanks))
    if not samples:
        raise ValueError(f"{path}: no samples")
    return samples


class Mapper:
    def __init__(self, targets, left, right):
        self.names = tuple(targets)
        self.refs = tuple(targets.values())
        self.motifs = [audit.Motif(s, min(2, len(s) - 1)) if s else None for s in (left, right)]
        self.ends = []
        self.postings = defaultdict(list)
        for i, seq in enumerate(self.refs):
            has_left, has_right = bool(left and seq.startswith(left)), bool(right and seq.endswith(right))
            start = len(left) if has_left else 0
            stop = len(seq) - len(right) if has_right else len(seq)
            if start >= stop:
                raise ValueError(f"Empty target core in {self.names[i]}")
            self.ends.append((has_left, has_right))
            for word in kmers(seq[start:stop]):
                self.postings[word].append(i)

    def assign(self, seq):
        best, oriented, target = 0, seq, None
        for strand in (seq, revcomp(seq)):
            votes = Counter()
            for word in kmers(strand):
                votes.update(self.postings.get(word, ()))
            if votes:
                score = max(votes.values())
                if score > best:
                    best, oriented = score, strand
                    target = min(i for i in votes if votes[i] == score)
        if best < (5 if len(seq) < 150 else 15):
            target = None
        return target, oriented

    def views(self, i, seq):
        left, right = (audit.best_hit((motif,), seq, prefer_last=bool(j)) if motif else None
                       for j, motif in enumerate(self.motifs))
        if left and right and left[1] > right[0]:
            left = right = None
        start = left[1] if left else 0
        stop = right[0] if right else len(seq)
        core = seq[start:stop]
        with_left, with_right = self.ends[i]
        if left and with_left:
            start = left[0]
        if right and with_right:
            stop = right[1]
        return seq[start:stop], core


@dataclass
class Profile:
    row: dict
    abundance: list
    distribution: list
    rates: list
    offsets: Counter


def profile(task):
    sample, limit, seed, cores = task
    mapper = Mapper(references(sample.fasta), sample.flank5, sample.flank3)
    if cores is not None and not set(mapper.names) <= cores.keys():
        raise ValueError(f"{sample.name}: core FASTA is missing target IDs")
    rng = random.Random(seed)
    counts = np.zeros(len(mapper.names), dtype=np.int64)
    total = mapped = 0
    reservoir = []
    for read in iter_fastq(sample.reads):
        total += 1
        target, seq = mapper.assign(read.sequence)
        if target is None:
            continue
        counts[target] += 1
        mapped += 1
        # A uniform reservoir of mapped reads suffices for any final mapped quota.
        if len(reservoir) < limit:
            reservoir.append((target, seq))
        else:
            j = rng.randrange(mapped)
            if j < limit:
                reservoir[j] = (target, seq)
    if not total:
        raise ValueError(f"{sample.name}: empty FASTQ")
    n = min(limit, total)
    nm = (2 * n * mapped + total) // (2 * total)
    hits = {"target": np.zeros(len(CUTS), dtype=int)}
    if cores is not None:
        hits["core"] = np.zeros(len(CUTS), dtype=int)
    for target, seq in rng.sample(reservoir, nm):
        observed, trimmed = mapper.views(target, seq)
        hits["target"] += np.asarray(CUTS) >= audit.edit_distance(mapper.refs[target], observed)
        if cores is not None:
            hits["core"] += np.asarray(CUTS) >= audit.edit_distance(cores[mapper.names[target]], trimmed)

    folder = sample.evaluation
    with open(join(folder, "recomb_eval_summary.json"), encoding="utf-8") as stream:
        summary = json.load(stream)
    if summary["preprocessing"]["total_pass_reads"] != total:
        raise ValueError(f"{sample.name}: evaluation and FASTQ read totals differ")
    junctions = sorted(read_table(join(folder, "per_junction_metrics.tsv")), key=lambda r: int(r["junction"]))
    m = len(summary["constructs"][0]["fragments"])
    if [int(r["junction"]) for r in junctions] != list(range(1, m)):
        raise ValueError(f"{sample.name}: junction table disagrees with fragment count")
    rates = [float(r["em_recombination_rate"]) for r in junctions]
    offsets = Counter()
    with open(join(folder, "breakpoints.tsv"), encoding="utf-8", newline="") as stream:
        for event in csv.DictReader(stream, delimiter="\t"):
            offsets[50 * (int(event["query_offset"]) // 50)] += 1
    meta = dict(sample_id=sample.name, group=sample.group)
    abundance = []
    for i, value in enumerate([*counts, total - mapped]):
        assigned = i < len(counts)
        abundance.append(dict(**meta, target_id=mapper.names[i] if assigned else "",
                              mapped=assigned, reads=int(value), total_reads=total,
                              ratio_pct=100 * value / total, log10_reads=np.log10(1 + value)))
    low, high = np.percentile(counts, [10, 90])
    row = dict(**meta, total_pass_reads=total, mapped_reads=mapped, unmapped_reads=total-mapped,
               target_count=len(counts), detected_targets=int((counts > 0).sum()),
               median_reads=float(np.median(counts)), p10_reads=low, p90_reads=high,
               p90_p10_ratio=high / low if low else None,
               targets_ge_half_pct=int((200 * counts >= total).sum()),
               targets_ge_100=int((counts >= 100).sum()), ed_sample_reads=n, ed_mapped_reads=nm,
               em_sampled_full_length=summary["preprocessing"]["sampled_reads"], fragment_count=m,
               peak_junction=int(np.argmax(rates)) + 1 if any(rates) else None,
               peak_junction_rate=max(rates, default=None))
    for j, rate in enumerate(rates, 1):
        row[f"junction_{j}_rate"] = rate
    for key in METRICS:
        row[key] = summary["metrics"][key]
        ci = summary["confidence_intervals"].get(key, {})
        for endpoint in ("ci_low", "ci_high"):
            row[f"{key}_{endpoint}"] = ci.get(endpoint)
    distribution = []
    for basis, tally in hits.items():
        for threshold, value in zip(CUTS, tally):
            fraction = int(value) / n
            row[f"{basis}_ed_le_{threshold}_fraction"] = fraction
            distribution.append(dict(**meta, basis=basis, threshold=threshold, sample_reads=n,
                                     mapped_sample_reads=nm, unmapped_sample_reads=n - nm,
                                     cumulative_reads=int(value), cumulative_fraction=fraction))
    return Profile(row, abundance, distribution, rates, offsets)


def percentage(value):
    return "NA" if value is None else f"{value:.1%}"


def write_tables(profiles, out):
    for name, rows in [
        ("per_target_counts_all_samples", [r for p in profiles for r in p.abundance]),
        ("edit_distance_distribution", [r for p in profiles for r in p.distribution]),
        ("assembly_summary", [p.row for p in profiles]),
    ]:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        tsv(join(out, name + ".tsv"), fields, rows)
    lines = ["# Assembly summary", "",
             "Depth includes every input read. Edit fractions include unmapped sample draws.",
             "", "| Sample | Group | Pass reads | Mapped | Detected / targets | Median depth | "
             "Topology (95% CI) | Base perfection (95% CI) | Perfect yield (95% CI) | Peak junction |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for p in profiles:
        r = p.row
        intervals = [f"{percentage(r[k])} ({percentage(r[k+'_ci_low'])} to "
                     f"{percentage(r[k+'_ci_high'])})" for k in METRICS]
        peak = f"J{r['peak_junction']}" if r['peak_junction'] else "NA"
        group = r['group'].replace('|', r'\|').replace('\n', ' ')
        lines.append(f"| {r['sample_id']} | {group} | {r['total_pass_reads']} | {r['mapped_reads']} | "
                     f"{r['detected_targets']} / {r['target_count']} | {r['median_reads']:g} | "
                     + " | ".join(intervals) + f" | {peak} |")
    lines.extend(["", "| Sample | ED basis | Draws | " + " | ".join(map(str, CUTS)) + " |",
                  "|---|---|---:|" + "---:|" * len(CUTS)])
    for p in profiles:
        for basis in dict.fromkeys(d["basis"] for d in p.distribution):
            values = [percentage(d["cumulative_fraction"]) for d in p.distribution if d["basis"] == basis]
            lines.append(f"| {p.row['sample_id']} | {basis} | {p.row['ed_sample_reads']} | "
                         + " | ".join(values) + " |")
    with open(join(out, "assembly_summary.md"), "w", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")


def ticks(axis, labels, maximum=20):
    positions = np.unique(np.linspace(0, len(labels) - 1, min(len(labels), maximum), dtype=int))
    axis.set_xticks(positions, [labels[i] for i in positions], rotation=75, fontsize=8)


def save(plt, fig, out, name):
    try:
        fig.savefig(join(out, name + ".png"), dpi=300)
        fig.savefig(join(out, name + ".pdf"))
    finally:
        plt.close(fig)


def draw(profiles, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(out, exist_ok=True)
    for p in profiles:
        r = p.row
        fig, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(12, 7), constrained_layout=True)
        labels = [v["target_id"] if v["mapped"] else "(unmapped)" for v in p.abundance]
        for ax, field, title, unit in [
            (a, "ratio_pct", "A   Read abundance", "% of input reads"),
            (b, "log10_reads", "B   Read depth", "log10(reads + 1)"),
        ]:
            ax.bar(range(len(labels)), [v[field] for v in p.abundance], color="#246078")
            ticks(ax, labels)
            ax.set(title=title, ylabel=unit)
        depth = sorted(v["reads"] for v in p.abundance if v["mapped"])
        c.bar(np.arange(len(depth))+1, depth, color="#78A99A")
        c.plot([0.5, len(depth) + 0.5], [r["median_reads"]] * 2, color="#28383C", linestyle="--", linewidth=1)
        ratio = "undefined" if r["p90_p10_ratio"] is None else f"{r['p90_p10_ratio']:.2f}"
        c.text(0.03, 0.96, f"Median  {r['median_reads']:g}\np90/p10  {ratio}\n"
               f"Detected  {r['detected_targets']} / {len(depth)}", transform=c.transAxes,
               va="top", bbox={"facecolor": "white", "edgecolor": "none", "alpha": .9})
        c.set(title="C   Target representation", xlabel="Target rank by depth", ylabel="Reads")
        for basis in dict.fromkeys(v["basis"] for v in p.distribution):
            values = [100 * v["cumulative_fraction"] for v in p.distribution if v["basis"] == basis]
            d.plot(range(len(CUTS)), values, marker="o", label=basis)
        d.set_xticks(range(len(CUTS)), CUTS)
        d.set(title="D   Cumulative edit distance", xlabel="Maximum edit distance",
              ylabel="% of sampled reads", ylim=(-2, 102))
        d.legend()
        fig.suptitle(f"{r['sample_id']}  /  {r['group']}   ({r['total_pass_reads']:,} reads)")
        save(plt, fig, out, f"fig1_{r['sample_id']}_dashboard")

    names = [p.row["sample_id"] for p in profiles]
    targets = list(dict.fromkeys(v["target_id"] for p in profiles for v in p.abundance if v["mapped"]))
    depth = []
    for p in profiles:
        values = {v["target_id"]: v["log10_reads"] for v in p.abundance if v["mapped"]}
        depth.append([values.get(name, np.nan) for name in targets])
    fig = plt.figure(figsize=(12, max(7, 5 + .22 * len(names))), constrained_layout=True)
    grid = fig.add_gridspec(2, 2)
    heat = fig.add_subplot(grid[0, :])
    im = heat.imshow(depth, aspect="auto", interpolation="nearest", cmap="viridis", vmin=0)
    heat.set_yticks(range(len(names)), [f"{p.row['sample_id']}  /  {p.row['group']}" for p in profiles])
    ticks(heat, targets)
    heat.set_title("A   Target depth across samples")
    fig.colorbar(im, ax=heat, label="log10(reads + 1)")
    ed, quality = fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])
    for p in profiles:
        ed.plot(range(len(CUTS)), [100 * p.row[f"target_ed_le_{c}_fraction"] for c in CUTS],
                marker="o", label=p.row["sample_id"])
    ed.set_xticks(range(len(CUTS)), CUTS)
    ed.set(title="B   Cumulative edit distance", xlabel="Maximum edit distance",
           ylabel="% of sampled reads", ylim=(-2, 102))
    ed.legend(fontsize=8)
    for j, (key, label) in enumerate(METRICS.items()):
        x = np.arange(len(names)) + (j - 1) * 0.25
        values = [np.nan if p.row[key] is None else 100 * p.row[key] for p in profiles]
        quality.bar(x, values, width=.23, label=label)
        for offset, p in zip(x, profiles):
            low, high = p.row[key + "_ci_low"], p.row[key + "_ci_high"]
            if low is not None and high is not None:
                quality.vlines(offset, 100 * low, 100 * high, color="#192929")
                quality.plot([offset, offset], [100 * low, 100 * high], "_", color="#192929")
    ticks(quality, names)
    quality.set(title="C   Assembly estimates with 95% bootstrap intervals", ylabel="Estimate (%)",
                ylim=(0, 104))
    quality.legend(fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.28))
    save(plt, fig, out, "fig2_all_samples_overview")

    fig, (rates, breaks) = plt.subplots(2, 1, figsize=(11, 7), constrained_layout=True)
    bins = sorted(set().union(*(p.offsets for p in profiles))) or [0]
    bottom = np.zeros(len(bins))
    for p in profiles:
        name = p.row["sample_id"]
        rates.plot(np.arange(len(p.rates)) + 1, 100 * np.asarray(p.rates), marker="o", label=name)
        values = np.array([p.offsets[b] for b in bins])
        breaks.bar(bins, values, width=50, bottom=bottom, align="edge", label=name)
        bottom += values
    count = max(len(p.rates) for p in profiles)
    step = max(1, (count + 24) // 25)
    pos = list(range(1, count + 1, step))
    rates.set_xticks(pos, [f"J{j}" for j in pos])
    rates.set(title="A   Recombination by junction", ylabel="EM switch rate (%)", ylim=(0, None))
    rates.legend(fontsize=8)
    breaks.set(title="B   Inferred crossover positions", xlabel="Offset in oriented core (bp, 50-bp bins)",
               ylabel="Inferred events")
    breaks.legend(fontsize=8)
    save(plt, fig, out, "fig3_recombination_junctions")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples-tsv", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--fig-dir", help="defaults to the output directory")
    parser.add_argument("--core-fasta", help="additional core references keyed by target ID")
    parser.add_argument("--ed-sample-reads", type=int, default=20000)
    parser.add_argument("--workers", type=int, default=1, help="number of parallel samples")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--summary-only", action="store_true", help="write tables without rendering")
    args = parser.parse_args(argv)
    if min(args.workers, args.ed_sample_reads) < 1:
        parser.error("workers and ED sample size must be positive")
    try:
        samples = load_samples(args.samples_tsv)
        cores = references(args.core_fasta) if args.core_fasta else None
        tasks = [(s, args.ed_sample_reads, args.seed + i, cores) for i, s in enumerate(samples)]
        if args.workers > 1 and len(tasks) > 1:
            with ProcessPoolExecutor(min(args.workers, len(tasks))) as pool:
                profiles = list(pool.map(profile, tasks))
        else:
            profiles = list(map(profile, tasks))
        os.makedirs(args.out_dir, exist_ok=True)
        write_tables(profiles, args.out_dir)
        if not args.summary_only:
            try:
                draw(profiles, args.fig_dir or args.out_dir)
            except ModuleNotFoundError as error:
                if error.name != "matplotlib":
                    raise
                parser.exit(1, "Tables written. Install the plot extra to render figures.\n")
    except (ValueError, OSError) as error:
        parser.exit(1, f"recomb-plot: {error}\n")


if __name__ == "__main__":
    main()
