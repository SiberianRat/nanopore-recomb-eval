"""FASTQ validation, strand-aware core extraction and file-stratified sampling."""

from __future__ import annotations

from array import array
from collections import Counter
from dataclasses import dataclass, replace
import gzip
from multiprocessing import Pool
import os
from os.path import join
import random

import numpy as np

from . import audit


@dataclass(frozen=True)
class FastqRead:
    read_id: str
    sequence: bytes
    quality: bytes
    q_mean: float
    has_flank5: bool = False
    has_flank3: bool = False
    strand: str = "+"
    raw_length: int = 0

    @property
    def q(self):
        return self.q_mean


def fastq_files(path_or_dir):
    path = os.fspath(path_or_dir)
    candidates = (join(folder, name) for folder, _, names in os.walk(path) for name in names)
    paths = sorted(p for p in (candidates if os.path.isdir(path) else [path])
                   if p.lower().endswith((".fastq.gz", ".fastq")))
    if not paths:
        raise ValueError(f"No FASTQ files at {path}")
    return paths


def iter_fastq(path_or_dir):
    for path in fastq_files(path_or_dir):
        opener = gzip.open if path.lower().endswith(".gz") else open
        with opener(path, "rb") as handle:
            for ordinal, header in enumerate(handle, 1):
                seq = handle.readline().rstrip(b"\r\n").upper()
                plus = handle.readline().rstrip(b"\r\n")
                qual = handle.readline().rstrip(b"\r\n")
                fields = header[1:].split()
                if (
                    not header.startswith(b"@")
                    or not fields
                    or not plus.startswith(b"+")
                    or not seq
                    or seq.strip(b"ACGTN")
                    or len(seq) != len(qual)
                    or min(qual) < 33
                    or max(qual) > 126
                ):
                    raise ValueError(f"{path}: malformed FASTQ record {ordinal}")
                yield FastqRead(
                    fields[0].decode(),
                    seq,
                    qual,
                    audit.mean_q(header, qual)[0],
                    raw_length=len(seq),
                )


def revcomp(seq):
    return seq.translate(audit.COMPLEMENT)[::-1]


def kmers(seq):
    # Directional words distinguish strands. Ignore ambiguous windows.
    return {part[i : i + 11] for part in seq.split(b"N") for i in range(len(part) - 10)}


def reverse_read(read):
    return replace(
        read,
        sequence=revcomp(read.sequence),
        quality=read.quality[::-1],
        strand="-" if read.strand == "+" else "+",
    )


class Preprocessor:
    def __init__(self, refs, flank5, flank3):
        self.refs = tuple(refs)
        self.words = set().union(*(kmers(seq) for seq in self.refs))
        self.flanks = []
        for flank in (flank5, flank3):
            seq = flank.upper().encode() if isinstance(flank, str) else flank
            if seq and seq.strip(b"ACGT"):
                raise ValueError("Flanks require unambiguous ACGT")
            self.flanks.append(audit.Motif(seq, min(2, len(seq) - 1)) if seq else None)

    def core(self, read):
        if not self.refs and not any(self.flanks):
            return "full_length_oriented", read
        options = []
        for oriented in (read, reverse_read(read)):
            seq = oriented.sequence
            hits = [
                audit.best_hit((motif,), seq, prefer_last=bool(i)) if motif else None
                for i, motif in enumerate(self.flanks)
            ]
            valid = all(h or not m for h, m in zip(hits, self.flanks))
            start = hits[0][1] if hits[0] else 0
            stop = hits[1][0] if hits[1] else len(seq)
            score = len(self.words & kmers(seq)) if self.refs else 0
            options.append(
                (
                    (valid and start < stop, sum(bool(h) for h in hits), -sum(h[2] for h in hits if h), score),
                    replace(oriented, has_flank5=bool(hits[0]), has_flank3=bool(hits[1])),
                    start,
                    stop,
                )
            )
        key, oriented, start, stop = max(options, key=lambda opt: opt[0])
        if not key[0]:
            return "unoriented_other", oriented
        if self.refs and not key[-1] and not any(self.flanks):
            # Also support fixtures and constructs shorter than the word length.
            if min(map(len, self.refs)) < 11:
                oriented = min(
                    (read, reverse_read(read)),
                    key=lambda r: min(audit.edit_distance(r.sequence, s) for s in self.refs),
                )
            else:
                return "unoriented_other", read
        return "full_length_oriented", replace(
            oriented, sequence=oriented.sequence[start:stop], quality=oriented.quality[start:stop]
        )


def _classify(proc, read, min_len, max_len):
    kind, core = proc.core(read)
    if kind == "full_length_oriented" or not any(proc.flanks):
        if min_len and len(core.sequence) < min_len:
            kind = "truncated_short"
        elif max_len and len(core.sequence) > max_len:
            kind = "concatemer_or_long"
    return kind, core


def _scan_file(task):
    path, proc, low, high = task
    counts, eligible = Counter(), array("Q")
    for i, read in enumerate(iter_fastq(path)):
        kind, _ = _classify(proc, read, low, high)
        counts[kind] += 1
        if kind == "full_length_oriented":
            eligible.append(i)
    return counts, eligible


def _select_file(task):
    path, proc, indices = task
    return [proc.core(r)[1] for i, r in enumerate(iter_fastq(path)) if i in indices]


def preprocess(
    path,
    *,
    ref_sequences=(),
    flank5=None,
    flank3=None,
    min_len=None,
    max_len=None,
    max_reads=20000,
    seed=42,
    workers=1,
):
    proc = Preprocessor(ref_sequences, flank5, flank3)
    paths = fastq_files(path)
    if min_len is None or max_len is None:
        if proc.refs:
            center = np.median([len(seq) for seq in proc.refs])
            low, high = 0.70, 1.35
        else:
            sizes = Counter()
            for read in iter_fastq(path):
                kind, core = proc.core(read)
                if kind == "full_length_oriented":
                    sizes[len(core.sequence)] += 1
            center = sizes.most_common(1)[0][0] if sizes else 0
            low, high = 0.65, 1.45
        min_len = low * center if min_len is None else min_len
        max_len = high * center if max_len is None else max_len
    if min_len is not None and max_len is not None and min_len > max_len:
        raise ValueError("min-len exceeds max-len")

    counts = Counter()
    eligible = []
    reads = []
    parallel = workers > 1 and len(paths) > 1
    if parallel:
        with Pool(min(workers, len(paths))) as pool:
            for file_counts, indices in pool.imap(
                _scan_file, ((p, proc, min_len, max_len) for p in paths)
            ):
                counts.update(file_counts)
                eligible.append(indices)
    else:
        for file in paths:
            indices = array("Q")
            for i, read in enumerate(iter_fastq(file)):
                kind, core = _classify(proc, read, min_len, max_len)
                counts[kind] += 1
                if kind == "full_length_oriented":
                    indices.append(i)
                    if not max_reads or counts[kind] <= max_reads:
                        reads.append(core)
            eligible.append(indices)
    n = counts["full_length_oriented"]
    if n and (parallel or (max_reads and n > max_reads)):
        # Proportional quotas preserve the read-weighted yield with file strata.
        limit = min(max_reads or n, n)
        quotas = [len(indices) * limit // n for indices in eligible]
        order = sorted(range(len(paths)), key=lambda j: -(len(eligible[j]) * limit % n))
        for j in order[: limit - sum(quotas)]:
            quotas[j] += 1
        rng = random.Random(seed)
        tasks = (
            (p, proc, set(rng.sample(indices, quota)))
            for p, indices, quota in zip(paths, eligible, quotas)
            if quota
        )
        if parallel:
            with Pool(min(workers, len(paths))) as pool:
                reads = [r for chunk in pool.imap(_select_file, tasks) for r in chunk]
        else:
            reads = [r for chunk in map(_select_file, tasks) for r in chunk]
    stats = {k + "_reads": counts[k] for k in audit.STRUCTURES}
    stats.update(
        total_pass_reads=sum(counts.values()),
        sampled_reads=len(reads),
        full_length_rate=n / sum(counts.values()) if counts else 0.0,
    )
    return reads, stats
