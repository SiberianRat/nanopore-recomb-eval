"""Manifest normalization and within-pool consensus discovery."""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
from dataclasses import dataclass, field
from itertools import accumulate
import heapq
from multiprocessing import Pool

import numpy as np
from Bio import SeqIO

from . import audit
from .io_preprocess import FastqRead, kmers, revcomp, reverse_read


@dataclass(frozen=True)
class FragmentSpec:
    slot_idx: int
    frag_id: str
    seq: bytes
    member_constructs: tuple[int, ...]


@dataclass(frozen=True)
class ConstructRef:
    construct_id: str
    full_seq: bytes
    fragments: tuple[bytes, ...]
    split_coords: tuple[tuple[int, int], ...]
    is_parental: bool = True
    status: str = "parental"
    in_frame: bool | None = None
    metadata: dict = field(default_factory=dict)


@dataclass
class ReferenceSet:
    mode: str
    constructs: tuple[ConstructRef, ...]
    slot_unique_fragments: tuple[tuple[FragmentSpec, ...], ...]
    construct_slot_frag_idx: np.ndarray
    split_coords_norm: tuple[tuple[float, float], ...]
    filtered_clusters: tuple[dict, ...] = ()


def dna(value):
    seq = value.strip().upper().encode("ascii")
    if not seq or seq.strip(b"ACGT"):
        raise ValueError("Design sequences must contain only ACGT")
    return seq


def boundaries(points):
    if isinstance(points, str):
        return [int(x) for x in points.split(",")] if points.strip() else []
    return list(points or ())


def split(seq, points, num_fragments):
    edges = boundaries(points) or [i * len(seq) // num_fragments for i in range(1, num_fragments)]
    edges = [0, *edges, len(seq)]
    if num_fragments < 1 or any(a >= b for a, b in zip(edges, edges[1:])):
        raise ValueError(f"Invalid slot boundaries {edges} for {len(seq)} bp")
    return tuple(seq[a:b] for a, b in zip(edges, edges[1:]))


def construct(name, fragments, metadata=None):
    if not name or not all(fragments):
        raise ValueError("Empty construct name or slot")
    seq = b"".join(fragments)
    edges = [0, *accumulate(map(len, fragments))]
    return ConstructRef(
        name,
        seq,
        tuple(fragments),
        tuple(zip(edges, edges[1:])),
        in_frame=len(seq) % 3 == 0 and "*" not in audit.translate(seq)[:-1],
        metadata=metadata or {},
    )


def build_reference_set(mode, constructs, filtered=()):
    constructs = tuple(constructs)
    if not constructs or len({c.construct_id for c in constructs}) != len(constructs):
        raise ValueError("Manifest requires unique nonempty construct IDs")
    m = len(constructs[0].fragments)
    if any(len(c.fragments) != m for c in constructs):
        raise ValueError("Constructs have different slot counts")
    indices = np.zeros((len(constructs), m), dtype=int)
    slots = []
    for j in range(m):
        members = defaultdict(list)
        for i, c in enumerate(constructs):
            members[c.fragments[j]].append(i)
        fragments = []
        for u, (seq, ids) in enumerate(members.items()):
            indices[ids, j] = u
            fragments.append(FragmentSpec(j, f"S{j + 1}F{u + 1}", seq, tuple(ids)))
        slots.append(tuple(fragments))
    coords = np.median([np.asarray(c.split_coords) / len(c.full_seq) for c in constructs], axis=0)
    return ReferenceSet(
        mode, constructs, tuple(slots), indices, tuple(map(tuple, coords)), tuple(filtered)
    )


def load_design_manifest(path, split_points=None, num_fragments=5):
    constructs = []
    with open(path, encoding="utf-8-sig", newline="") as handle:
        first = handle.readline()
        handle.seek(0)
        if first.startswith(">"):
            for record in SeqIO.parse(handle, "fasta"):
                constructs.append(
                    construct(record.id, split(dna(str(record.seq)), split_points, num_fragments))
                )
        else:
            reader = csv.DictReader(handle, delimiter="\t" if "\t" in first else ",")
            fields = set(reader.fieldnames or ())
            if {"construct_id", "fragment_index", "fragment_seq"} <= fields:
                groups = defaultdict(list)
                for row in reader:
                    groups[row["construct_id"].strip()].append(
                        (
                            int(row["fragment_index"]),
                            dna(row["fragment_seq"]),
                            int(row.get("overlap_bp") or 0),
                        )
                    )
                for name, rows in groups.items():
                    rows.sort()
                    base = rows[0][0]
                    cores, raw = [], []
                    for j, (index, seq, overlap) in enumerate(rows):
                        if base not in (0, 1) or index != base + j:
                            raise ValueError(f"{name}: duplicate or missing fragment index")
                        if (
                            overlap < 0
                            or overlap >= len(seq)
                            or (overlap and (not j or not raw[-1].endswith(seq[:overlap])))
                        ):
                            raise ValueError(f"{name}: invalid overlap at fragment {index}")
                        cores.append(seq[overlap:])
                        raw.append(seq)
                    constructs.append(
                        construct(name, cores, {"raw_fragment_seq": [s.decode() for s in raw]})
                    )
            elif {"construct_id", "full_seq"} <= fields:
                for row in reader:
                    seq = dna(row["full_seq"])
                    points = row.get("split_points") or split_points
                    constructs.append(
                        construct(row["construct_id"].strip(), split(seq, points, num_fragments))
                    )
            else:
                raise ValueError("Unrecognized design manifest header")
    return build_reference_set("design", constructs)


class _Serial:
    imap = staticmethod(map)


def polish(reads, limit=300):
    selected = sorted(reads, key=lambda r: -r.q_mean)[:limit]
    return audit.consensus(_Serial(), selected)[0]


def seed_groups(reads):
    groups, word_counts, directional, representatives = [], [], [], defaultdict(list)
    for read in reads:
        seq = read.sequence
        words = audit.canonical_kmers(seq)
        overlaps = Counter(i for word in words for i in representatives.get(word, ()))
        best, similarity = None, 0.0
        for i, overlap in overlaps.items():
            seed = groups[i][0]
            if abs(len(seed.sequence) - len(seq)) > 35:
                continue
            score = overlap / (len(words) + word_counts[i] - overlap)
            if score > similarity:
                best, similarity = i, score
        if similarity >= 0.40:
            reverse = reverse_read(read)
            if len(kmers(reverse.sequence) & directional[best]) > len(
                kmers(seq) & directional[best]
            ):
                read = reverse
            groups[best].append(read)
        elif len(groups) < 400:
            for word in words:
                representatives[word].append(len(groups))
            directional.append(kmers(seq))
            word_counts.append(len(words))
            groups.append([read])
    return sorted(groups, key=len, reverse=True)


def _mosaic(seq, parents, higher):
    if len(parents) < 2:
        return None
    read = FastqRead("", seq, b"I" * len(seq), 40)
    single = min(audit.edit_distance(p[1], seq) for p in higher)
    threshold = min(int(0.025 * len(seq)), single - 10)
    if threshold < 0:
        return None
    profiles, mappings = [], []
    for _, parent, _ in parents:
        profiles.append(audit.cumulative_alignment_edits(parent, read))
        x, y = audit.global_aligner().align(parent, seq)[0].coordinates
        mappings.append(np.rint(np.interp(np.arange(len(seq) + 1), y, x)).astype(int))
    for i, (left, a, _) in enumerate(parents):
        for j, (right, b, _) in enumerate(parents):
            if i == j:
                continue
            costs = (profiles[i] + profiles[j][-1] - profiles[j])[1:-1]
            cut = int(np.argmin(costs)) + 1
            if costs[cut - 1] <= threshold:
                mosaic = a[: mappings[i][cut]] + b[mappings[j][cut] :]
                distance = audit.edit_distance(seq, mosaic)
                if distance <= single - 10 and distance <= 0.025 * max(len(seq), len(mosaic)):
                    return dict(
                        left=left, right=right, cut=cut, edits=distance, single_edits=single
                    )
    return None


def _merge_consensuses(groups):
    while True:
        retained = []
        indexed = []
        for seq, members in groups:
            words = kmers(seq)
            reverse_words = kmers(revcomp(seq))
            for i, ((other, other_members), other_words) in enumerate(zip(retained, indexed)):
                forward = len(words & other_words)
                reverse = len(reverse_words & other_words)
                tolerance = 0.03 * max(len(seq), len(other))
                if (
                    audit.kmer_edit_bound(
                        seq, other, len(words), len(other_words), max(forward, reverse)
                    )
                    > tolerance
                ):
                    continue
                flip = reverse > forward
                if audit.edit_distance(revcomp(seq) if flip else seq, other) <= tolerance:
                    other_members.extend([reverse_read(r) for r in members] if flip else members)
                    consensus = polish(other_members)
                    retained[i] = consensus, other_members
                    indexed[i] = kmers(consensus)
                    break
            else:
                retained.append((seq, members))
                indexed.append(words)
        if len(retained) == len(groups):
            return retained
        groups = sorted(retained, key=lambda item: -len(item[1]))


def _orient_catalog(catalog):
    """Use shared directional sequence to orient connected, unanchored parents."""
    words = [kmers(seq) for _, seq, _ in catalog]
    edges = defaultdict(list)
    for i, (_, seq, _) in enumerate(catalog):
        reverse = kmers(revcomp(seq))
        for j in range(i):
            margin = len(words[i] & words[j]) - len(reverse & words[j])
            if abs(margin) >= 5:
                edges[i].append((-abs(margin), j, margin < 0))
                edges[j].append((-abs(margin), i, margin < 0))
    flips = {}
    for root in range(len(catalog)):
        if root in flips:
            continue
        queue = [(0, root, False)]
        while queue:
            _, i, flip = heapq.heappop(queue)
            if i in flips:
                continue
            flips[i] = flip
            for priority, j, opposite in edges[i]:
                if j not in flips:
                    heapq.heappush(queue, (priority, j, flip != opposite))
    return [
        (name, revcomp(seq) if flips[i] else seq, n) for i, (name, seq, n) in enumerate(catalog)
    ]


def discover_denovo_references(
    reads, num_fragments=5, split_points=None, workers=1, *, unanchored=False
):
    ranked = sorted(reads, key=lambda r: -r.q_mean)[:6000]
    if not ranked:
        raise ValueError("No full-length reads for reference discovery")
    high = [r for r in ranked if r.q_mean >= 17.5]
    groups = seed_groups(high if len(high) >= 500 else ranked)
    major = [g for g in groups if len(g) >= 15] or groups[:1]
    if workers > 1 and len(major) > 1:
        with Pool(min(workers, len(major))) as pool:
            seqs = pool.map(polish, [g[:300] for g in major])
    else:
        seqs = [polish(g) for g in major]
    merged = _merge_consensuses(list(zip(seqs, major)))
    catalog = [
        (f"C{i + 1:03d}", seq, len(group))
        for i, (seq, group) in enumerate(sorted(merged, key=lambda x: -len(x[1])))
    ]
    if unanchored:
        catalog = _orient_catalog(catalog)
    lengths = Counter()
    for _, seq, n in catalog:
        lengths[len(seq)] += n
    mode = lengths.most_common(1)[0][0]
    retained, filtered = [], []
    for name, seq, n in catalog:
        status = "structural_defect_cluster" if abs(len(seq) - mode) > 60 else None
        higher = [p for p in retained if p[2] > n]
        eligible = [p for p in higher if p[2] >= max(2 * n, 30)]
        mosaic = None if status else _mosaic(seq, eligible, higher)
        if mosaic:
            status = "suspected_chimeric_cluster"
        if status:
            filtered.append(
                dict(
                    construct_id=name,
                    sequence=seq.decode(),
                    support=n,
                    status=status,
                    is_parental=False,
                    mosaic=mosaic,
                )
            )
        else:
            retained.append((name, seq, n))
    points = boundaries(split_points)
    if points:
        split(b"A" * mode, points, num_fragments)
    constructs = []
    for name, seq, n in retained:
        scaled = []
        for j, x in enumerate(points):
            low = scaled[-1] + 1 if scaled else 1
            high = len(seq) - (len(points) - j)
            if high < low:
                raise ValueError(f"Too many slot boundaries for {name}")
            scaled.append(max(low, min(high, round(x * len(seq) / mode))))
        constructs.append(construct(name, split(seq, scaled, num_fragments), {"support": n}))
    return build_reference_set("denovo", constructs, filtered)
