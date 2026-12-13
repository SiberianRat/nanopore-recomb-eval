"""Create synthetic FASTQ and separate, conditional event truth for mosaic_study."""

import hashlib
import itertools
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from recomb_eval import audit
from recomb_eval.io_preprocess import iter_fastq, revcomp
from recomb_eval.reference import load_design_manifest


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical(seq):
    return digest(min(seq, revcomp(seq)))


def is_excluded(seq, hashes):
    """Accept historical hashes in either orientation, including canonical hashes."""
    return digest(seq) in hashes or digest(revcomp(seq)) in hashes


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8")


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def excluded(paths):
    hashes = set()
    for path in paths:
        for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            value = json.loads(line)["clean_hash"] if line.startswith("{") else line.strip()
            if len(value) == 64 and all(c in "0123456789abcdef" for c in value.lower()):
                hashes.add(value.lower())
            elif value and set(value.upper()) <= set("ACGTN"):
                hashes.add(canonical(value.upper().encode()))
            else:
                raise ValueError("Expected canonical SHA256, clean DNA, or truth JSONL")
    return hashes


def clusters(refs, fraction):
    """Single-linkage components, including reverse-complement near neighbours."""
    groups = []
    for ref in sorted(refs, key=lambda r: r.construct_id):
        joined = [ref]
        other = []
        for group in groups:
            if any(min(audit.edit_distance(s, r.full_seq)
                       for s in (ref.full_seq, revcomp(ref.full_seq)))
                   <= fraction * max(len(ref.full_seq), len(r.full_seq)) for r in group):
                joined.extend(group)
            else:
                other.append(group)
        groups = other + [joined]
    return groups


def hp(seq, i):
    return seq[max(0, i-1):i+2].count(seq[i:i+1]) >= 2


def empirical(path, refs, limit):
    """Resample aligned (quality, operation) observations from known intact controls."""
    if not path:
        return {}, {}
    profile = defaultdict(list)
    counts = Counter()
    aligner = audit.global_aligner()
    for read in itertools.islice(iter_fastq(path), limit):
        options = [(audit.edit_distance(query, r.full_seq), i, flip)
                   for i, r in enumerate(refs)
                   for flip, query in enumerate((read.sequence, revcomp(read.sequence)))]
        distance, i, flip = min(options)
        target = refs[i].full_seq
        if distance > 0.08 * len(target):
            counts["rejected"] += 1
            continue
        counts["accepted"] += 1
        query = revcomp(read.sequence) if flip else read.sequence
        qual = read.quality[::-1] if flip else read.quality
        x, y = aligner.align(target, query)[0].coordinates
        for a, b, c, d in zip(x, x[1:], y, y[1:]):
            a, b, c, d = map(int, (a, b, c, d))
            for j in range(max(b-a, d-c)):
                i = min(a+j if b > a else a, len(target)-1)
                k = min(c+j if d > c else c, len(query)-1)
                op = ("I" if b == a else "D" if d == c else
                      "M" if target[i] == query[k] else "X")
                profile[hp(target, i)].append((op, qual[k]))
                counts[op] += 1
    if not counts["accepted"]:
        raise ValueError("No near-full intact empirical controls passed the edit filter")
    return profile, dict(counts)


def corrupt(seq, mode, profile, rng):
    query, qual, cuts = bytearray(), bytearray(), [0]
    edits = Counter()
    for i, base in enumerate(seq):
        context = hp(seq, i)
        pool = profile.get(context) or profile.get(not context)
        if mode == "empirical":
            op, q = rng.choice(pool)
        else:
            q = {"clean": 40, "high": 24, "low": 12}[mode]
            p = 0 if mode == "clean" else 10 ** (-q / 10) * (2 if context else 1)
            op = rng.choice("XXIIDDD" if context else "XXXID") if rng.random() < p else "M"
            q += 33
        if op != "M":
            edits[op] += 1
            edits["homopolymer_edits"] += int(context)
        if op == "I":
            query.append(base if context else rng.choice(b"ACGT"))
            qual.append(q)
        if op != "D":
            query.append(rng.choice(bytes(x for x in b"ACGT" if x != base)) if op == "X" else base)
            qual.append(q)
        cuts.append(len(query))
    return bytes(query), bytes(qual), cuts, dict(edits)


def native_type(ref, p):
    for i, (a, b) in enumerate(ref.split_coords):
        if a == p and a:
            return "J", i
        if a < p < b:
            return "I", i
    return "U", -1


def template(donors, pattern, kind, loss, rng):
    slots = sorted(rng.sample(range(1, 15), len(pattern)))
    starts, ends, seams = [0], [], []
    for j, (slot, typ) in enumerate(zip(slots, pattern)):
        fraction = rng.uniform(.2, .8)
        pair = []
        for ref in donors[j:j+2]:
            a, b = ref.split_coords[slot]
            if typ == "I" and b-a < 2:
                return None
            pair.append(a if typ == "J" else a + max(1, min(b-a-1, int((b-a)*fraction))))
        ends.append(pair[0])
        starts.append(pair[1])
        seams.append(pair)
    ends.append(len(donors[-1].full_seq))
    parts = [ref.full_seq[a:b] for ref, a, b in zip(donors, starts, ends)]
    if not all(parts):
        return None
    seq = b"".join(parts)
    cuts = list(itertools.accumulate(map(len, parts)))[:-1]
    n = len(seq)
    size = min(max(2, n//12), n//3)
    loss_span = None
    if kind == "multi_deletion":
        anchor = min(40, n//6)
        if len(donors) != 1 or not size or n-2*anchor <= 2*size:
            return None
        p = rng.randint(anchor, n-anchor-2*size-1)
        q = rng.randint(p+size+1, n-anchor-size)
        return seq[:p] + seq[p+size:q] + seq[q+size:], [], [(p, p+size), (q, q+size)]
    if kind == "deletion" or loss != "none":
        anchor = min(40, n//6)
        first, last = anchor, n-size-anchor
        if first > last:
            return None
        if loss == "near":
            seam = rng.choice(cuts)
            first, last = max(first, seam-size+1), min(last, seam-1)
            if first > last:
                return None
            p = rng.randint(first, last)
        elif cuts:
            # Positive distance separates the entire deleted interval from every seam.
            distances = [(min(max(v-q, q-(v+size)) for q in cuts), v)
                         for v in range(first, last+1)]
            best = max(distance for distance, _ in distances)
            if best <= 0:
                return None
            p = rng.choice([v for distance, v in distances if distance == best])
        else:
            p = rng.randint(first, last)
        loss_span = (p, p+size)
    events = []
    for j, (q, (x, y)) in enumerate(zip(cuts, seams)):
        left, right = donors[j:j+2]
        lo = hi = 0
        while x+lo > 0 and y+lo > 0 and left.full_seq[x+lo-1] == right.full_seq[y+lo-1]:
            lo -= 1
        while (x+hi < len(left.full_seq) and y+hi < len(right.full_seq)
               and left.full_seq[x+hi] == right.full_seq[y+hi]):
            hi += 1
        # Retain at least one base in each generating segment.
        lo, hi = max(lo, 1-len(parts[j])), min(hi, len(parts[j+1])-1)
        classes = set()
        for k in range(lo, hi+1):
            a, b = native_type(left, x+k), native_type(right, y+k)
            classes.add(a[0] if a == b else "U")
        label = {frozenset("J"): "junction_only", frozenset("I"): "interior_only",
                 frozenset("JI"): "junction_or_interior"}.get(frozenset(classes),
                                                               "insufficient_evidence")
        events.append(dict(index=j+1, left=left.construct_id, right=right.construct_id,
                           native=[x, y], slot=slots[j]+1, generating_type=pattern[j],
                           clean_cut=q, equivalent_clean=[q+lo, q+hi], location=label))
    for j, e in enumerate(events):
        a, b = e["equivalent_clean"]
        overlap = ((j and events[j-1]["equivalent_clean"][1] >= a)
                   or (j+1 < len(events) and events[j+1]["equivalent_clean"][0] <= b))
        if overlap or (loss_span and a <= loss_span[1] and b >= loss_span[0]):
            e["location"] = "insufficient_evidence"
    if loss_span:
        a, b = loss_span
        seq = seq[:a] + seq[b:]
    if kind == "truncated":
        seq = seq[:rng.randint(max(1, n//3), max(1, 2*n//3))]
    elif kind == "concatemer":
        seq += seq
    elif kind == "outside":
        seq = bytes(rng.choices(b"ACGT", k=n))
    return seq, events, loss_span


def intervals(points):
    result = []
    for q in sorted(set(points)):
        if result and q == result[-1][1]+1:
            result[-1][1] = q
        else:
            result.append([q, q])
    return result


def cases():
    for kind in ("intact", "deletion", "truncated", "concatemer", "outside"):
        yield kind, "", "none", False
    yield "multi_deletion", "", "multiple", False
    for n in (1, 2, 3):
        for i, letters in enumerate(itertools.product("JI", repeat=n)):
            for j, loss in enumerate(("none", "remote", "near")):
                yield "switch", "".join(letters), loss, (i+j) % 2 == 0


def generate(args):
    refs = load_design_manifest(args.manifest, num_fragments=15,
                                split_points=args.split_points).constructs
    if any(len(r.fragments) != 15 for r in refs):
        raise ValueError("Expected exactly 15 ordered fragments per parent")
    if not 0 <= args.cluster_distance < 1 or min(args.blocks, args.rounds, args.replicas, args.empirical_limit) < 1:
        raise ValueError("Invalid cluster distance, blocks, rounds or replicas")
    groups = clusters(refs, args.cluster_distance)
    rng = random.Random(args.seed)
    rng.shuffle(groups)
    if len(groups) < 4:
        raise ValueError("Disjoint two-parent training and blind panels require four clusters")
    aliases = {r.construct_id: sorted(t.construct_id for t in refs if t.full_seq == r.full_seq)
               for r in refs}
    parental = {canonical(r.full_seq) for r in refs}
    deny = excluded(args.exclude)
    reuse = getattr(args, "reuse_intact_controls", False)
    used = set()
    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=False)
    if args.train_empirical and args.blind_empirical:
        if file_hash(args.train_empirical) == file_hash(args.blind_empirical):
            raise ValueError("Supply separate empirical control batches")
    metadata = dict(manifest=file_hash(args.manifest), seed=args.seed, aliases=aliases,
                    reuse_intact_controls=reuse,
                    historical_hashes=len(deny), cluster_distance=args.cluster_distance,
                    split_points=args.split_points, rounds=args.rounds, replicas=args.replicas,
                    block_limit=args.blocks, empirical_limit=args.empirical_limit,
                    exclude_files=[file_hash(p) for p in args.exclude], splits={})
    for split, half, control in (("train", groups[::2], args.train_empirical),
                                 ("blind", groups[1::2], args.blind_empirical)):
        folder = root / split
        folder.mkdir()
        # Independent blocks never reuse a parental cluster. Balance the last block.
        k = max(1, len(half)//3)
        blocks = [half[i::k] for i in range(min(k, args.blocks))]
        profile, counts = empirical(control, [r for g in half for r in g],
                                    args.empirical_limit)
        modes = ["clean", "high", "low"] + (["empirical"] if profile else [])
        records, owners, skipped = [], {}, Counter()
        for block_id, block in enumerate(blocks):
            family = f"{split}-{block_id}"
            for rep in range(args.rounds):
                for i, (kind, pattern, loss, back) in enumerate(cases()):
                    result = None
                    for attempt in range(32):
                        picked = [rng.choice(g) for g in rng.sample(block, len(block))]
                        a, b = picked[:2]
                        c = a if back or len(picked) < 3 else picked[2]
                        donors = [a, b, c, b if c != a else picked[-1]][:len(pattern)+1]
                        result = template(donors, pattern, kind, loss, rng)
                        if result:
                            h = canonical(result[0])
                            historical = is_excluded(result[0], deny)
                            if h in used or (historical and not (reuse and kind == "intact")):
                                continue
                            if owners.get(h, block_id) == block_id:
                                break
                            skipped["cross_block_draw"] += 1
                    else:
                        skipped[kind] += 1
                        continue
                    seq, events, loss_span = result
                    owners[h] = block_id
                    for replica in range(args.replicas):
                        mode = modes[(i+rep+replica+block_id) % len(modes)]
                        query, quality, projection, errors = corrupt(seq, mode, profile, rng)
                        if not query:
                            skipped["empty_read"] += 1
                            continue
                        flip = bool(rng.getrandbits(1))
                        row_events = []
                        for e in events:
                            def project(v):
                                if loss_span:
                                    x, y = loss_span
                                    v -= min(max(v-x, 0), y-x)
                                return projection[v]
                            lo, hi = e["equivalent_clean"]
                            positions = intervals(project(v) for v in range(lo, hi+1))
                            q = project(e["clean_cut"])
                            row_events.append(dict(e, cut=q, raw_cut=len(query)-q if flip else q,
                                                   equivalent_oriented=positions))
                        rid = f"r{rng.getrandbits(128):032x}"
                        truth = dict(id=rid, split=split, block=family, kind=kind, pattern=pattern,
                                     donors=[r.construct_id for r in donors], loss=loss,
                                     deletion=loss_span, strand="-" if flip else "+", error=mode,
                                     edits=errors, length=len(query), clean_hash=h, events=row_events,
                                     equals_panel_parent=h in parental)
                        truth["reused_intact_control"] = historical
                        if kind == "multi_deletion":
                            truth["deletions"] = loss_span
                            truth["deletion"] = None
                        records.append((truth, revcomp(query) if flip else query,
                                        quality[::-1] if flip else quality))
        if not records:
            raise ValueError(f"No eligible templates for {split}")
        rng.shuffle(records)
        with (folder/"reads.fastq").open("wb") as fq, (folder/"truth.jsonl").open(
                "w", encoding="utf-8") as labels:
            for truth, query, quality in records:
                fq.write(b"@" + truth["id"].encode() + b"\n" + query + b"\n+\n" + quality + b"\n")
                labels.write(json.dumps(truth, allow_nan=False) + "\n")
        used.update(owners)
        metadata["splits"][split] = dict(blocks=[[[r.construct_id for r in g] for g in b]
                                                  for b in blocks], reads=len(records),
                                         reused_intact_reads=sum(t["reused_intact_control"] for t, _, _ in records),
                                         unique_clean=len(owners), skipped=dict(skipped),
                                         empirical_counts=counts,
                                         empirical_hash=file_hash(control) if control else None,
                                         fastq=file_hash(folder/"reads.fastq"),
                                         truth=file_hash(folder/"truth.jsonl"))
    dump(root/"study.json", metadata)
