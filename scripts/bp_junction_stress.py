"""Generate paired low/high reads from single switches near known blind-panel junctions."""

import argparse
import random
from pathlib import Path

import bp_generate as gen


SHIFTS = (-5, -4, -3, -2, -1, 1, 2, 3, 4, 5)


def shifted_template(left, right, boundary, shift):
    """Shift both native cuts from the junction following one-based slot `boundary`."""
    slot = boundary - 1 if shift < 0 else boundary
    cuts = []
    for donor in (left, right):
        start, end = donor.split_coords[slot]
        cut = donor.split_coords[boundary][0] + shift
        if not start < cut < end:
            return None
        cuts.append(cut)
    x, y = cuts
    a, b = left.full_seq, right.full_seq
    lo = hi = 0
    # Every equivalent cut must retain a nonempty left prefix and right suffix.
    while x + lo > 1 and y + lo > 0 and a[x + lo - 1] == b[y + lo - 1]:
        lo -= 1
    while (x + hi < len(a) and y + hi < len(b) - 1
           and a[x + hi] == b[y + hi]):
        hi += 1

    junction = any(
        lo <= p - x <= hi and p - x == q - y
        for (p, _), (q, _) in zip(left.split_coords[1:], right.split_coords[1:])
    )
    event = dict(
        index=1, left=left.construct_id, right=right.construct_id, generating_type="I",
        native=cuts, slot=slot + 1, clean_cut=x,
        equivalent_clean=[x + lo, x + hi],
        location="junction_or_interior" if junction else "interior_only",
        signed_offset=shift, boundary_index=boundary,
    )
    return a[:x] + b[y:], event


def draw_candidate(groups, condition, shift, rng):
    first, second = rng.sample(groups, 2)
    left, right = rng.choice(first), rng.choice(second)
    boundary = rng.randint(1, 14)
    result = shifted_template(left, right, boundary, shift)
    if result is None:
        return None
    original, event = result
    spans = gen.positive_losses(len(original), [event["clean_cut"]], condition, rng)
    if spans is None:
        return None
    seq = original
    for start, end in reversed(spans):
        seq = seq[:start] + seq[end:]
    return original, (seq, [left, right], [event], spans, "switch")


def generate(args):
    if args.per < 1 or args.per % len(SHIFTS):
        raise ValueError("--per must be a positive multiple of 10")
    refs = gen.load_design_manifest(args.manifest, num_fragments=15).constructs
    if len(refs) != 52 or len({r.construct_id for r in refs}) != 52:
        raise ValueError("Expected 52 uniquely named constructs")
    if any(len(r.fragments) != 15 or len(r.split_coords) != 15 for r in refs):
        raise ValueError("Expected 15 ordered fragments and coordinate pairs per construct")
    rng = random.Random(args.seed)
    groups = gen.clusters(refs, 0.03)
    gen.shuffle_panel(groups, rng, args.panel_seed)
    blind = groups[1::2]
    if len(blind) < 2:
        raise ValueError("Blind split needs at least two donor clusters")

    deny = gen.read_exclusions(args.exclude)
    used = {gen.canonical(r.full_seq) for r in refs}
    modes = ["low", "high"]
    read_seed = f"{args.seed}/blind/junction-stress/reads"
    noise_rng = random.Random(read_seed)
    ids = set()
    rows = []
    schedule = []
    root = args.out
    root.mkdir(parents=True, exist_ok=False)
    for condition in gen.CONDITIONS:
        for i in range(args.per):
            shift = SHIFTS[i % len(SHIFTS)]
            for _ in range(gen.MAX_DRAWS):
                drawn = draw_candidate(blind, condition, shift, rng)
                if drawn is None:
                    continue
                original, candidate = drawn
                seq = candidate[0]
                clean_hash = gen.canonical(seq)
                original_hash = clean_hash if original == seq else gen.canonical(original)
                if (clean_hash in used or original_hash in used or gen.is_excluded(seq, deny)
                        or (original != seq and gen.is_excluded(original, deny))):
                    continue
                used.update((original_hash, clean_hash))
                rows.extend(gen.make_rows(candidate, "blind", condition, clean_hash, modes,
                                          noise_rng, ids))
                schedule.append(dict(condition=condition, signed_offset=shift, clean_hash=clean_hash))
                break
            else:
                raise ValueError(
                    f"blind: exhausted {gen.MAX_DRAWS} draws for {condition}, shift={shift:+d}, i={i}"
                )

    info = gen.write_split(root / "blind", rows, noise_rng)
    clusters = [[r.construct_id for r in group] for group in blind]
    info.update(clusters=clusters, donors=[name for group in clusters for name in group],
                unique_clean=len(schedule))
    gen.dump(root / "metadata.json", dict(
        seed=args.seed, panel_seed=args.panel_seed, read_seed=read_seed,
        manifest=gen.file_hash(args.manifest), exclude=gen.file_hash(args.exclude),
        per=args.per, neg=0, modes=modes, cluster_distance=0.03,
        schedule=schedule, splits={"blind": info},
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--exclude", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--panel-seed", required=True, type=int)
    parser.add_argument("--per", required=True, type=int)
    generate(parser.parse_args())


if __name__ == "__main__":
    main()
