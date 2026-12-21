"""Report structural identifiability for frozen competition records."""
import argparse
import gzip
import json
import os
import tempfile
from collections import Counter
from pathlib import Path

import edlib

from .bp_pipeline_v3 import _fragment_count
from .reference import load_design_manifest


def _single_rivals(template, refs):
    rivals = set()
    for name, parent in refs.items():
        delta = len(template) - len(parent)
        if abs(delta) > 1:
            continue
        distance = edlib.align(parent, template, mode="NW", task="distance", k=1)["editDistance"]
        if distance == 0:
            rivals.add((name, "single"))
        elif distance == 1:
            rivals.add((name, {-1: "single+del", 0: "single+SNV", 1: "single+ins"}[delta]))
    return rivals


def review(record, refs):
    raw_call, raw_source = record["call"], record["source"]
    call, source = raw_call, raw_source
    parents = list(record.get("parents", []))
    possible = list(record.get("possible", []))
    reasons, cache, rivals, positions = [], {}, set(), set()
    for name in parents:
        if name not in refs:
            raise ValueError(f"unknown parent {name!r}")
    for placement in record.get("compatible", []):
        names = placement["parents"]
        if not isinstance(names, list) or any(name not in refs for name in names):
            raise ValueError("invalid placement parents")
        if placement["kind"] not in ("junction", "internal"):
            continue
        if len(names) != 2:
            raise ValueError("cross placement requires two parents")
        p, q = names
        left, right = placement["left"], placement["right"]
        for coord, seq in ((left, refs[p]), (right, refs[q])):
            if type(coord) is not int or not 0 <= coord <= len(seq):
                raise ValueError("invalid native interbase coordinate")
        positions.add((p, left, q, right))
        if raw_source == "cross":
            template = refs[p][:left] + refs[q][right:]
            if template not in cache:
                cache[template] = _single_rivals(template, refs)
            rivals.update(cache[template])

    candidate = raw_call == "variant" and raw_source == "single"
    if raw_source == "cross":
        if not positions:
            reasons.append("no_cross_placement")
        if rivals:
            reasons.append("single_parent_template_rival")
            possible.extend(sorted({edit for _, edit in rivals}))
        best, single = record.get("best_ed"), record.get("best_single_ed")
        if best is None or single is None:
            reasons.append("missing_observed_gain")
        elif single - best < 2:
            reasons.append("weak_observed_gain")
        if reasons:
            source, call, parents = "uncertain", "ambiguous", []
    elif candidate:
        call = "ambiguous"
        reasons.append("read_error_or_variant")
        possible.extend(("single", "variant"))

    return dict(raw_call=raw_call, raw_source=raw_source, source=source, call=call,
                parents=parents, possible=list(dict.fromkeys(possible)), reasons=reasons,
                alternatives=[dict(parent=p, edit=e) for p, e in sorted(rivals)],
                variant_candidate=candidate, molecular_origin="unresolved",
                cross_placements=len(positions))


def run(manifest, predictions, out_dir):
    dest = Path(out_dir)
    if os.path.lexists(dest):
        raise FileExistsError(dest)
    design = load_design_manifest(manifest, num_fragments=_fragment_count(manifest))
    refs = {c.construct_id: b"".join(c.fragments) for c in design.constructs}
    seen = set()
    counts = {key: Counter() for key in ("raw_source", "raw_call", "source", "call", "reasons")}
    opener = gzip.open if str(predictions).endswith(".gz") else open
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "report"
        stage.mkdir()
        with opener(predictions, "rt", encoding="utf-8") as rows, gzip.open(
            stage / "reports.jsonl.gz", "wt", encoding="utf-8"
        ) as reports:
            for line in rows:
                row = json.loads(line)
                ident = row["id"]
                if ident in seen:
                    raise ValueError(f"duplicate prediction id {ident!r}")
                seen.add(ident)
                record = row["stages"]["full"] if "stages" in row else row
                report = review(record, refs)
                reports.write(json.dumps(dict(id=ident, **report)) + "\n")
                for key, counter in counts.items():
                    counter.update(report[key] if key == "reasons" else [report[key]])
        (stage / "summary.json").write_text(
            json.dumps(dict(rows=len(seen), **counts), indent=2) + "\n", encoding="utf-8"
        )
        if os.path.lexists(dest):
            raise FileExistsError(dest)
        stage.rename(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("--manifest", "--predictions", "--out-dir"):
        parser.add_argument(option, required=True, type=Path)
    args = parser.parse_args()
    run(args.manifest, args.predictions, args.out_dir)


if __name__ == "__main__":
    main()
