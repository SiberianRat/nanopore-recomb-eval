"""Audit scored breakpoint windows using observed panel-unique markers."""

import argparse
from bisect import bisect_right
from copy import deepcopy
from itertools import zip_longest
from pathlib import Path

from . import bp_window_cli as cli
from .io_preprocess import iter_fastq
from .reference import load_design_manifest

_K = 9
_DNA = b"ACGT"
_COMPLEMENT = bytes.maketrans(b"ACGTacgt", b"TGCATGCA")


class MarkerPanel:
    def __init__(self, constructs):
        self.sizes = {}
        self.unique = {}
        for ref in constructs:
            name, seq, spans = ref.construct_id, ref.full_seq, ref.split_coords
            cli._need(cli._text(name) and name not in self.sizes, "invalid or duplicate donor ID")
            cli._need(isinstance(seq, bytes) and seq, "invalid donor sequence")
            ends = []
            lo = 0
            for span in spans:
                cli._need(isinstance(span, (tuple, list)) and len(span) == 2 and all(map(cli._integer, span))
                          and span[0] == lo < span[1] <= len(seq), "invalid fragment coordinates")
                lo = span[1]
                ends.append(lo)
            cli._need(lo == len(seq), "fragment coordinates do not cover donor")
            self.sizes[name] = lo
            for pos in range(len(seq) - _K + 1):
                word = seq[pos:pos + _K].upper()
                if word.strip(_DNA):
                    continue
                if word in self.unique:
                    self.unique[word] = None
                else:
                    self.unique[word] = name, pos, bisect_right(ends, pos + _K // 2) + 1
        cli._need(self.sizes, "empty marker panel")
        self.unique = {word: hit for word, hit in self.unique.items() if hit is not None}

    def tracks(self, seq, qual, lo, hi, path):
        groups = {}
        for start in range(lo, hi - _K + 1):
            hit = self.unique.get(seq[start:start + _K])
            if hit is None or min(qual[start:start + _K]) < 33 + 6:
                continue
            donor, pos, slot = hit
            starts, slots = groups.setdefault((donor, pos - start), ([], []))
            if not starts or start >= starts[-1] + _K:
                starts.append(start)
                slots.append(slot)
        return [dict(donor=donor, offset=offset, starts=starts, outside=donor not in path, slots=slots)
                for (donor, offset), (starts, slots) in groups.items()
                if len(starts) >= 3]


def _backstep(tracks):
    markers = sorted((start, track["donor"], slot, track["outside"])
                     for track in tracks
                     for start, slot in zip(track["starts"], track["slots"]))
    previous = {}
    i = 0
    result = 0
    for start, donor, slot, outside in markers:
        while i < len(markers) and markers[i][0] + _K <= start:
            _, other, prior_slot, off_path = markers[i]
            key = other, off_path
            previous[key] = max(previous.get(key, 0), prior_slot)
            i += 1
        for (other, off_path), highest in previous.items():
            if other != donor and (off_path or outside):
                result = max(result, highest - slot)
    return result


def _confidence(item, domain):
    confidence = item.get("confidence")
    if item["status"] != "candidate":
        cli._need("confidence" not in item, "confidence on skipped event")
        return
    cli._need(isinstance(confidence, dict) and confidence.get("domain") == domain, "invalid confidence domain")
    for key in ("p_exact", "p_cover"):
        cli._need(key in confidence, f"missing confidence {key}")
        p = confidence[key]
        cli._need(p is None or type(p) in (int, float) and 0 <= p <= 1, f"invalid confidence {key}")
    exact, cover = confidence["p_exact"], confidence["p_cover"]
    cli._need(exact is None or cover is not None and exact <= cover, "inconsistent confidence probabilities")


def review(panel, base, read, scored):
    rid = read.read_id.decode() if isinstance(read.read_id, bytes) else read.read_id
    cli._need(rid == base["id"], f"FASTQ/base ID mismatch at {rid!r}")
    seq, qual = read.sequence, read.quality
    n = len(seq)
    cli._need(isinstance(seq, bytes) and isinstance(qual, bytes) and len(qual) == n
              and all(33 <= q <= 126 for q in qual), "invalid FASTQ sequence or quality")
    for key in ("length", "read_length"):
        if key in base:
            cli._need(cli._integer(base[key]) and base[key] == n, "base/FASTQ length mismatch")
    cli._check(base, scored, size=n, sizes=panel.sizes)
    rescue = base.get("rescue")
    cli._need(rescue is None or isinstance(rescue, dict), "invalid rescue record")
    rescued = cli._rescued(base)
    for item in scored["events"]:
        _confidence(item, "rescue" if rescued else "standard")
    result = deepcopy(scored)
    if base["state"] != "D" or not base["events"]:
        result["order_review"] = dict(status="not_applicable")
        return result
    strand = base.get("strand")
    cli._need(strand in ("+", "-"), "invalid review strand")
    path = set()
    for event in base["events"]:
        for side in ("left", "right"):
            name = event.get(side)
            cli._need(cli._text(name) and name in panel.sizes, "unknown path donor")
            path.add(name)
    lo, hi = 0, n
    if rescued:
        window = rescue.get("window")
        cli._need(cli._pair(window) and 0 <= window[0] < window[1] <= n, "invalid oriented rescue window")
        lo, hi = window
    if strand == "-":
        seq = seq.translate(_COMPLEMENT)[::-1]
        qual = qual[::-1]
    tracks = panel.tracks(seq.upper(), qual, lo, hi, path)
    flagged = any(track["outside"] for track in tracks)
    result["order_review"] = dict(status="out_of_path" if flagged else "no_flag",
                                  tracks=tracks, max_backstep=_backstep(tracks))
    if flagged:
        for item in result["events"]:
            if item["status"] == "candidate":
                item["confidence"].update(p_exact=None, p_cover=None, order_abstained=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "fastq", "base", "scored", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args(argv)
    design = load_design_manifest(args.manifest, num_fragments=15, split_points=None)
    panel = MarkerPanel(design.constructs)
    with cli._open(args.base, "rt") as base, cli._open(args.scored, "rt") as scored, cli._out(args.out) as write:
        for parent, read, side in zip_longest(cli._rows(base), iter_fastq(args.fastq), cli._rows(scored)):
            cli._need(all(x is not None for x in (parent, read, side)), "FASTQ, base and scored counts differ")
            write(review(panel, parent, read, side))


if __name__ == "__main__":
    main()
