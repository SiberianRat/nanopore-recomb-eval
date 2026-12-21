"""Empirical background fitting and exploratory ranking for oriented core reads."""
import argparse
import gzip
import hashlib
import json
import math
import os
import re
import tempfile
from itertools import zip_longest
from pathlib import Path

import edlib

from .bp_pipeline_v3 import _fragment_count
from .io_preprocess import iter_fastq
from .reference import load_design_manifest

BASES = "ACGT"
COMP = str.maketrans("ACGTN", "TGCAN")
OPS = re.compile(r"([1-9][0-9]*)([=XMID])")
VERSION = 1


def digest(data):
    return hashlib.sha256(data).hexdigest()


def references(path):
    constructs = load_design_manifest(path, num_fragments=_fragment_count(path)).constructs
    refs = {}
    for c in constructs:
        if c.construct_id in refs:
            raise ValueError("duplicate construct ID")
        refs[c.construct_id] = b"".join(c.fragments)
    return refs


def fingerprint(refs):
    h = hashlib.sha256()
    for name in sorted(refs):
        for field in (name.encode(), refs[name]):
            h.update(len(field).to_bytes(8, "big"))
            h.update(field)
    return h.hexdigest()


def rows(args):
    strands = {}
    with args.strands.open(encoding="utf-8") as stream:
        for line in stream:
            rid, strand = line.rstrip("\r\n").split("\t")
            if not rid or strand not in ("+", "-") or rid in strands:
                raise ValueError("invalid or duplicate strand entry")
            strands[rid] = strand
    opener = gzip.open if args.reports.suffix == ".gz" else open
    with opener(args.reports, "rt", encoding="utf-8") as stream:
        for read, line in zip_longest(iter_fastq(args.fastq), stream):
            if read is None or line is None:
                raise ValueError("FASTQ/report length mismatch")
            report = json.loads(line)
            rid = read.read_id
            if report["id"] != rid or rid not in strands:
                raise ValueError("missing, duplicate or mismatched read ID")
            snv = report["snv"]
            if not isinstance(snv, dict) or type(snv["eligible"]) is not bool:
                raise ValueError("invalid snv object")
            if snv["parent"] is not None and not isinstance(snv["parent"], str):
                raise ValueError("invalid snv parent")
            seq = read.sequence.decode("ascii").upper()
            if len(seq) != len(read.quality) or any(q < 33 or q > 126 for q in read.quality):
                raise ValueError("invalid FASTQ quality")
            yield rid, seq, read.quality, report, int(strands.pop(rid) == "-")
    if strands:
        raise ValueError("extra strand entries")


def status(report, refs, fitting):
    snv, decision = report["snv"], report["decision"]
    source, call, parent = decision["source"], decision["call"], snv["parent"]
    if snv["eligible"] and parent is not None and parent not in refs:
        raise ValueError(f"eligible parent absent from reference: {parent!r}")
    if source not in (("single",) if fitting else ("single", "uncertain")):
        return "skipped_source"
    if call is None or str(call).lower() in {"deletion", "del", "unknown", "cross"}:
        return "skipped_call"
    if call in ("D", "U"):
        return "skipped_call"
    if not snv["eligible"]:
        return "ineligible"
    return "ok" if parent in refs else "missing_parent"


def aligned(seq, ref, quality):
    path = edlib.align(seq, ref, mode="NW", task="path").get("cigar") or ""
    i = j = end = 0
    for op in OPS.finditer(path):
        n, kind = int(op[1]), op[2]
        if op.start() != end:
            raise ValueError("malformed alignment path")
        i += n if kind != "D" else 0
        j += n if kind != "I" else 0
        end = op.end()
    if not path or end != len(path) or (i, j) != (len(seq), len(ref)):
        return
    i = j = 0
    for op in OPS.finditer(path):
        n, kind = int(op[1]), op[2]
        if kind not in "ID":
            for k in range(n):
                if seq[i+k] in BASES and ref[j+k] in BASES:
                    yield j+k, seq[i+k], quality[i+k]-33
        i += n if kind != "D" else 0
        j += n if kind != "I" else 0


def levels(ref, pos, alt, q, minus):
    start = 5 + 3 * ((min(40, max(5, q)) - 5) // 3)
    trip = ("N" if pos == 0 else ref[pos-1]) + ref[pos] + (ref[pos+1:pos+2] or "N")
    trip = "".join(b if b in BASES else "N" for b in trip)
    if minus:
        trip, alt = trip[::-1].translate(COMP), alt.translate(COMP)
    key = str(start)
    return (key, key + trip[1], key + trip), BASES.index(alt)+1, 10**(-(start+1)/10)/3


def tally(counts, allele):
    counts[0] += 1
    if allele:
        counts[allele] += 1


def shared(pair):
    return min(s[0] for s in pair) >= 30 and any(
        all(s[a] >= 3 and 50*s[a] >= s[0] for s in pair) for a in range(1, 5)
    )


def fit(args, refs, out):
    sites, bg, ids, seqs = {}, {}, set(), set()
    for learning in (False, True):
        used = set()
        for rid, seq, qual, report, minus in rows(args):
            token = digest(seq.encode())
            if not learning:
                ids.add(digest(rid.encode()))
                seqs.add(token)
            if status(report, refs, True) != "ok" or token in used:
                continue
            used.add(token)
            parent = report["snv"]["parent"]
            ref = refs[parent]
            table = sites.setdefault(parent, {})
            for pos, alt, q in aligned(seq, ref, qual):
                key = str(pos)
                if not learning:
                    if key not in table:
                        table[key] = [[0]*5, [0]*5]
                    tally(table[key][minus], BASES.index(alt)+1 if alt != ref[pos] else 0)
                elif not shared(table[key]):
                    keys, a, _ = levels(ref, pos, alt, q, minus)
                    for k in keys:
                        tally(bg.setdefault(k, [0]*5), a if alt != ref[pos] else 0)
    if not bg:
        raise ValueError("empty training background after filtering")
    json.dump(dict(version=VERSION, reference=args.fingerprint, ids=sorted(ids),
                   sequences=sorted(seqs), sites=sites, background=bg), out, allow_nan=False)


def scores(report, seq, qual, ref, minus, model):
    candidates = report["reranked"]
    if not isinstance(candidates, list):
        raise ValueError("invalid reranked array")
    result, by_pos = [], {}
    for item in candidates:
        pos, alt, lr = item["pos"], item["alt"], item["log_lr"]
        if type(pos) is not int or not 0 <= pos < len(ref) or pos in by_pos:
            raise ValueError("invalid or duplicate candidate position")
        if alt not in tuple(BASES) or ref[pos] not in BASES or alt == ref[pos]:
            raise ValueError("invalid candidate substitution")
        if type(lr) not in (int, float) or not math.isfinite(lr):
            raise ValueError("invalid log_lr")
        site = dict(pos=pos, alt=alt, q=None, log_lr=lr, context_score=lr, site_score=lr,
                    shared=False, penalty=0.0, background=None, fallback_unadjusted=True)
        pair = model["sites"].get(report["snv"]["parent"], {}).get(str(pos), [[0]*5]*2)
        site["shared"] = shared(pair)
        by_pos[pos] = site, pair
        result.append(site)
    for pos, observed, q in aligned(seq, ref, qual) if result else ():
        if pos not in by_pos:
            continue
        site, pair = by_pos[pos]
        site["q"] = q
        if observed != site["alt"]:
            continue
        keys, a, e0 = levels(ref, pos, observed, q, minus)
        pool, base, ctx = (model["background"].get(k, [0]*5) for k in keys)
        p = (sum(pool[1:])/3 + 3000*e0)/(pool[0]+3000)
        p = (base[a] + 1000*p)/(base[0]+1000)
        p = (ctx[a] + 200*p)/(ctx[0]+200)
        adjusted = site["log_lr"] + max(-3, min(3, math.log(e0/p)))
        this, other = pair[minus], pair[1-minus]
        index = BASES.index(observed)+1
        penalty = 0.0
        if not site["shared"] and min(this[0], other[0]) >= 30 and this[index] >= 4:
            ratio = ((this[index]+1)/(this[0]+100)) / ((other[index]+1)/(other[0]+100))
            penalty = max(0.0, min(3.0, math.log(ratio)))
        site.update(context_score=adjusted, site_score=adjusted-penalty, penalty=penalty,
                    background=p, fallback_unadjusted=False)
    return result


def add_ranks(sites):
    for score, field in (("log_lr", "raw_rank"), ("context_score", "context_rank"),
                         ("site_score", "site_rank")):
        ordered = sorted(sites, key=lambda site: site[score], reverse=True)
        for rank_value, site in enumerate(ordered, start=1):
            site[field] = rank_value


def rank(args, refs, out):
    model = json.loads(args.model.read_text(encoding="utf-8"))
    if type(model["version"]) is not int or model["version"] != VERSION:
        raise ValueError("unsupported model version")
    if model["reference"] != args.fingerprint:
        raise ValueError("reference fingerprint mismatch")
    ids, seqs = set(model["ids"]), set(model["sequences"])
    for rid, seq, qual, report, minus in rows(args):
        if digest(rid.encode()) in ids or digest(seq.encode()) in seqs:
            raise ValueError("training overlap")
        reason = status(report, refs, False)
        sites = []
        if reason == "ok":
            sites = scores(report, seq, qual, refs[report["snv"]["parent"]], minus, model)
        add_ranks(sites)
        row = dict(id=rid, parent=report["snv"]["parent"], exploratory=True,
                   sites=sites, status=reason)
        out.write(json.dumps(row, allow_nan=False) + "\n")


def main(argv=None):
    subs = (parser := argparse.ArgumentParser()).add_subparsers(dest="command", required=True)
    for name in ("fit", "rank"):
        sub = subs.add_parser(name)
        for flag in ("manifest", "fastq", "reports", "strands", "out"):
            sub.add_argument("--" + flag, type=Path, required=True)
        if name == "rank":
            sub.add_argument("--model", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.exists():
        raise FileExistsError(args.out)
    raw = references(args.manifest)
    args.fingerprint = fingerprint(raw)
    refs = {name: seq.decode("ascii").upper() for name, seq in raw.items()}
    tmp = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=args.out.parent, delete=False)
    try:
        with tmp:
            (fit if args.command == "fit" else rank)(args, refs, tmp)
        os.link(tmp.name, args.out)
    finally:
        Path(tmp.name).unlink()


if __name__ == "__main__":
    main()
