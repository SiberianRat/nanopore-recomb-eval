"""Condition a reference panel on one independently registered SNV."""
import hashlib
import json
from pathlib import Path


_BASES = frozenset("ACGT")
_FIELDS = {"parent", "pos", "alleles", "plus", "minus", "evidence", "masked_sha256"}


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate profile key {key!r}")
        result[key] = value
    return result


def _locate(refs, parent, pos):
    if not isinstance(parent, str) or parent not in refs:
        raise ValueError("unknown profile parent")
    if type(pos) is not int or pos < 1:
        raise ValueError("pos must be a positive integer")
    offset = pos - 1
    for index, fragment in enumerate(refs[parent]):
        if offset < len(fragment):
            return index, offset
        offset -= len(fragment)
    raise ValueError("pos exceeds parent core length")


def _substitute(refs, parent, site, allele):
    index, offset = site
    fragments = list(refs[parent])
    original = fragments[index]
    fragments[index] = original[:offset] + allele.encode("ascii") + original[offset + 1:]
    return {**refs, parent: tuple(fragments)}


def fingerprint(refs, parent, pos):
    masked = _substitute(refs, parent, _locate(refs, parent, pos), "N")
    panel = [[name, [part.decode("ascii") for part in masked[name]]] for name in sorted(masked)]
    data = json.dumps(panel, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(data.encode("ascii")).hexdigest()


def _support(counts, alleles):
    if not isinstance(counts, dict) or counts.keys() != _BASES:
        raise ValueError("each strand requires counts for A, C, G and T")
    if any(type(n) is not int or n < 0 for n in counts.values()):
        raise ValueError("counts must be nonnegative integers")
    total = sum(counts.values())
    winner = max(counts, key=counts.get)
    if total < 100 or winner not in alleles or 100 * counts[winner] < 99 * total:
        raise ValueError("insufficient strand support for a registered allele")
    return winner, counts[winner] / total


def condition(refs, path):
    profile = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_unique)
    if not isinstance(profile, dict) or profile.keys() != _FIELDS:
        raise ValueError("expected one complete registered site")
    if not isinstance(profile["evidence"], str) or not profile["evidence"].strip():
        raise ValueError("missing evidence provenance")
    alleles = profile["alleles"]
    if (not isinstance(alleles, list) or len(alleles) != 2
            or any(not isinstance(a, str) or a not in _BASES for a in alleles)
            or alleles[0] == alleles[1]):
        raise ValueError("expected two distinct canonical alleles")
    parent, pos = profile["parent"], profile["pos"]
    site = _locate(refs, parent, pos)
    original = chr(refs[parent][site[0]][site[1]])
    if original not in alleles or profile["masked_sha256"] != fingerprint(refs, parent, pos):
        raise ValueError("input allele or masked panel differs from registration")
    dominant, plus = _support(profile["plus"], alleles)
    reverse, minus = _support(profile["minus"], alleles)
    if dominant != reverse:
        raise ValueError("strand winners disagree")
    counter = next(a for a in alleles if a != dominant)
    audit = dict(profile=profile, input_allele=original, dominant_allele=dominant,
                 counter_allele=counter, support_fractions=dict(plus=plus, minus=minus))
    return (_substitute(refs, parent, site, dominant),
            _substitute(refs, parent, site, counter), audit)


def _cuts(ranges):
    pairs = set()
    for a, b, c, d in ranges:
        if any(type(n) is not int for n in (a, b, c, d)) or b < a or b - a != d - c:
            raise ValueError("expected synchronized integer cut ranges")
        pairs.update((a + i, c + i) for i in range(b - a + 1))
    return pairs


def compare(primary, counter):
    p, q = primary["final"], counter["final"]
    decision, alternate = primary["decision"], counter["decision"]
    parents, ranges = q.get("parents", []), q.get("ranges", [])
    if decision["source"] != alternate["source"]:
        status = "source_changed"
    elif decision["call"] != alternate["call"]:
        status = "call_changed"
    elif p.get("parents", []) != parents:
        status = "path_changed"
    elif _cuts(p.get("ranges", [])) != _cuts(ranges):
        status = "cuts_changed"
    else:
        status = "stable"
    return dict(status=status, counter_source=alternate["source"], counter_call=alternate["call"],
                counter_parents=parents, counter_ranges=ranges)
