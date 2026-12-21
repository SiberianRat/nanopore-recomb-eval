"""Optional read-level diagnostics independent of truth labels."""
from copy import deepcopy
from statistics import median

import edlib


def sensitivity(seq, qual, refs, raw, final):
    call = final.get("call")
    possible = list(final.get("possible") or [])
    result = dict(call=call, strict_call=call, possible=possible, reasons=[], competing_cuts=[])
    parents = final.get("parents")
    if (final.get("source") != "cross" or call == "unknown"
            or not isinstance(parents, list) or len(parents) != 2
            or not all(isinstance(p, str) and p in refs for p in parents)
            or parents[0] == parents[1]):
        return result
    previous_possible = raw.get("possible") or []
    if (final.get("offset_status") == "accepted" and raw.get("source") == "cross"
            and raw.get("call") == "ambiguous"
            and "internal" in previous_possible and "junction" in previous_possible):
        result["previous_model"] = deepcopy({
            "possible": previous_possible,
            "parents": raw.get("parents"),
            "ranges": raw.get("ranges"),
        })
        result["call"] = result["strict_call"] = "ambiguous"
        result["reasons"].append("model_disagreement")
        for mechanism in previous_possible:
            if mechanism not in possible:
                possible.append(mechanism)
    floor = (final.get("offset_evidence") or {}).get("ed", raw.get("best_ed"))
    if floor is None or floor < 0:
        return result
    slack = int(floor >= 2 and bool(qual) and median(qual) - 33 < 23)
    left, right = (refs[p] for p in parents)
    p, q = b"".join(left), b"".join(right)
    L = R = 0
    for i in range(min(len(left), len(right)) - 1):
        L += len(left[i])
        R += len(right[i])
        native = p[:L] + q[R:]
        for d in (-1, 0, 1):
            slot = i if d < 0 else i + 1
            if d and min(len(left[slot]), len(right[slot])) <= 1:
                continue
            if not d and call != "internal":
                continue
            template = p[:L+d] + q[R+d:]
            ed = edlib.align(seq, template, mode="NW", task="distance",
                             k=floor + slack)["editDistance"]
            if ed < 0:
                continue
            reason = ("native_junction" if not d else
                      "exact_shared" if template == native else "junction_plus_snv")
            result["competing_cuts"].append(dict(L=L, R=R, d=d, ed=ed,
                                                 reason=reason, required_slack=ed > floor))
            if reason not in result["reasons"]:
                result["reasons"].append(reason)
            result["call"] = "ambiguous"
            if ed <= floor:
                result["strict_call"] = "ambiguous"
            junction = "junction+variant" if reason == "junction_plus_snv" else "junction"
            for mechanism in (junction, "internal"):
                if mechanism not in possible:
                    possible.append(mechanism)
    return result


def rerank(seq, qual, refs, raw, snv):
    from math import isfinite
    from .bp_cut_hmm import score_single_parent_hmm
    from .bp_pipeline_v3 import default_phred_profile_v3

    if not isinstance(snv, dict) or not isinstance(snv.get("sites"), list):
        return []
    parent = snv.get("parent")
    if not isinstance(parent, str) or parent not in refs:
        return []
    ref = b"".join(refs[parent])
    candidates = {}

    def add(pos, alt, isolated=False, quality=None):
        if (type(pos) is not int or not 0 <= pos < len(ref)
                or not isinstance(alt, str) or alt not in ("A", "C", "G", "T")
                or ref[pos] == ord(alt)):
            return
        key = (pos, alt)
        prev_iso, prev_q = candidates.get(key, (False, -1))
        quality = quality if isinstance(quality, (int, float)) else -1
        candidates[key] = (prev_iso or isolated, max(prev_q, quality))

    for site in snv["sites"]:
        add(site.get("pos"), site.get("alt"), True, site.get("q"))
    for variant in raw.get("variant_scores") or []:
        if parent in (variant.get("parents") or []):
            add(variant.get("parent_site"), variant.get("alt"))
    for pos, alt, quality in snv.get("observations") or []:
        add(pos, alt, quality=quality)
    if not candidates:
        return []
    profile = default_phred_profile_v3()
    drift = max(14, abs(len(seq) - len(ref)) + 8, min(36, (raw.get("best_ed") or 0) + 4))

    def score(template):
        ll, _ = score_single_parent_hmm(seq, qual, template, profile, drift=drift)
        return ll if isfinite(ll) and ll > -1e8 else None

    baseline = score(ref)
    if baseline is None:
        return []
    keys = sorted(candidates, key=lambda k: (-int(candidates[k][0]), -candidates[k][1], k))
    ranked = []
    for pos, alt in keys[:40]:
        ll = score(ref[:pos] + alt.encode("ascii") + ref[pos+1:])
        if ll is not None:
            ranked.append(dict(pos=pos, alt=alt, log_lr=ll - baseline))
    return sorted(ranked, key=lambda row: (-row["log_lr"], row["pos"], row["alt"]))
