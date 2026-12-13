"""Read-level QC orchestration for the opt-in breakpoint engine."""

from hashlib import sha256
import json
from itertools import groupby
from math import fsum
from operator import index
from pathlib import Path, PureWindowsPath
import re

from . import breakmap as bm, mosaic_output as mo
from .io_preprocess import revcomp
from .mosaic import MosaicCaller


EXTRA = ("teacher_chimeric", "teacher_eligible", "mosaic_detection", "mosaic_basis",
         "qc_route", "evidence_state", "screen_positive")
ROUTES = ("standard", "loss", "rescue", "excluded")
UNKNOWN = "insufficient_evidence"
SEARCH = {
    "incomplete_switch_search", "no_feasible_switch_witness", "best_witness_trace_unavailable",
    "exact_pair_history_limit", "weak_witness_markers", "weak_donor_markers",
    "exact_single_loss_competing_switches_unresolved", "witness_gain_below_threshold",
    "single_score_or_history_unverified",
}


def options(args):
    from .qc_profile import load_profile
    stage = getattr(args, "qc_stage", None) or "robust"
    if stage not in ("audit", "endpoint", "weighted", "robust", "chain"):
        raise ValueError("Unknown QC stage")
    digest = sha256(Path(args.design).read_bytes()).hexdigest()
    source = getattr(args, "qc_profile", None)
    profile = load_profile(source)
    if source is not None and (profile is None or profile.get("design_sha256") != digest):
        raise ValueError("QC profile design_sha256 does not match the supplied design manifest")
    metadata = {}
    for item in getattr(args, "sample_metadata", None) or ():
        key, sep, value = item.partition("=")
        if (not sep or key in metadata or not re.fullmatch(r"[\w.-]+", key)
                or not value.strip() or not re.fullmatch(r"[\w .+-]+", value)):
            raise ValueError("--sample-metadata requires a unique KEY=LABEL without paths")
        metadata[key] = value
    calibration = getattr(args, "calibration", None)
    only = getattr(args, "qc_only", False)
    provenance = dict(input_basename=PureWindowsPath(args.fastq).name, design_sha256=digest,
                      calibration_source=PureWindowsPath(source).name if source else "raw_phred",
                      mosaic_calibration=PureWindowsPath(calibration).name if calibration else None,
                      stage=stage, qc_only=only)
    if metadata:
        provenance["sample_metadata"] = metadata
    return dict(stage=stage, only=only, profile=profile, provenance=provenance)


class EndpointCaller(MosaicCaller):
    def infer_qc(self, read, t, s, teacher, qc):
        self.context = teacher, t, qc
        try:
            return super().infer(read, t, s)
        finally:
            self.context = None

    def _window(self, raw, s=None):
        original = super()._window(raw, s)
        if original != (None, "unsupported_or_ambiguous_ends") or not getattr(self, "context", None):
            return original
        teacher, t, qc = self.context
        oriented = teacher._orient(raw.decode("ascii"))
        if not oriented or t.status not in bm.TEACHER_ELIGIBLE:
            return original
        strand, seq = oriented
        expected = raw if strand == "+" else revcomp(raw)
        if (strand not in ("+", "-") or strand != t.strand or seq != expected.decode("ascii")
                or qc["strand"] not in ("", strand)
                or getattr(s, "strand", "") in ({"+", "-"} - {strand})
                or getattr(s, "reason", "") in {"repeated_end", "panel_sequence_in_overhang"}):
            return original
        try:
            lo, hi, left, right = map(index, teacher._anchor(seq))
        except (TypeError, ValueError):
            return original
        if (not 0 <= lo < hi <= len(raw) or not 400 <= hi - lo <= 900
                or not 0 <= left <= teacher.anchor_ed
                or not 0 <= right <= teacher.anchor_ed):
            return original
        if getattr(s, "core_start", None) is not None and getattr(s, "core_end", None) is not None:
            bounds = (lo, hi) if strand == "+" else (len(raw) - hi, len(raw) - lo)
            if bounds != (s.core_start, s.core_end):
                return original
        if _misplaced_terminal(self, raw, strand, lo, hi):
            return original
        return (strand, lo, hi), "teacher_terminal_anchors"


def _misplaced_terminal(caller, raw, strand, lo, hi):
    for direction, seq in (("+", raw), ("-", revcomp(raw))):
        for words, edge in ((caller.heads, lo), (caller.tails, hi - caller.anchor)):
            for word in words:
                pos = seq.find(word)
                if pos >= 0 and (direction != strand or pos != edge or pos != seq.rfind(word)):
                    return True
    return False


def _chain_window(read, raw, qc, t, s, teacher, caller):
    seq, strand = read.sequence, t.strand
    hazards = {"repeated_end", "panel_in_overhang", "panel_sequence_in_overhang"}
    if (strand not in ("+", "-") or raw["strand"] not in ("", None, strand)
            or qc["strand"] not in ("", strand)
            or getattr(s, "strand", "") in ({"+", "-"} - {strand})
            or any(r in hazards for r in (raw["switch_basis"], qc.get("reason"),
                                          getattr(s, "reason", "")))):
        return None
    core = raw.get("oriented_core")
    if core:
        try:
            lo, hi = map(index, core)
        except (TypeError, ValueError):
            return None
        if raw["strand"] != strand or not 0 <= lo < hi <= len(seq):
            return None
    else:
        if raw["switch_basis"] != "unsupported_or_ambiguous_ends":
            return None
        oriented = teacher._orient(seq.decode("ascii"))
        expected = seq if strand == "+" else revcomp(seq)
        if not oriented or tuple(oriented) != (strand, expected.decode("ascii")):
            return None
        try:
            lo, hi, left, right = map(index, teacher._anchor(oriented[1]))
        except (TypeError, ValueError):
            return None
        hi = min(hi, len(seq))
        if (not 0 <= lo < hi or not 0 <= left <= teacher.anchor_ed
                or not 0 <= right <= teacher.anchor_ed
                or _misplaced_terminal(caller, seq, strand, lo, hi)):
            return None
    return dict(qc, strand=strand, lo=lo, hi=hi)


def _same_path(t, path):
    pair = (t.geneA, t.geneB)
    if len(path) < 2 or not all(pair) or pair[0] == pair[1]:
        return False
    if t.status == "full_length":
        return tuple(dict.fromkeys(path)) == pair
    if t.status != "gapped_chimera":
        return False
    votes = [name for _, name, d, other in sorted(t.slot_dists or ())
             if name and d is not None and other is not None and d < other]
    order = [name for name, _ in groupby(votes)]
    return (set(path) == set(pair) and (len(order) < 2 or order == path)
            or order == path and set(pair) <= set(path))


def _decide(raw, qc, t, s, evidence, tolerance):
    state, basis = raw["switch_detection"], raw["switch_basis"]
    if raw["strand"] and (qc["strand"] not in ("", raw["strand"]) or t.strand != raw["strand"]
                          or getattr(s, "strand", "") in ({"+", "-"} - {raw["strand"]})
                          or getattr(s, "reason", "") in {"repeated_end", "panel_sequence_in_overhang"}):
        return UNKNOWN, "incompatible_terminal_evidence"
    mode = evidence.get("state")
    path = evidence.get("parents", [])
    corroborated = mode == "switch" and t.chimeric and _same_path(t, path)
    if qc.get("global_poor", False):
        if state != "detected" or not corroborated:
            return UNKNOWN, "global_quality_without_corroborated_switch"
        orders = {tuple(h["parents"]) for h in raw["hypotheses"]
                  if len(h.get("parents", ())) > 1}
        n = len(path) - 1
        low, high = raw["event_count_min"], raw["event_count_max"]
        if ((raw["parents"] and raw["parents"] != path)
                or (orders and tuple(path) not in orders)
                or (low is not None and n < low)
                or (high is not None and n > high)):
            return UNKNOWN, "global_quality_incompatible_switch_path"
        return state, basis
    if ((state == "detected" and mode == "single")
            or (state == "not_detected" and mode == "switch")):
        return UNKNOWN, "mosaic_and_tile_evidence_disagree"
    if state != UNKNOWN or basis not in SEARCH:
        return state, basis
    hypotheses = raw["hypotheses"]
    if (raw.get("search", {}).get("unobservable_exact_one_switch_histories")
            or any(h.get("unobservable_switch") or h.get("single_template_equivalent") for h in hypotheses)):
        return state, basis
    if corroborated:
        return "detected", "teacher_and_tile_switch_count_unresolved"
    best = raw.get("best_single_parents", [])
    competing = any(len(h.get("parents", ())) > 1 and h.get("segment_markers")
                    and (raw["c0"] is None or h.get("score", 0) <= raw["c0"] + tolerance)
                    for h in hypotheses)
    if (mode == "single" and not qc["quality_alert"] and not t.chimeric
            and t.status in {"full_length", "internal_deletion"}
            and path == [t.best_gene] and t.best_gene in best and not competing
            and getattr(s, "label", "") not in bm.LOCAL_POSITIVE):
        return "not_detected", "observable_single_supported_by_teacher_and_tiles"
    return state, basis


def _replicated_donors(evidence):
    slots, counts = set(), {}
    previous_end = 0
    for vote in sorted(evidence["votes"], key=lambda v: v["hi"]):
        slot, parent = vote["slot"], vote["parent"]
        if (slot in slots or parent not in evidence["parents"] or vote["d"] >= vote["second"]
                or not previous_end <= vote["lo"] < vote["hi"]):
            continue
        slots.add(slot)
        previous_end = vote["hi"]
        counts[parent] = counts.get(parent, 0) + 1
    return sum(n >= 2 for n in counts.values()) >= 2


def _chain_decide(raw, qc, t, s, evidence, tolerance):
    state, basis = raw["switch_detection"], raw["switch_basis"]
    if not evidence:
        return (state, basis) if state == UNKNOWN else (UNKNOWN, "chain_window_unavailable")
    mode, path = evidence["state"], evidence["parents"]
    switch = mode == "switch" and len(set(path)) >= 2
    pair = {t.geneA, t.geneB}
    supported = switch and t.chimeric and len(pair) == 2 and all(pair) and pair <= set(path)
    if qc.get("global_poor"):
        if state != "detected" or not supported:
            return UNKNOWN, "global_quality_without_corroborated_switch"
        n = len(path) - 1
        low, high = raw["event_count_min"], raw["event_count_max"]
        orders = [h["parents"] for h in raw["hypotheses"] if len(h.get("parents", ())) > 1]
        if ((raw["parents"] and raw["parents"] != path) or (orders and path not in orders)
                or (low is not None and n < low) or (high is not None and n > high)):
            return UNKNOWN, "global_quality_incompatible_switch_path"
        return state, basis
    if state == "detected":
        return state, basis
    positive = t.chimeric or getattr(s, "label", "") in bm.LOCAL_POSITIVE
    if state == "not_detected":
        if switch or positive:
            return UNKNOWN, "conflicting_switch_evidence"
        return state, basis
    hypotheses = raw["hypotheses"]
    if switch and (supported or _replicated_donors(evidence)):
        if (basis in SEARCH | {"score_indifference_band", "unsupported_or_ambiguous_ends"}
                and not (raw.get("search") or {}).get("unobservable_exact_one_switch_histories")
                and not any(h.get("unobservable_switch") or h.get("single_template_equivalent")
                            for h in hypotheses)):
            return "detected", "slot_chain_switch_count_unresolved"
    if (mode == "single" and not positive and t.best_gene and path == [t.best_gene]
            and t.status in {"full_length", "internal_deletion"}):
        competing = any(len(h.get("parents", ())) > 1 and h.get("segment_markers")
                        and not (h.get("unobservable_switch") or h.get("single_template_equivalent"))
                        and (None in (raw["c0"], h.get("score")) or h["score"] <= raw["c0"] + tolerance)
                        for h in hypotheses)
        if not competing:
            return "not_detected", "observable_single_supported_by_teacher_and_slot_chain"
    return state, basis


def _gate_locations(events, read, qc, used, profile):
    """Test the actual closed candidate components in full oriented read coordinates."""
    if not events:
        return
    lo, hi = 1, 0
    strand = qc["strand"]
    if (qc["allow_location"] and used and strand in ("+", "-") and strand == used["strand"]
            and qc["lo"] is not None and qc["hi"] is not None):
        lo = max(0, qc["lo"], used["lo"])
        hi = min(len(read.sequence), qc["hi"], used["hi"])
    probs = None
    if lo < hi and qc["quality_alert"]:
        quality = getattr(read, "quality", None)
        if (isinstance(quality, bytes) and len(quality) == len(read.sequence)
                and min(quality) >= 33 and max(quality) <= 126):
            from .qc_profile import error_probs
            seq = read.sequence
            if strand == "-":
                seq, quality = revcomp(seq), quality[::-1]
            probs = error_probs(seq, quality, profile)

    def damaged(cut):
        left, right = max(lo, cut - 25), min(hi, cut + 25)
        return fsum(probs[left:right]) >= 4 * (right - left) / 50

    for event in events:
        spans = json.loads(event["candidate_read_cut_ranges"])
        if not spans:
            continue
        if (lo >= hi or event["position_strand"] != strand
                or any(a < lo or b > hi for a, b in spans)):
            reason = "qc_location_gate"
        elif qc["quality_alert"] and probs is None:
            reason = "qc_missing_local_quality"
        elif probs is not None and any(damaged(q) for a, b in spans for q in range(a, b + 1)):
            reason = "qc_local_error_budget"
        else:
            continue
        event.update(location_class="insufficient_evidence", position_source=reason)
        event.update(dict.fromkeys(mo.RANGES, "[]"))


class Analysis:
    def __init__(self, panel, config, settings):
        from .read_qc import QCPanel
        self.teacher, refs, self.footprints = panel
        self.profile = settings["profile"]
        self.qc = QCPanel(refs, self.profile)
        self.stage, self.only = settings["stage"], settings["only"]
        if self.only:
            return
        self.parents = {p.construct_id: p for p in refs.constructs}
        self.structure = bm.StructureCaller(refs)
        self.words = bm._PanelWords(self.parents)
        self.local = mo.LocalPanel(self.parents.values())
        self.mosaic = (mo._caller(refs, config) if self.stage == "audit"
                       else EndpointCaller(refs, config=config))
        if self.stage in ("weighted", "robust"):
            self.mosaic.qc_profile = self.profile
        if self.stage == "robust":
            from .qc_evidence import EvidencePanel
            self.evidence = EvidencePanel(refs, settings["profile"])
        if self.stage == "chain":
            from .slot_chain import SlotChain
            self.chain = SlotChain(refs)

    def analyze(self, read):
        qc = self.qc.inspect(read)
        if qc["route"] not in ROUTES:
            raise ValueError("Unknown QC route")
        if self.only:
            return None, (), "", dict(id=read.read_id, **qc)
        t = raw = used = None
        evidence = {}
        if qc["route"] != "excluded":
            t = self.teacher.classify(read.sequence.decode("ascii"))
        eligible = t is not None and t.status in bm.TEACHER_ELIGIBLE
        if eligible:
            s = self.structure.classify(read.sequence)
            legacy, _ = bm.integrate(read, t, s, self.parents, self.footprints,
                                     self.teacher, self.words)
            if self.stage == "audit":
                raw = self.mosaic.infer(read, t, s)
            else:
                raw = self.mosaic.infer_qc(read, t, s, self.teacher, qc)
            raw = mo._native(raw)
            if self.stage == "chain":
                used = _chain_window(read, raw, qc, t, s, self.teacher, self.mosaic)
                if used:
                    window = used["strand"], used["lo"], used["hi"]
                    evidence = self.chain.assess(read, *window)
                    if evidence["state"] == "switch":
                        from .chain_intervals import candidates
                        evidence["candidate_intervals"] = candidates(
                            read, *window, self.parents, evidence["votes"])
            elif raw.get("oriented_core"):
                lo, hi = raw["oriented_core"]
                used = dict(qc, strand=raw["strand"], lo=lo, hi=hi)
                if self.stage == "robust":
                    evidence = self.evidence.assess(read, used.copy(), t)
        if raw is None:
            reason = "qc_excluded:" + qc["reason"] if t is None else "teacher_ineligible:" + t.status
            row = dict(id=read.read_id, switch_detection=UNKNOWN, switch_basis=reason,
                       mosaic_strand="", mosaic_parents="[]", read_length=len(read.sequence),
                       teacher_raw_class=t.status if t else "", **{"class": "unknown", "class_reason": reason})
            events = []
            history = dict(id=read.read_id, hypotheses=[], diagnostics={})
        else:
            row, events, encoded = mo._records(read, raw, legacy, self.local)
            history = json.loads(encoded)
            original = raw["switch_detection"]
            bounds = raw["event_count_min"], raw["event_count_max"]
            if ((original == "not_detected" and bounds != (0, 0))
                    or (original == UNKNOWN and bounds != (None, None))):
                raise ValueError(f"Inconsistent mosaic count bounds for {read.read_id}")
            if self.stage in ("robust", "chain"):
                decide = _chain_decide if self.stage == "chain" else _decide
                state, basis = decide(raw, qc, t, s, evidence, self.mosaic.cfg["tolerance"])
                if (self.stage == "chain" and original == UNKNOWN and state == "not_detected"
                        and legacy.get("switch_detection") == "detected"):
                    state, basis = UNKNOWN, "conflicting_switch_evidence"
                row.update(switch_detection=state, switch_basis=basis)
                if state != original:
                    n = 0 if state == "not_detected" else None
                    row.update(event_count_min=n, event_count_max=n)
                    events = []
            _gate_locations(events, read, qc, used, self.profile)
            history["diagnostics"]["raw_call"] = {k: raw[k] for k in
                ("switch_detection", "switch_basis", "strand", "parents", "events", *mo.METRICS)}
        teacher = ({k: getattr(t, k, None) for k in (*bm.TEACHER_FIELDS, "slot_dists")}
                   if t is not None else None)
        row.update(teacher_chimeric=int(t.chimeric) if t is not None else None,
                   teacher_eligible=int(eligible), mosaic_detection=raw["switch_detection"] if raw else "",
                   mosaic_basis=raw["switch_basis"] if raw else "", qc_route=qc["route"],
                   evidence_state=evidence.get("state", ""), screen_positive=int(bool(
                       (t and t.chimeric) or row.get("mosaic_detection") == "detected"
                       or (raw and raw["switch_detection"] == "detected") or evidence.get("state") == "switch")))
        history["diagnostics"].update(qc=qc, inference_window=used, teacher=teacher,
                                      evidence=evidence, qc_stage=self.stage)
        return row, events, mo._json(mo._native(history)), dict(id=read.read_id, **qc)


def summary(routes, decisions, only):
    total = sum(routes.values())
    yield "read", "total", total, total
    yield "read", "qc_eligible", total - routes["excluded"], total
    for route in ROUTES:
        yield "route", route, routes[route], total
        if not only:
            for state in ("detected", "not_detected", UNKNOWN):
                yield route, state, decisions[route, state], routes[route]
