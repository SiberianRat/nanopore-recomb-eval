"""Stream paired synthesis-report and reviewed read evidence into report tables."""

import argparse
import csv
import gzip
import hashlib
import json
import math
from bisect import bisect_left
from collections import Counter
from contextlib import ExitStack
from itertools import zip_longest
from pathlib import Path
from statistics import median

from . import synthesis_report as sr
from .io_preprocess import iter_fastq, revcomp


SLOTS = 15
FLAGS = "C T X L U END end5 end3 failed off skip intra jointdel".split()
BASE = dict(exact="C", compatible="T", cross="X", loss="L", unresolved="U",
            failed="failed", end="END", off="off")
COUNTS = (*BASE, "cross_loss", "unpaired", "unsupported", "located", "events",
          "backjump", "repeat", "missing_path")
CATEGORIES = ("质量检查失败", "保留但未判定", "跨亲本且有缺失", "仅跨亲本",
              "单亲本缺失", "单亲本相容", "其他")
KINDS = ("仅接点", "仅片段内部", "两者皆可能", "证据不足")
LOSS = {"intra_deletion": "片段内部缺失", "recomb_skip": "重组跳过片段",
        "truncation_5p": "5′端截短", "truncation_3p": "3′端截短",
        "terminal_gap": "靠近末端短臂的内部缺失", "jointdel": "前次报告的联合缺失"}
INTERNAL = {"intra_deletion", "recomb_skip"}
TRUNCATIONS = {"truncation_5p", "truncation_3p"}
REASONS = {
    "global_poor": "整体质量不足", "globally_poor_core": "核心区整体质量不足",
    "local_quality_dropout": "局部质量不足", "ordered_panel_structure": "观察到有序片段结构",
    "uncertain_panel_end": "末端片段证据不确定", "severe_terminal_truncation": "末端大范围截短信号",
    "short_anchored_core": "可锚定的核心区过短", "no_panel_support": "缺少设计亲本支持",
    "strand_conflict": "方向证据冲突", "repeated_panel_structure": "疑似重复片段结构",
    "low_quality": "读段质量低", "short": "读段过短", "too_short": "读段过短",
    "ambiguous": "归属不明确", "unsupported_parent": "亲本证据不足",
    "no_call": "无法判定",
}
FLAG_LABELS = ("精确匹配", "相容匹配", "跨亲本", "内部缺失", "未判定",
               "质量检查失败", "末端截短", "精确匹配非目标亲本")
MID_KEYS = ("exact", "compatible", "cross", "loss", "unresolved", "failed",
            "end", "cross_loss")
DISTANCES = (0, 2, 10, 20, 50, 100)
PERCENTS = (0, 1, 2, 5, 10)
ABSENT = object()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def integer(x, low=0, high=None):
    require(type(x) is int and x >= low and (high is None or x <= high),
            f"integer outside bounds: {x!r}")
    return x


def number(x):
    require(type(x) in (int, float) and math.isfinite(x), "invalid number")
    return x


def flag(x):
    require(type(x) in (int, bool, str) and x in (0, 1, "0", "1"), "invalid flag")
    return int(x)


def interval(a, b, limit):
    return integer(a, 0, limit), integer(b, a, limit)


def union_ranges(ranges, limit):
    """Normalize closed integer intervals, retaining holes."""
    merged = []
    for a, b in sorted(interval(a, b, limit) for a, b in ranges):
        if merged and a <= merged[-1][1] + 1:
            merged[-1][1] = max(b, merged[-1][1])
        else:
            merged.append([a, b])
    return merged


def axis(lengths):
    cuts = [0]
    for size in lengths:
        require(size > 0, "empty design fragment")
        cuts.append(cuts[-1] + size)
    return cuts


def inside(x, a, b, left, right):
    # The discrete reporting axis may have no internal cut in a short slot.
    if right - left < 2:
        return None
    return min(right - 1, max(left + 1, left + round((x-a)*(right-left)/(b-a))))


def native_cut(x, cuts, report):
    i = bisect_left(cuts, x)
    if cuts[i] == x:
        return report[i]
    return inside(x, cuts[i-1], cuts[i], report[i-1], report[i])


def slot_geometry(slots, length, panel):
    ordered = []
    require(len(slots) == SLOTS, "expected fifteen slots")
    for i, slot in enumerate(slots):
        donor, a, b = (slot[k] for k in ("donor", "start", "stop"))
        require(donor is None or donor in panel, "unknown slot donor")
        if slot["margin"] is not None:
            number(slot["margin"])
        if a is None and b is None:
            continue
        interval(a, b, length)
        require(a < b, "empty observed slot")
        ordered.append((a, b, i, donor))
    ordered.sort()
    eligible = set()
    anchors = {}
    for first, second in zip(ordered, ordered[1:]):
        a, cut, i, left = first
        start, b, j, right = second
        if cut == start and j == i + 1 and left and right:
            if any(c < cut < d for c, d, _, _ in ordered):
                continue
            if sum(c == cut or d == cut for c, d, _, _ in ordered) != 2:
                continue
            eligible.add(i)
            anchors[cut] = (left, right, i)
    return ordered, eligible, anchors


def read_cut(x, pair, ordered, anchors, report):
    if x in anchors:
        left, right, i = anchors[x]
        return report[i+1] if pair == (left, right) else None
    covering = [(a, b, i, d) for a, b, i, d in ordered if a <= x <= b]
    if len(covering) != 1:
        return None
    a, b, i, d = covering[0]
    if not a < x < b or d not in pair:
        return None
    # Require observed support on the appropriate side of the transition.
    if d == pair[0]:
        partners = [s for s in ordered if s[0] >= b]
        valid = partners and partners[0][3] == pair[1]
    else:
        partners = [s for s in ordered if s[1] <= a]
        valid = partners and partners[-1][3] == pair[0]
    return inside(x, a, b, report[i], report[i+1]) if valid else None


def projected(ranges, map_cut):
    result = set()
    for a, b in ranges:
        for x in range(a, b+1):
            value = map_cut(x)
            if value is None:
                return set()
            result.add(value)
    return result


def json_rows(stream):
    for line in stream:
        row = json.loads(line)
        require(isinstance(row, dict), "expected JSON object")
        yield row


def aligned(streams):
    seen = set()
    for rows in zip_longest(*streams, fillvalue=ABSENT):
        require(all(row is not ABSENT for row in rows), "stream count mismatch")
        ids = [row["id"] if isinstance(row, dict) else row.read_id for row in rows]
        rid = ids[0]
        require(isinstance(rid, str) and rid and ids.count(rid) == len(ids),
                f"stream identity mismatch: {ids!r}")
        require(rid not in seen, f"duplicate read: {rid!r}")
        seen.add(rid)
        yield rows


def table(stack, directory, name, header):
    stream = stack.enter_context(gzip.open(directory / (name+".tsv.gz"), "wt",
                                          newline="", encoding="utf-8", compresslevel=2))
    writer = csv.writer(stream, delimiter="\t", quoting=csv.QUOTE_ALL)
    writer.writerow(header.split())

    def write(*cells):
        values = []
        for cell in cells:
            if isinstance(cell, (list, dict, tuple)):
                cell = json.dumps(cell, ensure_ascii=False, allow_nan=False,
                                  separators=(",", ":"))
            if isinstance(cell, str) and (cell.lstrip()[:1] in ("=", "+", "-", "@")
                                         or cell.startswith(("\t", "\r", "\n"))):
                cell = "'" + cell
            values.append(cell)
        writer.writerow(values)
    return write


def category(c):
    if c["failed"]:
        return CATEGORIES[0]
    if c["unresolved"]:
        return CATEGORIES[1]
    if c["cross"]:
        return CATEGORIES[2 if c["loss"] else 3]
    if c["loss"]:
        return CATEGORIES[4]
    return CATEGORIES[5 if c["compatible"] or c["exact"] else 6]


def blank(keys):
    return dict.fromkeys(keys, 0)


def make_summary(meta, targets, panel, lengths):
    before = blank(COUNTS)
    for key in ("events", "located", "unsupported", "missing_path", "unpaired",
                "backjump", "repeat"):
        before[key] = None
    return dict(name=meta["name"], batch=meta["batch"], n=0, targets=targets,
                manifest_sha256=meta["manifest_sha256"], panel=panel, lengths=lengths,
                before=before, after={**blank(COUNTS), "repeat": None},
                partial_reads=0, partial_intervals=0,
                intermediate=blank(MID_KEYS),
                composition=blank(CATEGORIES), transitions=Counter(), qc_reasons=Counter(),
                classes=Counter(), switches=Counter(), lengths_hist=Counter(),
                quality=Counter(), designs={d: blank(("exact", "compatible", "off"))
                                            for d in panel},
                edit=blank(DISTANCES), edit_n=0, normalized=blank(PERCENTS),
                positions=[{**blank(("resolved", "other", "missing", "unknown")), "repeat": None}
                           for _ in lengths], links=Counter(), losses=Counter(),
                gap_lengths=Counter(), gaps=Counter(), pairs=Counter(), examples=[],
                confidence={k: [0]*10 for k in ("cross", "path", "cover")},
                confidence_n=0, junctions=[blank(("eligible", "definite", "possible"))
                                          for _ in lengths[1:]], kinds=blank(KINDS),
                density=Counter(), offsets=Counter(), width=Counter())


def validate_model(model, panel, length):
    require(model["source"] in ("single", "cross", "uncertain"), "invalid source")
    path = model["path"]
    require(isinstance(path, list) and all(d in panel for d in path), "invalid path")
    upper = None if model["source"] == "cross" and not path else len(path) - 2
    candidates = {}
    for item in model.get("candidate_read_ranges", []):
        i = integer(item["event"], 0, upper)
        candidates.setdefault(i, []).extend(union_ranges(item["ranges"], length))
    return {i: union_ranges(r, length) for i, r in candidates.items()}


def complete_path_ranges(s, rid, path, ranges, cross, tables):
    if path:
        return ranges
    if cross and any(ranges.values()):
        s["partial_reads"] += 1
        for index, intervals in sorted(ranges.items()):
            if intervals:
                closed_set = ",".join(f"[{lo},{hi}]" for lo, hi in intervals)
                tables[4].writerow((rid, index + 1, closed_set, "亲本路径未定的局部证据"))
                s["partial_intervals"] += 1
    return {}


def partial_table(stack, directory):
    import csv
    import gzip
    from pathlib import Path

    stream = stack.enter_context(gzip.open(Path(directory) / "partial.tsv.gz", "wt",
                                           encoding="utf-8", newline=""))
    writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
    writer.writerow(("读段标识", "原始片段转移序号", "定向读段闭区间并集", "说明"))
    return writer


def raw_edges(raw, path, pairs, native, length):
    donors = []
    for block in raw["blocks"]:
        d = block["donor"]
        require(d is None or d in native, "unknown block donor")
        interval(block["start"], block["end"], length)
        donors.append(d)
    events = raw["events"]
    observed_pairs = []
    result = []
    for event in events:
        pair = event.get("left"), event.get("right")
        require(all(d is None or d in native for d in pair), "unknown event donor")
        observed_pairs.append(pair)
        ranges = []
        if event.get("coordinate_space", "read") == "read":
            ranges = union_ranges(event.get("ranges") or [], length)
        result.append(ranges if event.get("status") == "ok" and None not in pair else [])
    match = donors == path and len(events) == len(path) - 1 and observed_pairs == pairs
    return result if match else []


def record_junctions(junctions, eligible, possible, definite):
    for i in eligible:
        junctions[i]["eligible"] += 1
        junctions[i]["possible"] += int(i in possible)
        junctions[i]["definite"] += int(i in definite)


def breakpoints(s, raw, model, candidates, cross, unsupported, geometry, native,
                report, after, write):
    ordered, eligible, anchors = geometry
    path = model["path"]
    edges = [(i, (a, b)) for i, (a, b) in enumerate(zip(path, path[1:])) if a != b]
    evidence = raw_edges(raw, path, [pair for _, pair in edges], native, raw["length"])
    possible, definite = set(), set()
    if cross:
        s["switches"][str(len(edges)) if edges else "未定"] += 1
        after["missing_path"] = int(not edges)
    for j, (i, pair) in enumerate(edges if cross else []):
        after["events"] += 1
        s["pairs"][pair] += 1
        source, ranges, cuts = "缺少可定位证据", [], set()
        raw_ranges = evidence[j] if evidence else []
        if not unsupported:
            if raw_ranges:
                ranges = raw_ranges
                cuts = projected(ranges, lambda x: read_cut(x, pair, ordered,
                                                            anchors, report))
                source = "原始读段坐标"
            if not cuts and candidates.get(i):
                source, ranges = "复核读段坐标", candidates[i]
                cuts = projected(ranges, lambda x: read_cut(x, pair, ordered,
                                                            anchors, report))
        hits = {k for k, cut in enumerate(report[1:-1]) if cut in cuts}
        internal = len(cuts) > len(hits)
        kind = KINDS[3]
        if cuts:
            kind = KINDS[2 if hits and internal else 0 if hits else 1]
            after["located"] += 1
            s["width"][sum(b-a+1 for a, b in ranges)] += 1
            mass = 1 / len(cuts)
            for x in sorted(cuts):
                s["density"][x] += mass
                nearest = min(report[1:-1], key=lambda y: abs(y-x))
                s["offsets"][x-nearest] += mass
            matched = {k for left, right, k in anchors.values() if (left, right) == pair}
            possible.update(hits & matched)
            if len(cuts) == 1:
                definite.update(hits & matched)
        s["kinds"][kind] += 1
        write(raw["id"], i+1, *pair, source, raw_ranges, candidates.get(i, []),
              sorted(cuts), kind)
    record_junctions(s["junctions"], eligible, possible, definite)


def losses(raw, final, passed, native, old, jointdel, s, write):
    kinds, missing = set(), set()
    for event in raw["deletions"]:
        kind, d = event["kind"], event["donor"]
        require((kind in INTERNAL or kind in TRUNCATIONS) and d in native,
                "invalid deletion annotation")
        cuts = native[d]
        a, b = interval(event["start"], event["end"], cuts[-1])
        size = integer(event["length"], 1)
        slots = [integer(i, 1, SLOTS) for i in event["slots"]]
        write(raw["id"], LOSS[kind], d, a, b, size, slots, int(passed))
        if passed:
            kinds.add(kind)
            if kind in INTERNAL:
                missing.update(i for i in range(SLOTS) if max(a, cuts[i]) < min(b, cuts[i+1]))
                s["gaps"][a, b] += 1
                s["gap_lengths"][size] += 1
    mid_loss = int(passed and bool(old["loss"] or kinds & INTERNAL))
    end = int(passed and bool(old["end"] or kinds & TRUNCATIONS))
    if passed and final["source"] == "cross" and final.get("reason") == "terminal_gap":
        kinds.add("terminal_gap")
        write(raw["id"], LOSS["terminal_gap"], "", "", "", "", [], 1)
    if passed and jointdel:
        kinds.add("jointdel")
        write(raw["id"], LOSS["jointdel"], "", "", "", "", [], 1)
    for k in kinds:
        s["losses"][LOSS[k]] += 1
    return int(mid_loss or "terminal_gap" in kinds), end, missing, mid_loss


def slot_counts(s, rid, slots, geometry, missing, write):
    ordered = geometry[0]
    votes = Counter(slot["donor"] for slot in slots if slot["donor"])
    leaders = [d for d in votes if votes[d] == max(votes.values())]
    dominant = leaders[0] if len(leaders) == 1 else None
    for i, slot in enumerate(slots):
        donor = slot["donor"]
        p = s["positions"][i]
        p["resolved" if donor else "unknown"] += 1
        p["missing"] += int(i in missing)
        p["other"] += int(bool(donor and dominant and donor != dominant))
        write(rid, i+1, donor, slot["start"], slot["stop"], slot["margin"],
              slot["reason"], slot["ed"], slot["candidates"])
    back = False
    for left, right in zip(ordered, ordered[1:]):
        if left[3] and right[3] and left[1] <= right[0]:
            if any(a < left[1] and b > left[0] and i != left[2]
                   or a < right[1] and b > right[0] and i != right[2]
                   for a, b, i, _ in ordered):
                continue
            s["links"][left[2]+1, right[2]+1] += 1
            back |= right[2] < left[2]
    return back


def confidence(s, row, native, length):
    if not flag(row["scored"]):
        return
    validate_model(row["final"], native, length)
    for k, bins in s["confidence"].items():
        value = (row.get("confidence") or {}).get(k)
        if value is None:
            continue
        value = number(value)
        require(0 <= value <= 1, "invalid conditional probability")
        bins[min(9, int(10*value))] += 1
    s["confidence_n"] += 1


def edit_counts(s, fq, raw, span, sequence):
    strand = raw.get("strand")
    if strand is None:
        return
    if sequence is None or span is None or span[0] == span[1]:
        return
    import edlib
    oriented = fq.sequence if strand == "+" else revcomp(fq.sequence)
    core = oriented[span[0]:span[1]]
    distance = edlib.align(core, sequence, mode="NW", task="distance")["editDistance"]
    require(distance >= 0, "global alignment failed")
    s["edit_n"] += 1
    for k in DISTANCES:
        s["edit"][k] += int(distance <= k)
    for k in PERCENTS:
        s["normalized"][k] += int(100*distance <= k*len(sequence))


def single_matches(model, passed, loss, row, old, targets):
    counts = blank(("exact", "compatible"))
    if not passed or loss or model["source"] != "single":
        return counts
    explicit = set(model["path"])
    require(len(explicit) <= 1, "multiple donors on single-parent path")
    for key, field in (("exact", "exact_id"), ("compatible", "relaxed_id")):
        donor = row[field]
        if old[key] and donor in targets:
            require(not explicit or donor in explicit, "single-parent assignment mismatch")
            counts[key] = 1
    return counts


def unresolved_reason(failed, row, reviewed, raw):
    diagnostic = (reviewed.get("diagnostics") or {}).get("reason")
    reasons = (row["qc_reason"], diagnostic, reviewed["final"].get("reason"),
               reviewed.get("review_reason"))
    label = next((REASONS[r] for r in reasons if r in REASONS), None)
    if failed:
        return "质量检查失败：" + (label or "整体证据不足")
    if label:
        return "通过质量检查：" + label
    donors = {d for d in raw.get("donors") or [] if d}
    labels = [slot["donor"] for slot in reviewed["slots"] if slot["donor"]]
    if len(set(labels) | donors) > 1:
        return "多个亲本有支持，路径未判定"
    if 0 < len(labels) < SLOTS:
        return "仅部分片段有亲本支持"
    if labels or donors:
        return "有亲本支持，归属未判定"
    return "缺少可归属的亲本证据"


def path_class(path, after):
    if after["missing_path"]:
        return "亲本路径未定"
    if after["unpaired"]:
        return "切换亲本证据不配对"
    if after["events"] == 1:
        return "一次亲本切换"
    if after["events"] == 2:
        return "两次切换并返回起始亲本" if path[0] == path[-1] else "三个不同亲本依次切换"
    return "三次及以上亲本切换"


def process(s, rows, native, sequences, target_set, report, tables, has_cond, has_fq):
    oldrow, raw, reviewed = rows[:3]
    rid = raw["id"]
    length = integer(raw["length"], 1)
    require(length == int(oldrow["length"]), "length mismatch")
    require(integer(raw["cluster_size"]) == 1 and not flag(raw["is_consensus"]),
            "expected singleton raw read")
    require(raw["member_ids"] == [rid], "singleton member identity mismatch")
    require(raw.get("strand") in (None, "+", "-"), "invalid strand")
    span = raw.get("core_span")
    if span is not None and span != [None, None]:
        span = interval(*span, length)
    else:
        span = None
    f = {k: flag(oldrow[k]) for k in FLAGS}
    old = {k: f[v] for k, v in BASE.items()}
    old["cross_loss"] = old["cross"] * old["loss"]
    oldcat = category(old)
    for k, value in old.items():
        s["before"][k] += value
    base, final = reviewed["baseline"], reviewed["final"]
    validate_model(base, native, length)
    ranges = validate_model(final, native, length)
    unsupported = reviewed["unsupported_parents"]
    require(isinstance(unsupported, list) and all(d in native for d in unsupported),
            "invalid unsupported parent")
    failed = flag(reviewed["qc_failed"])
    resolved = not failed and final["source"] != "uncertain"
    loss, end, missing, mid_loss = losses(raw, final, not failed, native, old,
                                          f["jointdel"], s, tables[3])
    cross = int(resolved and final["source"] == "cross")
    after = blank(COUNTS)
    after.update(failed=failed, unresolved=int(not resolved), cross=cross, loss=loss,
                 cross_loss=cross*loss, end=end, unsupported=int(bool(unsupported)),
                 off=old["off"])
    for field in ("exact_id", "relaxed_id"):
        assigned = oldrow[field]
        if assigned and assigned not in ("-", ".", "NA"):
            require(assigned in native, "unknown assigned donor")
    after.update(single_matches(final, not failed, loss, oldrow, old, target_set))
    donor = oldrow["relaxed_id"]
    for k, field in (("exact", "exact_id"), ("compatible", "relaxed_id"), ("off", "exact_id")):
        if after[k]:
            d = oldrow[field]
            require(d in native and (k != "off" or d not in target_set),
                    "inconsistent design assignment")
            s["designs"][d][k] += 1
    mid_cross = int(not failed and base["source"] == "cross")
    mid = single_matches(base, not failed, mid_loss, oldrow, old, target_set)
    mid.update(cross=mid_cross, loss=mid_loss, cross_loss=mid_cross*mid_loss,
               failed=failed, end=end, unresolved=int(bool(failed or base["source"] == "uncertain")))
    for k, value in mid.items():
        s["intermediate"][k] += value
    slots = reviewed["slots"]
    geometry = slot_geometry(slots, length, native)
    back = slot_counts(s, rid, slots, geometry, missing, tables[1])
    after["backjump"] = int(bool(not failed and back))
    ranges = complete_path_ranges(s, rid, final["path"], ranges, cross, tables)
    breakpoints(s, raw, final, ranges, cross, unsupported, geometry, native, report,
                after, tables[2])
    if cross:
        after["unpaired"] = int(after["missing_path"] or bool(unsupported))
        s["classes"][path_class(final["path"], after)] += 1
    cat = category(after)
    for k, value in after.items():
        if s["after"][k] is not None:
            s["after"][k] += value
    s["composition"][cat] += 1
    s["transitions"][oldcat, cat] += 1
    reason = reviewed.get("review_reason") or final.get("reason") or oldrow["qc_reason"]
    if after["unresolved"]:
        reason = unresolved_reason(failed, oldrow, reviewed, raw)
        s["qc_reasons"][reason] += 1
    tables[0](rid, oldcat, cat, base["path"], final["path"], reason, unsupported,
              *(old[k] for k in BASE), *(after[k] for k in BASE),
              after["events"], after["located"], oldrow["exact_id"], oldrow["relaxed_id"])
    signature = cat, tuple(final["path"])
    examples = s["examples"]
    if len(examples) < 8 and signature not in examples:
        examples[signature] = dict(id=rid, category=cat, labels=[v["donor"] for v in slots],
                                   margins=[v["margin"] for v in slots])
    lb = length//20*20
    s["lengths_hist"][lb] += 1
    error = raw.get("mean_error")
    if error is not None:
        require(0 <= number(error) <= 1, "invalid mean error")
        if error > 0:
            s["quality"][lb, math.floor(-10*math.log10(error))] += 1
    if has_cond:
        confidence(s, rows[3], native, length)
    if has_fq:
        fq = rows[-1]
        require(len(fq.sequence) == length, "FASTQ length mismatch")
        edit_counts(s, fq, raw, span, sequences[donor] if after["compatible"] else None)
    s["n"] += 1


def check_previous_counts(counts, before):
    for key, field in BASE.items():
        if field in counts:
            require(integer(counts[field]) == before[key],
                    f"previous count mismatch: {field}")


def run(args):
    manifest = args.manifest
    meta = json.loads((args.previous/"sample.json").read_text(encoding="utf-8-sig"))
    require(hashlib.sha256(manifest.read_bytes()).hexdigest() == meta["manifest_sha256"],
            "manifest hash mismatch")
    constructs = list(sr.load_design(manifest).constructs)
    panel = [c.construct_id for c in constructs]
    require(panel and len(set(panel)) == len(panel) and all(panel), "invalid panel")
    native = {c.construct_id: axis(list(map(len, c.fragments))) for c in constructs}
    require(all(len(v) == SLOTS+1 for v in native.values()), "invalid design slot count")
    sequences = {c.construct_id: c.full_seq for c in constructs}
    lines = (args.previous/"targets.txt").read_text(encoding="utf-8-sig").splitlines()
    listed = [line.strip() for line in lines if line.strip()]
    targets = meta["targets"]
    require(isinstance(targets, list) and all(isinstance(d, str) for d in targets),
            "invalid target metadata")
    target_set = set(targets)
    require(targets and len(target_set) == len(targets) and target_set <= set(panel),
            "invalid targets")
    require(len(listed) == len(targets) and set(listed) == target_set, "target metadata mismatch")
    lengths = [median(len(c.fragments[i]) for c in constructs) for i in range(SLOTS)]
    # Map integer cuts onto the nearest integer cumulative median boundary.
    report = [round(x) for x in axis(lengths)]
    require(all(a < b for a, b in zip(report, report[1:])), "degenerate median axis")
    s = make_summary(meta, targets, panel, lengths)
    s["examples"] = {}
    with sr.new_directory(args.out) as stage:
        directory = Path(stage)
        with ExitStack() as stack:
            def gz(path):
                return stack.enter_context(gzip.open(path, "rt", newline="", encoding="utf-8-sig"))
            streams = [csv.DictReader(gz(args.previous/"reads.tsv.gz"), delimiter="\t"),
                       json_rows(gz(args.calls)), json_rows(gz(args.reviewed))]
            if args.conditional:
                streams.append(json_rows(gz(args.conditional)))
            if args.fastq:
                streams.append(iter_fastq(args.fastq))
            tables = [
                table(stack, directory, "classification",
                      "读段标识 前次合成报告分类 本次分类 片段基线亲本路径 最终亲本路径 原因 缺少支持的亲本 "
                      + " ".join(prefix + label for prefix in ("前次", "本次")
                                 for label in FLAG_LABELS)
                      + " 本次切换事件数 本次可定位事件数 前次精确匹配亲本 前次相容匹配亲本"),
                table(stack, directory, "fragments",
                      "读段标识 片段序号 亲本 定向读段起点 定向读段终点 得分差 原因 编辑距离 候选亲本"),
                table(stack, directory, "breakpoints",
                      "读段标识 路径转移序号 左亲本 右亲本 采用的坐标来源 原始区间并集 复核读段区间并集 设计轴候选切点 类型"),
                table(stack, directory, "losses",
                      "读段标识 缺失类型 亲本 亲本参考起点 亲本参考终点 缺失长度 片段序号 是否保留"),
                partial_table(stack, directory),
            ]
            for rows in aligned(streams):
                try:
                    process(s, rows, native, sequences, target_set, report, tables,
                            bool(args.conditional), bool(args.fastq))
                except (ValueError, KeyError, TypeError) as exc:
                    raise ValueError(f"read {rows[0]['id']!r}: {exc}") from exc
        require(s["n"] and s["n"] == integer(meta["counts"]["all"]), "read count mismatch")
        check_previous_counts(meta["counts"], s["before"])
        s["examples"] = list(s["examples"].values())
        for k in ("transitions", "quality", "links", "gaps", "pairs"):
            s[k] = [[*key, value] for key, value in sorted(s[k].items())]
        with (directory/"summary.json").open("w", encoding="utf-8") as out:
            json.dump(s, out, ensure_ascii=False, allow_nan=False, indent=2)
            out.write("\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=(
        "配对比较使用前次合成报告作为基线。片段基线来自复核记录。"
        "条件模型置信度仅统计该模型已评分的读段。断点密度为候选切点等权计数。"
        "缺失坐标为亲本参考坐标，末端不含在区间内。质量分数按平均错误率计算。"
        "既往报告未提供的路径指标及无法判定的重复片段计数为空值。"
        "片段缺失位置统计与内部缺失区间有交集的位置，允许同一位置仍有亲本支持。"
        "非目标精确匹配沿用前次质量检查前的标记。"))
    for key in ("manifest", "previous", "calls", "reviewed", "out", "conditional", "fastq"):
        parser.add_argument("--"+key, type=Path, required=key not in ("conditional", "fastq"))
    run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
