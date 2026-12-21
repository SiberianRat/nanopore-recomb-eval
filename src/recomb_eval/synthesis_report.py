"""Stream raw-read evidence into sample summaries and a Chinese cohort report."""

import argparse
import csv
import gzip
import hashlib
import html
import json
import math
import os
import shutil
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, contextmanager
from itertools import islice, zip_longest
from pathlib import Path


SCHEMA = "recomb_eval.synthesis_report.v2"
METRICS = {
    "all": "全部通过测序的读段", "eligible": "质控保留", "failed": "质控失败",
    "excluded": "质控排除路线", "poor": "全局质量差", "alert": "质量提醒",
    "standard": "标准路线", "loss": "缺失路线", "rescue": "补救路线",
    "D": "原始D", "N": "原始N", "Uraw": "原始U",
    "single": "质控前单来源", "cross": "质控前跨亲本来源",
    "uncertain": "质控前来源未决", "exact": "质控前唯一精确匹配",
    "off": "质控前非目标唯一精确匹配", "multi": "质控前多重精确匹配",
    "C": "严格设计匹配 C", "T": "长度相容 T", "other": "其余单来源",
    "X": "跨亲本重组候选 X", "pair": "已定亲本对", "unpaired": "亲本对未定",
    "selected": "已选候选断点", "complex": "未决多供体候选",
    "L": "内部缺失L", "skip": "跨片段缺失", "intra": "片段内缺失",
    "jointdel": "最终单来源缺失", "END": "端部截短", "end5": "5′端截短",
    "end3": "3′端截短", "anyloss": "内部缺失或端部截短",
    "LX": "内部缺失且跨亲本", "LU": "内部缺失且来源未决",
    "U": "来源未决 U", "ret_uncertain": "质控保留且来源不确定",
}
EXTRA = (
    "id length qc_route qc_reason global_poor quality_alert qc_strand lo hi "
    "raw_state raw_strand core_span donors events deletion_kinds truncation_5p "
    "truncation_3p final_source final_call final_status confirmed_path selected_point "
    "exact_id classification reason"
).split()
DESIGN_FIELDS = ("exact", "eligible", "C", "T")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_name(name):
    require(isinstance(name, str) and name and name == name.strip()
            and name.isprintable() and name not in (".", "..")
            and not any(ch in name for ch in "/\\:"),
            "Expected a nonempty printable sample label without path components")


def native(value):
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"Cannot encode {type(value).__name__}")


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=native,
                      allow_nan=False)


@contextmanager
def new_directory(path):
    path = Path(path).absolute()
    path.parent.mkdir(parents=True, exist_ok=True)
    if os.path.lexists(path):
        raise ValueError(f"Output already exists: {path}")
    stage = Path(tempfile.mkdtemp(prefix=f".{path.name}-", dir=path.parent))
    try:
        yield stage
        if os.path.lexists(path):
            raise ValueError(f"Output already exists: {path}")
        stage.rename(path)
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def load_design(path):
    from .bp_pipeline_v3 import _fragment_count
    from .reference import load_design_manifest

    return load_design_manifest(path, num_fragments=_fragment_count(path))


def background_cores(design, path):
    if path is None:
        return None
    from .bp_shared_background import condition

    fragments = {ref.construct_id: ref.fragments for ref in design.constructs}
    dominant, _, _ = condition(fragments, path)
    require(dominant.keys() == fragments.keys(), "Conditioned panel has different construct IDs")
    cores = [(name, b"".join(parts)) for name, parts in dominant.items()]
    require(all(core for _, core in cores), "Empty conditioned reference")
    return cores


def setup(manifest, profile, bg_cores):
    from .bp_pipeline_v3 import ADAPTIVE_V05
    from .read_qc import QCPanel

    global _panel, _cores, _bg_cores
    design = load_design(manifest)
    _panel = QCPanel(design, profile=profile, params=ADAPTIVE_V05)
    _cores = [(ref.construct_id, ref.full_seq) for ref in design.constructs]
    _bg_cores = bg_cores


def exact_hit(sequence, reverse, cores):
    """Return multiplicity capped at two, and ID only for a unique hit."""
    hit = None
    for name, core in cores:
        for oriented in (sequence, reverse):
            pos = oriented.find(core)
            if pos >= 0:
                if hit is not None or oriented.find(core, pos + 1) >= 0:
                    return 2, None
                hit = name
    return int(hit is not None), hit


def inspect(read):
    from .io_preprocess import revcomp

    reverse = revcomp(read.sequence)
    multiplicity, hit = exact_hit(read.sequence, reverse, _cores)
    qc = _panel.inspect(read)
    if _bg_cores is not None:
        _, qc["bg_hit"] = exact_hit(read.sequence, reverse, _bg_cores)
    return read.read_id, len(read.sequence), qc, multiplicity, hit


def ordered_reads(reads, manifest, profile, workers, stack, bg_cores):
    if workers == 1:
        setup(manifest, profile, bg_cores)
        yield from map(inspect, reads)
        return
    pool = stack.enter_context(ProcessPoolExecutor(
        workers, initializer=setup, initargs=(manifest, profile, bg_cores)))
    while batch := list(islice(reads, workers * 256)):
        yield from pool.map(inspect, batch, chunksize=64)


def classify(observation, raw, wrapper, lengths, targets):
    rid, length, qc, multiplicity, hit = observation
    joint = wrapper["joint"]
    require(rid == raw["id"] == wrapper["id"] == joint["id"], f"ID mismatch near {rid}")
    require(raw["length"] == length, f"Length mismatch for {rid}")
    require(raw["member_ids"] == [rid] and raw["cluster_size"] == 1
            and raw["is_consensus"] is False, f"Clustered call for {rid}")
    donors, parents = raw["donors"], joint["parents"]
    require(isinstance(donors, list) and isinstance(parents, list)
            and all(d in lengths for d in donors + parents), f"Invalid donor for {rid}")
    distinct = set(donors)
    source, call = joint["source"], joint["call"]
    require(source in ("single", "cross", "uncertain"), f"Unknown source for {rid}")
    require(not parents or (source == "cross" and len(parents) == len(set(parents)) == 2),
            f"Invalid confirmed parents for {rid}")
    state, route = raw["fused_state"], qc["route"]
    require(state in ("D", "N", "U"), f"Invalid fused state for {rid}")
    require(route in ("standard", "excluded", "loss", "rescue"), f"Unknown QC route for {rid}")
    poor, alert = bool(qc["global_poor"]), bool(qc["quality_alert"])
    eligible = route != "excluded" and not poor
    kinds = {d["kind"] for d in raw["deletions"]}
    end5 = "truncation_5p" in kinds
    end3 = "truncation_3p" in kinds
    skip = eligible and "recomb_skip" in kinds
    intra = eligible and "intra_deletion" in kinds
    jointdel = eligible and source == "single" and call == "deletion"
    internal = skip or intra or jointdel
    end = eligible and (end5 or end3)
    clean_single = eligible and source == "single" and not (kinds or jointdel or end)
    correct = clean_single and hit in targets
    events = raw["events"]
    # A path can leave a donor and return in an ordinary series of transitions.
    seen = set()
    returned = False
    previous = None
    for event in events:
        returned |= any("return" in str(event[k]).lower() for k in ("kind", "status"))
        for donor in (event["left"], event["right"]):
            if donor is not None and donor != previous:
                returned |= donor in seen
                seen.add(donor)
                previous = donor
    lo, hi = qc["lo"], qc["hi"]
    relaxed_id = hit if correct else None
    if (not correct and clean_single and route != "loss" and not returned
            and len(distinct) == 1 and distinct <= targets
            and qc["strand"] == raw["strand"] and qc["strand"] in ("+", "-")
            and lo is not None and hi is not None and hi > lo):
        donor = next(iter(distinct))
        size = lengths[donor]
        if abs(hi - lo - size) <= max(3, math.ceil(.02 * size)):
            relaxed_id = donor
    cross = eligible and source == "cross"
    unresolved = not eligible or source == "uncertain"
    group = "U" if unresolved else "X" if cross else "C" if correct else "other"
    flags = dict.fromkeys(METRICS, 0)
    flags.update(all=1, eligible=eligible, failed=not eligible, poor=poor, alert=alert,
                 exact=hit is not None, off=hit is not None and hit not in targets,
                 multi=multiplicity > 1, T=relaxed_id is not None,
                 pair=cross and bool(parents), unpaired=cross and not parents,
                 selected=cross and joint["selected_point"] is not None,
                 complex=eligible and source == "uncertain" and state == "D" and len(distinct) >= 2,
                 L=internal, skip=skip, intra=intra, jointdel=jointdel, END=end,
                 end5=eligible and end5, end3=eligible and end3, anyloss=internal or end,
                 LX=internal and cross, LU=internal and unresolved,
                 ret_uncertain=eligible and source == "uncertain")
    for key in (group, route, "Uraw" if state == "U" else state, source):
        flags[key] = 1
    flags = {k: int(v) for k, v in flags.items()}
    if "bg_hit" in qc:
        flags["C_bg"] = int(clean_single and qc["bg_hit"] in targets)
    reason = ("qc_excluded" if route == "excluded" else "global_poor" if poor else
              "source_uncertain" if unresolved else "cross" if cross else
              "target_exact" if correct else "deletion_or_end" if not clean_single else
              "off_list" if hit else "multiple_exact" if multiplicity else "no_exact")
    audit = [rid, length, route, qc["reason"], int(poor), qc["quality_alert"], qc["strand"],
             lo, hi, state, raw["strand"], compact(raw["core_span"]), compact(donors),
             compact(events), compact(sorted(kinds)), int(raw["truncation_5p"]),
             int(raw["truncation_3p"]), source, call,
             joint["status"], compact(parents), compact(joint["selected_point"]), hit,
             group, reason]
    return audit, flags, hit, relaxed_id


def validate(s):
    require(s["schema"] == SCHEMA, "Unsupported sample schema")
    validate_name(s["name"])
    c = s["counts"]
    n = c["all"]
    require(n > 0 and all(type(c[k]) is int and 0 <= c[k] <= n for k in METRICS),
            "Invalid sample counts")
    bg = c["C_bg"]
    require(bg is None or (type(bg) is int and 0 <= bg <= c["C"] + c["other"]),
            "Invalid conditioned match count")
    for keys in (("eligible", "failed"), ("C", "other", "X", "U"),
                 ("excluded", "standard", "loss", "rescue"), ("D", "N", "Uraw"),
                 ("single", "cross", "uncertain")):
        require(sum(c[k] for k in keys) == n, f"Counts do not partition reads: {keys}")
    require(c["pair"] + c["unpaired"] == c["X"] and c["selected"] <= c["X"]
            and c["failed"] + c["ret_uncertain"] == c["U"]
            and c["C"] <= c["T"] <= c["C"] + c["other"]
            and c["complex"] <= c["ret_uncertain"]
            and c["LX"] + c["LU"] <= c["L"]
            and max(c["L"], c["END"]) <= c["anyloss"] <= min(c["eligible"], c["L"] + c["END"]),
            "Inconsistent secondary counts")
    designs, targets = s["designs"], s["targets"]
    require(targets and len(targets) == len(set(targets)) and set(targets) <= designs.keys(),
            "Invalid target list")
    for key in ("exact", "C", "T"):
        require(sum(d[key] for d in designs.values()) == c[key], f"Invalid design total {key}")
    require(sum(d["exact"] for k, d in designs.items() if k not in set(targets)) == c["off"],
            "Invalid off-list count")
    for k, d in designs.items():
        require(0 <= d["C"] <= d["eligible"] <= d["exact"]
                and d["C"] <= d["T"] and (k in targets or not d["T"]), "Invalid design counts")


def check_calibration(run, source, num):
    """Compare calibration metadata where recorded by the upstream summary."""
    for key in ("profile_source", "calibration_source", "error_profile_source"):
        if key in run:
            require(run[key] == source, f"Calibration source differs from {key}")
    for key in ("calibration_n", "calibration_reads", "n_calibration_reads",
                "profile_n_reads", "profile_reads_used", "calibration_reads_used"):
        if key in run:
            require(run[key] == num, f"Calibration read count differs from {key}")
    calibration = run.get("self_calibration")
    if isinstance(calibration, dict):
        for key, expected in (("source", source), ("n_reads", num), ("reads_used", num)):
            if key in calibration:
                require(calibration[key] == expected, f"Calibration mismatch at {key}")


def sample(a):
    from .bp_deletions import _thresholds
    from .bp_pipeline_v3 import ADAPTIVE_V05, self_calibrate_profile
    from .error_profile import error_profile_sha256
    from .io_preprocess import iter_fastq
    from .params import params_sha256
    from .read_qc import QCPanel

    validate_name(a.name)
    require(a.workers > 0, "Worker count must be positive")
    design = load_design(a.manifest)
    bg_cores = background_cores(design, a.background)
    lengths = {r.construct_id: len(r.full_seq) for r in design.constructs}
    require(lengths and all(lengths.values()) and len(lengths) == len(design.constructs),
            "Empty or duplicate manifest constructs")
    listing = [line.strip() for line in a.targets.read_text(encoding="utf-8-sig").splitlines()
               if line.strip()]
    targets = set(listing)
    require(listing and len(listing) == len(targets), "Empty or duplicate target list")
    require(targets <= lengths.keys(), f"Unknown targets {sorted(targets - lengths.keys())}")
    run = json.loads(a.summary.read_text(encoding="utf-8-sig"))
    require(run["clustering"]["enabled"] is False, "Expected non-clustered pipeline summary")
    profile, source, num = self_calibrate_profile(iter_fastq(a.fastq), design, ADAPTIVE_V05)
    digest = error_profile_sha256(profile)
    require(digest == run["profile_sha256"], "Self-calibrated profile hash mismatch")
    require(params_sha256(ADAPTIVE_V05) == run["params_sha256"], "Pipeline parameter hash mismatch")
    check_calibration(run, source, num)
    panel = QCPanel(design, profile=profile, params=ADAPTIVE_V05)
    minimum, trunc = _thresholds(profile, panel.geometry, ADAPTIVE_V05)
    designs = {k: dict.fromkeys(DESIGN_FIELDS, 0) for k in lengths}
    counts = Counter(dict.fromkeys(METRICS, 0))
    seen = set()
    with new_directory(a.out) as stage:
        with ExitStack() as stack:
            def gz(path, mode):
                return stack.enter_context(gzip.open(path, mode, encoding="utf-8", newline=""))
            calls, joint = gz(a.calls, "rt"), gz(a.joint, "rt")
            writer = csv.writer(gz(stage / "reads.tsv.gz", "wt"), delimiter="\t")
            writer.writerow([*EXTRA, "relaxed_id", *METRICS, "C_bg"])
            reads = ordered_reads(iter(iter_fastq(a.fastq)), a.manifest, profile, a.workers,
                                  stack, bg_cores)
            for i, triple in enumerate(zip_longest(reads, calls, joint), 1):
                obs, raw, final = triple
                require(None not in triple, f"Input streams differ in length at record {i}")
                require(obs[0] not in seen, f"Duplicate read ID at record {i}")
                seen.add(obs[0])
                row, flags, hit, relaxed = classify(obs, json.loads(raw), json.loads(final),
                                                    lengths, targets)
                counts.update(flags)
                if hit is not None:
                    designs[hit]["exact"] += 1
                    designs[hit]["eligible"] += flags["eligible"]
                    designs[hit]["C"] += flags["C"]
                if relaxed is not None:
                    designs[relaxed]["T"] += 1
                writer.writerow([*row, relaxed, *(flags[k] for k in METRICS),
                                 flags.get("C_bg", "—")])
        require(counts["all"] == run["n_reads"], "Read total differs from pipeline summary")
        counts["C_bg"] = counts["C_bg"] if bg_cores is not None else None
        result = dict(schema=SCHEMA, name=a.name, batch=a.batch, note=a.note,
                      targets=listing, designs=designs, counts=counts,
                      manifest_sha256=hashlib.sha256(a.manifest.read_bytes()).hexdigest(),
                      panel_size=len(lengths), length_range=[min(lengths.values()), max(lengths.values())],
                      profile_sha256=digest, profile_source=getattr(profile, "source", source),
                      calibration_source=source, calibration_n=num, params_sha256=run["params_sha256"],
                      min_dels=minimum, trunc=trunc)
        validate(result)
        shutil.copyfile(a.targets, stage / "targets.txt")
        (stage / "sample.json").write_text(compact(result) + "\n", encoding="utf-8")


def rate(n, total):
    return f"{100 * n / total:.2f}%" if total else "—"


def portion(value, total):
    return "—" if value is None else f"{rate(value, total)}（{value:,}）"


def table(headers, rows, text_columns=(0,), batch_starts=()):
    def esc(v):
        return html.escape(str(v), quote=True)

    def cell(i, value):
        cls = "text" if i in text_columns else "number"
        if type(value) is int or "％" in str(value) or "%（" in str(value):
            cls += " keep"
        display = f"{value:,}" if type(value) is int else value
        return f'<td class="{cls}">{esc(display)}</td>'

    head = "".join(f"<th>{esc(v)}</th>" for v in headers)
    body = []
    for index, row in enumerate(rows):
        start = '<tr class="batch-start">' if index in batch_starts else "<tr>"
        body.append(start + "".join(cell(i, v) for i, v in enumerate(row)) + "</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"


CSS = """
@page{size:A4 landscape;margin:0}
*{box-sizing:border-box}body{margin:0;background:#e8f0ef;color:#18344b;
font:15px/1.45 system-ui,'Microsoft YaHei',sans-serif}
section{width:297mm;min-height:208mm;padding:12mm;background:white;margin:0 auto 8px;
break-after:page}section:last-child{break-after:auto}h1{font-size:26px;color:#103954;
border-bottom:3px solid #16847f;padding-bottom:6px;margin:0 0 12px}
h2{font-size:18px;color:#08746e}p{max-width:95ch}table{width:100%;border-collapse:collapse;
font-size:14px;line-height:1.25}thead{display:table-header-group}th,td{text-align:left;padding:4px;
overflow-wrap:anywhere;border-bottom:1px solid #d2e1e0}th{background:#dcefeb;color:#104d53}
td.number{text-align:right;font-variant-numeric:tabular-nums}
td.keep,td.text,th:first-child,th:nth-child(2){white-space:nowrap}
.batch-start td{border-top:2px solid #508882}
.note-key{font-size:14px;line-height:1.4;margin:6px 0 0;max-width:none;overflow-wrap:anywhere}
.note-key b{color:#075653}
aside{margin-top:8px;padding:6px 10px;border-left:4px solid #16847f;background:#edf6f4}
h2{margin:12px 0 4px}h2+p{margin-top:0}
tr{break-inside:avoid}tbody tr:nth-child(even){background:#f4f8f8}
@media print{body{background:white}section{margin:0}
section>p{margin:5px 0 8px}section>.note-key{margin:6px 0 0}
td,th{padding:3px 4px}
th,aside{print-color-adjust:exact;-webkit-print-color-adjust:exact}}
"""


def report(samples, example):
    pages = []
    notes = {}
    total_reads = sum(s["counts"]["all"] for s in samples)
    panel_size = samples[0].get("panel_size", len(samples[0]["designs"]))

    def highest_fraction(key):
        return max(samples, key=lambda s: s["counts"][key] / s["counts"]["all"])

    def sample_label(s):
        return html.escape(s["name"].strip() or "该样品")

    def append(title, explanation, headers, rows, notice="", text_columns=(0,), note_key=False):
        printed_notes = set()
        for i in range(0, len(rows), 12):
            chunk = samples[i:i + 12]
            starts = {j for j in range(1, len(chunk)) if chunk[j]["batch"] != chunk[j - 1]["batch"]}
            key = ""
            if note_key:
                entries = []
                for s in chunk:
                    note = s["note"]
                    if note in notes and note not in printed_notes:
                        entries.append(f"<b>[{notes[note]}]</b> {html.escape(note)}")
                        printed_notes.add(note)
                if entries:
                    key = '<p class="note-key"><strong>设计范围</strong>　' + "　".join(entries) + "</p>"
            pages.append(f"<section><h1>{title}</h1><p>{explanation}</p>"
                         + table(headers, rows[i:i + 12], text_columns, starts) + key
                         + (f"<aside>{notice}</aside>" if notice else "") + "</section>")

    overview, exact, sources, losses = [], [], [], []
    for s in samples:
        c, name, targets = s["counts"], s["name"], s["targets"]
        n = c["all"]
        overview.append([s["batch"], name, n, *(portion(c[k], n) for k in "CXLUT")])
        note = s["note"]
        key = f"[{notes.setdefault(note, len(notes) + 1)}]" if note.strip() else "—"
        exact.append([name, key, len(targets), c["eligible"], c["exact"], c["off"],
                      c["multi"], c["C"], portion(c["C_bg"], n), c["T"]])
        sources.append([name, c["X"], c["pair"], c["unpaired"], c["selected"], c["failed"],
                        c["excluded"], c["poor"], c["ret_uncertain"], portion(c["complex"], n), c["U"]])
        thresholds = s["min_dels"]
        if isinstance(thresholds, dict):
            thresholds = " / ".join(f"{k}={v}" for k, v in thresholds.items())
        elif isinstance(thresholds, list):
            thresholds = " / ".join(map(str, thresholds))
        losses.append([name, thresholds, s["trunc"], c["skip"], c["intra"], c["jointdel"],
                       portion(c["L"], n), c["end5"], c["end3"], portion(c["END"], n),
                       c["anyloss"], c["LX"], c["LU"]])
    highest_u = highest_fraction("U")
    u = highest_u["counts"]
    takeaway = (f"{sample_label(highest_u)} 的来源未决比例最高（{rate(u['U'], u['all'])}），"
                f"其中 {u['failed']:,} 条质控失败，{u['ret_uncertain']:,} 条通过质控后仍无法确定来源。"
                "未决比例高时，不能凭较低的 X 为样品排序。")
    append("样品结果总览",
           f"<strong>{len(samples):,} 个样品　·　{total_reads:,} 条通过测序的读段　·　"
           f"参考面板含 {panel_size:,} 个设计</strong><br>"
           "各比例的分母为本样品全部通过测序的读段（pass），括号内为条数。X 表示读段不同部分更符合不同亲本。"
           "L 可与 X 或 U 重叠，长度相容 T 包含 C。",
           ["批次", "样品", "全部 pass", "严格设计匹配 C", "跨亲本候选 X",
            "内部缺失 L", "来源未决 U", "长度相容 T"], overview,
           "<strong>严格设计匹配只能作为正确合成的观测代理。</strong>测序误差或样品与参考模板的差异都可能使 C 为零，"
           "不能由此推算合成产率。<br>" + takeaway,
           text_columns=(0, 1))
    append("有多少读段与预期设计完全一致", "质控前在两个方向搜索全部原始设计，要求完整核心逐碱基一致，忽略侧翼。"
           "唯一匹配包含非目标，多处命中另计。C 还要求命中目标、通过质控、最终单来源且无缺失或截短标记。",
           ["样品", "范围", "目标数", "质控保留", "唯一匹配", "其中非目标",
            "多重匹配", "原设计 C", "样品模板 C_bg", "长度相容 T"], exact,
           "C_bg 是附加比较，只替换样品背景位点，再按相同规则匹配。差值反映模板选择的影响，不能据此确认变异。"
           "破折号表示未运行。", text_columns=(0, 1), note_key=True)
    highest_complex = highest_fraction("complex")
    cx = highest_complex["counts"]
    source_example = (f"{sample_label(highest_complex)} 的未决多供体占比最高。其 X 占全部读段的 "
                      f"{rate(cx['X'], cx['all'])}，另有 {portion(cx['complex'], cx['all'])} "
                      "带原始多供体信号但归入 U，不能计作已确认的跨亲本事件。")
    append("跨亲本候选与来源未决", "X 表示最终复核支持跨亲本来源。亲本对可以未定，选出候选断点也不保证位置准确。"
           "该比例描述读段的来源判定，不能直接估计物理重组率。",
           ["样品", "跨亲本 X", "亲本对已定", "亲本对未定", "已选断点", "质控失败",
            "排除路线", "全局质量差", "保留后不确定", "未决多供体占全部", "来源未决 U"], sources,
           "U = 质控失败 + 保留后来源不确定。排除路线与全局质量差可重叠。未决多供体指原始检测提示重组、"
           "涉及至少两个供体且质控保留后仍未决的读段。<br>" + source_example)
    append("内部缺失与端部截短", "仅计质控保留读段。阈值 m 只用于片段内缺失，按缺口处连续相同碱基数"
           "分为 1、2、3、4、≥5 五档，单位为碱基。跳段信号可只跨越部分片段。"
           "跳段、片段内缺失与复核支持的单来源缺失合并去重得到 L。",
           ["样品", "片段内阈值 m", "截短阈值", "跳段信号", "片段内", "单来源缺失", "内部 L",
            "5′端", "3′端", "端部 END", "任一缺失或截短", "L∩X", "L∩U"], losses,
           "5′或3′端达到上游截短标记条件才计入 END，两端均有标记只计一次。端点投影偏短可来自覆盖不足，"
           "不能据此确认分子发生真实缺失。末两列为同一读段同时具有两种判断的数量。")
    s = next(item for item in samples if item["name"] == example)
    c = s["counts"]
    pages.append("<section><h1>用一个样品复算结果</h1><h2>" + html.escape(example)
                 + "</h2><p>分子取相应指标的读段数，分母取该样品全部通过测序的读段数。</p>"
                 + table(["指标", "读段数 ÷ 全部读段", "占全部"], [
                     [METRICS[k], f"{c[k]:,} ÷ {c['all']:,}", rate(c[k], c["all"])] for k in "CXLUT"])
                 + "<h2>核对来源分区</h2><p>C + 其余单来源 + X + U = 全部读段。代入本样品得到 "
                 + f"{c['C']:,} + {c['other']:,} + {c['X']:,} + {c['U']:,} = {c['all']:,}。</p>"
                 + "<h2>为什么原始 N 不能代替 C</h2><p>原始 N 表示原始检测未判为重组。单来源读段也可能有错配、"
                 "缺失或端部截短，C 还要求完整核心严格匹配目标。统计单位是一次测序得到的读段，"
                 "未按原始分子去重，因此读段数不能直接换算成独立分子数。</p>"
                 + "<h2>如果只看质控保留读段</h2><p>排除路线或全局质量差均归入 U。单独的局部警报仍可保留。"
                 + f"条件比例只在保留读段中取分子和分母，本例条件 U 为 {c['ret_uncertain']:,} ÷ "
                 + f"{c['eligible']:,}，结果为 {rate(c['ret_uncertain'], c['eligible'])}。</p></section>")
    pages.append("<section><h1>如何从原始读段复现判定</h1>"
                 "<h2>按样品估计测序误差</h2><p>从最先读入的至多 2,000 条读段中，选至多 400 条高质量、"
                 "可用单个连续区段拟合的读段。少于 15 条时使用备用参数。该误差模型用于原始检测和质控，"
                 "竞争复核使用标准 Phred 默认设置，质量分数 Q 对应的碱基错误概率为 p = 10<sup>−Q/10</sup>。</p>"
                 "<h2>检查方向与读段质量</h2><p>对照全参考面板检查方向、匹配支持、过长跨度、未确定碱基 N 和截短。"
                 "典型片段上的预期错误数超过自适应阈值，或大范围低质量伴局部警报，归入全局质量差。</p>"
                 "<h2>比较来源解释</h2><p>按全长编辑距离（ED）筛选候选。ED 是把一条序列变成另一条所需的插入、"
                 "缺失和替换的最少总次数。按碱基质量比较单次跨亲本、单亲本、单碱基变异和缺口解释，再复核末端。"
                 "多次事件、跳段伴跨亲本及回跳超出单事件范围，无法判定时归入 U。模型按观测数据的拟合情况"
                 "作启发式判断，缺少逐读段真值来验证准确率。</p>"
                 "<h2>计算片段内缺失阈值</h2><p>在每个连续相同碱基长度档，取 2 至 40 中满足 "
                 "P开 × P延<sup>m−1</sup> &lt; 10<sup>−4</sup> ÷ 参考长度中位数的最小整数 m，"
                 "无解时取 40。P开为打开缺口的概率，P延为延长缺口的概率。结构上跳过片段与单来源复核支持的缺失"
                 "分别记录，可在同一读段重叠。</p>"
                 "<h2>区分序列匹配与长度检查</h2><p>C 要求完整核心编辑距离为零。T 除 C 外，还纳入质控保留、"
                 "无缺失标记及缺失路线、无回跳、唯一供体属于目标的单来源读段。两个端点须有效，方向与原始检测一致。"
                 "跨度与供体长度之差的绝对值不超过 3 个碱基与供体长度 2% 向上取整的较大值。"
                 "长度检查不能识别等长替换。单条读段缺少独立真值，各样品也没有固定的全局错误率。</p></section>")
    return ('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>逐读段实验报告</title>'
            f"<style>{CSS}</style><body>" + "".join(pages) + "</body></html>")


def csv_label(value):
    if value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def render(a):
    samples = [json.loads(p.read_text(encoding="utf-8-sig")) for p in a.samples]
    for s in samples:
        validate(s)
    names = [s["name"] for s in samples]
    require(len(names) == len(set(names)), "Duplicate sample names")
    require(len({s["manifest_sha256"] for s in samples}) == 1, "Different design manifests")
    example = names[0] if a.example is None else a.example
    require(example in names, "Unknown example sample")
    with new_directory(a.out) as stage:
        with (stage / "counts.csv").open("w", newline="", encoding="utf-8-sig") as handle:
            w = csv.writer(handle)
            conditional = {"C": "C", "T": "T", "X": "X", "L": "L", "U": "ret_uncertain"}
            w.writerow(["批次", "样本", "备注", *(h for v in METRICS.values() for h in
                        (v, v + "占全部")), *(k + "占QC保留" for k in conditional),
                        "内部缺失阈值", "截短阈值", "C_bg", "C_bg占全部"])
            for s in samples:
                c = s["counts"]
                bg = c["C_bg"]
                labels = [csv_label(s[key]) for key in ("batch", "name", "note")]
                w.writerow([*labels, *(v for k in METRICS for v in
                           (c[k], rate(c[k], c["all"]))), *(rate(c[k], c["eligible"])
                           for k in conditional.values()), s["min_dels"], s["trunc"],
                           "—" if bg is None else bg, "—" if bg is None else rate(bg, c["all"])])
        with (stage / "designs.csv").open("w", newline="", encoding="utf-8-sig") as handle:
            w = csv.writer(handle)
            w.writerow(["批次", "样本", "构建体", "非目标", "唯一精确", "质控保留且精确", "C", "T"])
            for s in samples:
                labels = [csv_label(s[key]) for key in ("batch", "name")]
                for k, d in s["designs"].items():
                    w.writerow([*labels, csv_label(k), int(k not in s["targets"]),
                                *(d[field] for field in DESIGN_FIELDS)])
        (stage / "report.html").write_text(report(samples, example), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    p = subs.add_parser("sample")
    for key in ("manifest", "fastq", "calls", "summary", "joint", "targets", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    for key in ("name", "batch"):
        p.add_argument("--" + key, required=True)
    p.add_argument("--background", type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--note", default="")
    r = subs.add_parser("render")
    r.add_argument("--out", required=True, type=Path)
    r.add_argument("--example")
    r.add_argument("samples", type=Path, nargs="+")
    args = parser.parse_args(argv)
    try:
        (sample if args.command == "sample" else render)(args)
    except (ValueError, KeyError, TypeError, OSError, EOFError) as exc:
        parser.exit(2, f"{args.command} failed: {exc}\n")


if __name__ == "__main__":
    main()
