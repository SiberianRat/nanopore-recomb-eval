"""Offline cohort reports from public collector summaries."""

import argparse
import base64
import csv
import hashlib
import html
import json
import math
import statistics
import sys
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


VERSION = "0.6.0"
STAGES = {"before": "旧版报告", "intermediate": "片段复核前", "after": "最终结果"}
METRICS = {
    "exact": "严格设计匹配", "compatible": "长度相容目标", "cross": "跨亲本重组",
    "loss": "内部缺失", "unresolved": "来源未决", "failed": "质量未通过",
    "end": "末端截短", "cross_loss": "跨亲本重组且内部缺失", "off": "非目标设计",
    "unpaired": "亲本未配对", "unsupported": "缺乏支持", "located": "已定位事件",
    "events": "切换事件", "backjump": "逆向跳转", "missing_path": "缺乏明确路径",
}
CORE = ("exact", "cross", "loss", "unresolved", "compatible")
BASE = ("exact", "compatible", "cross", "loss", "unresolved", "failed", "end", "cross_loss")
FINAL = ("unpaired", "unsupported", "located", "events", "backjump", "missing_path", "off")
CONF = {"cross": "跨亲本重组支持", "path": "路径支持", "cover": "覆盖支持"}
POS = {
    "resolved": "亲本已判定", "other": "其他亲本", "missing": "与内部缺失重叠",
    "unknown": "亲本未知", "repeat": "重复位置",
}
JUNCTION = {"eligible": "可评估", "definite": "确定", "possible": "可能（含确定）"}
LOCATION_KINDS = ("仅接点", "仅片段内部", "两者皆可能", "证据不足")
NA = "—"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def count(x):
    return type(x) is int and x >= 0


def number(x):
    return type(x) in (int, float) and math.isfinite(x)


def label(x):
    return isinstance(x, str) and bool(x.strip())


def counts(mapping, where, upper=None, nullable=False):
    require(isinstance(mapping, dict), where)
    for key, value in mapping.items():
        if value is None and nullable:
            continue
        require(count(value) and (upper is None or value <= upper), f"{where}.{key}")


def distinct_ids(values, where):
    require(isinstance(values, list) and all(map(label, values)), where)
    require(len(values) == len(set(values)), f"{where} 含重复标识符")


def rows_of(value, size, where):
    require(isinstance(value, list), where)
    for row in value:
        require(isinstance(row, list) and len(row) == size and count(row[-1]), where)
    return value


def binned(s, key, *, decimal=False, weighted=False):
    values = s[key]
    require(isinstance(values, dict), key)
    for k, v in values.items():
        bin_value = float(k) if decimal else int(k)
        require(math.isfinite(bin_value), key)
        require(number(v) and v >= 0 if weighted else count(v), key)


def validate(s):
    require(isinstance(s, dict), "摘要必须是对象")
    require(label(s["name"]) and isinstance(s["batch"], str), "样本名称或批次无效")
    n = s["n"]
    require(count(n), "读段总数无效")
    digest = s["manifest_sha256"]
    require(isinstance(digest, str) and len(digest) == 64
            and all(c in "0123456789abcdefABCDEF" for c in digest), "设计清单摘要无效")
    panel = s["panel"]
    distinct_ids(panel, "设计清单")
    distinct_ids(s["targets"], "目标设计")
    require(panel and set(s["targets"]) <= set(panel), "目标设计不在清单中")
    require(isinstance(s["lengths"], list) and len(s["lengths"]) == 15
            and all(number(v) and v > 0 for v in s["lengths"]), "设计位置长度无效")
    for stage in STAGES:
        m = s[stage]
        needed = BASE + (FINAL if stage == "after" else ())
        require(isinstance(m, dict) and all(k in m for k in needed), STAGES[stage])
        for k in METRICS.keys() & m.keys():
            v = m[k]
            if v is None and k not in CORE + ("failed",):
                continue
            require(count(v) and (k in ("events", "located") or v <= n), f"{STAGES[stage]} {METRICS[k]}")
        require(m["failed"] <= m["unresolved"], "质量未通过数超过来源未决数")
        if m["cross_loss"] is not None:
            require(m["cross_loss"] <= min(m["loss"], m["cross"]), "交集超过边际计数")
    after = s["after"]
    for key in ("partial_reads", "partial_intervals", "edit_n", "confidence_n"):
        require(count(s[key]), key)
    require(s["edit_n"] <= n and s["confidence_n"] <= n, "条件子集大于总数")
    require(s["partial_reads"] <= s["partial_intervals"]
            and s["partial_reads"] <= after["cross"], "局部支持计数不一致")
    if after["missing_path"] is not None:
        require(s["partial_reads"] <= after["missing_path"], "局部支持超过无路径读段数")
    for key in ("composition", "classes", "switches", "qc_reasons", "losses", "kinds"):
        counts(s[key], key)
    require(sum(s["composition"].values()) == n, "互斥组成总数不一致")
    require(set(s["kinds"]) <= set(LOCATION_KINDS), "事件定位类别无效")
    for key in ("classes", "switches"):
        require(sum(s[key].values()) == after["cross"], f"{key} 与跨亲本重组读段总数不一致")
    trans = rows_of(s["transitions"], 3, "分类变化")
    require(all(label(a) and label(b) for a, b, _ in trans)
            and sum(v for _, _, v in trans) == n, "互斥分类变化总数不一致")
    designs = s["designs"]
    require(isinstance(designs, dict) and set(designs) <= set(panel), "设计编号无效")
    for d in designs.values():
        require(isinstance(d, dict) and {"exact", "compatible", "off"} <= d.keys(), "设计计数缺项")
        counts(d, "设计计数", n)
    for key, levels in (("edit", (0, 2, 10, 20, 50, 100)), ("normalized", (0, 1, 2, 5, 10))):
        counts(s[key], key, s["edit_n"])
        require(set(s[key]) <= {str(i) for i in levels}, key)
        seq = [s[key][str(i)] for i in levels if str(i) in s[key]]
        require(seq == sorted(seq), f"{key} 累计计数下降")
    for key, size, fields in (("positions", 15, POS), ("junctions", 14, JUNCTION)):
        require(isinstance(s[key], list) and len(s[key]) == size, key)
        for row in s[key]:
            require(isinstance(row, dict) and fields.keys() <= row.keys(), key)
            for k in fields:
                v = row[k]
                require((k == "repeat" and v is None) or (count(v) and v <= n), f"{key}.{k}")
            if key == "junctions":
                require(row["definite"] <= row["possible"] <= row["eligible"], "接点分子超过分母")
    for a, b, _ in rows_of(s["links"], 3, "位置连接"):
        require(count(a) and count(b) and 1 <= a <= 15 and 1 <= b <= 15, "位置连接越界")
    for a, b, _ in rows_of(s["pairs"], 3, "亲本配对"):
        require(a in panel and b in panel, "亲本不在清单中")
    for a, b, _ in rows_of(s["gaps"], 3, "缺失坐标"):
        require(count(a) and count(b) and a <= b, "缺失坐标无效")
    for a, b, _ in rows_of(s["quality"], 3, "质量分箱"):
        require(number(a) and number(b), "质量分箱无效")
    for key in ("lengths_hist", "gap_lengths", "width"):
        binned(s, key)
    for key in ("density", "offsets"):
        binned(s, key, decimal=True, weighted=True)
    confidence = s["confidence"]
    require(isinstance(confidence, dict) and set(confidence) <= CONF.keys(), "条件评分无效")
    for bins in confidence.values():
        require(isinstance(bins, list) and len(bins) == 10 and all(map(count, bins))
                and sum(bins) <= s["confidence_n"], "条件评分分箱无效")
    require(isinstance(s["examples"], list) and len(s["examples"]) <= 8, "示例索引无效")
    for e in s["examples"]:
        require(label(e["id"]) and label(e["category"]), "示例缺少标识或类别")
        for k in ("labels", "margins"):
            require(isinstance(e[k], list) and len(e[k]) == 15, "示例位置数无效")
        require(all(v is None or label(v) for v in e["labels"])
                and all(v is None or number(v) for v in e["margins"]), "示例位置证据无效")


def load_samples(paths):
    require(1 <= len(paths) <= 12, "每份报告需要一至十二个样本")
    samples, hashes, names = [], [], set()
    for index, path in enumerate(paths, 1):
        raw = Path(path).read_bytes()
        try:
            s = json.loads(raw.decode("utf-8-sig"))
            validate(s)
        except (ValueError, KeyError, TypeError, OverflowError) as exc:
            raise ValueError(f"第 {index} 个摘要无效（{exc}）") from exc
        require(s["name"] not in names, "样本名称必须唯一")
        if samples:
            first = samples[0]
            require(first["manifest_sha256"].lower() == s["manifest_sha256"].lower()
                    and first["panel"] == s["panel"] and first["lengths"] == s["lengths"],
                    "样本的设计清单或位置轴不一致")
        names.add(s["name"])
        samples.append(s)
        hashes.append(hashlib.sha256(raw).hexdigest())
    return samples, hashes


def pct(num, den):
    return 100 * num / den if num is not None and den else None


def uniform(values):
    if not values or not sum(values):
        return None, None, None
    ordered = sorted(values)
    size = len(ordered)
    def quantile(p):
        i = (size - 1) * p
        lo = math.floor(i)
        return ordered[lo] + (i - lo) * (ordered[math.ceil(i)] - ordered[lo])
    gini = sum((2*i - size - 1)*v for i, v in enumerate(ordered, 1)) / (size * sum(ordered))
    low = quantile(.1)
    return statistics.pstdev(ordered) / statistics.mean(ordered), gini, quantile(.9)/low if low else None


METHOD = (
    ("统计范围", "每一行样本对应一个输入摘要。批次和样本名称来自输入，样本按输入顺序排列。"
     "全体读段百分比等于计数除以该样本读段总数乘一百。不同目标集合分别按本样本计算。"),
    ("比较阶段", "旧版报告指上一版完整合成分析结果。片段复核前指紧邻最终复核的基线。"
     "百分点变化等于最终阶段的百分比减去对应基线的百分比，两个阶段均以全体读段为分母。"),
    ("严格设计匹配", "分子为质量保留、来源单一的读段，其中完整目标核心序列在正反两个方向搜索后"
     "得到唯一的完全匹配，且无内部缺失或末端截短。除以全部读段数得到正确合成率的观测代理。"
     "即使结构和长度相容，核心序列中的碱基差异、测序错误或匹配不唯一也可使严格匹配数为零。"),
    ("长度相容目标", "包含严格匹配及放宽条件的目标读段。后者要求原分类为单一目标亲本，方向与端点"
     "有效且一致，无返回证据。跨度与目标长度之差的绝对值至多为三个碱基或目标长度的百分之二"
     "向上取整值，取两者较大者。沿用先前分类，再筛选质量保留、单一来源且无缺失的读段。"
     "这一规则使相容分类在复核中保持稳定，不能据此推断真实正确合成率提高。"),
    ("非目标设计", "质量筛选前唯一归属到非目标设计的读段计入分子。汇总百分比以全部读段为分母。"),
    ("质量与分母", "质量控制（QC，quality control）保留数等于总数减质量未通过数。来源未决包含质量未通过。"
     "保留读段中的来源未决数等于来源未决减质量未通过，保留率表中的其他分子取最终保留分类计数。"
     "来源未决原因按采集器记录的理由计数，占比以全部来源未决读段为分母。"),
    ("结构指标", "跨亲本重组指具有多个亲本来源证据的读段。内部缺失指存在内部序列丢失的读段。"
     "两项可重叠，交集单列。末端截短单独统计。逆向跳转表示路径回到较早位置。"
     "重复位置不能由每个位置仅一个匹配结果判定。缺失值保留为不可评估。"),
    ("路径与事件", "缺乏明确路径表示跨亲本重组读段未获得完整路径。其中有局部证据的读段每条计一次。"
     "另按原始事件序号统计获得局部支持的事件，一个事件可有多个候选区间。未配对指未获得亲本配对，"
     "缺乏支持指缺少相应定位证据。切换事件与已定位事件都按事件计数，一条读段可发生多次切换。"
     "事件数除以全体读段数再乘一百，表示每百条读段的事件数。"),
    ("组成与分类变化", "组成是互斥读段类别。分类变化按原类别和最终类别成对计数，每条读段只计一次。"
     "路径类别与切换次数分布以全部跨亲本重组读段为分母，未定表示未获得次数。"
     "左右亲本标识符表示有序配对，配对表的占比按所列配对计数总和计算。"),
    ("位置与接点", "十五个设计位置按原顺序编号。位置表分别给出亲本已判定、其他亲本、"
     "与原始内部缺失重叠、亲本未知和重复位置的读段计数，分母为全体读段。"
     "连接记录非重叠且已判定的相邻匹配，分母为记录的连接总数。十四个接点分别以两侧相邻"
     "位置的亲本均已判定且符合条件的读段为分母。确定表示候选切点仅投影到该接点一个边界。"
     "可能包含确定，也包含候选切点覆盖该边界且可能位于片段内部的情况。"),
    ("定位不确定性", "定位类别按事件计数。读段上不相交的候选切点投影到设计位置中位长度构成的坐标轴，"
     "候选切点等权分摊。密度和距最近接点偏移量记录投影权重，不能解释为后验概率或原生序列精确碱基坐标。"
     "区间宽度记录每个事件的候选碱基数。缺失坐标保留亲本原生坐标和采集器端点约定。"),
    ("目标观测与均匀性", "设计编号由清单顺序从一编号。每个目标以长度相容读段数达到指定阈值视为观测到。"
     "观测比例为达到阈值的目标数除以全部目标数，仅描述本次观察灵敏度。"
     "均匀性包含零计数目标。变异系数（CV，coefficient of variation）为总体标准差除以均值。"
     "基尼系数为所有有序目标对的计数绝对差均值除以两倍均值。第九十与第十百分位数用线性插值，"
     "两者相除得到分位数比。分母为零时无定义。"),
    ("编辑距离与质量", "编辑距离曲线给出距离不超过阈值的累计读段数。归一化编辑距离的阈值单位为百分比。"
     "两类曲线以可评估编辑距离的读段数为分母。长度直方图按二十碱基分箱，记录下界。"
     "质量与长度联合分箱沿用输入边界。Phred 质量分数 = -10 × log10（错误概率），"
     "其中 log10 表示以十为底的对数。读段分数使用该读段的平均错误概率。"),
    ("条件评分与示例", "条件评分来自早期可评估子集，仅描述当时的证据强度，不能作为最终分类的置信度。"
     "每项评分分十箱，各箱百分比以该项十箱计数总和为分母，未取得该项评分的读段排除。"
     "示例序号在每个样本内从一开始，与图 23 对应。可用读段标识符核对位置亲本与评分差值。"
     "示例没有逐读段真值，无法据此估计分类准确率。"),
    ("直方图与缺失", "缺失与截短类型按读段计数并除以全体读段数。缺失长度、坐标、候选宽度和定位类别按各表"
     "事件总数计算占比。投影权重占比按该表总权重计算。实测零显示为零，无法计算或未提供"
     "显示为破折号，工作簿数值单元格留空。"),
    ("文件与单位", "CSV（comma-separated values）为逗号分隔值文件。PDF（Portable Document Format）为便携式文档格式。"
     "HTML（HyperText Markup Language）为超文本标记语言。SVG（Scalable Vector Graphics）为可缩放矢量图形。"
     "PNG（Portable Network Graphics）为便携式网络图形。JSON（JavaScript Object Notation）为结构化数据交换格式。"),
    ("表格文件", "TSV（tab-separated values）是用制表符分隔各列的文本格式。"
     "XLSX（Excel Open XML Spreadsheet）是可包含多张工作表的电子表格文件。"),
    ("输入与标识", "FASTQ（FASTA with quality）是同时存储序列与逐碱基质量分数的文本格式。"
     "每条记录包含标识行、序列行、加号分隔行和质量行。"
     "bp（base pair）表示碱基对。ID（identifier）表示标识符。输入摘要与设计清单以 SHA-256"
     "（Secure Hash Algorithm 256-bit，二百五十六位安全散列算法）记录内容指纹。"),
)


def build_tables(samples, minimum):
    tables = {}

    def table(title, *fields):
        rows = []
        tables[title] = (("样本", *fields), rows)
        return rows

    metrics = (*METRICS.values(), "有局部支持的无路径读段", "有局部支持的原始事件")
    summary = table("样本汇总", "批次", "读段总数", "质量保留读段数",
                    *(h for m in metrics for h in (m + "数", m + "（每百条读段）")))
    stages = table("阶段指标", "阶段", "指标", "计数", "全体读段百分比")
    changes = table("阶段变化", "基线阶段", "指标", "基线计数", "最终计数",
                    "基线百分比", "最终百分比", "变化（百分点）")
    retained = table("保留读段指标", "指标", "计数", "保留读段数", "保留读段百分比")
    transition = table("互斥分类变化", "原类别", "最终类别", "读段数", "全体读段百分比")
    categories = table("分类与原因", "统计项目", "类别", "计数", "分母", "百分比")
    positions = table("设计位置", "位置", "指标", "读段数", "全体读段百分比")
    links = table("位置连接", "起始位置", "结束位置", "连接数", "连接百分比")
    junctions = table("接点归属", "接点", "可评估读段数", "确定数", "可能数（含确定）", "确定百分比", "可能百分比")
    designs = table("设计观测", "清单编号", "设计标识符", "是否目标", "严格设计匹配数", "长度相容数", "非目标数", "目标达到阈值")
    detection = table("目标检出", "最低相容读段数", "目标数", "观测目标数", "观测百分比")
    balance = table("目标均匀性", "目标数", "总体变异系数", "基尼系数", "第九十与第十百分位数比")
    pairs = table("亲本配对", "左侧亲本", "右侧亲本", "计数", "配对百分比")
    examples = table("示例索引", "示例序号", "读段标识符", "类别", "位置", "亲本标识符", "评分差值")
    scores = table("条件评分", "评分类型", "分箱序号（一至十）", "读段数", "本项有评分读段数", "本项有评分读段百分比")
    hist = table("分布明细", "统计项目", "分箱值", "计数或权重", "分母", "百分比")
    gaps = table("缺失坐标", "原生起点", "原生终点", "事件数", "事件百分比")
    edits = table("编辑距离", "距离类型", "上限", "累计读段数", "可评估读段数", "累计百分比")
    quality = table("长度与质量", "长度分箱", "质量分箱", "读段数", "全体读段百分比")
    for s in samples:
        name, n, a = s["name"], s["n"], s["after"]
        kept = n - a["failed"]
        values = [a.get(k) for k in METRICS] + [s["partial_reads"], s["partial_intervals"]]
        summary.append((name, s["batch"], n, kept, *(x for v in values for x in (v, pct(v, n)))))
        for k in CORE:
            for stage, title in STAGES.items():
                v = s[stage][k]
                stages.append((name, title, METRICS[k], v, pct(v, n)))
                if stage != "after":
                    changes.append((name, title, METRICS[k], v, a[k],
                                    pct(v, n), pct(a[k], n), pct(a[k]-v, n)))
        for k in (*CORE, "cross_loss", "end"):
            v = a[k] - a["failed"] if k == "unresolved" else a[k]
            retained.append((name, METRICS[k], v, kept, pct(v, kept)))
        for old, new, v in s["transitions"]:
            transition.append((name, old, new, v, pct(v, n)))
        for key, title, den in (
            ("composition", "互斥组成", n), ("qc_reasons", "来源未决原因", a["unresolved"]),
            ("classes", "跨亲本重组路径类别", a["cross"]), ("switches", "每条读段切换次数", a["cross"]),
            ("losses", "缺失与截短类型", n), ("kinds", "事件定位类别", sum(s["kinds"].values())),
        ):
            for category, v in s[key].items():
                categories.append((name, title, category, v, den, pct(v, den)))
        for i, p in enumerate(s["positions"], 1):
            for k, title in POS.items():
                positions.append((name, i, title, p[k], pct(p[k], n)))
        for i, j in enumerate(s["junctions"], 1):
            d, p, e = j["definite"], j["possible"], j["eligible"]
            junctions.append((name, i, e, d, p, pct(d, e), pct(p, e)))
        for key, dest in (("links", links), ("pairs", pairs), ("gaps", gaps)):
            den = sum(row[-1] for row in s[key])
            for x, y, v in s[key]:
                dest.append((name, x, y, v, pct(v, den)))
        target_counts = []
        for i, design in enumerate(s["panel"], 1):
            target = design in s["targets"]
            d = s["designs"].get(design, {})
            v = d.get("compatible")
            if target:
                target_counts.append(v)
            hit = ("是" if v >= minimum else "否") if target and v is not None else None
            designs.append((name, i, design, "是" if target else "否", d.get("exact"), v, d.get("off"), hit))
        available = None not in target_counts
        for threshold in sorted({1, 5, 10, minimum}):
            hits = sum(v >= threshold for v in target_counts) if available else None
            detection.append((name, threshold, len(target_counts), hits, pct(hits, len(target_counts))))
        stats = uniform(target_counts) if available else (None, None, None)
        balance.append((name, len(target_counts), *stats))
        for example_number, e in enumerate(s["examples"], 1):
            for i, (donor, margin) in enumerate(zip(e["labels"], e["margins"]), 1):
                examples.append((name, example_number, e["id"], e["category"], i, donor, margin))
        for k, bins in s["confidence"].items():
            scored = sum(bins)
            for i, v in enumerate(bins, 1):
                scores.append((name, CONF[k], i, v, scored, pct(v, scored)))
        for key, title in (("width", "候选碱基数"), ("density", "设计轴切点"), ("offsets", "最近接点偏移"),
                           ("gap_lengths", "缺失长度"), ("lengths_hist", "读段长度分箱下界")):
            den = n if key == "lengths_hist" else sum(s[key].values())
            for bin_key, v in sorted(s[key].items(), key=lambda item: float(item[0])):
                hist.append((name, title, float(bin_key), v, den, pct(v, den)))
        for key, title in (("edit", "编辑操作数"), ("normalized", "归一化距离百分比")):
            for k, v in sorted(s[key].items(), key=lambda item: int(item[0])):
                edits.append((name, title, int(k), v, s["edit_n"], pct(v, s["edit_n"])))
        for lbin, qbin, v in s["quality"]:
            quality.append((name, lbin, qbin, v, pct(v, n)))
    return tables


def display(value):
    if value is None:
        return NA
    if isinstance(value, float):
        return format(value, ".6g")
    return str(value)


def csv_cell(value):
    if isinstance(value, str):
        stripped = unicodedata.normalize("NFKC", value).lstrip()
        if stripped.startswith(("=", "+", "-", "@")) or value.startswith(("\t", "\r", "\n")):
            return "'" + value
    return NA if value is None else value


def width(value):
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in display(value))


def write_tables(tables, stage):
    import xlsxwriter

    directory = stage / "Tables"
    directory.mkdir()
    options = {"constant_memory": True, "strings_to_formulas": False, "strings_to_urls": False}
    with xlsxwriter.Workbook(str(stage / "summary.xlsx"), options) as book:
        heading = book.add_format({"bold": True, "bg_color": "#17485A", "font_color": "white"})
        for title, (headers, rows) in tables.items():
            with (directory / (title + ".csv")).open("w", newline="", encoding="utf-8-sig") as f:
                writer = csv.writer(f)
                writer.writerow(headers)
                for row in rows:
                    writer.writerow([csv_cell(v) for v in row])
            limit = 100_000
            for part in range(max(1, (len(rows) + limit - 1) // limit)):
                sheet = book.add_worksheet(title if part == 0 else f"{title}_{part+1}")
                sheet.freeze_panes(1, 1)
                sheet.write_row(0, 0, headers, heading)
                widths = list(map(width, headers))
                end = min(len(rows), (part + 1) * limit)
                for index in range(part * limit, end):
                    row = rows[index]
                    require(all(not isinstance(v, str) or len(v) <= 32767 for v in row),
                            "文本超过工作簿单元格长度限制")
                    sheet.write_row(index % limit + 1, 0, row)
                    widths = [max(w, width(v)) for w, v in zip(widths, row)]
                sheet.autofilter(0, 0, end - part * limit, len(headers)-1)
                for col, w in enumerate(widths):
                    sheet.set_column(col, col, min(88, w + 2))


def wrap_text(text, limit):
    lines, line, used = [], "", 0
    for c in text:
        w = width(c)
        if c == "\n" or (line and used + w > limit):
            lines.append(line)
            line, used = "", 0
        if c != "\n":
            line += c
            used += w
    lines.append(line)
    return "\n".join(lines)


def write_pdf(samples, tables, stage, minimum):
    import matplotlib as mpl
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.figure import Figure
    from pypdf import PdfReader, PdfWriter
    from .report_plots import _font

    def page(title, subtitle):
        fig = Figure(figsize=(12, 7), facecolor="white")
        fig.text(.055, .91, title, fontsize=23, color="#17485a")
        fig.text(.055, .845, subtitle, fontsize=11)
        fig.text(.055, .04, "术语、统计分母与证据边界见计算方法页", fontsize=9, color="#475d66")
        return fig

    def grid(pdf, title, subtitle, headers, rows, fractions=None):
        fig = page(title, subtitle)
        ax = fig.add_axes([.05, .11, .9, .68])
        ax.set_axis_off()
        tab = ax.table(cellText=rows, colLabels=headers, cellLoc="center", colWidths=fractions,
                       bbox=(0, 1-min(1, (len(rows)+1)*.078), 1, min(1, (len(rows)+1)*.078)))
        tab.auto_set_font_size(False)
        tab.set_fontsize(9)
        for (r, c), cell in tab.get_celld().items():
            cell.set_edgecolor("white")
            cell.set_facecolor("#17485a" if r == 0 else ("#eaf1f3" if r % 2 else "#f7f9fa"))
            if r == 0:
                cell.get_text().set_color("white")
        pdf.savefig(fig)

    def short(value, limit):
        first = wrap_text(value, limit).split("\n")[0]
        return first + "…" if first != value else first

    def rate(v, n, digits=2):
        return f"{100*v/n:.{digits}f}" if n and v is not None else NA

    params = {"font.family": _font(), "pdf.fonttype": 42, "text.parse_math": False,
              "axes.unicode_minus": False}
    with mpl.rc_context(params), PdfPages(stage / "summary.pdf") as pdf:
        rows = []
        for i, s in enumerate(samples, 1):
            a, n = s["after"], s["n"]
            rows.append([short(s["batch"], 11), f"{i} {short(s['name'], 18)}", str(n),
                         rate(n-a["failed"], n), rate(a["exact"], n, 3),
                         *(rate(a[k], n) for k in ("compatible", "cross", "loss", "end", "unresolved"))])
        grid(pdf, "样本结果总览", "版本 0.6.0   |   各项百分比均以全部读段为分母。严格设计匹配比例是正确合成率的观测代理。",
             ["批次", "样本", "读段总数", "质量保留", "严格设计匹配", "长度相容目标", "跨亲本重组", "内部缺失", "末端截短", "来源未决"],
             rows, [.08, .15, .11, .09, .11, .11, .10, .08, .08, .09])
        for baseline, description in (
            ("before", "旧版报告为上一版完整合成分析结果。"),
            ("intermediate", "片段复核前为紧邻最终复核的基线。"),
        ):
            rows = []
            for i, s in enumerate(samples, 1):
                cells = [f"{i} {short(s['name'], 18)}"]
                for k in CORE[:4]:
                    b, a, n = s[baseline][k], s["after"][k], s["n"]
                    digits = 3 if k == "exact" else 2
                    delta = f"{100*(a-b)/n:+.{digits}f}" if n else NA
                    cells.append(f"{rate(b,n,digits)} → {rate(a,n,digits)}（{delta}）")
                rows.append(cells)
            grid(pdf, f"{STAGES[baseline]}与最终结果", description + "各列显示基线百分比 → 最终百分比（变化百分点）。",
                 ["样本", *(METRICS[k] for k in CORE[:4])], rows)
        observed = {r[0]: r for r in tables["目标检出"][1] if r[1] == minimum}
        rows = []
        for i, s in enumerate(samples, 1):
            _, _, total, hits, fraction = observed[s["name"]]
            rows.append([f"{i} {short(s['name'], 24)}", total, display(hits), rate(hits, total),
                         s["partial_reads"], display(s["after"]["missing_path"])])
        grid(pdf, "目标观测与路径不确定性", f"每个目标至少需要 {minimum} 条长度相容读段。完整目标清单与接点证据见数据表。",
             ["样本", "目标数", "观测目标数", "观测百分比", "局部支持读段", "无明确路径读段"], rows)
        rows = []
        for i, s in enumerate(samples, 1):
            kinds = s["kinds"]
            rows.append([f"{i} {short(s['name'], 24)}", *(kinds.get(k, 0) for k in LOCATION_KINDS),
                         sum(kinds.values())])
        grid(pdf, "切换事件的位置证据", "仅统计有明确路径的事件。两者皆可能表示定位仍有歧义，不能计为确定的接点或片段内部事件。",
             ["样本", *LOCATION_KINDS, "分类事件总数"], rows,
             [.25, .14, .16, .16, .14, .15])
        for start in range(0, len(METHOD), 3):
            fig = page("术语与计算方法", "阅读报告时请将每个指标与其分母及证据范围对应。")
            for j, (term, explanation) in enumerate(METHOD[start:start+3]):
                y = .735 - j*.224
                fig.text(.055, y, term, fontsize=14, color="#17485a")
                fig.text(.055, y-.03, wrap_text(explanation, 119), fontsize=10, va="top", linespacing=1.4)
            pdf.savefig(fig)
    writer = PdfWriter()
    try:
        for name in ("summary.pdf", "analysis.pdf"):
            writer.append(PdfReader(str(stage / name)))
        with (stage / "report.pdf").open("wb") as f:
            writer.write(f)
    finally:
        writer.close()


def write_html(samples, tables, plots, stage, minimum):
    esc = lambda v: html.escape(display(v), quote=True)
    with (stage / "report.html").open("w", encoding="utf-8") as out:
        w = out.write
        w("""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>样本队列分析报告</title>
<style>*{box-sizing:border-box}body{margin:auto;max-width:1300px;padding:1rem 3vw 4rem;
font:16px/1.55 system-ui,sans-serif;color:#183642;background:#f6f9fa}h1,h2{color:#17485a}
nav,.controls{display:flex;gap:1em;flex-wrap:wrap;align-items:center}a{color:#005c76}
section,figure,details{background:white;padding:1rem;border-radius:.5rem;margin:1rem 0}
figure img{max-width:100%;height:auto}figcaption{color:#374e57}.scroll{overflow:auto;max-height:65vh}
table{border-collapse:collapse;font-size:.9rem}th,td{padding:.35rem .65rem;border:1px solid #dbe5e8;
white-space:nowrap;text-align:left}th{position:sticky;top:0;background:#e4eef1}summary{cursor:pointer;
font-weight:650}select,input{font:inherit}small{color:#475d66}</style>
<header><small>版本 0.6.0</small><h1>样本队列分析报告</h1></header>
<nav><a href="#data">数据表</a><a href="#figures">分析图</a><a href="#terms">术语与计算方法</a></nav>
<section><h2>下载报告</h2><nav>""")
        for file, title in (("report.pdf", "完整报告"), ("summary.pdf", "结果摘要"),
                            ("comparison.pdf", "比较图集"), ("analysis.pdf", "全部分析图"),
                            ("summary.xlsx", "数据工作簿"), ("run_information.json", "运行信息"),
                            ("术语与计算方法.txt", "术语文本")):
            w(f'<a download href="{file}">{title}</a>')
        w(f'</nav></section><h2 id="data">数据表</h2><p>共 {len(samples)} 个样本。目标观测阈值为 {minimum} 条相容读段。</p>')
        w('<div class="controls"><label>显示样本 <select id="sample"><option value="">全部样本</option>')
        order = {s["name"]: i for i, s in enumerate(samples, 1)}
        for name, i in order.items():
            w(f'<option value="{i}">{esc(name)}</option>')
        w('</select></label></div>')
        for title, (headers, rows) in tables.items():
            w(f'<details{" open" if title == "样本汇总" else ""}><summary>{esc(title)}</summary>')
            w(f'<a download href="Tables/{esc(title)}.csv">下载此表</a><div class="scroll"><table><thead><tr>')
            for h in headers:
                w(f'<th>{esc(h)}</th>')
            w('</tr></thead><tbody>')
            for row in rows:
                w(f'<tr data-s="{order[row[0]]}">')
                for value in row:
                    w(f'<td>{esc(value)}</td>')
                w('</tr>')
            w('</tbody></table></div></details>')
        w('<h2 id="figures">分析图</h2>')
        for p in plots:
            fid = p["id"]
            require(fid in {f"{i:02}" for i in range(1, 26)}, "图编号无效")
            data = base64.b64encode((stage / "Figures" / f"{fid}.svg").read_bytes()).decode("ascii")
            w(f'<figure><h3>{esc(p["title"])}</h3><img loading="lazy" alt="{esc(p["title"])}" '
              f'src="data:image/svg+xml;base64,{data}"><figcaption>{esc(p["caption"])}</figcaption>'
              f'<a download href="Figures/{fid}.png">下载位图</a> · '
              f'<a download href="Figures/{fid}.svg">下载矢量图</a></figure>')
        w('<section id="terms"><h2>术语与计算方法</h2><dl>')
        for term, explanation in METHOD:
            w(f'<dt><b>{esc(term)}</b></dt><dd>{esc(explanation)}</dd>')
        w("""</dl></section><script>document.getElementById('sample').addEventListener('change',function(){
for(const row of document.querySelectorAll('tr[data-s]')) row.hidden=!!this.value && row.dataset.s!==this.value;
});</script></html>""")


def render(paths, out, minimum):
    require(type(minimum) is int and minimum > 0, "最低读段数必须是正整数")
    samples, fingerprints = load_samples(paths)
    from .synthesis_report import new_directory
    from .report_plots import render_plots

    with new_directory(out) as directory:
        stage = Path(directory)
        plots = render_plots(samples, stage)
        require([p["id"] for p in plots] == [f"{i:02}" for i in range(1, 26)], "图集不完整")
        tables = build_tables(samples, minimum)
        write_tables(tables, stage)
        write_pdf(samples, tables, stage, minimum)
        information = {
            "version": VERSION, "date": datetime.now(timezone.utc).isoformat(),
            "min_reads": minimum, "manifest_sha256": samples[0]["manifest_sha256"],
            "inputs": [{"sample": s["name"], "sha256": h} for s, h in zip(samples, fingerprints)],
        }
        (stage / "run_information.json").write_text(
            json.dumps(information, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (stage / "术语与计算方法.txt").write_text(
            "版本 0.6.0　术语与计算方法\n\n" + "\n\n".join(f"{t}\n{v}" for t, v in METHOD) + "\n",
            encoding="utf-8")
        write_html(samples, tables, plots, stage, minimum)


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args[:1] == ["sample"]:
        from .report_data import main as collect
        return collect(args[1:])
    parser = argparse.ArgumentParser(prog="recomb-report", description="生成离线中文队列报告")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("sample", help="采集单样本摘要")
    cmd = commands.add_parser("render", help="汇总同一设计清单的样本")
    cmd.add_argument("--out", type=Path, required=True, help="新建输出目录")
    cmd.add_argument("--min-reads", type=int, default=1, help="观测目标所需最低相容读段数")
    cmd.add_argument("samples", type=Path, nargs="+", help="按展示顺序提供的样本摘要")
    options = parser.parse_args(args)
    try:
        render(options.samples, options.out, options.min_reads)
    except ImportError as exc:
        parser.exit(2, f'缺少报告组件，请在源码目录运行 pip install ".[report]"（{exc}）\n')
    except (OSError, ValueError) as exc:
        parser.exit(2, f"报告生成失败（{exc}）\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
