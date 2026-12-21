"""Chinese report figures for the aggregated nanopore pipeline output."""

from collections import Counter
from pathlib import Path
from textwrap import fill

import matplotlib as mpl
import numpy as np
from matplotlib import font_manager
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import ListedColormap, to_rgb
from matplotlib.figure import Figure
from matplotlib.patches import Patch, PathPatch, Rectangle
from matplotlib.path import Path as MplPath
from matplotlib.ticker import MaxNLocator


COLORS = (
    "#157A76", "#37689B", "#B67B22", "#825985", "#588FAD", "#B65B4A",
    "#679656", "#6C69A4", "#99704F", "#477B96", "#B2597A", "#485A67",
)
GRAY = "#DADFE2"
INK = "#203540"
STAGES = ("before", "intermediate", "after")
STAGE_LABELS = ("旧版报告", "片段复核前", "新版报告")


def _source_label(label):
    if label in ("未分配", "未分配来源", "来源未分配", "来源未定", "未定来源"):
        return "来源未决"
    return label


def _percent(count, denominator):
    """Broadcast percentages and leave undefined rates missing."""
    count, denominator = np.broadcast_arrays(
        np.asarray(count, dtype=float), np.asarray(denominator, dtype=float)
    )
    return np.divide(
        count * 100, denominator, out=np.full(count.shape, np.nan),
        where=denominator > 0,
    )


def _junction_rates(samples):
    """Pool numerators and eligible reads separately at each junction."""
    totals = np.zeros((3, 14))
    individual = np.full((len(samples), 14), np.nan)
    for i, sample in enumerate(samples):
        for j, row in enumerate(sample["junctions"]):
            values = [row[k] for k in ("eligible", "definite", "possible")]
            totals[:, j] += values
            individual[i, j] = _percent(values[2], values[0]).item()
    return _percent(totals[1:], totals[0]), individual


def _font():
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in (
        "Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Source Han Sans SC",
        "PingFang SC",
    ):
        if name in available:
            return name
    raise RuntimeError(
        "缺少中文字体。请安装 Noto Sans CJK SC 或 Microsoft YaHei，"
        "刷新 Matplotlib 字体缓存后重新运行。"
    )


def _keys(samples, field):
    return list(dict.fromkeys(k for s in samples for k in s[field]))


def _color(i):
    if i < len(COLORS):
        return COLORS[i]
    return mpl.colormaps["turbo"]((i * .618034) % 1)


def _empty(ax, message="无可用观测"):
    ax.text(.5, .5, message, transform=ax.transAxes, ha="center", va="center",
            color=INK, bbox=dict(facecolor="white", edgecolor="none", alpha=.9))


def _ticks(ax, labels, rotate=False):
    ax.set_xticks(np.arange(len(labels)), labels,
                  rotation=35 if rotate else 0, ha="right" if rotate else "center")


def _index_axis(ax, size, label):
    ticks = np.unique(np.r_[1, np.arange(5, size + 1, 5), size])
    ax.set_xticks(ticks)
    ax.set_xlim(.5, size + .5)
    ax.set_xlabel(label)


def _legend(ax, **kwargs):
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(handles, labels, loc="upper left", bbox_to_anchor=(1.015, 1),
                  frameon=False, borderaxespad=0, fontsize=8, **kwargs)


def _heat(fig, ax, data, label, *, log=False, vmax=None, missing=GRAY,
          annotate=False, annotation_size=8):
    data = np.asarray(data, dtype=float)
    valid = np.isfinite(data)
    cmap = mpl.colormaps["YlGnBu"].copy()
    cmap.set_bad(missing)
    shown = np.log1p(data) if log else data
    top = vmax if vmax is not None else (
        max(1., np.nanmax(shown)) if valid.any() else 1.
    )
    ax.grid(False)
    im = ax.imshow(np.ma.masked_invalid(shown), cmap=cmap, aspect="auto",
                   interpolation="nearest", vmin=0, vmax=top)
    bar = fig.colorbar(im, ax=ax, pad=.025, fraction=.035)
    bar.set_label(label + ("（自然对数变换）" if log else ""))
    if log:
        max_count = int(np.nanmax(data)) if valid.any() else 0
        ticks = sorted({0, max_count, *(10**p for p in range(
            len(str(max_count))) if 10**p <= max_count)})
        bar.set_ticks(np.log1p(ticks), labels=list(map(str, ticks)))
    if annotate:
        for i, j in zip(*np.where(valid)):
            ax.text(j, i, str(int(data[i, j])), ha="center", va="center",
                    fontsize=annotation_size,
                    color="white" if shown[i, j] > .58 * top else INK)
    if not valid.any():
        _empty(ax)


def _sample_heat(fig, ax, data, names, label, *, start=1, **kwargs):
    _heat(fig, ax, data, label, **kwargs)
    ax.set_yticks(range(len(names)), names)
    size = data.shape[1]
    step = 1 if size <= 18 else 5
    cols = np.unique(np.r_[0, np.arange(step - 1, size, step), size - 1])
    ax.set_xticks(cols, cols + start)


def _stack(ax, samples, field, keys, denominators, ylabel):
    x = np.arange(len(samples))
    bottom = np.zeros(len(samples))
    for j, key in enumerate(keys):
        counts = [s[field].get(key, 0) for s in samples]
        y = _percent(counts, denominators) if denominators is not None else counts
        ax.bar(x, y, bottom=bottom, width=.68, color=_color(j),
               label=_source_label(key))
        bottom += np.nan_to_num(y)
    _ticks(ax, [s["name"] for s in samples], True)
    ax.set_ylabel(ylabel)
    if denominators is not None:
        ax.set_ylim(0, 101)
        for i, d in enumerate(denominators):
            if d == 0:
                ax.text(i, 3, "无观测", ha="center", fontsize=8)
    elif not bottom.any():
        _empty(ax)
    _legend(ax)


def _flow(fig, grid, samples):
    parts = grid.subgridspec(1, 2, width_ratios=[1, 1.3], wspace=.52)
    left, right = (fig.add_subplot(parts[0, j]) for j in range(2))
    records = [r for s in samples for r in s["transitions"]]
    keys = list(dict.fromkeys(k for a, b, _ in records for k in (a, b)))
    if not keys:
        for ax in (left, right):
            _empty(ax)
        return
    indices = {k: i for i, k in enumerate(keys)}
    matrix = np.zeros((len(keys), len(keys)), dtype=np.int64)
    for a, b, n in records:
        matrix[indices[a], indices[b]] += n
    total = matrix.sum()
    left.set_xlim(-.08, 1.08)
    left.set_ylim(0, 100)
    left.set_xticks([0, 1], ["处理前", "处理后"])
    left.set_ylabel("占全部读段（%）")
    if total:
        rates = 100 * matrix / total
        starts = []
        for xpos, shares in ((0, rates.sum(1)), (1, rates.sum(0))):
            edges = np.r_[0, np.cumsum(shares)]
            starts.append(edges[:-1].copy())
            for i, height in enumerate(shares):
                left.bar(xpos, height, bottom=edges[i], width=.055,
                         color=_color(i), zorder=3)
        source, dest = starts
        for i, j in zip(*np.nonzero(matrix)):
            a, b, h = source[i], dest[j], rates[i, j]
            verts = [(0, a), (.45, a), (.55, b), (1, b), (1, b+h),
                     (.55, b+h), (.45, a+h), (0, a+h), (0, a)]
            codes = [1, 4, 4, 4, 2, 4, 4, 4, 79]
            left.add_patch(PathPatch(MplPath(verts, codes), facecolor=_color(i),
                                     edgecolor="none", alpha=.62))
            source[i] += h
            dest[j] += h
    else:
        _empty(left)
    _heat(fig, right, matrix, "读段数", annotate=True, annotation_size=6.5)
    labels = [_source_label(k) for k in keys]
    _ticks(right, labels, True)
    right.set_yticks(range(len(keys)), labels)
    right.set(xlabel="处理后类别", ylabel="处理前类别")
    box = left.get_position()
    fig.legend(handles=[Patch(color=_color(i), label=k) for i, k in enumerate(labels)],
               loc="lower center", bbox_to_anchor=(box.x0 + box.width / 2, .125),
               ncol=2, frameon=False, fontsize=7, labelspacing=.25)


def _design_values(samples, panel):
    values = np.full((len(samples), len(panel)), np.nan)
    target = np.zeros_like(values, dtype=bool)
    for i, s in enumerate(samples):
        targets = set(s["targets"])
        for j, key in enumerate(panel):
            target[i, j] = key in targets
            row = s["designs"].get(key, {})
            if "compatible" in row:
                values[i, j] = row["compatible"]
    return values, target


def _series(ax, x, rows, names):
    for i, (row, name) in enumerate(zip(rows, names)):
        ax.plot(x, row, color=_color(i), label=name, lw=1.35, marker=".",
                markersize=4, alpha=.92)
    if not np.isfinite(rows).any():
        _empty(ax)


def _overflow_start(lengths):
    """First 20-base lower bin edge at or above twice the median core length."""
    return int(20 * np.ceil(2 * sum(lengths) / 20))


def _overflow_axis(ax, limit):
    ticks = [v for v in MaxNLocator(nbins=7, integer=True).tick_values(0, limit)
             if 0 <= v < .89 * limit]
    ax.set_xticks([*ticks, limit], [*(f"{v:g}" for v in ticks), f"≥{limit}"])
    ax.set_xlim(0, limit + 20)


def _hist_curve(ax, samples):
    limit = _overflow_start(samples[0]["lengths"])
    for i, s in enumerate(samples):
        hist = Counter()
        for k, n in s["lengths_hist"].items():
            hist[min(int(k), limit)] += n
        if hist and s["n"]:
            edges = np.arange(0, limit + 21, 20)
            y = _percent([hist[k] for k in edges[:-1]], s["n"])
            ax.stairs(y, edges, baseline=None, color=_color(i), label=s["name"])
    _overflow_axis(ax, limit)
    ax.axvline(sum(samples[0]["lengths"]), ls="--", color=INK, lw=1.3,
               label="参考核心长度")
    if not any(sum(s["lengths_hist"].values()) for s in samples):
        _empty(ax)
    ax.set(xlabel="读段长度（碱基）", ylabel="区间内读段占样本全部读段（%）")
    _legend(ax)


def _binned(fig, ax, records, xlabel, ylabel, *, length_limit=None):
    rows = np.array([r for r in records if r[2] > 0], dtype=float)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    if not rows.size:
        _empty(ax)
        return
    x, y, weights = rows.T
    def edges(a, step):
        low, high = a.min(), a.max()
        if length_limit is not None:
            return low + step * np.arange(int(np.ceil((high-low)/step)) + 2)
        return np.linspace(low, high + 1, min(36, int(high-low) + 1) + 1)
    if length_limit is None:
        xe = edges(x, 20)
    else:
        x = np.minimum(x, length_limit)
        xe = np.arange(0, length_limit + 21, 20)
    ye = edges(y, 1)
    counts, _, _ = np.histogram2d(x, y, bins=(xe, ye), weights=weights)
    ax.grid(False)
    mesh = ax.pcolormesh(xe, ye, np.log1p(counts.T), cmap="YlGnBu", shading="flat")
    if length_limit is not None:
        _overflow_axis(ax, length_limit)
    fig.colorbar(mesh, ax=ax, pad=.025).set_label("自然对数（1＋观测数）")


def _density(fig, grid, samples, names):
    top, bottom = _two(fig, grid, vertical=True)
    edges = np.rint(np.cumsum(samples[0]["lengths"])).astype(int)
    last = max(1, edges[-1], *(int(k) for s in samples for k in s["density"]))
    x = np.arange(last + 1)
    data = np.full((len(samples), len(x)), np.nan)
    for i, s in enumerate(samples):
        if sum(s["density"].values()) > 0:
            data[i] = 0
            for k, value in s["density"].items():
                data[i, int(k)] += value
    if np.isfinite(data).any():
        top.plot(x, np.nansum(data, axis=0), color=COLORS[0], lw=1)
    else:
        _empty(top)
    top.set_ylabel("汇总事件权重")
    _heat(fig, bottom, data, "事件权重")
    upper, lower = top.get_position(), bottom.get_position()
    top.set_position([lower.x0, upper.y0, lower.width, upper.height])
    top.sharex(bottom)
    bottom.set_yticks(range(len(names)), names, fontsize=7)
    bottom.set_xlabel("设计坐标（切点）")
    for ax in (top, bottom):
        ax.set_xlim(-.5, last + .5)
        for cut in np.r_[0, edges]:
            ax.axvline(cut, color=INK, lw=.55, alpha=.65, ls="--")


def _two(fig, grid, vertical=False):
    sub = (grid.subgridspec(2, 1, hspace=.38) if vertical else
           grid.subgridspec(1, 2, wspace=.38))
    return [fig.add_subplot(sub[i]) for i in range(2)]


def _pooled_hist(ax, samples, field, xlabel, ylabel, weighted=False):
    pooled = Counter()
    for s in samples:
        for k, n in s[field].items():
            if n > 0:
                pooled[int(k)] += n
    if pooled:
        x = sorted(pooled)
        if weighted:
            ax.bar(x, [pooled[k] for k in x], width=.9, color=COLORS[0])
            ax.axvline(0, color=INK, ls="--", lw=.8)
        else:
            bins = np.linspace(x[0]-.5, x[-1]+.5, min(40, x[-1]-x[0]+1)+1)
            ax.hist(x, bins=bins, weights=[pooled[k] for k in x], color=COLORS[0])
    else:
        _empty(ax)
    ax.set(xlabel=xlabel, ylabel=ylabel)


def _examples(ax, samples, panel):
    idx = {key: i + 1 for i, key in enumerate(panel)}
    rows = [(s["name"], j, ex) for j in range(max(len(s["examples"]) for s in samples))
            for s in samples for ex in s["examples"][j:j+1]]
    seen, categories, chosen = set(), set(), []
    # Start with multi-parent paths, then take one example per category.
    rows.sort(key=lambda r: len(set(r[2]["labels"]) - {None}) < 2)
    for diverse in (True, False):
        for name, j, ex in rows:
            key = tuple(ex["labels"])
            if key in seen or (diverse and ex["category"] in categories):
                continue
            seen.add(key)
            categories.add(ex["category"])
            chosen.append((name, j, ex))
            if len(chosen) == 7:
                break
        if len(chosen) == 7:
            break
    if not chosen:
        _empty(ax)
        return
    ax.grid(False)
    margins = [float(m) for _, _, ex in chosen for m in ex["margins"] if m is not None]
    scale = max([1.e-12, *margins])
    for i, (_, _, ex) in enumerate(chosen):
        for j, (key, margin) in enumerate(zip(ex["labels"], ex["margins"])):
            number = idx.get(key)
            color = to_rgb(GRAY)
            if number is not None:
                base = np.array(to_rgb(_color(number-1)))
                tone = .32 + .68 * np.clip((margin or 0) / scale, 0, 1)
                color = 1 - (1-base)*tone
            ax.add_patch(Rectangle((j-.5, i-.5), 1, 1, facecolor=color,
                                   edgecolor="white"))
            ax.text(j, i, str(number) if number else "—", ha="center", va="center",
                    color="white" if np.dot(color, [.21,.72,.07]) < .48 else INK)
    ax.set_xlim(-.5, 14.5)
    ax.set_ylim(len(chosen)-.5, -.5)
    ax.set_xticks(range(15), range(1, 16))
    ax.set_yticks(range(len(chosen)), [f"{n} · 示例 {j+1}\n{_source_label(e['category'])}"
                                       for n, j, e in chosen], fontsize=8)
    ax.set_xlabel("片段位置")


# Captions are shared with the downstream HTML and workbook.
PAGES = (
    ("处理后读段组成", "各类别互斥。每根柱以该样本全部读段为分母。"),
    ("三个处理阶段的读段判定率", "三个阶段使用同一批输入读段。每个点为该阶段相应类别的读段数占样本全部输入读段的百分比。"),
    ("全部读段的类别流向", "带宽占队列全部读段的比例，颜色对应起始类别。矩阵列出各流向的实际读段数。"),
    ("读段长度分布", "每箱占样本全部读段的比例。箱宽为 20 碱基；末箱合并所有 ≥{limit} 碱基的读段。虚线为各位置中位设计长度之和。"),
    ("读段长度与测序质量", "长度每 20 碱基分箱，末箱合并所有 ≥{limit} 碱基的读段。Phred 质量分数为平均错误概率的常用对数乘以负十。"),
    ("各目标设计的相容读段比例", "以样本全部读段为分母，仅显示该样本的目标设计。横轴编号见设计编号对照表。"),
    ("各目标设计的相容读段丰度", "显示各目标设计的相容读段数加一后的常用对数，排除非目标设计。横轴编号见设计编号对照表。"),
    ("目标设计的相容读段比例", "以样本全部读段为分母。灰色为非目标，斜线为目标缺测；最低色阶含实测零值。编号见设计编号对照表。"),
    ("全局编辑距离的累积通过率", "两图均以样本中参与编辑距离评估的读段为分母。点表示不超过对应阈值的累积比例。"),
    ("跨亲本读段的路径类型", "按样本统计，各类型以该样本的跨亲本读段数为分母。"),
    ("跨亲本读段的切换次数", "以各样本跨亲本读段为分母。未能确定切换次数的读段单列。"),
    ("接点切换率（分母为各接点合格读段数）", "逐接点汇总连续相邻位置均已解析的读段。可能范围含确定事件；无覆盖接点留空。"),
    ("各样本的接点切换率（含可能事件）", "每格以该样本在该接点的合格读段为分母。灰色表示无覆盖或缺测。"),
    ("片段位置的亲本偏离与未解析比例", "偏离比例以已解析读段为分母，统计异于唯一最高票亲本的计数；未知比例以全部读段为分母。"),
    ("断点在统一设计坐标上的分布", "每个有定位支持的事件总权重相同，分摊至其支持的切点（可不连续）。虚线为累计中位长度取整的片段边界；坐标不代表原生碱基的精确位置。"),
    ("断点相对最近接点的有向偏移", "汇总具有定位支持的事件权重。负值在最近接点左侧，正值在右侧，零为接点位置。"),
    ("切换事件的定位类别", "按样本显示显式切换事件数，每个事件归入一个定位类别。"),
    ("已定位内部缺失的长度", "每个原始已定位内部缺失事件计一次。横轴为缺失长度，纵轴为区间内事件数。"),
    ("内部缺失的起止坐标", "汇总原始已定位缺失事件。起止位置沿各自亲本原生参考序列计量，跨参考合并仅用于描述分布。"),
    ("片段与内部缺失重叠及末端截短", "左图为位置与原始内部缺失重叠的读段数，同一读段可覆盖多个位置。右图单列处理后末端截短读段。"),
    ("已观测到的有序片段连接", "汇总相邻且不重叠的已解析片段连接次数。每次连接计一次，方向由行指向列。"),
    ("已观测到的亲本切换对", "汇总已观测路径的相邻亲本切换，含低支持观测。次数仅描述路径，不推断因果。编号见设计编号对照表。"),
    ("代表性读段的片段亲本路径", "每行一个不同路径示例，可按样本及示例序号查找。格内为设计编号（见对照表），灰色为未解析；同一亲本颜色越深表示判定分差越大，色深不表示概率。"),
    ("未解析读段的原因", "每格为该原因的读段数占样本全部读段的百分比，保留两位小数。灰色表示分母为零。"),
    ("早期已评分子集的置信度分布", "前三图仅汇总早期已评分读段。区间宽度另按有候选区间记录的事件计数。"),
)


def _draw(num, fig, grid, samples):
    names = [s["name"] for s in samples]
    n = np.array([s["n"] for s in samples])
    panel = samples[0]["panel"]
    x = np.arange(1, len(panel)+1)
    if num == 3:
        _flow(fig, grid, samples)
        return
    if num == 15:
        _density(fig, grid, samples, names)
        return
    if num in (2, 25):
        axes = [fig.add_subplot(g) for g in grid.subgridspec(
            2, 2, wspace=.28, hspace=.68)]
        if num == 2:
            for ax, key, title in zip(axes, ("exact","cross","loss","unresolved"),
                                     ("完全匹配","跨亲本","缺失","未解析")):
                rows = [_percent([s[t].get(key, np.nan) for t in STAGES], s["n"])
                        for s in samples]
                _series(ax, range(3), rows, names)
                _ticks(ax, STAGE_LABELS)
                ax.set(title=title, ylabel="占全部读段（%）", ylim=(-2,102))
                if key == "exact":
                    observed = np.asarray(rows)
                    finite = observed[np.isfinite(observed)]
                    ax.set_ylim(0, max(.1, 1.15 * finite.max()) if finite.size else .1)
            _legend(axes[1])
        else:
            for ax, key, title in zip(axes, ("cross","path","cover"),
                                     ("跨亲本判定","路径判定","覆盖判定")):
                hist = [s["confidence"].get(key, []) for s in samples if s["confidence_n"]]
                hist = [h for h in hist if len(h) == 10]
                if hist and np.sum(hist):
                    ax.bar(np.arange(10)/10, np.sum(hist, axis=0), width=.095,
                           align="edge", color=COLORS[0])
                else:
                    _empty(ax)
                ax.set(title=title, xlabel="置信度", ylabel="已评分读段数", xlim=(0,1))
            _pooled_hist(axes[3], samples, "width", "候选区间宽度（碱基）", "事件数")
            axes[3].set_title("定位区间宽度")
        return
    if num in (9, 14, 20):
        a, b = _two(fig, grid)
        if num == 9:
            for ax, field, thresholds, label in (
                (a,"edit",[0,2,10,20,50,100],"全局编辑距离阈值（次）"),
                (b,"normalized",[0,1,2,5,10],"归一化编辑距离阈值（%）"),
            ):
                rows = [_percent([s[field].get(str(k), np.nan) for k in thresholds],
                                 s["edit_n"]) for s in samples]
                _series(ax, thresholds, rows, names)
                ax.set(xlabel=label, ylabel="累积通过率（%）", ylim=(-2,102))
            _legend(b)
        if num == 14:
            for ax, key, label in ((a,"other","偏离唯一最高票亲本"),
                                   (b,"unknown","亲本未知")):
                rows = [np.full(15, np.nan) for s in samples]
                for i, s in enumerate(samples):
                    for j, p in enumerate(s["positions"]):
                        rows[i][j] = _percent(p[key], p["resolved"] if key=="other"
                                              else s["n"]).item()
                _series(ax, range(1,16), rows, names)
                ax.set(title=label, xlabel="片段位置", ylabel="读段比例（%）")
                ax.set_xticks([1,3,5,7,9,11,13,15])
            _legend(b)
        if num == 20:
            d = np.full((len(samples),15), np.nan)
            for i,s in enumerate(samples):
                for j,p in enumerate(s["positions"]):
                    d[i,j] = p["missing"]
            _sample_heat(fig,a,d,names,"重叠读段数")
            a.set_xlabel("片段位置")
            end = [s["after"].get("end",np.nan) for s in samples]
            b.barh(range(len(names)), end, color=COLORS[2])
            b.set_yticks(range(len(names)), names)
            b.invert_yaxis()
            b.set_xlabel("末端截短读段数")
            if not np.nansum(end):
                _empty(b,"无末端截短观测")
        return
    ax = fig.add_subplot(grid)
    if num in (1,10,11,17):
        field = {1:"composition",10:"classes",11:"switches",17:"kinds"}[num]
        keys = _keys(samples, field)
        denom = n if num == 1 else [s["after"].get("cross",0) for s in samples]
        if num == 11:
            keys = sorted(keys, key=lambda k: int(k) if k.isdigit() else np.inf)
        _stack(ax,samples,field,keys,None if num==17 else denom,
               "切换事件数" if num==17 else "读段比例（%）")
    elif num == 4:
        _hist_curve(ax,samples)
    elif num in (5,19):
        quality = num == 5
        field = "quality" if quality else "gaps"
        _binned(fig,ax,[r for s in samples for r in s[field]],
                "读段长度（碱基）" if quality else "缺失起点（原生碱基）",
                "质量分数（Phred）" if quality else "缺失终点（原生碱基）",
                length_limit=_overflow_start(samples[0]["lengths"]) if quality else None)
    elif num in (6,7,8):
        values, target = _design_values(samples,panel)
        values = np.where(target, values, np.nan)
        rates = _percent(values,n[:,None])
        if num == 8:
            _sample_heat(fig,ax,rates,names,"相容读段（%）")
            for i,j in zip(*np.where(target & ~np.isfinite(rates))):
                ax.add_patch(Rectangle((j-.5,i-.5),1,1,fill=False,hatch="///",
                                       edgecolor=INK,linewidth=0))
            ax.set_xlabel("设计编号")
        else:
            _series(ax,x,rates if num==6 else np.log10(1+values),names)
            _index_axis(ax,len(x),"设计编号")
            ax.set_ylabel("相容读段占样本比例（%）" if num==6 else "常用对数（1＋相容读段数）")
            _legend(ax)
    elif num in (12,13):
        rates, individual = _junction_rates(samples)
        if num == 13:
            _sample_heat(fig,ax,individual,names,"可能范围切换率（%）")
        else:
            for j,label in enumerate(("确定","可能范围（含确定）")):
                ax.bar(np.arange(1,15)+(j-.5)*.38,rates[j],width=.38,
                       label=label,color=COLORS[j])
            for j in range(14):
                if not np.isfinite(rates[0,j]):
                    ax.text(j+1,.02,"缺",transform=ax.get_xaxis_transform(),ha="center")
            ax.set_xticks(range(1,15))
            ax.set_ylim(bottom=0,top=max(1.,np.nanmax(rates)) * 1.08
                        if np.isfinite(rates).any() else 1)
            if not np.isfinite(rates).any():
                _empty(ax,"无合格读段")
            ax.set_ylabel("占该接点合格读段（%）")
            _legend(ax)
        ax.set_xlabel("相邻片段接点编号")
    elif num in (16,18):
        offset = num == 16
        _pooled_hist(ax,samples,"offsets" if offset else "gap_lengths",
                     "距最近接点的偏移（设计坐标单位）" if offset else "内部缺失长度（碱基）",
                     "汇总事件权重" if offset else "缺失事件数",weighted=offset)
    elif num in (21,22):
        slots = num == 21
        size = 15 if slots else len(panel)
        indices = {k:i for i,k in enumerate(panel)}
        matrix = np.zeros((size,size))
        for s in samples:
            for a,b,count in s["links" if slots else "pairs"]:
                i,j = (int(a)-1,int(b)-1) if slots else (indices[a],indices[b])
                matrix[i,j] += count
        _heat(fig,ax,matrix,"连接次数" if slots else "切换次数",log=True)
        if not matrix.any():
            _empty(ax,"无连接观测" if slots else "无亲本切换观测")
        ticks = np.arange(size) if slots else np.unique(np.r_[0,np.arange(4,size,5),size-1])
        ax.set_xticks(ticks,ticks+1)
        ax.set_yticks(ticks,ticks+1)
        label = "片段位置" if slots else "亲本设计编号"
        ax.set(xlabel="后一个"+label,ylabel="前一个"+label)
    elif num == 23:
        _examples(ax,samples,panel)
    elif num == 24:
        keys = _keys(samples,"qc_reasons")
        if not keys:
            _empty(ax,"无未解析原因记录")
            return
        # Put samples in columns so even long reason labels remain horizontal.
        counts = np.array([[s["qc_reasons"].get(k,0) for s in samples] for k in keys])
        rates = _percent(counts,n)
        _heat(fig,ax,rates,"占样本全部读段（%）")
        _ticks(ax,[fill(name, 14) for name in names],True)
        ax.set_yticks(range(len(keys)),[fill(_source_label(k), 16) for k in keys],
                      fontsize=min(8, max(5, 200 / len(keys))))
        top = np.nanmax(rates) if np.isfinite(rates).any() else 1
        for i,j in zip(*np.where(np.isfinite(rates))):
            ax.text(j,i,f"{rates[i,j]:.2f}%",ha="center",va="center",
                    fontsize=min(8, max(5, 200 / len(keys))),
                    color="white" if rates[i,j]>.58*max(1,top) else INK)


def render_plots(samples, out: Path):
    """Render all 25 reusable figures and both PDF reports."""
    if not 1 <= len(samples) <= 12:
        raise ValueError("需要 1 至 12 个样本。")
    panel, lengths = samples[0]["panel"], samples[0]["lengths"]
    if not panel or len(lengths)!=15 or any(
        s["panel"] != panel or s["lengths"] != lengths for s in samples
    ):
        raise ValueError("所有样本须共享有序设计列表及十五个位置的参考长度。")
    if not out.is_dir() or any(out.iterdir()):
        raise ValueError("请选择已有的空输出目录。")
    style = {
        "font.family": _font(), "svg.fonttype":"none", "pdf.fonttype":42,
        "axes.unicode_minus":False, "text.parse_math":False, "text.usetex":False,
        "font.size":10, "axes.titlesize":12, "axes.labelcolor":INK,
        "axes.spines.top":False, "axes.spines.right":False, "axes.edgecolor":"#AFBFC3",
        "axes.grid":True, "axes.grid.axis":"y", "axes.axisbelow":True,
        "grid.color":"#DFE7E6", "grid.linewidth":.55, "legend.frameon":False,
        "xtick.labelsize":8, "ytick.labelsize":8, "figure.facecolor":"white",
        "savefig.facecolor":"white", "savefig.bbox":None,
    }
    folder = out / "Figures"
    folder.mkdir()
    metadata = []
    with mpl.rc_context(style), PdfPages(out/"analysis.pdf") as full, \
            PdfPages(out/"comparison.pdf") as comparison:
        for num,(title,caption) in enumerate(PAGES,1):
            if num in (4, 5):
                caption = caption.format(limit=_overflow_start(lengths))
            ident = f"{num:02}"
            fig = Figure(figsize=(12,7))
            FigureCanvasAgg(fig)
            fig.text(.045,.94,f"图 {ident}",color=COLORS[0],weight="bold",fontsize=14)
            fig.text(.135,.935,title,color=INK,fontsize=19,weight="bold")
            left = .23 if num in (23,24) else .13
            right = .81 if num in (1,2,4,6,7,9,10,11,12,14,17) else .945
            grid = fig.add_gridspec(1,1,left=left,right=right,top=.84,
                                    bottom=.30 if num in (3, 24) else .235)[0]
            _draw(num,fig,grid,samples)
            fig.text(.05,.085,caption,fontsize=9,color=INK)
            population = (f"早期已评分读段 {sum(s['confidence_n'] for s in samples):,}"
                          if num==25 else f"队列全部读段 {sum(s['n'] for s in samples):,}")
            fig.text(.05,.038,f"{len(samples)} 个样本  ·  {population}",fontsize=8,
                     color="#526A73")
            full.savefig(fig)
            if num<=3:
                comparison.savefig(fig)
            fig.savefig(folder/f"{ident}.svg")
            fig.savefig(folder/f"{ident}.png",dpi=300)
            metadata.append(dict(id=ident,title=title,caption=caption))
            fig.clear()
    return metadata
