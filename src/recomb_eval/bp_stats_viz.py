"""Dependency-free SVG figures and offline report for the distribution tables."""

from __future__ import annotations

import json
from math import ceil, floor, log10
from pathlib import Path
from typing import Any, TYPE_CHECKING
from xml.etree import ElementTree as ET

if TYPE_CHECKING:
    from .panel_geometry import PanelGeometry


BP = {"J": "#128258", "I": "#cb4141", "B": "#ed8b19"}
DEL = {"recomb_skip": "#e69f00", "intra_deletion": "#d55e00",
       "truncation_5p": "#429dcc", "truncation_3p": "#b85e96"}
GAP = {"return": "#7658ac", "ordered": "#14877e", "skip": "#e69f00"}
INK, MUTED, GRID = "#152e42", "#50697a", "#dce6ec"
WIDTH = 1080
NAMES = ("fig1_breakpoint_distribution", "fig2_deletion_distribution", "fig3_donor_transition_and_gap")


def _element(parent, tag, **attributes):
    return ET.SubElement(parent, tag, {k.replace("_", "-"): str(v) for k, v in attributes.items()})


def _text(svg, x, y, value, size=13, color=MUTED, anchor="start", bold=False):
    node = _element(svg, "text", x=x, y=y, fill=color, font_size=size,
                    font_weight="bold" if bold else "normal", text_anchor=anchor)
    node.text = str(value)


def _line(svg, x, y, x2, y2, color=GRID, dashed=False):
    node = _element(svg, "line", x1=x, y1=y, x2=x2, y2=y2, stroke=color)
    if dashed:
        node.set("stroke-dasharray", "4 4")


def _rect(svg, x, y, w, h, color, tip=None):
    node = _element(svg, "rect", x=round(x, 3), y=round(y, 3), width=round(w, 3),
                    height=round(h, 3), fill=color)
    if tip:
        _element(node, "title").text = tip
    return node


def _figure(number, title, height, palette, mode):
    svg = ET.Element("svg", {"viewBox": f"0 0 {WIDTH} {height}", "width": str(WIDTH),
                             "height": str(height), "font-family": "Arial, sans-serif", "role": "img",
                             "aria-label": title})
    _rect(svg, 0, 0, WIDTH, height, "#ffffff")
    _text(svg, 34, 38, f"{number:02}", 18, "#087f78", bold=True)
    _text(svg, 77, 39, title, 23, INK, bold=True)
    _text(svg, WIDTH - 35, 38, mode.replace("_", "-").capitalize(), 14, anchor="end")
    x = 78
    for key, color in palette.items():
        _rect(svg, x, 59, 12, 12, color)
        label = key if key in BP else key.replace("_", " ").capitalize()
        _text(svg, x + 19, 70, label)
        x += max(65, 44 + len(label) * 8)
    _line(svg, 34, 89, WIDTH - 34, 89)
    return svg


def _chart(svg, title, x_label, rows, field, palette, limits, top, *, left=78, right=1039,
           height=145, slots=0, markers=(), coverage=None, group=""):
    """Use a common linear scale for both standalone and interactive bars."""
    low, high = limits
    bottom = top + height
    step = (right - left) / (high - low + 1)
    width = min(32, step * (0.84 if step > 4 else 1))
    def x(p):
        return left + (p - low + 0.5) * step

    peak = max((sum(row[k] for k in palette) for row in rows), default=0)
    if coverage is not None:
        peak = max((row["coverage_rate"] * 100 for row in rows), default=0)
    scale = height / (peak or 1)
    _text(svg, left, top - 33, title, 16, INK, bold=True)
    for f in (0, 0.5, 1):
        y = bottom - f * height
        _line(svg, left, y, right, y)
        value = (peak or 1) * f
        _text(svg, left - 10, y + 4, f"{value:.4g}" + ("%" if coverage is not None else ""),
              12, anchor="end")
    target = max(1, (high - low) / (6 if right - left < 600 else 12))
    unit = 10 ** floor(log10(target))
    stride = next(n * unit for n in (1, 2, 5, 10) if n * unit >= target)
    for p in range(ceil(low / stride) * stride, high + 1, stride):
        _text(svg, x(p), bottom + 19, p, 12, anchor="middle")
    _text(svg, (left + right) / 2, bottom + 42, x_label, anchor="middle")
    if slots:
        for i in range(slots):
            start = left + i * (right - left) / slots
            if i:
                _line(svg, start, top, start, bottom, "#93a9b7", True)
            if i % max(1, (slots + 29) // 30) == 0:
                _text(svg, start + (right - left) / (2 * slots), top - 8, f"S{i+1}", 11, anchor="middle")
    for pos, label in markers:
        _line(svg, x(pos), top, x(pos), bottom, "#1c526a", True)
        _text(svg, x(pos), top - 9, label, 12, INK, "middle", True)
    if not peak:
        _text(svg, (left + right) / 2, top + height / 2 - 8, "No observations", anchor="middle")
    for row in rows:
        p = row[field]
        y = bottom
        if coverage is not None:
            value = row["coverage_rate"] * 100
            h = scale * value
            bar = _rect(svg, x(p) - width / 2, y - h, width, h, "#186c88",
                        f"{p} bp · {value:.3g}% ({row['total']:,})")
            bar.set("data-pos", str(p))
            bar.set("data-scale", str(scale * 100 / (coverage or 1)))
            bar.set("data-base", str(bottom))
            continue
        for key, color in palette.items():
            if row[key]:
                h = row[key] * scale
                y -= h
                bar = _rect(svg, x(p) - width / 2, y, width, h, color,
                            f"{field} {p} bp · {key} · {row[key]:,}")
                if group:
                    bar.set("data-" + group, key)
                    bar.set("data-y", bar.get("y"))
                    bar.set("data-base", str(bottom))


def _transitions(svg, pairs):
    """Rows are ranked donor pairs, columns are the four call classes."""
    _text(svg, 34, 126, "Top donor pairs by call", 16, INK, bold=True)
    keys = ("J", "I", "B", "U", "count")
    x0, stride = 220, 59
    for j, k in enumerate(keys):
        _text(svg, x0 + stride * (j + 0.5), 154, "Total" if k == "count" else k, 12, anchor="middle")
    peak = max((row["count"] for row in pairs), default=1)
    if not pairs:
        _text(svg, 250, 215, "No transitions", anchor="middle")
    for i, row in enumerate(pairs[:16]):
        label = f"{row['left']} → {row['right']}"
        y = 163 + 24 * i
        _text(svg, x0 - 10, y + 15, label if len(label) <= 25 else label[:11] + "…" + label[-11:],
              12, INK, "end")
        for j, k in enumerate(keys):
            v = row[k]
            f = (v / peak) ** 0.5 if peak else 0
            color = "#" + "".join(f"{round(a + f * (b - a)):02x}"
                                  for a, b in zip((238, 245, 248), (10, 91, 117)))
            x = x0 + j * stride
            _rect(svg, x, y, stride - 2, 22, color, f"{label} · {k} · {v:,}")
            _text(svg, x + stride / 2, y + 15, v, 11, "white" if f > .61 else INK, "middle")


def _figures(stats, geom, mode):
    bp, dels = stats["breakpoints"][mode], stats["deletions"][mode]
    units = stats["total_reads" if mode == "read_weighted" else "total_calls"]
    panel = (0, round(geom.total_len_median) - 1)
    fig1 = _figure(1, "Breakpoint distribution", 635, BP, mode)
    _chart(fig1, "Localized switches", "Normalized panel position (bp)", bp["density_1bp"],
           "pos", BP, panel, 155, slots=geom.n_slots, group="call")
    offsets = bp["boundary_offset_hist"]
    _chart(fig1, "Proximity to a slot boundary", "Signed offset from nearest boundary (bp)",
           offsets, "offset", BP, (offsets[0]["offset"], offsets[-1]["offset"]), 417,
           markers=[(0, "Canonical junction")], group="call")

    fig2 = _figure(2, "Deletion distribution", 895, DEL, mode)
    _chart(fig2, "Deletion coverage", "Normalized panel position (bp)", dels["density_1bp"], "pos",
           DEL, panel, 155, slots=geom.n_slots, coverage=units)
    lengths = dels["length_hist"]
    marks = [(geom.slot_len_median * i, f"{i}× slot") for i in (1, 2, 3)]
    max_len = max(round(3.3 * geom.slot_len_median), max((d["length"] for d in lengths), default=0))
    _chart(fig2, "Deletion length spectrum", "Deletion length (bp)", lengths, "length", DEL,
           (0, max_len), 415, markers=marks, group="kind")
    ends = {k: DEL[k] for k in ("truncation_5p", "truncation_3p")}
    end_max = max((d["length"] for d in lengths if any(d[k] for k in ends)), default=10)
    _chart(fig2, "5′ and 3′ truncations", "Truncation length (bp)", lengths, "length", ends,
           (0, end_max), 676, group="kind")

    fig3 = _figure(3, "Donor transitions and signed gaps", 588, GAP, mode)
    _transitions(fig3, bp["donor_transitions"])
    bins = bp["gap_hist"]["bins"]
    extent = max(1, max((abs(d["gap"]) for d in bins), default=0))
    _chart(fig3, "Signed gap distribution", "Gap (bp)", bins, "gap", GAP, (-extent, extent), 163,
           left=600, right=1035, height=345, markers=[(0, "0 bp")])
    return fig1, fig2, fig3


def _png(svg, path, Figure, Canvas, Rectangle):
    """Render the same text, line and rectangle primitives with optional Agg."""
    height = int(svg.get("height"))
    fig = Figure(figsize=(WIDTH / 96, height / 96), dpi=144)
    canvas = Canvas(fig)
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, WIDTH), ylim=(height, 0))
    ax.set_axis_off()
    for node in svg:
        attr = node.attrib
        if node.tag == "line":
            ax.plot([float(attr["x1"]), float(attr["x2"])], [float(attr["y1"]), float(attr["y2"])],
                    color=attr["stroke"], linewidth=.75, linestyle="--" if "stroke-dasharray" in attr else "-")
        elif node.tag == "rect":
            ax.add_patch(Rectangle((float(attr["x"]), float(attr["y"])), float(attr["width"]),
                                   float(attr["height"]), facecolor=attr["fill"], linewidth=0, zorder=2))
        elif node.tag == "text":
            ax.text(float(attr["x"]), float(attr["y"]), node.text, color=attr["fill"],
                    fontsize=float(attr["font-size"]) * .75, weight=attr["font-weight"],
                    ha={"start": "left", "middle": "center", "end": "right"}[attr["text-anchor"]])
    canvas.print_png(str(path))


_REPORT = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Recombination | Panel statistics</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f6f8;color:#152e42;font:15px/1.5 system-ui,sans-serif}
main{max-width:1170px;margin:auto;padding:36px 24px}header,nav,.tools{display:flex;gap:12px;
flex-wrap:wrap;align-items:center;justify-content:space-between}h1{font-size:clamp(24px,4vw,36px);
letter-spacing:-.035em;margin:0}h2{font-size:18px;margin:0}p{color:#50697a;margin:6px 0 16px}
small{color:#08766f;text-transform:uppercase;letter-spacing:.13em;font-weight:700}
section,article,nav{background:white;border:1px solid #dce5ea;border-radius:12px;margin:15px 0;overflow:hidden}
#kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}article{padding:17px 21px;color:#50697a}
strong{display:block;font-size:29px;color:#152e42;font-variant-numeric:tabular-nums}
button,input,select{font:inherit;color:inherit;border:1px solid #cadae1;border-radius:7px;background:white;padding:7px 12px}
button,select{cursor:pointer}button[aria-pressed=true]{background:#115c68;color:white;border-color:#115c68}
nav{padding:14px 19px;margin-top:0}label{font-weight:600}select{margin-left:8px;font-weight:400}
.chart{overflow:auto}svg{display:block;width:100%;height:auto;min-width:680px}
svg text{pointer-events:none}rect:has(title):hover{stroke:#112c40;stroke-width:1.5}
.tools{padding:18px 24px;border-top:1px solid #e2eaef}.scroll{overflow:auto;max-height:340px}
table{width:100%;border-collapse:collapse;text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums}
td,th{padding:9px 22px;border-bottom:1px solid #e9eff3}th{position:sticky;top:0;background:#edf4f6}
td:first-child,th:first-child{text-align:left}tbody tr:hover{background:#f0f8f7}
#tip{position:fixed;pointer-events:none;background:#122e41;color:white;border-radius:5px;padding:6px 10px;
font-size:13px;max-width:300px;overflow-wrap:anywhere;z-index:2}
@media(max-width:740px){#kpis{grid-template-columns:1fr 1fr;gap:6px}article{margin:4px 0;padding:12px}
main{padding:18px 10px}nav{margin-top:13px}strong{font-size:23px}}
</style></head><body><main>
<header><div><small>Panel analysis</small><h1>Recombination statistics</h1></div>
<div id="weight"><button data-mode="read_weighted" aria-pressed="true">Read-weighted</button>
<button data-mode="cluster_weighted" aria-pressed="false">Cluster-weighted</button></div></header>
<div id="kpis"><article>Total Reads<strong id="reads"></strong></article>
<article>Clusters/Singletons<strong id="clusters"></strong></article>
<article>E[J]<strong id="expected"></strong></article><article>Deletion Rate<strong id="rate"></strong></article></div>
<nav><label>Breakpoint call<select id="call"><option>All</option><option>J</option><option>I</option><option>B</option>
</select></label><label>Deletion kind<select id="kind"><option>All</option><option>recomb_skip</option>
<option>intra_deletion</option><option>truncation_5p</option><option>truncation_3p</option></select></label></nav>
<p>Deletion rate counts units with at least one deletion. Filters apply to the corresponding distribution
and hotspot table. Summary metrics and donor transitions include all categories.</p>
<section><div class="chart" id="fig1"></div>
<div class="tools"><h2>Breakpoint hotspots</h2><input id="bpSearch" type="search" aria-label="Search breakpoints"
placeholder="Search position or pair"></div><div class="scroll"><table><thead><tr>
<th>Top donor pair</th><th>Slot</th><th>Position (bp)</th><th>J</th><th>I</th><th>B</th><th>U</th><th>Count</th>
</tr></thead><tbody id="bpRows"></tbody></table></div></section>
<section><div class="chart" id="fig2"></div>
<div class="tools"><h2>Deletion hotspots</h2><input type="search" id="delSearch" aria-label="Search deletions"
placeholder="Search donor or interval"></div><div class="scroll"><table><thead><tr>
<th>Donor</th><th>Kind</th><th>Start</th><th>End</th><th>Length (bp)</th><th>Slots</th><th>Count</th>
</tr></thead><tbody id="delRows"></tbody></table></div></section>
<section><div class="chart" id="fig3"></div></section>
<p>Hotspot tables show up to 100 matching rows. Breakpoint positions use the outgoing donor on the normalized
panel. Deletion intervals use native, zero-based coordinates with the end excluded. Slots start at 1.</p>
<noscript>Enable JavaScript to explore the embedded statistics.</noscript>
</main><div hidden id="tip"></div>
<!--FIGURES-->
<script type="application/json" id="stats">__STATS__</script>
<script>
"use strict";
const el = id => document.getElementById(id), stats = JSON.parse(el("stats").textContent);
let mode = "read_weighted";
const number = n => n.toLocaleString("en-US",{maximumFractionDigits:3});
function table(id, search, rows, cols) {
  const query = el(search).value.trim().toLowerCase(), body = el(id);
  body.replaceChildren();
  for (const row of rows) {
    const cells = cols(row);
    if (!cells.join(" ").toLowerCase().includes(query)) continue;
    const tr = body.insertRow();
    for (const value of cells) tr.insertCell().textContent = value;
    if (body.rows.length === 100) break;
  }
  if (!body.rows.length) {
    const td = body.insertRow().insertCell();
    td.colSpan = 8; td.textContent = "No matching hotspots";
  }
}
function tables() {
  const call = el("call").value, kind = el("kind").value, field = call === "All" ? "total" : call;
  const points = stats.breakpoints[mode].density_1bp.filter(d => d[field] > 0);
  points.sort((a,b) => b[field]-a[field] || a.pos-b.pos);
  table("bpRows","bpSearch",points,d => [
    call==="All" ? d.top_donor_pair : (d.top_pair_by_call[call] || ""),d.slot,d.pos,d.J,d.I,d.B,d.U,d[field]]);
  table("delRows","delSearch",stats.deletions[mode].hotspots.filter(d => kind==="All" || d.kind===kind),
        d => [d.donor,d.kind,d.start,d.end,d.length,d.slots.join(", "),d.count]);
}
function filter() {
  for (const group of ["call","kind"]) {
    const key = el(group).value;
    document.querySelectorAll("main rect[data-"+group+"]").forEach(bar => {
      const d = bar.dataset;
      bar.style.display = key==="All" || key===d[group] ? "" : "none";
      bar.setAttribute("y", key==="All" ? d.y : d.base - Number(bar.getAttribute("height")));
    });
  }
  const kind = el("kind").value, units = mode==="read_weighted" ? stats.total_reads : stats.total_calls;
  const density = new Map(stats.deletions[mode].density_1bp.map(d => [d.pos,d]));
  el("fig2").querySelectorAll("rect[data-pos]").forEach(bar => {
    const d = bar.dataset, item = density.get(Number(d.pos)), count = item[kind==="All" ? "total" : kind];
    const h = count * d.scale;
    bar.setAttribute("y",d.base-h); bar.setAttribute("height",h);
    bar.firstElementChild.textContent = d.pos+" bp · "+number(100*count/(units||1))+"% ("+count+")";
  });
  tables();
}
function render() {
  document.querySelectorAll("[data-mode]").forEach(b => b.setAttribute("aria-pressed",b.dataset.mode===mode));
  el("reads").textContent = number(stats.total_reads);
  el("clusters").textContent = number(stats.total_calls);
  el("expected").textContent = number(stats.breakpoints[mode].expected_j_count);
  el("rate").textContent = number(100*stats.deletions[mode].deletion_rate)+"%";
  el(mode).content.querySelectorAll("svg").forEach((svg,i) => el("fig"+(i+1)).replaceChildren(svg.cloneNode(true)));
  filter();
}
document.querySelectorAll("[data-mode]").forEach(b => b.onclick = () => {mode=b.dataset.mode;render()});
for (const id of ["call","kind"]) el(id).onchange = filter;
for (const id of ["bpSearch","delSearch"]) el(id).oninput = tables;
const tip = el("tip");
document.addEventListener("pointermove", e => {
  const title = e.target.closest("rect")?.querySelector("title");
  tip.hidden = !title;
  if (!title) return;
  tip.textContent = title.textContent;
  tip.style.left = Math.max(0, Math.min(e.clientX+14, innerWidth-tip.offsetWidth-8))+"px";
  tip.style.top = Math.max(0, e.clientY-tip.offsetHeight-10)+"px";
});
document.addEventListener("pointerleave", () => tip.hidden=true);
render();
</script></body></html>
"""


def export_stats_visualizations(stats: dict[str, Any], geom: PanelGeometry, out_dir: Path) -> dict[str, Path]:
    """Export read-weighted figures and an interactive report with both modes."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    try:
        import matplotlib
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        from matplotlib.patches import Rectangle
    except ImportError:
        matplotlib = None

    templates = []
    for mode in ("read_weighted", "cluster_weighted"):
        figures = _figures(stats, geom, mode)
        inline = "".join(ET.tostring(svg, encoding="unicode") for svg in figures)
        inline = inline.replace("://", ":&#47;&#47;")
        templates.append(f'<template id="{mode}">{inline}</template>')
        if mode == "read_weighted":
            for name, svg in zip(NAMES, figures):
                svg.set("xmlns", "http://www.w3.org/2000/svg")
                paths[name + ".svg"] = out_dir / (name + ".svg")
                ET.ElementTree(svg).write(paths[name + ".svg"], encoding="utf-8", xml_declaration=True)
                if matplotlib is not None:
                    paths[name + ".png"] = out_dir / (name + ".png")
                    _png(svg, paths[name + ".png"], Figure, FigureCanvasAgg, Rectangle)

    # Prevent donor labels from terminating the inline JSON script element.
    data = json.dumps(stats, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c").replace("/", r"\/")
    html = _REPORT.replace("__STATS__", data).replace("<!--FIGURES-->", "".join(templates))
    paths["recomb_stats_report.html"] = out_dir / "recomb_stats_report.html"
    paths["recomb_stats_report.html"].write_text(html, encoding="utf-8", newline="\n")
    return paths

