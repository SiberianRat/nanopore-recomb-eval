"""Matplotlib fragment maps from saved breakmap tables, paged in FASTQ order."""

import colorsys
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np


def _records(path):
    with path.open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream, delimiter="\t")


def _short(value, limit):
    if len(value) <= limit:
        return value
    side = (limit - 1) // 2
    return value[:side] + "…" + value[-side:]


def _paths(row):
    t = row["teacher_status"]
    pair = [row["teacher_geneA"], row["teacher_geneB"]]
    if row["teacher_chimeric"] == "1":
        joiner = " + " if t == "gapped_chimera" else " → "
        teacher = joiner.join(_short(s, 20) for s in pair)
    else:
        teacher = _short(row["teacher_best_gene"], 20) or t
    path = json.loads(row["structure_parents"])
    local = " → ".join(_short(s, 20) for s in path) or row["structure_label"]
    return f"T  {teacher}    |    S  {local}"


def _panel_band(ax, y, entries, panel, shared):
    """Each slot contains one reference/observation cell per listed nominee."""
    from matplotlib.patches import Rectangle

    for k, entry in enumerate(entries):
        g = entry["parent"]
        width = 1 / len(entries)
        for j in range(15):
            x = j + k * width
            ref = panel[g, j + 1]
            symbol = "=" if ref["allele_group"] in shared else ref["panel_unique_9mers"]
            counts, usable = entry["counts"], entry["usable"]
            n = counts[j] if counts is not None else 0
            label = str(n)
            if usable is None:
                label = "?"
            elif not usable[j]:
                label = "×"
            light = (0.94, 0.78, 0.60, 0.42)[min(3, n)]
            color = colorsys.hls_to_rgb((j * 0.618034) % 1, light, 0.56)
            ax.add_patch(Rectangle((x, y - 0.44), width, 0.20, facecolor=color,
                                   edgecolor="0.75", linewidth=0.4))
            for _, _, lo, hi in entry["excluded"]:
                start, end = max(lo, j), min(hi, j + 1)
                if start < end:
                    ax.add_patch(Rectangle((x + (start - j) * width, y - 0.44),
                                           (end - start) * width, 0.20, facecolor="none",
                                           hatch="//", edgecolor="0.45", linewidth=0))
            if symbol == "=":
                ax.plot([x, x + width], [y - 0.44] * 2, color="0.2", lw=1.6, solid_capstyle="butt")
            linear = [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in color]
            luminance = np.dot(linear, (0.2126, 0.7152, 0.0722))
            ax.text(x + width / 2, y - 0.34, f"{symbol}/{label}", ha="center",
                    va="center", fontsize=6, color="black" if luminance > 0.179 else "white")
    names = " / ".join(_short(e["parent"], 18) for e in entries)
    ax.text(-0.18, y - 0.34, "panel  " + (names or "no nominated donor"),
            ha="right", va="center", fontsize=7)


def plot_page(products, output, page=1, rows=20, *, read_ids=None):
    """Save one figure. Explicit IDs select every requested row, in supplied order."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.patches import Rectangle

    if page < 1 or rows < 1:
        raise ValueError("Plot page and rows must be positive")
    ids = None if read_ids is None else list(read_ids)
    if ids is not None and (page != 1 or len(set(ids)) != len(ids)):
        raise ValueError("Explicit selection requires unique IDs and page 1")
    wanted = set(ids or ())
    selected = {}
    total = 0
    root = Path(products)
    for total, record in enumerate(_records(root / "reads.tsv"), 1):
        keep = (record["id"] in wanted if ids is not None
                else (page - 1) * rows < total <= page * rows)
        if keep:
            selected[record["id"]] = record
    if ids is not None:
        absent = wanted - selected.keys()
        if absent:
            raise ValueError(f"Requested IDs absent from products: {sorted(absent)!r}")
        selected = {k: selected[k] for k in ids}
        subtitle = f"Explicit selection · {len(ids)} of {total} reads"
    else:
        pages = max(1, (total + rows - 1) // rows)
        if page > pages:
            raise ValueError(f"Page {page} exceeds the {pages} available pages")
        subtitle = (f"Page {page} of {pages} · FASTQ order · "
                    f"reads {(page - 1) * rows + 1}–{min(total, page * rows)} of {total}"
                    if total else "Empty FASTQ · 0 reads")
    by_id = {key: [] for key in selected}
    panel = {}
    if (root / "panel_slots.tsv").is_file():
        panel = {(r["parent"], int(r["slot"])): r for r in _records(root / "panel_slots.tsv")}
    shared = {group for group, n in Counter(r["allele_group"] for r in panel.values()).items() if n > 1}
    for event in _records(root / "events.tsv"):
        if event["id"] in by_id:
            by_id[event["id"]].append(event)

    n = len(selected)
    footer = 0.60 if panel else 0
    height = 3.25 + footer + 0.91 * max(n, 1)
    fig = Figure(figsize=(18, height))
    FigureCanvasAgg(fig)
    ax = fig.add_axes((0.31, (1.54 + footer) / height, 0.44, (height - 2.77 - footer) / height))
    fig.text(0.02, 1 - 0.31 / height, "Fragment evidence by read", fontsize=16, weight="bold")
    fig.text(0.02, 1 - 0.58 / height, subtitle, fontsize=10)
    ax.set_xlim(0, 15)
    ax.set_ylim(max(n, 1) - 0.5, -0.5)
    ax.set_xticks(np.arange(15) + 0.5, [f"f{i}" for i in range(1, 16)])
    ax.xaxis.tick_top()
    ax.tick_params(axis="both", length=0)
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    if not n:
        ax.text(7.5, 0, "No reads selected", ha="center")
    for y, (key, row) in enumerate(selected.items()):
        edges = json.loads(row["slot_edges"])
        missing = json.loads(row["missing_tile_spans"])
        event_rows = by_id[key]
        shade = [0.88] * 15
        marks = []
        details = []
        read_marks = []
        read_labels = []
        evidence = json.loads(row.get("donor_slot_evidence") or "[]")
        if panel and row.get("panel_slot_evidence"):
            _panel_band(ax, y, json.loads(row["panel_slot_evidence"]), panel, shared)
        for e in event_rows:
            res = e["resolution"]
            components = json.loads(e.get("read_cut_ranges") or "[]")
            if res == "cut_set" or len(components) > 1:
                read_marks.extend(components)
                intervals = " ∪ ".join(f"[{lo}, {hi}]" for lo, hi in components)
                read_labels.append(f"{intervals} ({_short(e['left_parent'], 14)} → "
                                   f"{_short(e['right_parent'], 14)})")
                details.append(f"{_short(e['left_parent'], 14)} → {_short(e['right_parent'], 14)} "
                               f"({len(components)} read component{'s' if len(components) != 1 else ''})")
                continue
            dual = e.get("coordinate_system") == "forward_read"
            if dual:
                for field in ("slot_first", "slot_last"):
                    shade[int(e[field]) - 1] = 0.52
            elif res != "unknown":
                for j in range(int(e["slot_first"]) - 1, int(e["slot_last"])):
                    shade[j] = min(shade[j], 0.52 if res == "bracket" else 0.73)
            if res == "bracket":
                lo, hi = int(e["cut_lo"]), int(e["cut_hi"])
                if dual:
                    marks.append(("donors", float(e["left_slot_x"]), float(e["right_slot_x"])))
                    details.append(f"{_short(e['left_parent'], 14)}@{e['left_design_bound']} / "
                                   f"{_short(e['right_parent'], 14)}@{e['right_design_bound']}")
                else:
                    marks.append(("bracket", *np.interp([lo, hi], edges, np.arange(16))))
                    details.append(f"{_short(e['coordinate_ref'], 14)} [{lo}, {hi}]")
                if e.get("read_cut_lo"):
                    read_marks.append((int(e["read_cut_lo"]), int(e["read_cut_hi"])))
                    read_labels.append(f"[{e['read_cut_lo']}, {e['read_cut_hi']}]")
            elif res == "slot_candidate":
                j = int(e["candidate_before_slot"]) - 1
                marks.append(("slot", j, j))
                details.append(f"candidate f{j} / f{j + 1}")
            else:
                details.append("unknown location")
        unassessed = row["teacher_eligible"] == row["structure_eligible"] == "0"
        for j, light in enumerate(shade):
            color = colorsys.hls_to_rgb((j * 0.618034) % 1, light, 0.56)
            rect = Rectangle((j, y - 0.20), 1, 0.40,
                             facecolor="0.92" if unassessed else color,
                             edgecolor="white", linewidth=1)
            ax.add_patch(rect)
        for _, start, end in missing:
            left, right = np.interp([start, end], edges, np.arange(16))
            ax.add_patch(Rectangle((left, y - 0.20), right - left, 0.40, facecolor="none",
                                   hatch="///", edgecolor="0.35", linewidth=0))
        deletion = json.loads(row["mapped_deletion"])
        if deletion:
            left, right = np.interp(deletion, edges, np.arange(16))
            ax.plot([left, right], [y + 0.14] * 2, color="0.25", lw=3, solid_capstyle="butt")
        for kind, left, right in marks:
            if kind == "slot":
                ax.plot(left, y, marker="v", color="0.2", markersize=5)
            elif kind == "donors":
                ax.plot(left, y - 0.06, ">", color="black", markersize=5)
                ax.plot(right, y + 0.06, "<", color="black", markersize=5)
            else:
                ax.plot([left, right], [y, y], "|-", color="black", lw=2, markersize=10)
        for k, entry in enumerate(evidence):
            for _, _, left, right in entry.get("excluded", ()):
                ax.plot([left, right], [y + 0.18 + 0.037 * k] * 2,
                        color="0.3", lw=0.9, linestyle=":")
            for j, count in enumerate(entry["counts"]):
                if count:
                    color = colorsys.hls_to_rgb((j * 0.618034) % 1, 0.28 + 0.16 * k, 0.68)
                    ax.scatter(j + (k + 1) / (len(evidence) + 1), y + 0.24,
                               s=8 + 3 * min(count, 6), c=[color], edgecolors="0.2", linewidths=0.4)
        if evidence:
            names = " / ".join(_short(entry["parent"], 18) for entry in evidence)
            ax.text(-0.18, y + 0.27, f"markers  {names}", ha="right", va="center", fontsize=7)
        joins = json.loads(row.get("loss_join_ranges") or "[]")
        if read_marks or joins:
            length = int(row["read_length"])
            ax.plot([0, 15], [y + 0.42] * 2, color="0.8", lw=0.7)
            for lo, hi in read_marks:
                xs = [lo] if lo == hi else [lo, hi]
                ax.plot(np.array(xs) * 15 / length, [y + 0.42] * len(xs),
                        "|-", color="#134c66", lw=2, markersize=5)
            spans = "  ".join(read_labels)
            seam = row.get("forward_loss_join")
            if seam:
                ax.plot(15 * int(seam) / length, y + 0.42, "x", color="0.25", markersize=5)
                spans += f"  (× loss join {seam})"
            elif joins:
                for lo, hi in joins:
                    ax.plot([15 * lo / length, 15 * hi / length], [y + 0.42] * 2,
                            "|:", color="0.3", markersize=6)
                positions = ", ".join(str(lo) if lo == hi else f"{lo}–{hi}" for lo, hi in joins)
                spans += f"  (possible loss joins {positions}; {row['loss_join_status']})"
            ax.text(15.15, y + 0.42,
                    f"F {row['evidence_strand']} {spans}  / {length} bp", va="center", fontsize=8)
        junction = json.loads(row.get("teacher_junction_edges") or "[]")
        for g, bp, x in junction:
            ax.plot(x, y - 0.22, marker="|", color="#904612", markersize=5)
        label = ([row["event_source"], *details] if details else ["no positive call"])
        if any(e["reason"] == "conditional_retained_mosaic_flanks" for e in event_rows):
            label.append("conditional on retained flanks")
        if row["teacher_missing_slots"] and (
                set(json.loads(row["teacher_missing_slots"])) - {m[0] for m in missing}):
            label.append("donor-specific missing span" if any(v.get("excluded") for v in evidence)
                         else "unmapped missing tile")
        ax.text(-0.18, y - 0.13, _short(key, 54), ha="right", va="center", fontsize=9)
        ax.text(-0.18, y + 0.06, _paths(row), ha="right", va="center", fontsize=7)
        ax.text(15.15, y - 0.30, "   ".join(label), va="center", fontsize=9)
        relation = row["path_relation"].replace("_", " ")
        if row["strand_relation"] == "conflict":
            relation += " · opposite strands"
        if row["candidate_relation"] == "different_slots":
            relation += " · different candidate slots"
        if row["path_relation"] == "competing_ordered_paths":
            relation += f" · conditional on {row['event_source']} path"
        if junction:
            relation += f" · raw J{row['teacher_junction']}"
            if not row.get("teacher_candidate_before_slot"):
                relation += " (native tile edges)"
        elif row.get("teacher_junction") and row["teacher_chimeric"] == "0":
            relation += f" · negative T proposal J{row['teacher_junction']}"
        ax.text(15.15, y - 0.06, f"{row['comparison']} · {relation}",
                va="center", fontsize=8, color="0.25")
        audits = json.loads(row.get("gapped_order_audit") or "[]")
        if audits:
            scores = " / ".join(str(v["discordant"]) for v in audits)
            flanks = " / ".join(str(v["balanced_disjoint"]) for v in audits)
            losses = " / ".join(str(v["single_loss_edits"]) for v in evidence)
            ax.text(15.15, y + 0.18, f"Rank order / reverse: {scores} discordant words. "
                    f"Balanced flank counts: {flanks}. Single-parent loss residuals: {losses}",
                    va="center", fontsize=7)
        elif row["teacher_status"] == "gapped_chimera":
            ax.text(15.15, y + 0.18, "No anchored marker audit; see teacher raw slot votes",
                    va="center", fontsize=7)

    if panel:
        fig.text(0.02, 1.85 / height,
                 "Panel band, in listed donor order: reference / observed disjoint 9-mers. "
                 "Top rule and = mark an exact shared slot (parents in panel_slots.tsv); "
                 "0 means no panel-specific word.")
        fig.text(0.02, 1.56 / height,
                 "Observed count and darker slot shade show panel-specific read support (0, 1, 2, 3+). "
                 "× = no usable exact word; ? = unavailable; hatch = excluded bases. "
                 "Dotted F ranges show possible loss joins.")
    fig.text(0.02, 1.25 / height,
             "Hue = normalized slot (equal-width columns, linear bp within each).  "
             "Light = ordinary   ·   medium + ▼ = candidate only   ·   dark = bracket flanks.")
    fig.text(0.02, 0.99 / height,
             "Black |—| = shared design coordinates.  > and < = separate donor bounds on their own slot grids.  "
             "Brown ticks = raw teacher J tile edges.  F track = forward-oriented full read, 0 to its stated bp length.")
    fig.text(0.02, 0.73 / height,
             "Dots within a slot follow the listed donor order. Shades distinguish donors; size counts disjoint "
             "exact diagnostic words (capped at six). Each count is conditional on the nominated parents.")
    fig.text(0.02, 0.47 / height,
             "Hatching = shared missing-tile span   ·   dotted = donor-specific mask   ·   bar = possible deletion span   ·   grey = both unassessed. "
             "All numerical brackets are closed interbase intervals.")
    fig.text(0.02, 0.13 / height,
             "T = teacher, S = structure.  Arrows show representative paths, + an unordered pair.  "
             "Each bracket is conditional on its source path. Shade represents evidence, without a probability scale.")
    fig.savefig(output, bbox_inches="tight")
