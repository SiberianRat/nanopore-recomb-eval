"""Write machine-readable calls alongside a short interpretation of the estimates."""

import csv
from dataclasses import asdict
import gzip
import json
import os
from os.path import join
from tempfile import mkstemp

import numpy as np

from .error_model import MAX_EDIT_FRACTION
from .likelihood_hmm import locate_breakpoint


def tsv(path, fields, rows):
    opener = gzip.open if os.fspath(path).endswith(".gz") else open
    with opener(path, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_outputs(out_dir, reads, refs, stats, model, ident, em, base, ci, sensitivity, parameters):
    out = out_dir
    os.makedirs(out, exist_ok=True)
    constructs = []
    for i, c in enumerate(refs.constructs):
        consistent, involved = em["consistent"][i], em["involved"][i]
        constructs.append(
            dict(
                construct_id=c.construct_id,
                sequence=c.full_seq.decode(),
                fragments=[f.decode() for f in c.fragments],
                split_coords=c.split_coords,
                in_frame=c.in_frame,
                support=c.metadata.get("support"),
                em_proportion=em["pi"][i],
                consistent_reads_expected=consistent,
                chimera_involved_reads=involved,
                topology_fidelity=consistent / (consistent + involved)
                if consistent + involved
                else None,
                consensus_matches_design=base["consensus"].get(i),
            )
        )
    fields = [key for key in constructs[0] if key not in ("fragments", "split_coords")]
    tsv(join(out, "per_construct_metrics.tsv"), fields, ({k: c[k] for k in fields} for c in constructs))

    junctions = []
    for j, (rate, count, matrix) in enumerate(zip(em["rho"], em["jumps"], em["pairs"]), 1):
        entries = {
            c.construct_id: {
                refs.constructs[k].construct_id: float(x) for k, x in enumerate(matrix[i]) if x > 0
            }
            for i, c in enumerate(refs.constructs)
        }
        junctions.append(
            dict(
                junction=j,
                em_recombination_rate=rate,
                expected_jump_reads=count,
                parent_pair_matrix=json.dumps(entries, separators=(",", ":")),
            )
        )
    tsv(
        join(out, "per_junction_metrics.tsv"),
        ["junction", "em_recombination_rate", "expected_jump_reads", "parent_pair_matrix"],
        junctions,
    )
    slot_rows = ident["slots"]
    tsv(join(out, "design_identifiability.tsv"), list(slot_rows[0]), slot_rows)
    tsv(
        join(out, "error_calibration.tsv"),
        ["q_bin", "source", "empirical_sub", "empirical_total"],
        (
            dict(q_bin=q, source=model.source, empirical_sub=s, empirical_total=t)
            for q, s, t in zip(
                ("<10", "10-14", "15-19", "20-24", "25-29", ">=30"),
                model.q_bin_emp_sub,
                model.q_bin_emp_total,
            )
        ),
    )
    breaks = []
    tiers = dict(HIGH=0, MEDIUM=0, AMBIGUOUS=0)

    def calls():
        for r, p, call in zip(reads, em["posteriors"], em["calls"]):
            tier = call["confidence_tier"]
            tiers[tier] += 1
            path = call["path"]
            for j, (a, b) in enumerate(zip(path, path[1:]), 1):
                if a != b:
                    left, right = refs.constructs[a], refs.constructs[b]
                    pos = locate_breakpoint(left.full_seq, right.full_seq, r)
                    breaks.append(
                        dict(
                            read_id=r.read_id,
                            junction=j,
                            left=left.construct_id,
                            right=right.construct_id,
                            query_offset=pos,
                            bin_start=50 * (pos // 50),
                        )
                    )
            yield dict(
                read_id=r.read_id,
                strand=r.strand,
                raw_length=r.raw_length,
                core_length=len(r.sequence),
                q_mean=r.q_mean,
                has_flank5=r.has_flank5,
                has_flank3=r.has_flank3,
                assigned=refs.constructs[call["assigned"]].construct_id,
                p_correct=p[0],
                p_chimera=p[1],
                p_defect=p[2],
                delta_llr_chimera=call["delta_llr_chimera"],
                posterior_entropy=call["posterior_entropy"],
                confidence_tier=tier,
            )

    tsv(
        join(out, "per_read_calls.tsv.gz"),
        [
            "read_id",
            "strand",
            "raw_length",
            "core_length",
            "q_mean",
            "has_flank5",
            "has_flank3",
            "assigned",
            "p_correct",
            "p_chimera",
            "p_defect",
            "delta_llr_chimera",
            "posterior_entropy",
            "confidence_tier",
        ],
        calls(),
    )
    tsv(
        join(out, "breakpoints.tsv"),
        ["read_id", "junction", "left", "right", "query_offset", "bin_start"],
        breaks,
    )
    metrics = {**em["metrics"], **base["metrics"]}
    summary = dict(
        mode=refs.mode,
        parameters=parameters,
        preprocessing=stats,
        metrics=metrics,
        error_model=asdict(model),
        constructs=constructs,
        filtered_clusters=refs.filtered_clusters,
        identifiability=ident,
        confidence_tiers=tiers,
        confidence_intervals=ci,
        error_sensitivity=sensitivity,
        edit_histogram=np.bincount(base["counts"]).tolist() if len(base["counts"]) else [],
        pi_null=em["pi_null"],
    )
    audit_path = join(out, "topology_audit.tsv.gz")
    if parameters.get("audit_topology"):
        from .topology_audit import FIELDS, audit_rows

        counts = dict(compatible=0, mosaic=0, uninformative=0)

        def counted_rows():
            for row in audit_rows(reads, refs, em["posteriors"]):
                counts[row["slot_call"]] += 1
                yield row

        fd, temp_path = mkstemp(dir=out, prefix=".topology_audit-", suffix=".tsv.gz")
        try:
            os.close(fd)
            tsv(temp_path, FIELDS, counted_rows())
            os.replace(temp_path, audit_path)
        except BaseException:
            os.unlink(temp_path)
            raise
        summary["topology_audit"] = counts
    else:
        try:
            os.remove(audit_path)
        except FileNotFoundError:
            pass
    with open(join(out, "recomb_eval_summary.json"), "w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")

    def pct(value):
        return f"{value:.2%}" if value is not None else "unavailable"

    if parameters.get("analysis_mode") == "full":
        method = "Full mode infers posterior probabilities for every eligible full-length read."
    else:
        method = "In posterior mode, the fit uses a sample stratified by FASTQ file."

    lines = [
        "# DNA assembly evaluation",
        "",
        method,
        f"The {refs.mode} analysis used {stats['sampled_reads']:,} of "
        f"{stats['full_length_oriented_reads']:,} eligible full-length reads. "
        f"Across all {stats['total_pass_reads']:,} input reads, {stats['full_length_rate']:.2%} passed structural QC.",
        "",
        f"Error calibration used {model.source} (total edit rate {model.total_error_rate:.2%}).",
        "Base-level deconvolution groups reads by construct length and mean read Q. "
        "Groups without enough matched control reads use the pooled control or nominal model. "
        f"The fit excluded {metrics['tail_outlier_reads']:,} aligned reads "
        f"({metrics['tail_outlier_fraction']:.2%}) whose edit count exceeded "
        f"{MAX_EDIT_FRACTION:.0%} of the construct length.",
        "",
        "| Estimate | Rate | Bootstrap 95% interval | Error-scale range |",
        "|---|---:|---:|---:|",
    ]
    for key in (
        "topology_success_rate_fl",
        "topology_success_rate_fl_bg_adjusted",
        "topology_success_rate_total_yield",
        "molecule_error_free_given_topology",
        "in_frame_weighted_fraction",
        "overall_perfect_rate_fl",
        "overall_perfect_in_frame_rate_fl",
        "overall_perfect_yield_total",
        "naive_zero_edit_fraction",
        "p_perfect_poisson",
    ):
        interval = ci.get(key)
        band = sensitivity["bands"].get(key)
        lines.append(
            f"| {key} | {pct(metrics.get(key))} | "
            + (f"{pct(interval['ci_low'])} to {pct(interval['ci_high'])}" if interval else "—")
            + " | "
            + (f"{pct(band['sens_low'])} to {pct(band['sens_high'])}" if band else "—")
            + " |"
        )
    lines.extend(
        [
            "",
            "## Confidence and interpretation",
            "",
            f"Tier 1 design identifiability was {pct(ident['identifiability_score'])}. "
            f"{len(ident['high_risk_pairs'])} slot pairs were shared or differed by one or two edits.",
            f"Tier 2 read counts were {tiers['HIGH']} high, {tiers['MEDIUM']} medium and {tiers['AMBIGUOUS']} ambiguous.",
            "Tier 3 intervals resample reads and their topology states, conditional on the reference catalog and calibration. "
            "Sensitivity endpoints refit the sequencing error model at 0.75× and 1.35×.",
            "",
            "Topology success among full-length reads conditions on nondefective topology calls. "
            "Total yield includes structural rejects and modeled defects. Error-free rates use an additive "
            "sequencing and synthesis edit model. Without UMIs the sampling unit is a read.",
            "",
            "In de novo mode a perfect molecule matches its inferred parental consensus. "
            "The frame metric assumes a coding sequence starting at core offset zero.",
        ]
    )
    if "topology_audit" in summary:
        lines.extend([
            "",
            "## Independent slot audit",
            "",
            f"Among {len(reads):,} analyzed full-length reads, the slot audit called "
            f"{counts['compatible']:,} compatible, {counts['mosaic']:,} mosaic and "
            f"{counts['uninformative']:,} uninformative.",
        ])
    with open(join(out, "recomb_eval_report.md"), "w", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")
    return summary
