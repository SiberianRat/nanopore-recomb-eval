# QC-first breakpoint calling

Add `--engine qc` to the usual `recomb-breakmap` panel and FASTQ arguments.
`--qc-only` writes `qc.tsv`, `qc_summary.tsv` and `provenance.json`. The QC
table keeps every input ID in FASTQ order. Duplicate IDs fail before publication.
Provenance records the FASTQ basename, SHA-256 of the design manifest bytes,
stage, QC-only flag, quality calibration source and mosaic calibration basename.
Repeat `--sample-metadata KEY=LABEL` to supply sample labels such as a barcode.
Omitted labels stay unspecified. Labels are used only for provenance.

`--qc-stage audit` runs the existing callers after QC routing and teacher
eligibility checks. `endpoint` additionally permits a teacher window when the
mosaic caller reports `unsupported_or_ambiguous_ends`. This fallback requires
consistent orientation, both teacher anchors within the detector's edit limit,
and an oriented core of 400–900 bases. These bounds are experimental.
`weighted` adds conditional quality scoring to the endpoint caller. These
three stages report the selected caller's read decision directly. `robust`
(default) also assesses ordered tile evidence on the actual inference window.
`--qc-profile FILE` supplies a control-derived profile. Its `design_sha256`
must match the supplied manifest. Without a profile, conditional scoring
uses the read's Phred qualities. `--calibration FILE` sets mosaic cost parameters.

Fit the profile with `python -m recomb_eval.qc_profile` using the design,
explicit single-parent controls and output arguments listed by `--help`.
Run the stress script with `python scripts/qc_stress.py --source DIR --out DIR --seed SEED`.

Use `reads.tsv` columns `switch_detection` and `switch_basis` for the final
decision. `screen_positive` counts reads flagged by any teacher, mosaic, or
tile switch call. `mosaic_detection` and `mosaic_basis` record the call after
window selection. Blank model fields identify skipped assessments.
The JSONL diagnostics retain the QC inspection, inference window, teacher
fields, tile evidence, raw mosaic decision and event candidates.

A provisional teacher-and-tile switch has unknown count and no event rows.
A localized quality alert permits this rescue when the tile fit supports the
teacher's parents. It vetoes a new observable-single call. On a globally poor
read, robust retains a positive only when mosaic, teacher and ordered tile
evidence support a compatible switch. Other decisions become unknown.

Official event positions require location eligibility and candidate cuts
within the shared oriented QC and inference windows. Loss reads remain
eligible when the QC panel supports localization. On a quality alert, each
candidate cut uses up to 25 bases on either side, clipped to the shared core.
A window reaching four expected errors per 50 available bases masks that
event's official intervals. The check skips holes between candidate ranges.
Remote clean events retain their intervals and masked events retain their
counts. Raw candidates and loss joins remain in the JSON diagnostics.
`summary.tsv` uses all input reads for read totals and counted events for
location totals. `qc_summary.tsv` reports route fractions over all reads and
final decisions within each route. All decision rules are experimental.

## Slot-chain stage

Run `recomb-breakmap --engine qc --qc-stage chain` with your usual panel,
FASTQ, teacher reference, teacher fragment and output arguments. Run
`recomb-breakmap --help` for the complete argument list. This stage requires
the Professor teacher used by the endpoint stage. It checks teacher eligibility
after QC routing and uses raw endpoint mosaic scores. Independently, it aligns
each slot to the oriented window using HW (infix) alignment. A missed slot
abstains. The ordered winning votes define the supported donor runs.
The chain uses the oriented mosaic core when available. Only an
`unsupported_or_ambiguous_ends` failure permits a separate teacher-anchored
window. Both anchor edits must pass, and the end is clipped to the read.

`slot_chain_switch_count_unresolved` records a rescued switch with unknown
count and no event rows. The chain must support both distinct teacher parents
on a chimeric teacher call, or have at least two independent winning slots
for each of two donors. Exact unobservable alternatives block switch rescue.
Globally poor reads require an existing endpoint positive with compatible
teacher and chain support. `observable_single_supported_by_teacher_and_slot_chain`
requires the single donor in the chain to match the teacher's best donor on
a nonchimeric full-length or internal-deletion call. Positive legacy or
structural evidence and credible competing switch hypotheses block a new
single call. This decision means no observable switch and has zero counted
events. Reads with unresolved support or incompatible orientation remain
`insufficient_evidence`.

A full chain run writes `chain_candidates.tsv` alongside `hypotheses.jsonl`.
Each row comes from `diagnostics.evidence.candidate_intervals` for a read
whose final `switch_detection` is `detected`. A read with no candidates
contributes no rows. `chain_path` preserves the ordered donor runs as JSON,
including returns to an earlier donor. `index` identifies a transition in
that order. The candidate ranges bracket informative markers, and the review
ranges give coarse windows for inspection. `candidate_read_cut_ranges` and
`review_cut_ranges` use oriented interbase coordinates. Their `raw` counterparts
use the input read orientation. Missing review ranges appear as `[]` with
`review_reason` set to `unavailable` when the reason is also missing.
Certifying a junction requires evidence beyond these marker brackets.
Use `events.tsv` for official positions and `reads.tsv` for count bounds.
