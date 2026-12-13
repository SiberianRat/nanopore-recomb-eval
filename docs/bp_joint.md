# Breakpoint sidecars

Run `python -m recomb_eval.bp_joint --manifest FILE --fastq FILE --chain DIR --out NEWDIR --workers N`
after qc-stage chain. `DIR` contains `reads.tsv` and `hypotheses.jsonl`. The runner joins both
files to FASTQ by exact, unique read ID and writes in FASTQ order. The output directory must
be fresh. Failed input validation can leave an empty directory. Production inputs are the
design, read bases and qualities, chain decision, and diagnostics. Thresholds are fixed
heuristics. Evaluation labels and evaluation-derived calibration are outside this protocol.

`analyze(read, parents, row, diag, joint=True)` accepts the diagnostics object inside a
history record. `local.jsonl` preserves eligible chain decisions and refines each successive
change in the observed vote order using `bp_local.refine` on the full oriented read.
`joint.jsonl` compares donor explanations on the inference window, falling back to QC
bounds, explicit teacher bounds, or a unique pair of exact observed terminal words
spaced by the teacher insert length. Missing votes are reassessed with `SlotChain`.
Excluded and explicitly teacher-ineligible records have state `U`.

Every single donor competes. Up to 24 distinct mosaic slot paths come from the ordered votes,
one-run omissions, teacher slot nominations and alternate placements across unvoted slots.
Templates retain native sequence between fragments. Each switch occurs at the start of the
next assigned fragment. An edlib global alignment seeds the interiors of long unique matches.
Intervening blocks use global affine alignment with mismatch cost 1, deletion cost
`3 + length/4`, and insertion cost `1.5 + length/2`. Every donor change adds 3.
Normalized exponential weights over unique slot paths use temperature 1.5 in these units.
Identical templates and repeated affine blocks reuse per-read results. When available,
a compatible Biopython global aligner scores unanchored blocks in native code. A worker
checks its insertion, deletion, terminal-gap and mismatch conventions before using it.
The winning template uses the original traceback and tie rules. NumPy supplies the
fallback when the optional scorer is unavailable. Costs include terminal differences. Reported
deletions require at least 12 missing bases and six matching bases somewhere on each side.

Only `U` can be rescued. With two independently verified, nonoverlapping markers in
every donor run, each transition needs at least 0.75 path support and the penalized
gain over the best single must reach six units, or four for a concordant teacher pair.
With a singleton run, every run still needs a verified marker. Two donors must each
have two markers across their runs, or a replicated run must flank a singleton that
beats every alternative allele by at least five edits. This branch also requires both
distinct donors nominated by a chimeric teacher, gain of at least eight and support of
at least 0.90 for every transition. Existing `D` records keep their observed event order.
Either a local deletion-obscured crossing or a loss join inside the candidate ranges or
between the flanking votes suppresses the location, including both nested interval sets.

Each line carries `id`, `state` (`D`, `U`, `N`), `strand`, `events`, `deletions`,
`read_score`, `reason`, `rescue_reason`, `single_gain`, and `competing_margin`. Joint fits
include `template_path` (one donor per slot), `best_single`, and `candidate_count`.
`single_gain` measures the best single's excess cost over the winning model.
`competing_margin` measures the runner-up's excess cost. `read_score` is mosaic weight
after fitting, clipped to one. Eligible local calls with a window encode D, U, and N
as 1, 0.5, and 0. Ineligible calls and calls without a window have a null score.
Events retain `left`, `right`, `ranges`, `point`, `event_score`, `visible_score`,
`local_score`, and `junction_score`. `path_support` sums weights supporting that specific
ordered change between the two marker slots. A fitted joint event multiplies its local
marker event score by this support. Obscured events retain diagnostic mass and event
support, with null local and junction scores and zero visibility. All scores are proxies. Location ranges are
closed interbase coordinates in the full oriented read. `raw_ranges` uses FASTQ orientation.
Empty ranges and a null point denote abstention. Each loss gives half-open reconstructed
template endpoints `template_lo`, `template_hi`, its `length`, and full oriented read `join`.

`runtimes.json` gives the read count, workers, elapsed wall seconds and summed worker seconds
for local and incremental joint processing. Identical local refinements are cached per read.
The candidate cap, fixed slot boundaries, and fixed exact-match seeds can miss competing
histories. Repeats can move an equally scoring loss join. Endpoint truncation cannot establish
an internal loss. Sparse or ambiguous markers can leave a true mosaic unresolved.

## Optional secondary corroboration (stage D)

`--corroborate` also writes `corroborated.jsonl`, with one record per FASTQ read. The
Python equivalent is `analyze(read, parents, row, diag, corroborate=True)`. Stage D
starts from the strict joint record and examines eligible `U` calls with positive
penalized single gain. Both distinct nominees of a chimeric teacher must occur in the
winning path. Strand, window, quality and conflict guards apply.

The primary criterion uses three independent, ordered, nonoverlapping retained slots
assigned to their winning donors. Both teacher nominees must be represented. Each
observed allele must beat its alternatives by at least two edits after masking bases
below Phred 7. Alternatively, gain of at least eight permits a teacher slot for each
nominee with a reported margin of at least three. These alleles must also have
independently verified, disjoint read spans inside the shared window.

A promotion carries `reason="secondary_read_corroboration"` and its criterion in
`rescue_reason`. Events require observed, verified flanks spanning one winning donor
change. A corroborated read can have an empty event list. The order of teacher names
supplies no breakpoint direction. All three outputs are simulation candidates.
Corroboration reuses the strict fit's score convention and adds no calibration.
