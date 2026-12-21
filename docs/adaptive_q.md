# Adaptive terminal read QC

Select `--path-review adaptive` on the evidence CLI to run coupled review and
append `adaptive` to each report. The companion command emits one effective
call per report in input order.

```sh
python -m recomb_eval.bp_qcal fit --reports dev/reports.jsonl.gz --truth dev/truth.jsonl --out model.json
python -m recomb_eval.bp_qcal apply --reports eval/reports.jsonl.gz --model model.json --out calls.jsonl.gz
```

Omitting `--model` preserves coupled selections and exposes exploratory
candidates. `bp_qcal.baseline(row)` returns the coupled call in the same
schema. Training requires one truth record per report, in identical ID order,
with `id`, ordered `parents`, and integer `x`, `y` or two nulls. An empty
parent list represents a negative. Use independent evaluation reads.

The search examines missing confirmed paths on clean reads of at least 240
bases with 2–128 reference parents. The full panel participates in the search.
Larger panels yield `panel_size`. The core excludes 100 bases at each end
and must favor one parent by at least five edits. The read length must differ
from that parent by at least six bases and all intact fits must cost at least
eight edits. Each end contributes its median Phred quality and expected
error count over 75 bases. The latter sums `10**(-Q/10)` over individual
bases, so a short poor-quality tract can trigger widening even with a high
median. Either end with median Q below 20 or expected errors at least 3.5
widens the ED band from one to two and shortens the minimum arm from 12 to nine.

For a paired research ablation, rerun evidence generation on the same inputs
with `RECOMB_FIXED_BAND=1` in the process environment. This fixes slack at one
and the minimum arm at 12. `adaptive.band_mode` records the arm of the
comparison. Fit each arm on the same development IDs and compare effective
calls on the same held-out IDs.

Full-sequence HMM scoring covers every unique sequence in the retained band
in both arms. A band of 193 or more yields `hmm_cap` before the first fit.
The winner must differ from
the major parent in length by at least five, gain at least eight edits over
intact, and cost at most 11% of read length. Ordinary rescue requires a
gain of at least two edits over the indel null. After the preceding search
and ambiguity checks pass, a gain of exactly one qualifies for `weak_null`
only with an intact gain of at least 12 and a completed-band `pair_margin`
that is either null or strictly greater than six log-likelihood units.
A null gain of zero or less blocks both classes.
Templates within ln(10) contribute synchronized native-coordinate ranges.
An intact, single-parent gap or alternative ordered-pair spelling in that
set blocks rescue. A competing pair within ln(30) also blocks rescue.
`pair_margin` is measured among evaluated competitors. Null means no observed
competitor. Disjoint ranges retain gaps. The ranked point comes from a
winning placement. A rescued switch receives an ambiguous junction call.

The calibration tables count every eligible proposal, including wrong
ordered pairs. Exact success requires both the ordered parents and the
reported coordinate. Model schema `adaptive-q/2` requires a fresh development
fit. `rescue_weak` has its own path and exact tables at every level of
shrinkage. Other path strata distinguish ordinary rescue, existing selected,
changed, and remaining confirmed paths. Exact strata additionally separate
singleton, two-to-three, wider and unknown coordinate sets. Coarse rates use
a Beta(0.1, 0.9) prior. Detail estimates shrink toward that coarse rate
with weight eight. Exact probability is capped at path probability.
The reported supports count coarse and detail development observations.
An absent or empty coarse bucket has zero support and a null probability.
An accepted pair can therefore retain a ranked point with a null exact
probability. New formal selections require observed exact support.
Both companion commands require a structured `adaptive` audit on every row.
`baseline(row)` also accepts coupled reports.

Ordinary rescue requires path probability at least 0.95 and 30 coarse path
examples. A `weak_null` path requires at least 0.975 and 60 weak path
examples. Its singleton point requires an accepted path, joint exact
probability at least 0.80, and at least 30 weak singleton exact examples.
Both the evidence audit and the companion `candidate` carry `weak_null=true`
for this class, including candidates withheld during calibration.
A report with an explicit empty confirmed pair enters the missing-pair branch.
Competing paths, mixed competition and blocked proposals cannot win rescue.
`candidate_status` describes the path proposal independently of formal point
selection. Values are `none`, `existing`, `blocked`, `proposed` (eligible,
uncalibrated), `withheld` (calibration gate), and `accepted` (rescued path).
An ordinary rescued singleton or a guarded, stable coupled donor change can receive
a formal point with path probability at least 0.95, joint exact probability
at least 0.60 and 20 coarse exact examples. Existing selections persist.
Top-level probabilities describe the effective parents and ranked coordinate.
Withheld calibrated proposals carry their estimates under `candidate`.
For a coupled change, a skipped stability search qualifies only when
`tested` is false, `search_reason` is `not_checked`, and the independent
proposal donor review explicitly reports `tested=true` and `conflict=false`.
The singleton, robustness, completeness, QC and junction guards still apply.

Reliability describes agreement with labels under the development simulation
design. It does not establish molecular origin or performance on real reads.
