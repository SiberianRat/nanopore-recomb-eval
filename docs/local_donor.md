# Local 5-prime donor review

Run this optional stage after adaptive reporting. Supply the manifest, reads,
orientation calls and background configuration used for those reports.

```sh
python -m recomb_eval.bp_local_donor score --reports adaptive.gz --base-model final-adaptive.json --manifest X.tsv --fastq reads.fastq.gz --calls X.jsonl --background X.json --out scores.gz --workers 32
python -m recomb_eval.bp_local_donor fit --scores training1.gz training2.gz --truth truth1.jsonl truth2.jsonl --out local.json
python -m recomb_eval.bp_local_donor apply --scores scores.gz --model local.json --out reviewed.gz
python -m recomb_eval.bp_local_donor apply --scores scores.gz --model local.json --strict --out strict.gz
python -m recomb_eval.bp_local_donor apply --scores scores.gz --model local.json --gate --out gated.gz
```

`--calls` and `--background` are optional. Streams must agree in order and ID.
Each training score file has one matching truth file. IDs must be unique across
the entire fit. Truth rows contain `id`, ordered `parents`, `x` and `y`. Use two
null coordinates when no truth point exists. A reported point on such a row
counts as an exact miss. Use independent labeled reads to assess reliability.
JSON and JSONL outputs use gzip for `.gz` and are replaced on successful completion.

`score` stores the accepted adaptive result in `base`, the coupled result in
`fallback`, and the evidence in `local`. Review covers accepted 5-prime paths
with donor cut 1–96. It holds the major parent fixed and tests alternate donors
within five donor bases and two bases of synchronized movement on the major.
Each surviving distinct sequence receives one full-read likelihood score.
Alias ranges are inclusive synchronized cut coordinates extended from a cut
found in the search. Equivalent cuts and donors share one template score.

`best_margin` is winner minus strongest rival log likelihood. Negative values
favor a rival. `rival_log_support` is the log sum of relative likelihoods for
distinct rivals within eight nats, including any better rivals. Both statistics
describe this local search. The audit shows up to six rival templates and all
their discovered aliases. Counts and risk use the complete retained set.
Differing blocks and read quality windows use zero-based half-open intervals.
An empty interval represents a boundary. Quality depends on one global
alignment and can shift within repeats.

`equivalent` identifies a donor swap spelling the proposed sequence exactly.
`strong_rival` means a distinct sequence is within ln(30) or better.
After those checks, a localized difference with minimum window Q below 20 and
gap at most ln(400) qualifies for `fragile`. Such a call enters `crowded` when
the sum of relative likelihoods across all distinct near rivals reaches 0.01.
Both classes are flagged. The threshold defines an evidence stratum. The sum
uses a restricted search and likelihood ratios relative to the winner. A path
posterior would require priors over paths and normalization over the hypotheses.
Attenuating the ratios or counting aliases cannot supply either ingredient.

`fragile_block` records the highest-likelihood qualifying rival even outside
the display limit. Each displayed rival has its read edit distance `ed` and
its template edit distance `distance_to_winner`. `separated` means no flag
applied after a complete review. More than 512 distinct candidate rivals
produces `incomplete` with winner aliases and no partial ranking. Missing
read quality also produces `incomplete`. Calls with scope flags skip review.

Calibration stores total and successful observations per origin, risk and old
probability bin. Exact-point groups also distinguish range widths. Estimates
use a Jeffreys prior and up to four observations of shrinkage from the other
bins in the same group. Separated calls also use four prior observations at
the old estimate when available. Flagged calls can only retain or reduce an
existing probability at any support level. The same ceiling applies to
separated calls with fewer than 20 bin observations. An empty bin retains
the old estimate and produces a `no_support` warning in `local_warnings`.
Exact estimates are bounded by ordered-path estimates. These empirical estimates
and support counts carry no coverage guarantee.

Regenerate training and application score files with this scorer and refit
the `local-donor/2` model. Older score files can contain stale `fragile` and
`incomplete` labels. The application reads their stored labels directly.
Use matching adaptive model, manifest, orientation and background settings.
Bin counts describe the calibration cohort. A change in chemistry, read
quality or panel can change reliability even in a well-populated bin.

In `apply`, top-level probabilities describe the returned call. The top-level
`candidate` subrecord, its probabilities, and the adaptive support fields
come from the upstream call returned in that mode.
`local_calibration` gives the reviewed proposal's endpoint estimates and local
support. `local_flagged` reports ambiguity independently of decision mode.
Default application preserves decisions and ranges. `--strict` restores the
coupled result for every flagged rescue. `--gate` always restores it for an
equivalent, incomplete or strong-rival rescue. A crowded or fragile rescue
retains its path with at least 20 observations in its path bin and a path
estimate of at least 0.95. A retained rescue keeps a previously selected
point with at least 20 observations in its exact bin and an exact estimate
of at least 0.60. Otherwise only `selected_point` is cleared.

`path_demoted` records restoration of the coupled call. `point_demoted` records
point-only removal on a retained path. Both actions preserve the reviewed
call and estimates in `reviewed_proposal`. `strict_demoted` applies only in
strict mode. Both modes preserve legacy selections and withheld decisions.
