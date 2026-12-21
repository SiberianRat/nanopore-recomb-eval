# Exploratory single-read residual scores

```sh
python -m recomb_eval.bp_residual_review fit --manifest design.tsv --fastq background.fastq --reports background.jsonl.gz --strands background.tsv --out model.json
python -m recomb_eval.bp_residual_review rank --manifest design.tsv --fastq heldout.fastq --reports heldout.jsonl.gz --strands heldout.tsv --model model.json --out ranked.jsonl
```

Use an independent, unmodified background set. Both FASTQs must contain the original oriented cores used for their reports, with quality bytes in the same orientation. Supply one report per read in FASTQ order. The headerless strand map records physical sequencing orientation before core orientation as `id<TAB>+` or `id<TAB>-`. Keep inputs fixed across both fitting passes. Outputs require a fresh filename on a filesystem supporting hard links.

The first eligible single-parent observation per distinct oriented sequence contributes to fitting. Every supplied training ID and uppercased core sequence participates in the overlap check, including skipped reads. Keep training artifacts private. Deterministic SHA256 hashes permit membership testing.

Counts include aligned unambiguous matches in each denominator. Quality bins span 5–7 through 38–40 after clipping. Minus-strand contexts and alleles are reverse complemented. Missing or ambiguous flanks use N. A qualifying shared allele protects its entire parent position from background fitting and directional penalties.

Rank preserves upstream candidate order and original log likelihood ratios. `background` is the smoothed per-alternate mismatch fraction. `q` is the observed Phred score before clipping. `fallback_unadjusted` marks a candidate whose aligned observation could not reproduce the upstream substitution. Its scores retain the original value. Use paired held-out evaluation to assess ranking changes. These exploratory scores produce no event calls or calibrated posterior probabilities.

## Reading the ranked output

Each JSONL row includes the reported `parent` (possibly null) and a `status`.
Skipped reads have an empty `sites` list. Site positions are 0-based offsets
into the oriented parent. Candidates stay in upstream order. `raw_rank`,
`context_rank` and `site_rank` give separate 1-based ranks within the read
by decreasing `log_lr`, `context_score` and `site_score`, respectively.
Ties receive consecutive ranks in input order. Fallback candidates participate
in all three rankings using their unchanged score.

## Score calculation

Clip the observed Phred score to [5, 40] for binning. For bin midpoint `m`,
set `e0 = 10**(-m/10)/3`. Each depth below includes usable matches and
mismatches after shared-site exclusion. `M_q` counts all mismatches in the
quality bin. `H_base` and `H_ctx` count mismatches to the candidate alternate
in the quality-plus-reference-base and quality-plus-triplet groups, using
physical sequencing orientation. An unseen group has zero counts.

```text
p_q   = (M_q/3 + 3000*e0)    / (depth_q + 3000)
p_ref = (H_base + 1000*p_q)  / (depth_base + 1000)
p_ctx = (H_ctx + 200*p_ref)  / (depth_ctx + 200)
context_score = log_lr + clip(ln(e0/p_ctx), -3, 3)
```

The three pseudocount depths are 3000, 1000 and 200 usable bases.
For an aligned candidate, `background` reports `p_ctx`. A higher estimated
background lowers the context score.

At a parent position, a single alternate allele must reach **all three**
thresholds independently on both physical strands to qualify as shared:
depth ≥30, at least 3 observations of that same alternate, and alternate
fraction ≥2%. Any qualifying allele protects the entire position for every
alternate. All observations there are excluded from background fitting, and
its directional penalty is zero.

At other positions, the penalty is zero unless each strand has depth ≥30
and the candidate alternate has at least 4 hits on the read's physical
strand. Site hits use the allele in parent coordinates on both strands.
When those conditions hold, use the natural logarithm and compute

```text
rate_this  = (hits_this + 1)  / (depth_this + 100)
rate_other = (hits_other + 1) / (depth_other + 100)
penalty    = clip(ln(rate_this/rate_other), 0, 3)
site_score = context_score - penalty
```

Site asymmetry can only lower the score. Ranks describe relative ordering
among the supplied candidates and do not establish variant truth. Fit and
rank on disjoint reads. Reusing a training core under a new ID also fails
the overlap check. Fitting requires at least one usable background observation.

See [Evidence review](evidence_review.md) for the accompanying review workflow.
