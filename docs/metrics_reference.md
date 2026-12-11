# Metrics reference

## Structural QC and sampling

The unit of observation is a FASTQ record. Repeated reads of a molecule can therefore contribute more than once. `total_pass_reads` counts all records supplied to the evaluator. It assumes the input is the intended pass set. Invalid DNA, malformed four-line records, out-of-range quality bytes, or unequal sequence and quality lengths raise an error.

| Preprocessing field | Definition |
|---|---|
| `full_length_oriented_reads` | Reads with an accepted orientation and a core within the inclusive length bounds. |
| `truncated_short_reads` | Reads below the minimum core length after orientation, or below the raw length bound in unanchored preprocessing. |
| `concatemer_or_long_reads` | Reads above the maximum under the same rule. Length alone cannot establish a concatemer. |
| `unoriented_other_reads` | Remaining reads without usable reference evidence or an ordered match to every supplied flank. A missing required flank sends a read here even if it is also short. |
| `full_length_rate` | Full-length oriented count divided by total input count. The four structural counts partition the input. |
| `sampled_reads` | Number of eligible cores entering inference. If capped, each file receives a quota proportional to its eligible count, with largest remainders allocated first. Within-file sampling is uniform without replacement. |

The evaluator checks both strands. Flank matching allows up to two substitutions (at most flank length minus one). It ranks valid orientations by flank evidence and reference 11-mer support. The core excludes matched flanks. With reference sequences alone, directional 11-mers orient the read, with an edit-distance fallback for short references. With neither reference nor flanks, both directions initially pass and de novo reference discovery establishes relative orientation where possible.

Missing length bounds default to 70–135% of median reference core length or, without references, 65–145% of the modal eligible core length. Per-read calls record `strand`, `raw_length`, `core_length`, `has_flank5`, `has_flank3`, and `q_mean`. Mean Q comes from a finite FASTQ header `qs:f` value when available, otherwise the arithmetic mean of Phred+33 base scores.

## Error calibration

A known single-parent control core or the dominant inferred control consensus provides the sequence comparison. Up to 10,000 screened control reads contribute. Alignments exceeding 15% divergence are excluded. `control_reads_screened` and `control_reads_used` expose that difference. The nominal model uses the requested total per-base error rate and a length-dependent binomial edit count.

| Model output | Interpretation |
|---|---|
| `sub_rate`, `ins_rate`, `del_rate`, `total_error_rate` | Substitutions, inserted bases and deleted bases per canonical reference opportunity, and their sum. An insertion of length three counts three bases. |
| `homopolymer_indel_rate`, `non_homopolymer_indel_rate` | Indel bases per opportunity inside or outside runs of at least three identical bases, including one neighboring position on each side. |
| `error_calibration.tsv` | Per-base Q bands <10, 10–14, 15–19, 20–24, 25–29, ≥30. The empirical columns use smoothed frequencies of substitution and any error. Indels are associated with the nearest canonical aligned observation. The source column identifies control or nominal calibration. |
| `control_ref_len`, `control_error_pmf`, `control_error_pmf_by_q` | Reference length and probability mass over integer alignment edit counts. Read-mean Q strata are <16, [16,18), [18,20), and ≥20. A stratum needs 100 accepted controls to supply its own distribution. Others use the pooled control. |
| `control_bg_chimera_rate` | Proxy based on the fraction of screened background reads in recurrent minor clusters with at least 15 reads and a consensus more than 3% divergent from the control. |

For the edit mixture, shorter reference lengths thin the control distribution and longer lengths add Poisson noise to match the scaled mean. Sparse and tail bins are smoothed. `--save-error-model` serializes calibration settings and probabilities. `--load-error-model` reuses the same calibration across samples.

## HMM and EM estimates

Every catalog parent is a hidden state at every fragment slot. For each analyzed read, the evaluator aligns every distinct fragment sequence in a slot to the same read window. Parents sharing that sequence use the same emission, scored from quality-binned matches and substitutions, gap opens by homopolymer context, and gap extensions. When the median length of the slot-specific unique fragments is below 80 bp, each window extends up to 15 bases on either side and semi-global alignment permits free read overhangs. Otherwise the model uses global alignment to the unpadded window.

The number of fragment evaluations per read is the sum of the distinct fragment counts across slots. Large panels with many distinct sequences therefore require more alignment time and more memory for cached counts. Each parent retains its own HMM column. A transition can stay or switch to another parent, weighted by parent abundance. EM estimates parent proportions, junction-specific switch rates and the defect prior.

The per-read probabilities `p_correct`, `p_chimera` and `p_defect` sum to one. Correct means the fragment sequence tuple is present in the catalog, including cases where several hidden paths give the same tuple. Chimera is non-null posterior mass outside the catalog. A null emission captures poor fits. If the best slot-wise improvement over a single parent is below one log unit, the model assigns all non-null mass to correct topology. `assigned` identifies the most likely catalog parent conditional on a valid tuple.

Let C, X and D be the sums of these three posterior columns, R the sampled read count, and F the all-read full-length rate.

| Summary metric | Definition |
|---|---|
| `topology_success_rate_fl` | C / (C + X), conditional on nondefective full-length reads. |
| `topology_success_rate_fl_bg_adjusted` | Divide the preceding estimate by one minus the control background proxy and cap at one. Unavailable for proxy ≥0.5 or an undefined input rate. |
| `topology_success_rate_total_yield` | F × C / R, on the all-input denominator. |
| `defect_fraction_fl`, `pi_null` | D / R and the separately regularized EM defect prior. |
| `em_iterations`, `em_converged` | EM update count and whether the maximum absolute change in fitted parameters fell below 0.00001 within the iteration limit. |
| `em_proportion` | Regularized parent proportion from posterior slot occupancy. |
| `consistent_reads_expected`, `chimera_involved_reads` | Expected consistent reads attributed to a parent, and expected chimeric reads whose path visits that parent at least once. A chimera may involve multiple parents. |
| `topology_fidelity` | Consistent divided by consistent plus involved for a parent with positive denominator. |
| `support`, `consensus_matches_design` | Discovery-cluster read support in de novo mode, and equality of the polished assigned-read consensus to the design in design mode, when available. |

### All-pass topology composition

Figure 4 and `all_pass_topology.tsv` use the same expected read counts. Let **T** be `preprocessing.total_pass_reads`, **L** be `preprocessing.full_length_oriented_reads`, **d** be `metrics.defect_fraction_fl`, and **y** be `metrics.topology_success_rate_total_yield`. The fitted full-length mixture gives an estimated **V = L × (1 − d)** nondefective full-length reads.

| TSV category | Expected reads | Interpretation |
|---|---:|---|
| `design` | T × y | Full-length reads consistent with a catalog topology (an inferred parent in de novo mode) |
| `recombination` | V − T × y | Nondefective full-length reads with a topology outside the catalog |
| `other` | T − V | All reads outside the full-length oriented set, including unclassified reads, plus expected full-length defects |
| `design_plus_recombination` | V | Combined total of the first two categories |

Each `*_expected_reads` value can be fractional. Each `*_fraction` divides that count by **T**, including reads that the dashboard mapper could not assign. Figure 4 displays those fractions as percentages. The conditional `topology_success_rate_fl` instead divides the expected design-consistent count by **V** when **V** is positive. Breakpoint tables count switch events and can contain multiple events from one read.

The `scope` column identifies sample rows in manifest order, group rows in order of first appearance, and one `all` row. Pools sum expected counts and pass counts over member samples before calculating fractions. Missing, nonnumeric, nonfinite or infeasible composition inputs give `status=unavailable` and blank estimate fields for the sample and every pool containing it. The full pass denominator remains visible. Rounding at probability boundaries is tolerated.

### Junctions and crossover offsets

Junction Jj lies between slots j and j+1. `expected_jump_reads` sums posterior switch probabilities at that junction with nondefect weighting. `em_recombination_rate` is the fitted switch probability, with update (expected jumps + 0.5) / (expected nondefective reads + 10), clipped to [0.0001, 0.8] for multiple parents. A single parent gives zero. `parent_pair_matrix` contains expected directed off-diagonal transitions. Shared fragments can permit a hidden switch inside a catalog-compatible tuple.

For reads with `p_chimera` ≥0.5, the reported path gives discrete parent changes. For each change, the breakpoint fit minimizes prefix edits to the left parent plus suffix edits to the right parent over interior query positions. It chooses an optimal position nearest the midpoint of tied optima. `query_offset` is in bases from the start of the oriented core. `bin_start` is 50 × floor(offset / 50). Figure 3 counts these inferred events in half-open 50-base bins. A read with several switches can contribute several events. Repeated or identical parental sequence limits localization.

## Sequence fidelity

Reads with `p_correct` ≥0.80 qualify for base-level inference. Up to 5,000 are aligned to their assigned parent using the control's affine alignment scoring. `consistent_reads_aligned` counts these alignments. `tail_outlier_reads` and `tail_outlier_fraction` count and normalize alignments with edit counts above 15% of reference length. `edit_histogram` bins the retained counts. A count includes each mismatch and each inserted or deleted base along the chosen affine alignment.

| Metric | Definition |
|---|---|
| `molecule_error_free_given_topology` | Estimated zero-synthesis-edit mixture weight among retained, topologically consistent assignments. The other component convolves calibrated sequencing noise with a positive, zero-truncated Poisson synthesis edit count. |
| `lambda_syn` | Poisson parameter of the positive-edit component before truncation. |
| `poisson_lambda`, `p_perfect_poisson` | Cross-check fitting ordinary Poisson synthesis errors on top of sequencing noise, with zero-edit probability exp(−lambda). |
| `naive_zero_edit_fraction` | Fraction of retained alignments with zero observed edits, before correcting for sequencing noise. |
| `in_frame`, `in_frame_weighted_fraction` | A core is in frame if its length is divisible by three and translation from offset zero has no stop before the last codon. The fraction averages this flag across qualifying per-read assignments before the alignment cap. |
| `overall_perfect_rate_fl` | Conditional topology success × estimated zero-synthesis-edit weight. |
| `overall_perfect_in_frame_rate_fl` | The preceding product × in-frame weighted fraction. |
| `overall_perfect_yield_total` | All-input topology yield × estimated zero-synthesis-edit weight. |

Unestimable rates are null in JSON and blank in TSV. In de novo mode fidelity is relative to inferred parental consensuses. `filtered_clusters` records consensus families excluded as length outliers or suspected mosaics, with support and the filter reason.

## Confidence

1. **Tier 1, design identifiability.** Within each slot, unit-cost edit distances classify construct pairs as identical (0), high risk (1–2), moderate (3–5), or well separated (≥6). The slot table counts each class and gives the maximum estimated confusion among differing pairs. Confusion approximates the probability that at least half the distinguishing bases favor the competing allele, with an additional error-rate allowance at distance ≤2. Identical pairs receive 0.5. The overall score is the fraction of parent pairs with at least one slot differing by ≥3 and no slot differing by 1–2. A one-parent catalog has no pairwise score. The JSON lists each pair and slot at distance ≤2.
2. **Tier 2, read confidence.** `posterior_entropy` is −Σ p log(p) over the three topology classes, in nats. `delta_llr_chimera` is the nonnegative improvement in summed best slot emission scores over the best single parent's summed emissions. HIGH requires maximum posterior ≥0.95 and either that improvement or the log ratio of the top two posteriors ≥5. MEDIUM requires maximum posterior ≥0.80 among remaining reads. The rest are AMBIGUOUS. The summary counts each tier.
3. **Tier 3, sampling and calibration uncertainty.** The bootstrap samples reads with replacement, draws a topology state from each posterior and refits the base mixture using matched edit observations. `ci_low` and `ci_high` are the 2.5th and 97.5th percentiles of usable replicates, conditional on the reference catalog, calibration, and measured F. Zero replicates disables intervals. Separately, sensitivity refits scale sequencing error to 0.75× and 1.35×. `sens_low` and `sens_high` span those two point estimates.

## All-read abundance, uniformity and edit distance

The dashboard indexes distinct directional 11-mers of reference cores. It compares both strands and assigns the largest target vote, resolving equal target scores within a strand by FASTA order and equal strand scores in favor of the input orientation. Windows containing ambiguous bases give no vote. Reads below 150 bases need at least five shared words, longer reads need 15. A target with fewer distinct 11-mers than the threshold cannot receive a mapped read.

* **Abundance and depth.** Each target gets its all-read count, including explicit zero counts. A blank target ID with `mapped=False` holds the unmapped bin. `ratio_pct` is 100 × count / total input reads, and `log10_reads` is log10(count + 1). The heatmap matches target IDs across catalogs.
* **Representation.** `median_reads`, `p10_reads`, and `p90_reads` are percentiles of target counts including zeros, excluding the unmapped bin. `p90_p10_ratio` is undefined when p10 is zero. `detected_targets` counts targets seen at least once. `targets_ge_half_pct` and `targets_ge_100` count targets contributing at least 0.5% of all input reads or at least 100 reads, respectively.
* **Sampling.** `ed_sample_reads` is the smaller of the requested sample size and total input count. The mapped quota is the nearest integer to sample size × all-read mapped fraction. A bounded reservoir gives a uniform draw of mapped reads without replacement. The remaining quota represents unmapped reads, each exceeding every threshold. `ed_mapped_reads` reports the realized mapped quota.
* **Edit distance.** For each mapped draw, compute global unit-cost Levenshtein distance to the assigned target. The target comparison retains matched flanks present at that end of the target FASTA and removes matched external flanks absent from it. The optional core comparison removes both matched flanks and uses the same target ID from the core FASTA. Missing flank hits leave the corresponding observed end intact. Unrecognized extra sequence or missing bases can therefore increase ED. Thresholds 0, 2, 10, 20, 50 and 100 are inclusive. Each cumulative fraction divides passing draws by **all** draws, including the unmapped stratum. ED measures observed read fidelity and includes sequencing error.
* **Integrated summary.** `em_sampled_full_length` records the evaluator's inference sample size, independently of ED draws. `fragment_count` determines the number of `junction_j_rate` columns. `peak_junction` is the first junction attaining the largest positive rate. It is blank for a flat zero profile or a single fragment. `peak_junction_rate` is the maximum available rate.
