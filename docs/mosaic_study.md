# Matched mosaic validation

Run from the repository root with the study package installed in the driver environment. Use separate pinned caller environments for the three breakmap builds. The Professor comparison reads the embedded teacher decision from the release run. It has read-level results only.

~~~sh
python scripts/mosaic_study.py generate --manifest panel.tsv --out study --seed 8319 --blocks 1 --rounds 1 --replicas 3
~~~

The compact design draws up to 48 histories per block per round before exclusions. New collections add a sixth control kind, `multi_deletion`, with one parent, two disjoint internal losses in `deletions`, and zero switches. The single-loss `deletion` group retains its original truth format and gate. For a larger study change the output directory and use, for example, --blocks 100 --rounds 5 --replicas 4. Supply --split-points for nonuniform FASTA boundaries. Fragment-row manifests retain their explicit boundaries. At least four near-homology clusters are needed for disjoint two-parent panels. Three clusters per block permit three distinct donors. Inspect the generated strata and rejected draws.

Internal deletions retain at least `min(40, length // 6)` bases at each end before sequencing noise. A near deletion spans its selected seam. Remote deletions maximize separation from the closest seam with random tie breaking. Infeasible histories are redrawn. Noise replicas of the same retained template share one block. Regenerate the collections for this protocol before fitting.

Pass `--exclude` repeatedly with one clean sequence or SHA256 per line, or a previous `truth.jsonl`. Each draw is checked against the hashes of both orientations, including historical forward-only hashes. New truth records store the hash of the lexicographically smaller orientation. Supply clean historical templates or their hashes before drawing either collection.

`--reuse-intact-controls` permits historically excluded intact negatives. Truth flags each reused read and `study.json` counts them per split. These controls appear in descriptive rates, are ineligible as independent representatives, and block PASS. Cross-split clean-template and parental-cluster exclusions still apply.

For a control-based demo add --train-empirical train-controls.fastq --blind-empirical blind-controls.fastq --empirical-limit 100. Use intact controls from separate acquisition batches with the corresponding split's parents. For each control the generator chooses the nearest oriented split parent and accepts global distances up to 8%. It samples quality/operation pairs separately inside and outside repeated-base contexts. An insertion draw emits one extra base. This marginal model omits correlated error bursts and systematic batch effects. Inspect accepted counts and edit profiles. The synthetic clean, high-Q and low-Q strata remain available.

## Matched calls and calibration

Set `NEW_PYTHON`, `BASE_PYTHON` and `REL_PYTHON` to the Python executables for the mosaic build, frozen local baseline and v0.3.1. Set the corresponding `*_SRC` variables to their installed source directories. Set `FASTA` and `TILES` to the same teacher reference and teacher fragment files in all four invocations. Keep the quoted placeholders. The runner expands them and supplies the mosaic engine and calibration arguments.

Each run creates a fresh directory for logs and `run.json`. Breakmap receives its own fresh `pred` subdirectory. `--read-table` and `--event-table` are relative to `pred`. The recorded table paths are relative to `run.json`, for example `pred/reads.tsv`. The record includes source fingerprints, elapsed time and peak process RSS where available. Repeat `--source` for independently installed components, including the embedded teacher.

~~~sh
python scripts/mosaic_study.py run --role mosaic --split train --study study --manifest panel.tsv --source "$NEW_SRC" --out train-new -- "$NEW_PYTHON" -m recomb_eval.breakmap --design '{manifest}' --fastq '{reads}' --teacher-ref "$FASTA" --teacher-fragments "$TILES" --out '{out}'
python scripts/mosaic_study.py fit --study study --run train-new --out frozen.json
python scripts/mosaic_study.py run --role mosaic --split blind --study study --manifest panel.tsv --source "$NEW_SRC" --calibration frozen.json --out blind-new -- "$NEW_PYTHON" -m recomb_eval.breakmap --design '{manifest}' --fastq '{reads}' --teacher-ref "$FASTA" --teacher-fragments "$TILES" --out '{out}'
python scripts/mosaic_study.py run --role baseline --split blind --study study --manifest panel.tsv --source "$BASE_SRC" --out blind-base -- "$BASE_PYTHON" -m recomb_eval.breakmap --design '{manifest}' --fastq '{reads}' --teacher-ref "$FASTA" --teacher-fragments "$TILES" --out '{out}'
python scripts/mosaic_study.py run --role v031 --split blind --study study --manifest panel.tsv --source "$REL_SRC" --out blind-release -- "$REL_PYTHON" -m recomb_eval.breakmap --design '{manifest}' --fastq '{reads}' --teacher-ref "$FASTA" --teacher-fragments "$TILES" --out '{out}'
python scripts/mosaic_study.py score --study study --mosaic blind-new --baseline blind-base --v031 blind-release --calibration frozen.json --out report.json
~~~

Separate generator/scorer custody from prediction for a formal blind run. Expose just the FASTQ and panel to the caller environment. The wrapper uses trusted executables and arguments and provides no OS-level isolation. Freeze the software, manifest, baseline parameters, historical exclusions, empirical batches, seed, family definition and tail fraction before opening blind truth. Fit uses only training deltas and reports missing scores and threshold crossings by error stratum. Both thresholds are in caller cost units. Retain study.json, frozen.json and its audit sidecar with all run directories.

Fit accepts finite, complete-search scores with both costs present and checks Δ against C0−C1. The worse of the intact and deletion upper tails protects the positive boundary. The positive lower tail protects the negative boundary. A separation gap retains the prior −1 and +2 when both fit inside it. Thresholds stay in [−100, 0] and [0, 100] with tolerance 0.25. Fit replays the candidate configuration through the same caller on every training read in a fresh `<config>.train` directory. The audit records three-state decisions, omissions and support by stratum. An unsupported calibration class blocks PASS.

Training also accepts a certified upper Δ for a negative tail or a certified lower Δ for a positive tail. Each bound requires a matching C1 bound in the fingerprinted diagnostics and agreement with the read's C0. Exact percentiles and `scored` counts still use complete scores alone. Audit strata report complete, bounded and unscored totals by control or switch kind and noise mode. A negative lower bound reaching the positive threshold blocks PASS. A pure-loss class with zero decided reads on training replay or in either paired blind run also blocks PASS.

Mosaic runs also fingerprint `pred/hypotheses.jsonl`. Scoring validates declared counts, ordered histories, losses and projected event coordinates. Only fixed counts can contribute counted events. Teacher input hashes must agree across methods. The Python module invocation records the resolved caller and teacher package fingerprints and available Git revision metadata. Duplicate caller builds invalidate the comparison.

## Reading the report

Truth stores the joint generating history, both parental native cut coordinates, pre-deletion clean cuts, the deletion interval and projected cuts on the full oriented and raw noisy read. Clean equivalent ranges permit sliding at the same native offset along identical donor sequence with nonempty segments. These labels condition on the generating donor path and deletion. Overlapping slide ranges and deletion-affected ranges lose their definite type. Other donor paths and alternative deletion alignments can introduce additional ambiguity. No global exhaustive truth or biological mechanism is inferred. The intact-parent identity flag separately exposes perfectly parental retained templates. Opposite orientation always maps a cleanly projected interbase q to L-q on the raw read.

Read denominators include omitted predictions as abstentions. Sensitivity uses all generated switch reads. The five control kinds are negative for a within-design switch; truncated, concatemer and outside-panel controls can appropriately abstain. Event matching uses ordinal, strand and ordered donors with identical full-sequence aliases. A mismatched event contributes both one miss and one extra. Coordinates never select the match. Width counts points in the interval union and span includes intervening holes. Assigned coverage in the paired gate conditions on matched assigned events. The all-reported coverage and risk include unmatched coordinate claims. Coverage targets the generating cut. An event across a deleted interval cannot earn a hit at the collapsed deletion join. The report also gives confusion counts, observable-event numerators, assigned-only coverage, width-filtered coordinate risk and common-event comparisons. Unavailable release location labels map to insufficient evidence. Professor's event results have no localization output to assess.

Gate estimates hash-select one read or event per disjoint parental block for each endpoint. All-row summaries describe a different, read-weighted population. A gate assumes independence across blocks. Shared batch effects can reduce effective replication further. Bounds use exact binomial marginals for paired discordances with Bonferroni allocation over seven gates. Conditional coverage bounds propagate paired hit and assignment differences and uncertainty in the assignment denominator. Gains in observable interior and deletion-associated classification must have positive lower bounds. The common-width gate bounds the paired frequency of narrower minus wider sets. A newly definite assignment wider than its baseline set (or the conditional truth point count when unassigned) fails the width audit. Headline intervals and gate signs are in report.json.

Exit 0 means PASS, 1 means FAIL, and 2 means INCONCLUSIVE for a successfully scored report. Execution and validation errors produce no new verdict. Even with zero new false positives, a single one-sided 95% bound at a 0.005 margin requires at least 598 independent units per negative group. A panel of 52 parents cannot supply those units. Extra noise draws and extra histories within a block do not improve the gate's independent sample count. Keep the frozen default through an inconclusive comparison.

Read sensitivity is reported both for all generated switches and after excluding retained templates identical to a panel parent. The sensitivity gate uses the latter population. Complete equivalence coverage requires every conditional truth interbase, including disjoint intervals. Common-event risk and mean width use the same matched events for both callers. The paired coverage gate retains its matched-event denominator. A drop exceeding one percentage point on all reported coordinate claims, including extra events, blocks PASS.

~~~sh
python -m unittest discover -s scripts -p mosaic_checks.py
python -m unittest discover -s tests
~~~
