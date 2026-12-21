# Reviewing per-read evidence

Use `recomb-review` for single-event, length-changing structural review.
With a design TSV and a FASTQ of oriented core reads, run:

```sh
recomb-review --manifest design.tsv --fastq reads.fastq --oriented-core --out-dir review
```

For FASTQ input with no-cluster calls, replace `--oriented-core` with
`--calls calls.jsonl`. By default, review computes raw predictions using
only the default v3 Phred profile. To reuse cached raw full predictions,
pass `--predictions` with the matching competition output in input order.
Review decisions cannot serve as prediction input.

Offset review is enabled by default. Use `--no-offset` for legacy review.
The upstream raw pipeline remains independent. The project version is unchanged.

In each report, `final` retains the reviewed geometry. `decision` records
its source and uses the strict call when available, falling back to the
final call. Molecular origin remains unresolved. Single-parent SNVs and
group corroboration are exploratory. Grouping requires `--groups`.
Use `--structure-only` to skip SNV analysis and re-ranking while retaining
the structural review. This option cannot be combined with `--groups`.

Join `reports.jsonl.gz` to the input by `id`. `base` contains the old review. `final` adds offset
switch support when the edit-distance gain is at least 2 against the previous explanation and
at least 6 against the single-parent explanation. These comparisons do not establish causation.
`snv` is exploratory and retains the existing candidate priority and corroboration.

With `--offset`, `checks` tests the native junction and its immediately adjacent internal cuts.
Use `checks.strict_call` for structural interpretation. It retains the final call unless a
competing cut meets the edit-distance floor without slack or the models disagree as described
below. `checks.call` reports the stress analysis with slack. A change to ambiguous under slack
alone does not provide direct evidence for rejecting a junction. `exact_shared` means the
two templates have identical sequence. `junction_plus_snv` means one substitution at the native
junction produces the internal-cut template. Each cut records the native donor coordinates,
shift, observed edit distance and whether it needed one edit of slack. Slack applies only at
a floor of at least 2 and median Phred quality below 23. A rival requiring slack fits one edit
worse than the floor. Each valid immediately shifted template differs from the native
template by at most one edit. Allowing one edit of slack can therefore mark even a true
low-quality native junction as ambiguous. Report the sensitivity call in `checks` alongside
the raw geometric ranges and point estimate in `final`.

An accepted offset can improve edit distance while the previous cross model still admits
both junction and internal mechanisms. In that case `model_disagreement` makes both checks
ambiguous. `checks.previous_model` retains the earlier possibilities, parents and ranges
in their original coordinates. This warning records competing interpretations across models.
It does not establish that the models produce identical sequences.

`reranked` compares up to 40 candidate single substitutions with the selected unchanged parent,
realigning the whole read under each template. Positive `log_lr` favors the substitution.
Direct likelihood comparisons require predictions scored with the same default Phred+33
profile used by `reranked`. Custom scoring profiles are unsupported. These natural-log likelihood
differences provide exploratory scores without posterior probabilities or formal variant calls.

Optionally supply `--groups group.tsv` (headerless, read ID and group separated by a tab) for
user-confirmed independent observations of the same template only. Supported calls in `groups.jsonl`
require at least three eligible observations and at least 80% agreement on the same informative
base. Recurrent systematic errors remain possible. Barcode, donor, output call or sequence
similarity alone cannot establish independent observations of one template.

For exploratory within-read candidate ranks, see the [single-read residual review](residual_review.md).
