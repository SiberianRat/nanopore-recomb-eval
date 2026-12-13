# Stage C breakpoint confidence calibration

Stage C consumes the joint JSONL produced after QC. It copies each read, deletion,
event, proxy score and diagnostic detail into the output and adds confidence fields.
The required `.fastq` or `.fastq.gz` file supplies read lengths for coordinate bounds
and strand conversion. With `--by-quality`, it also supplies the existing Phred+33
quality bytes. Parent references and teacher calls stay upstream.

```sh
python -m recomb_eval.bp_calibrate fit --pred calibration.jsonl --truth calibration-truth.jsonl --fastq calibration.fastq --out model.json
python -m recomb_eval.bp_calibrate apply --pred blind.jsonl --model model.json --fastq blind.fastq --out final.jsonl
```

Add `--by-quality` to `fit` to use the prespecified Q18 split. `apply` reads
the mode from the model. Each group (mean Q < 18 or mean Q ≥ 18) fits its own
six score curves and two interval radii. Mean Q is the arithmetic mean of the
per-base integer Phred scores. Grouped mode requires a nonempty valid quality
string aligned to each sequence. An unseen group raises an error. A sampled
group with too few scores yields null for that curve. With the flag omitted,
fit writes the original pooled model format.

Freeze the caller before fitting. Use a separate labeled simulator split for `fit`
and reserve the blind split for `apply`. Fit requires identical unique prediction
and truth IDs in any row order. FASTQ IDs must be unique and cover all predictions.
Apply checks UTF-8 ID hashes against the calibration split. Outputs require new paths.
Renamed reads and related molecules can cross an ID-based split undetected.

| Output | Raw score | Calibration population and positive outcome |
| --- | --- | --- |
| `p_read` | `read_score` | Scored reads only. Truth kind is `switch`. An unscored read retains null for `p_read`. |
| `p_event` | `event_score` | All predicted events. The event matches a truth event. |
| `p_visible_given_event` | `visible_score` | Matched events. Truth has `hidden=false`. |
| `p_within5` | `local_score` | Matched visible events with an issued point. Absolute cut error is at most five bases. |
| `p_joint5` | Product of available event, visibility and local scores | All issued points with at least one component. The pair matches, is visible and is within five bases. |
| `p_junction` | `junction_score` | Matched visible events labeled `J` or `I`. The generating type is `J`. |

Matching requires equal strand and takes a longest common subsequence of ordered
donor pairs. Equal pairs match immediately. On a skip tie, advance in the truth list.
Cut coordinates never break ties. Hidden boundary events use the supplied hidden label.
Each curve uses its own available scores. The model records these denominators.
Up to ten approximately equal-frequency bins retain ties, with at least `--min-bin`
observations per bin (default 20). Each bin receives one pseudo-success and one
pseudo-failure before adjacent decreasing rates are pooled. Scores outside the
fitted span use the nearest endpoint rate. Missing scores and undersized curves yield null.

Truth cuts and predicted ranges use absolute oriented interbase coordinates `[0,L]`.
For each matched visible event with a nonempty range union, fit measures the minimum
integer distance from truth to that union. At coverage `q`, the expansion margin is
the sorted distance at one-based rank `ceil((n+1)*q)`. Rank `n+1` uses the full read.
Zero eligible examples yield null for issued sets. Abstentions remain empty lists.
`cut_sets_90` and `cut_sets_95` expand each interval independently and clip to `[0,L]`.
On the minus strand, `raw_cut_sets_90` and `raw_cut_sets_95` map `[a,b]` to `[L-b,L-a]`.

The probabilities are simulation-specific. Interval coverage assumes exchangeability
among eligible events within the fitted population. Events within a read can be
dependent. Q18 stratification gives no guarantee of transfer to real sequencing data.
