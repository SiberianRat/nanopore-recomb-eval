# Breakpoint fusion in v0.4.1

Fusion is an optional advanced workflow. The default evaluator runs independently of these stages.
Supply a 15-slot design manifest, matching reference and fragment files, and an external `scfvrecomb` installation whose private `Detector` interface matches the tile caller.
For each split, keep the original external caller TSV in FASTQ order. Supply candidate JSONL from `bp_walk_candidates` and reviewed candidate labels for rank training.
The release ships no proprietary panel, raw reads or trained models.

## Run from a checkout

Install the checkout in the active Python environment. Only the optional lattice stage needs the Linux shared library. To build and select it from the repository root, run

```sh
g++ -O3 -std=c++17 -fPIC -shared src/recomb_eval/bp_lattice.cpp -o libbplattice.so
export BP_LATTICE_LIB="$(pwd)/libbplattice.so"
```

Use independent development, calibration and test splits. Fit the review ranker on development reads, then use that same ranker for both held-out splits. The sample stems below identify the files belonging to each split.

```sh
python scripts/fit_walk_review.py --manifest design.tsv --fastq dev.fastq --pred dev.candidates.jsonl --truth dev.truth.jsonl --out rank.json

for split in cal test
do
  python -m recomb_eval.bp_walk_review --manifest design.tsv --fastq "$split.fastq" --pred "$split.candidates.jsonl" --rank rank.json --out "$split.review.jsonl"
  python -m recomb_eval.bp_fusion_tiles --ref cores.fa --fragments fragments.tsv --fastq "$split.fastq" --professor "$split.original.tsv" --workers 4 --out "$split.tiles.jsonl"
  python -m recomb_eval.bp_fusion --manifest design.tsv --fastq "$split.fastq" --tiles "$split.tiles.jsonl" --review "$split.review.jsonl" --rank rank.json --out "$split.fusion.jsonl"
done

python -m recomb_eval.bp_fusion_cal fit --manifest design.tsv --pred cal.fusion.jsonl --truth cal.truth.jsonl --out calibration.json
python -m recomb_eval.bp_fusion_cal apply --pred test.fusion.jsonl --model calibration.json --out test.calibrated.jsonl
```

## Interpret a call

`fused_state` records the read-level cross-parent decision (`D` detected, `N` negative, `U` unresolved). For a junction call, inspect `integrated.selection.events[].call`. Only `J` counts as a formal junction. `native_junction` is diagnostic. Newly added ordered events carry `U`. A `structural_walk` route can lack a tile matrix.

The `cross`, `path` and `points` entries in `fusion_confidence` are calibrated separately for read detection, path selection and point placement. Each score must be interpreted for its own outcome and calibration population.

## Synthetic QC

The [aggregate counts](fusion_benchmark.tsv) describe two noise views of 3,200 distinct clean templates held apart from development. The main split contains 3,200 positive and 3,200 negative read views. A positive has at least two distinct parents. The low-quality positive subset contains 1,600 read views. Earlier multi-parent candidate counts include unresolved candidates.

Ordered typed path correctness is scored across 1,600 low-quality positive reads. Exact cuts, point issuance and segment-union coverage each use all 2,400 true low-quality cross-parent breakpoints as the denominator, including unmatched breakpoints. Coverage counts a true breakpoint when it falls within the union of its issued segments. Interval width counts integer positions in that union and is summarized only for issued sets. The two main event checks use 2,400 true internal events and 2,400 true junctions, respectively.

Conditional point accuracy was essentially unchanged. Median interval width was 7 bases for both stages, and mean width rose from 8.10 to 8.40 bases. Across 3,585 shared low-quality point predictions, paired Brier score rose from 0.16792 to 0.17218 (lower is better). These synthetic results do not establish a universal score threshold or accuracy on real samples.
