# Breakpoint benchmark splits and repeats

To repeat template sampling on a fixed donor panel, keep `--panel-seed` fixed,
change `--seed`, and use a fresh output directory for each run. For example:

```sh
python scripts/bp_generate.py --manifest design.json --exclude hashes.txt --out run1 --panel-seed 17 --seed 101 --per 30 --neg 20
python scripts/bp_generate.py --manifest design.json --exclude hashes.txt --out run2 --panel-seed 17 --seed 102 --per 30 --neg 20
```

With the same manifest and generator, `--panel-seed` fixes the shuffle of the
3% single-linkage clusters. Alternating whole clusters assigns donors to
calibration and blind. `metadata.json` records the donor IDs and clusters for
each split and the panel seed when supplied. Omitting `--panel-seed` preserves
the original draw order: `--seed` drives the panel shuffle before template
sampling. Supplying both options with the same integer uses separate streams.

Fixed-panel repeats measure variation from template sampling and read noise
on the same donors. Changing the panel seed resamples the split from the same
52 constructs, so blind donor sets can overlap across runs. Freeze calibration
choices before inspecting blind results. Clean-template deduplication covers
both splits of a run and the supplied exclusions. For uniqueness across runs,
add prior `clean_hash` values to the next run's exclusion list.

With `--modes low high clean`, each template yields one read per mode. Pair
comparisons by `clean_hash` and report the number of unique templates alongside
read counts. Each mode shares the template's donors, switch cuts and losses.
