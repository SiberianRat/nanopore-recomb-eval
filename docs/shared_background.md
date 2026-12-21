# Sample-conditioned structural review

Add `--background profile.json` to a direct structural review. The option is mutually exclusive with `--predictions` because both panels require fresh candidate generation.

Supply one JSON object with exactly these fields.

| Field | Meaning |
| --- | --- |
| `parent`, `pos` | Construct ID and one-based integer position in its concatenated core fragments, in manifest order. |
| `alleles` | Two distinct uppercase bases from A, C, G, T. The input base must be one of them. |
| `plus`, `minus` | Per-strand objects with all four uppercase base keys and nonnegative integer counts. |
| `evidence` | Nonempty provenance string identifying the independently obtained counts. |
| `masked_sha256` | Lowercase hex digest from `bp_shared_background.fingerprint(refs, parent, pos)`. |

The fingerprint covers the whole panel, including parent names and fragment boundaries. Only the registered base is masked. Both strands must independently support the same registered allele at ≥99% of all observations, with ≥100 observations per strand. Mixed or low-support profiles that fail these criteria are unsupported. The caller is responsible for trusted evidence disjoint from the reads under review. The digest checks panel identity and cannot establish evidence provenance.

The dominant allele is fixed for every read and every hypothesis, including exploratory SNV review. A second structural review uses the other registered allele with the same read, quality, hints and settings. Each report retains the primary decision and its uncertainties. The `background` annotation records the first difference in decision source, decision call, ordered parents or synchronized cut pairs, or `stable` if all agree. Equivalent partitions of the same discrete pairs agree. The summary records the registration, input and selected alleles, strand support fractions and observed status counts.

The primary call is conditional on the sample profile. Stability measures sensitivity to this single allele substitution. Neither outcome estimates a universal probability of correctness or establishes biological origin.
