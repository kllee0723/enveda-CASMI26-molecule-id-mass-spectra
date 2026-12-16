# `chebi-lipidmaps-casmi26` V1

## Inputs and provenance

The published V1 card describes a 62,744-row structure candidate bank containing neutral masses, packed fingerprints, and pickle metadata. Its upstream databases are ChEBI and LIPID MAPS; both currently state CC BY 4.0. The exact raw source releases, source row membership, standardization/deduplication procedure, selected-bit order, and combined-bank producer were not retained. The nearby COCONUT bank builder is a different asset and is not included as a substitute.

## Command order

No exact historical command sequence is available. The retained source record explicitly says the raw snapshots and combined-bank builder are unbound. A fresh build from current ChEBI/LIPID MAPS downloads would be a new dataset, not a reproduction of V1.

## Published outputs

These hashes were computed from the anonymously downloaded Kaggle V1 files on 2026-11-01. The files are listed for verification and are **not** included in this code release.

| File | Recorded shape/type | Bytes | SHA-256 |
| --- | --- | ---: | --- |
| `bio_mass.npy` | 62,744 ascending neutral masses, `float64` | 502,080 | `7b67b125f7bed307c2ac08bf41ad92044bfc2177519c5d4bb36c2c51789a2921` |
| `bio_fp.npy` | `(62744, 867)`, `uint8`; 6,930 selected bits plus padding | 54,399,176 | `e1c0687abc73ca093920aa5b19c93db934c6064543289b7ef37dd8f6a7449f51` |
| `bio_meta.pkl` | Companion structure/source metadata; trusted pickle | 5,545,993 | `b94aaa0c68d6a0d7bb36db267d271f679e4286b0cd2de31f982f14f0f1bcc051` |

`SHA256SUMS.txt` in the release root records hashes for every code/document/image/notebook file actually published in the new code dataset.

## License

The current Kaggle V1 card says CC-BY-NC-SA-4.0. ChEBI and LIPID MAPS source databases separately say CC BY 4.0; see the root `DATA_ATTRIBUTION.md`. The source database licenses do not by themselves establish the combined V1 bank's complete provenance or replace its current Kaggle license label.
