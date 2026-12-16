# casmi26-midx2-x1full — the "x1full" VT scorer, retrained with the public kit

`casmi-scorer-x1full/{final_model.pt, config_used.json}` replace ishankarnick/casmi-scorer-x1full in the CASMI 2026 midx pipeline's
virtual-tier scorer ensemble. The original's training notebook was deleted and its licence is not stated, so the model was retrained here with the
public sanpier training kit (Apache-2.0, as staged by popwenman/casmi26-scorer-train-v80) on the competition training data only, with the
original's recorded settings: full-data refit, 210 epochs (the original `refit_history.json` has 210 epochs), no validation split.

## Evidence (`rebuild/`)
Training loss at epoch 210: 1.3218 (original 1.3295). On 2,000 training queries × 256 candidates: MRR@25 0.5731 vs original 0.5724,
top-1 0.453 vs 0.448; score correlation Pearson 0.89, within-query Spearman median 0.81, rank-1 agreement 47 % (seed / GPU nondeterminism).
`config_used.json` is this run's config (differs from the original only in output paths, `epochs` written as run, `val_fraction` 0, `require_gpu`).

Licence: code Apache-2.0 (sanpier kit); weights derived from the competition training data → competition data terms (CC BY-NC 4.0 here).
