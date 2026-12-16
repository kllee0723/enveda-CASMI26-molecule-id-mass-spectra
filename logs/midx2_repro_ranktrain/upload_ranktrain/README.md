# casmi26-midx2-ranktrain — public-input rebuild of the Engine-2 ranker training rows

`rank_train.npz` (X float32 [147878, 31], Y, M, G) — the training rows of the second engine's LightGBM ranker
(prvsiyan's "two-ranker" engine), rebuilt from public inputs instead of the historical `prvsiyan/casmi26-ranker-features`
V6 file, whose cache writers and fingerprint-logit caches were never published (author's own note in
prvsiyan/casmi26-generation-code).

## How it was built (2026-12-12)
1. prvsiyan/casmi26-generation-code (Apache-2.0), fp-models-v2 preparation recipe, on the competition `train.parquet`
   and COCONUT 10-2026 (CC0; the recipe names the 09-2026 CSV): library export, structure fingerprints, `ds/split.pkl`,
   candidate pool (711,703 structures).
2. Its chain-3 public rebuild scripts: `c2_np_recs2` (250 common NPs), `feat2_c1` / `feat_c2`, `c2_fragscores`.
3. Its original chain-2 scripts `val_hard.py` (559 obscure held-out structures; historical 569) and `gen_feats_hard.py`.
4. Model channel with the published fp-models-v2 checkpoints (fp_single_s2 / fp_merged_m1):
   B = the original `hard_logits_combo.py`; A = `code/val_logits_combo.py` (same recipe applied to dataset A; the historical
   writer of `val_model_logits_combo.npy` was not published).
5. The original `make_ranker3.py --model` (byte-identical to the published source): W1 = 0.50, predicted LB 0.2926
   (c1 0.8068, c2 0.5975).

## Comparison with the historical V6 file
rows 147,878 vs 142,762; positives 1,618 vs 1,638; M = 0 share 0.50 vs 0.50; the 31 feature columns have nearly identical
means and non-zero rates (largest differences: logit-range column and two fragment columns). Logs in `logs/`.
The fp-models-v2 checkpoints themselves were also retrained with the original trainers (same quality:
A-set MRR@25 s2 0.484 vs 0.484, m1 0.505 vs 0.494; `logs/compare_*.json`).

Licence: rows are derived from the competition training data (competition rules apply) and public code; released under
CC BY-NC-SA 4.0 like the historical file.
