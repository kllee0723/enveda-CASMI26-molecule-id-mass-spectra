# casmi26-midx2-fold-safe-fpnet

(Layout: files live in `casmi26-fold-safe-fpnet/`, the original dataset name; the pipeline locates them as `**/casmi26-fold-safe-fpnet/MODEL_INPUTS.json`. This top-level README keeps Kaggle from flattening that folder.)

Rebuilt replacement for the files the midx2 pipeline reads from dmitriigluzdov/casmi26-fold-safe-fpnet.

- `fpnet_fold0.pt`: retrained on 2026-12-12 with the published `train_fpnet.py` (same arguments, fold 0) on public inputs
  (competition train.parquet, the public candidate pool rebuilt from COCONUT / train). Final evaluation vs the original fold0_history.json:
  hold MRR@25 0.7875 vs 0.7898, hold top-1 0.6763 vs 0.6763, NP MRR@25 0.5026 vs 0.5058. Logs in `rebuild_evidence/`.
- `fp_bits.npy`: rebuilt; byte-identical to the original (sha256 c3869e86...).
- `MODEL_INPUTS.json`: original record with the checkpoint sha256 updated to the retrained file (original sha kept as original_checkpoint_sha256).
- `SPLIT_AUDIT.json`, `PANEL_REPLAY_PUBLIC.json`: original documentation files (unchanged); the fold split was regenerated and matches (55,367 rows identical).

Credit: architecture and training code by Ahmed Berat Özer (ahmedberatozer/casmi26-v3-models) and the fold-safe protocol by dmitriigluzdov; terms of the originals apply.
