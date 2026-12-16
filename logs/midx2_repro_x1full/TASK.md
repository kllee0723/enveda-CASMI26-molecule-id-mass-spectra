# Task (from Claude, CASMI project): retrain the public scorer "casmi-scorer-x1full" from public code + data and compare it with the published weights

## Why
x1full (ishankarnick) was trained with sanpier's public training kit on the competition train data only; the author's run notebook was deleted.
We need evidence that the published final_model.pt can be regenerated within a reasonable delta (bit-identical is NOT required).
Sister model scorer-v2 (same kit) is already known to be byte-reproducible by popwenman's public notebook "casmi26-scorer-train-v80".

## Inputs (read-only)
- sanpier kit: /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/public_backup/datasets/sanpier__casmi-spectrum-model-v1/casmi_spectrum_model_v1/ (train.py, prepare.py, model.py, features.py, inference.py, README.txt, config.json, ...)
- published x1full: find it under /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/public_backup/datasets (directory name contains "x1full"): final_model.pt, config_used.json, training history / result json if present.
- published scorer-v2 (for reference): /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/public_backup/datasets/bgunshui__casmi26-scorer-v2-model/
- v80 run log (shows how the kit is driven on Kaggle, incl. CFG and steps): /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/midx2_repro/v80_output/casmi26-scorer-train-v80.log
- competition train data: /home/ri/Dev/CASMI/data/train.parquet (stable path; do not use /kaggle/*)
- Python: /home/ri/Dev/CASMI/.venv479/bin/python (torch with CUDA). Do not install anything.

## Do
1. Work out from the kit + x1full's config_used.json (+ its history json, + the v80 log) the exact command/config that produced x1full (seed, epochs actually trained, val_fraction 0, batch size, etc.). If the config says 1000 epochs/patience 1000 but the history shows how many epochs were actually run, use that number. Write the reconstructed command into REPORT.md before training.
2. Train it on the local GPU (RTX 5090, CUDA device 0) with these limits: GPU memory <= 12 GB (another job uses the same GPU in short bursts; set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True and keep batch size as in the config; if it needs more memory than 12 GB, report instead of changing the recipe), CPU cores 8-11 only (prefix commands with: taskset -c 8-11; <= 4 workers/threads; OMP_NUM_THREADS=4), wall-time cap 3 h (if training would exceed it, stop and report how far it got and the projected time).
3. Compare rebuilt vs published final_model.pt on the same inputs: use the kit's inference code on a fixed sample of molecules/candidates (e.g. the kit's validation_candidates.npz, or 2,000 train molecules with their candidate sets as the kit builds them). Report: score correlation (Pearson/Spearman), within-query rank-1 agreement, within-query rank correlation, and MRR@25 of both models on that sample if labels are available.

## Rules
- Write only inside /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/midx2_repro/x1full. Never write elsewhere, never touch /kaggle/*, never delete anything outside this directory.
- No network, no installs, no git commits. Kill only processes you started; stop all background helpers when done.
## Deliverable
/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/midx2_repro/x1full/REPORT.md: reconstructed command, training log summary (epochs, time, final metrics vs the published history), comparison numbers, verdict.

## Note (added right after launch)
Every training/inference command MUST run under `taskset -c 8-11` with OMP_NUM_THREADS=4 (this text was missing from the first version of this file).
