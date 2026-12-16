# ms-pred source tree used for MAGMA labelling and GLACIER fine-tuning

- Upstream: ms-pred (Samuel Goldman et al.), MIT licence (see `LICENSE` in this folder).
- This is the exact tree we copied on 2026-11-06 to `$B/ms2smiles/magma_smoke/ms_pred_src` and used for the MAGMA fragment labels and the GLACIER fine-tune chain ([REPRODUCE_GLACIER.md](../../ms2smiles/REPRODUCE_GLACIER.md), gap G8). The copy had no `.git`, so the upstream commit is not recorded; shipping the tree itself removes that gap.
- Only `__pycache__` / `*.pyc` were left out. No file was changed.
- The Rust core that replaces the hot loop of `run_magma.magma_augmentation` is ours: [rust/magma_fast](../../rust/magma_fast), loaded through [ms2smiles/magma_rs.py](../../ms2smiles/magma_rs.py).
- The GLACIER inference subset used at Kaggle inference time is a separate copy (ms-pred commit `708148c2a8eb`) inside `wuliaokaola/casmi26-midx2-glacier`.
