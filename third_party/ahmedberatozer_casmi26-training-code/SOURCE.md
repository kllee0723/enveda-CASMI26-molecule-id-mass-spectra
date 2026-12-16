# Source

- Origin: Kaggle dataset `ahmedberatozer/casmi26-training-code` (public; downloaded for the midx2 rebuild, 12-12). Kaggle lists its licence as "other"; the package's own `LICENSE` is MIT and governs.
- Included: every `.py`, `.sh` and `.md` file, `LICENSE`, `THIRD_PARTY_NOTICES.txt`, unchanged.
- Left out: training logs and result files (`*.log`, `logs/`, `*.json`, `*.txt` reports, pid lists), `fpnet_v2/*.parquet`, `dreams_ft/runs.jsonl`, `*.pyc`. Some of them list competition molecules (Rules 2.4b).
- Version used by our scripts: the `casmi` package we load (originally `fpnet_cmp/v3/code/casmi`) is byte-identical to `v1fe_code_casmi/` here (15 / 15 files). The top-level `casmi/` is a later revision (4 files differ, adds `pubchem.py`).
