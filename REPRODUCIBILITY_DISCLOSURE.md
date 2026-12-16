# Reproducibility disclosure

Status of 2026-12-16. This page says plainly what we re-ran and measured, and what is covered only by recovered recipes. The module documents linked below give the details.

## 1. Re-run and checked

| Item | Check | Result |
|---|---|---|
| Frozen notebooks (both picks) | code cells compared with the Kaggle versions pulled on 12-15; file hashes in [SHA256SUMS](ms2smiles/repro/final/SHA256SUMS) ([FROZEN.md](ms2smiles/repro/final/FROZEN.md) §1) | identical, 3/3 and 21/21 cells; dataset and kernel sources match |
| mix2 (ancestor of mix4prod / mix5) | data rebuilt, retrained from the surviving v13g checkpoint; paired MRR@25 against the original weights, fold-0 eval v3 (645 unseen molecules) | −0.003, 95 % CI −0.022 to +0.016 (COCONUT block substituted, see §2) |
| Retrieval-side datasets of Pick 1 | rebuilt with our code, compared item by item ([midx2_deps.md](midx2_deps.md)) | see per-item verdicts there |
| PubChem popularity prior | 43 arrays rebuilt on the 2026-12-12 PubChem snapshot; local end-to-end replay | base MRR 0.9162 vs 0.9177, rank 1 identical 166/166 |
| Exclusion list of mix2, FPNet `fp_bits` | rebuilt | byte-identical |
| ICEBERG COCONUT rows (stage 1); mix3 simulated spectra | restored from surviving packed data | exact content; count check passed |
| COCONUT simulation plan of mix2 | `sim_cache.py prepare --source coconut` re-run | 394,792 structures / 1,688,601 spectra, equal to the original log |
| Local environment `.venv` | [env/setup.sh](env/setup.sh) in a fresh clone: install, imports, `uv pip check`, `infer_e2e.py --help` | passed (with a warm package cache) |

## 2. Recipe only: not re-run by us

Each item has a builder script or recovered commands, but we have **not** executed it end to end and measured the output against the original.

| Item | What exists | Why it is not verified | Doc |
|---|---|---|---|
| CE-fill model v4u (80 eV blocks in mix5 / cont2prod / DreaMS rows) | commands recovered ([rebuild_cefill_v4u.sh](ms2smiles/repro/cefill/rebuild_cefill_v4u.sh)); original 80 eV outputs survive | model and training log deleted; reference metric only (npex single-energy cosine 0.786) | REPRODUCE_DREAMS G3, REPRODUCE_CONT2PROD C2 |
| Group-A validation file `val_a400` | build command recovered ([build_val_a400.sh](ms2smiles/repro/build_val_a400.sh)) | not rebuilt; affects checkpoint choice only | REPRODUCE_DREAMS G4 |
| Original COCONUT simulation of mix2 | default path of [build_mix2_data.sh](ms2smiles/repro/build_mix2_data.sh), weight map recovered | ~1.7M GLACIER spectra not re-simulated; the mix2 retrain above used the later C-production simulation instead | REPRODUCE_E2E_MIX §8 |
| mix3 → mix4 / mix5 → mix4prod | data builders and training settings | not retrained | REPRODUCE_E2E_MIX §7 |
| Main model r5lprod (DreaMS line) | lineage script, configs, training logs | not retrained | REPRODUCE_DREAMS |
| cont2prod | build scripts and logs of the shipped run | not re-run; one block replays earlier simulations (C3) | REPRODUCE_CONT2PROD |
| GLACIER fine-tune chain (`ft_C_prod`) and simulation stores | scripts under `repro/glacier/` | not retrained; C base was stopped by a wall-clock budget (G1), two runs reconstructed from log headers (G3) | REPRODUCE_GLACIER |
| FPNet `fpnet_rank_prodreal` | scripts, configs, logs | not retrained | REPRODUCE_FPNET |
| Stages 1–12 before the v13g checkpoint | stage table and scripts; part of the data deleted | chain anchored at the surviving v13g checkpoint-100000 | REPRODUCE_E2E_MIX §4 |
| Re-running the frozen notebooks | — | `submission.csv` of a fresh Kaggle run not compared with the scored one | — |
| Training environment `.venv-train` | [env/setup.sh](env/setup.sh) | only dependency resolution checked (`CHECK=1`); flash-attn / causal-conv1d are compiled locally | README "Setup" |

## 3. Sources of run-to-run difference

- GPU training is not bit-deterministic (bf16 autocast, flash-attn, data-loader order).
- RDKit random-SMILES spellings are not seeded; some `canon_mix` seeds were not recorded.
- GLACIER output depends slightly on batch padding (mean cosine 0.9998 between batch sizes).

## 4. Points not confirmed by the hosts

- **Accepted tolerance.** We read the hosts' forum replies (discussions 762314 / 764288) as saying that bit-exact reproduction is not required and that a "reasonable delta" is enough. This is our reading of public forum posts. It is not a ruling on this package, and we do not know what delta the hosts will accept.
- **Datasets mounted but not read.** Four mounted datasets take no part in prediction ([FROZEN.md](ms2smiles/repro/final/FROZEN.md) §5, with code line numbers); one of them is still a hard runtime dependency through a sha256 assertion. Whether this affects eligibility has not been answered by the hosts.

## 5. Internal notes cited in the documents

Some documents cite our internal work notes: the dated work log (`task.md`, `task_archive_*.md`), the leaderboard log (`lb.md`) and short internal notes (named like `casmi-competition-facts.md`). These are Chinese working notes that cover much more than this solution, so they are not published. Wherever a claim rests on them, the cited fact (date, number, setting) is written out in the document itself, and the source is marked as "internal work log", "internal LB log" or "internal note". Such claims count as [I] (from notes), not [V] (re-checked), unless the text also points to a file in this repository. Log files that earlier citations pointed to outside the repository have been copied into [logs/](logs/). One raw test-set record was removed from `logs/riken_calib/official_stats.log` before publishing.
