# `casmi26-ranker-features` V6

## Inputs and original command

The retained original ranker builder and cache source files are included under `src/ranker-features/`. The original ranker command is:

```sh
python src/ranker-features/original-ranker-source/make_ranker3.py --model
```

Run it from a fresh working directory containing the historical `data/`, pool, and `up_rank3/` layout. Required inputs include the five row caches `c2_np_recs2.pkl`, `feat2_c1.pkl`, `feat_c2.pkl`, `c2_fragscores.pkl`, and `hard_feats.pkl`, plus `val_model_logits_combo.npy` and `hard_model_logits.npy`. The original command writes `up_rank3/rank_train.npz` and `data/w1_v3.pkl`. These historical cache inputs are not included here. Missing FP caches can silently produce zero-valued fingerprint columns, so do not claim a historical rebuild unless both are explicitly bound.

## Recovered cache order and gaps

1. `python run_c2_base.py` writes `c2_np_recs.pkl` and `c2_np_recs_light.pkl`; it is not the exact writer for `c2_np_recs2.pkl`.
2. `python gen_feats.py c1` writes `feat2_c1.pkl`. `python gen_feats.py c2` writes `feat2_c2.pkl`, not the retained `feat_c2.pkl`.
3. `python eval_frag.py` writes `c2_fragscores.pkl`, but requires `c2_np_recs2.pkl` and `feat_c2.pkl` first.
4. `python val_hard.py` writes `val_hard.pkl`; then `python gen_feats_hard.py` writes `hard_feats.pkl`.
5. `python make_ranker3.py --model` consumes the caches and writes the ranker archive.

The exact historical `c2_np_recs2.pkl` writer was not found. The retained nearest writer reproduced 250 records with 9 of 10 shared fields matching, but its collision energy is zeroed and it omits `idxs`. The exact historical `feat_c2.pkl` writer was also not found: the retained `gen_feats.py` emits up to 120 analogs while the reference cache has 80. The chain-3 public rebuild scripts are included as reconstructions, not exact historical producers. Their small sample checks do not establish full public-input parity. The separate A/B fingerprint-logit cache lineage remains unresolved.

The chain-3 reconstruction order, in a writable working copy of the source folder, is:

```sh
python src/ranker-features/public-rebuilds/rebuild_c2_np_recs2.py --train inputs/train.parquet --split inputs/split.pkl --pool-dir inputs/pool --output src/ranker-features/public-rebuilds/c2_np_recs2.public.pkl --max-mols 400 --seed 0
python src/ranker-features/public-rebuilds/rebuild_public_feature_caches.py --train inputs/train.parquet --records src/ranker-features/public-rebuilds/c2_np_recs2.public.pkl --output-dir src/ranker-features/public-rebuilds/generated --modes c1 c2 --full
python src/ranker-features/public-rebuilds/rebuild_public_c2_fragscores.py --records src/ranker-features/public-rebuilds/c2_np_recs2.public.pkl --pool-dir inputs/pool --output src/ranker-features/public-rebuilds/c2_fragscores.public.pkl --full
```

The reconstruction requires public CASMI train/split/pool inputs and writes only to the working copy's source subfolder. It does not produce `hard_feats.pkl` or either historical FP-logit cache, and it is not a full reproduction of V6. The chain-3 validation scripts compare generated caches against separately retained references; those reference files are not part of this package.

## Published output

The retained V6 reference archive hash is from the source record and Kaggle V6 metadata; the archive is not included here.

| File | Shape | Bytes | SHA-256 |
| --- | --- | ---: | --- |
| `rank_train.npz` | `X (142762,31)`, `Y/M/G (142762,)` | 9,553,020 | `41ccec87fba5f8ab255aaf5a723567f25bd766064265c5cc2b83ba2cf15f57f8` |

`SHA256SUMS.txt` lists every code file included in this release.

## License

The current Kaggle V6 card says CC-BY-NC-SA-4.0. Ranker rows are competition-derived data and are deliberately not redistributed in this code package. This release's Apache-2.0 license applies to its code only.
