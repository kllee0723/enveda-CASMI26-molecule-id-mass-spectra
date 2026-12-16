# `casmi26-fp-models-v2` V1

## Inputs and source status

The original V1 trainer sources and preparation scripts are included under `src/fp-models-v2/`. The recovered trainer recipes name `prvsiyan/casmi26-spec-fp` and `prvsiyan/casmi26-pool`, but the historical versions and runtime package versions are unknown. Current V1 input listings do not establish which versions trained the published checkpoints. The preparation scripts are retained for a new reconstruction route; they do not prove the historical run's exact input bytes.

The exact trainer source SHA-256 values match the immutable source binding at commit `f4b645acffa70809885eb14082fbe83af47a903d`:

| Source | SHA-256 |
| --- | --- |
| `src/fp-models-v2/original-trainers/fpmodel.py` | `69f2656778a08233e22235bf4853f0b3d2420b431390a32d6c8ed453cde85c76` |
| `src/fp-models-v2/original-trainers/train_fp3.py` | `43bb618dd512def4ccb1119f813aabce2b9f9bcbfa681c9d2db5adfa05e66840` |
| `src/fp-models-v2/original-trainers/train_fp4.py` | `e2eaef630c5f09f157eea3652095b8b9780cbe7fdffa6f0652ae5845d7b18c8a` |

All other published source file hashes are in the release-root `SHA256SUMS.txt`.

## Command order

Use separately acquired, authorized inputs. For the retained preparation route, stage `inputs/train.parquet` and `inputs/coconut_csv-09-2026.csv` beside a new `work/fp-v2` directory, then run these steps from `work/fp-v2`:

```sh
source_dir=../../src/fp-models-v2/preparation
input_train=../../inputs/train.parquet
input_coconut=../../inputs/coconut_csv-09-2026.csv
python "$source_dir/prepare_legacy_exports.py" flat --train "$input_train" --output data
ln -s ../../../inputs/train.parquet data/train.parquet
mkdir -p db/coconut
ln -s ../../../../inputs/coconut_csv-09-2026.csv db/coconut/coconut_csv-09-2026.csv
python "$source_dir/build_fps.py"
python "$source_dir/build_coconut.py"
python "$source_dir/build_dataset.py"
python "$source_dir/prepare_legacy_exports.py" selected --data data --output up_train
python "$source_dir/build_pool.py"
python -u ../../src/fp-models-v2/original-trainers/train_fp3.py --spec ds/spec.npz --fpdir up_train --pooldir . --steps 24000 --bs 256 --lr 2e-4 --K 63 --lam 1.0 --seed 202 --d 512 --layers 6 --val_every 2000 --max_minutes 300 --out fp_model_s2.pt
python -u ../../src/fp-models-v2/original-trainers/train_fp4.py --spec ds/spec.npz --fpdir up_train --pooldir . --steps 50000 --bs 256 --lr 2e-4 --K 63 --lam 1.0 --seed 404 --d 512 --layers 6 --merge_p 0.60 --val_every 2000 --max_minutes 420 --out fp_model_m1.pt
```

The first eight commands are the retained preparation recipe; the final two are the exact configured S2/M1 trainer argv. They are not a verified byte-exact recipe for the published V1 files. The trainers seed after model construction; configured maximum steps (24,000 and 50,000) differ from the selected published steps (20,000 and 24,000). The historical output rename/export chain is also unproven. Do not rename a new checkpoint to imply it is byte-identical to V1.

## Published outputs

The recorded hashes below are bound in the retained checkpoint source record and the V1 card; this release did not redownload these large checkpoints. Neither file is included in the code dataset.

| File | Bytes | Selected step | SHA-256 |
| --- | ---: | ---: | --- |
| `fp_single_s2.pt` | 144,110,255 | 20,000 | `c19aa29016ed4d7a67bac38105b8fa5076c696c29eb66a504558c9b2e52b614a` |
| `fp_merged_m1.pt` | 144,110,255 | 24,000 | `261529c823825cbe2028684bbf7214a95a7e631ca9f656336d577c507cce8294` |

## License

The current Kaggle V1 card says CC-BY-NC-SA-4.0. This code-only package is Apache-2.0; it contains no checkpoint or training data and does not change the model dataset's license.
