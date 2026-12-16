#!/bin/bash
# RECONSTRUCTED, not the original command (written 2026-12-11 for ms2smiles/REPRODUCE_DREAMS.md).
# The original staging of casmi/kaggle_e2e_dreams08b_r4prod (12-04) and casmi/kaggle_e2e_dreams08b_r5lprod (12-10) was done by hand
# (internal work log, 12-04 06:15 / 12-10 21:18: "hard-linked staging"); only its result survives. This script rebuilds the same 17-file layout,
# verified on 2026-12-11 by `ls -la` + `stat` of the existing staging dirs:
#   * from the HF checkpoint dir (hard links): model.safetensors config.json generation_config.json chat_template.jinja
#     preprocessor_config.json processor_config.json tokenizer.json tokenizer_config.json
#   * 7 legacy code files + formula_prior.json, hard-linked from the r4prod staging (same inodes in r4clean / r4prod / r5lprod;
#     the notebook copies the dataset with ignore '*.py' and only uses spectra.py / features.py / formula.py from it via PYTHONPATH;
#     its own embedded spec_encoder / dreams_model / infer_e2e come first on PYTHONPATH)
#   * dataset-metadata.json {id, title, licenses CC-BY-NC-4.0}  (see the licence note in REPRODUCE_DREAMS.md)
# It does NOT upload (upload = `kaggle datasets create -p DIR`, see logs/e2e_clean/r5lprod_upload_smoke.sh; needs approval).
# Usage: bash stage_kaggle_dreams_dataset.sh CHECKPOINT_DIR SLUG OUT_DIR [CODE_SRC_DIR]
#   e.g. CHECKPOINT_DIR=$B/e2e_dreams08b_r5lprod/out/v0-20261210-033606/checkpoint-126863 SLUG=casmi26-e2e-dreams08b-r5lprod
#        expected model.safetensors sha256 5d189d43bb6c16e7f5d52c969faa61deff53f25a6e777156599fbd36c76d0e17 (r4prod: 6b5dee93...)
set -euo pipefail
CK=${1:?checkpoint dir}; SLUG=${2:?slug}; OUT=${3:?out dir}
CODE=${4:-/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/kaggle_e2e_dreams08b_r4prod}
OWNER=${KAGGLE_OWNER:-wuliaokaola}
[ -e "$OUT" ] && { echo "refusing to touch existing $OUT"; exit 1; }
mkdir -p "$OUT"
for f in model.safetensors config.json generation_config.json chat_template.jinja preprocessor_config.json processor_config.json tokenizer.json tokenizer_config.json; do
  ln "$CK/$f" "$OUT/$f"
done
for f in build_data.py features.py formula.py infer_e2e.py spec_encoder.py spectra.py train_fp.py formula_prior.json; do
  ln "$CODE/$f" "$OUT/$f"
done
printf '{"id": "%s/%s", "title": "%s", "licenses": [{"name": "CC-BY-NC-4.0"}]}\n' "$OWNER" "$SLUG" "$SLUG" > "$OUT/dataset-metadata.json"
ls -la "$OUT"
echo "sha256 (pin this in the notebook builder):"; sha256sum "$OUT/model.safetensors"
