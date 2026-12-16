#!/bin/bash
# Clean-machine install entry point for the local (training / data-building) environments.
# Inference does not need this: the submitted notebooks run on Kaggle with their mounted datasets (see README "Setup").
#
#   bash env/setup.sh repo     # .venv        Python 3.13: data building, evaluation, inference-side scripts
#   bash env/setup.sh train    # .venv-train  Python 3.12: LLM fine-tuning (ms-swift, ms2smiles/train.sh), GLACIER / ICEBERG simulation
#   bash env/setup.sh all      # both
#   CHECK=1 bash env/setup.sh all   # resolve every pin against the package indexes only (uv --dry-run), install nothing
#
# Requirements: Linux x86_64, NVIDIA driver for CUDA 12.9+ (train) / 13.0 (repo), uv (https://docs.astral.sh/uv/),
# a Rust toolchain (cargo) for the extension, and nvcc + a C++ compiler for flash-attn / causal-conv1d (train only).
# The lock files in env/ are `uv pip freeze` of our machines; this script removes the machine-specific lines from them:
#   "Using Python ... environment at" (uv output captured in the file), editable installs (-e file://...: the Rust
#   extension is built from rust/magma_fast below; arc2/train/hybrid3 is an unrelated package that no CASMI code imports)
#   and local wheel paths (file://...). venv479 (the retrieval stack's original environment, local replay only) is not
#   installed here: its rdkit 2026.3.3 wheel comes from the Kaggle dataset rdkit-2026-3-3-wheel.
set -euo pipefail
cd "$(dirname "$0")/.."
WHAT="${1:?usage: bash env/setup.sh repo|train|all}"; CHECK="${CHECK:-0}"
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
command -v uv >/dev/null || { echo "uv not found: curl -LsSf https://astral.sh/uv/install.sh | sh"; exit 1; }

clean_lock() {   # $1 lock file -> stdout without machine-specific lines; $2 extra regex of packages built separately
  grep -v -E '^(Using Python|-e |#)' "$1" | grep -v ' @ file://' | { [ -n "${2:-}" ] && grep -v -E "$2" || cat; }
}
inst() {   # $1 venv, rest: uv pip install arguments. The locks are complete freezes (every transitive package pinned), so they are
           # installed --no-deps exactly as recorded: our train env carries pins no resolver accepts (cuda-python 13.2.0 next to
           # cuda-bindings 12.9.4, installed out of band); `uv pip check` at the end lists such inconsistencies.
  local v=$1; shift
  if [ "$CHECK" = 1 ]; then uv pip install --dry-run --python "$v/bin/python" "$@" | tail -3
  else uv pip install --python "$v/bin/python" "$@"; fi
}
mkvenv() { [ -x "$1/bin/python" ] || uv venv --python "$2" "$1"; }
link_src() {   # make ms2smiles/ and the casmi package importable without PYTHONPATH (casmi = the v1fe copy the notebooks load)
  local sp; sp=$("$1/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
  echo "$PWD/ms2smiles" > "$sp/casmi26_ms2smiles.pth"
  ln -sfn "$PWD/third_party/ahmedberatozer_casmi26-training-code/v1fe_code_casmi" "$sp/casmi"
}

if [ "$WHAT" = repo ] || [ "$WHAT" = all ]; then
  echo "== .venv (Python 3.13.13)"
  mkvenv .venv 3.13.13
  clean_lock env/requirements-repo-venv.lock.txt > "$TMP/repo.txt"
  inst .venv --no-deps -r "$TMP/repo.txt"
  [ "$CHECK" = 1 ] || { inst .venv ./rust/magma_fast; link_src .venv; }
fi

if [ "$WHAT" = train ] || [ "$WHAT" = all ]; then
  echo "== .venv-train (Python 3.12.13)"
  mkvenv .venv-train 3.12.13
  # torch / torchvision / torchao +cu129 come from the PyTorch index; flash-attn and causal-conv1d compile against that torch
  clean_lock env/requirements-casmi-train.lock.txt '^(flash-attn|causal-conv1d)[ =@]' > "$TMP/train.txt"
  inst .venv-train --no-deps -r "$TMP/train.txt" --extra-index-url https://download.pytorch.org/whl/cu129 --index-strategy unsafe-best-match
  if [ "$CHECK" != 1 ]; then
    inst .venv-train --no-deps --no-build-isolation flash-attn==2.8.3 \
      'causal-conv1d @ git+https://github.com/Dao-AILab/causal-conv1d@0d2252d161f25f7907bbd05985c08ab98d255874'
    inst .venv-train ./rust/magma_fast; link_src .venv-train
  fi
fi

[ "$CHECK" = 1 ] && { echo "dry run: all pins resolved"; exit 0; }

echo "== self-check"
chk() { "$1/bin/python" - <<'EOF'
import importlib, sys
mods = ['numpy', 'pandas', 'pyarrow', 'rdkit.Chem', 'torch', 'transformers', 'magma_fast', 'casmi.chem']
if sys.version_info[:2] == (3, 12):
    mods += ['swift', 'vllm', 'flash_attn']
for m in mods:
    importlib.import_module(m)
import torch
from rdkit import Chem
assert Chem.MolToSmiles(Chem.MolFromSmiles('OCC')) == 'CCO'
print(sys.version.split()[0], 'imports ok:', ', '.join(mods), '| torch', torch.__version__, '| cuda', torch.cuda.is_available())
EOF
}
for v in .venv .venv-train; do
  [ -x "$v/bin/python" ] || continue
  chk "$v"
  uv pip check --python "$v/bin/python" || echo "($v: inconsistencies above are those of the recorded environment)"
done
[ -x .venv/bin/python ] && .venv/bin/python ms2smiles/infer_e2e.py --help > /dev/null && echo "infer_e2e.py --help ok"
echo "done. fingerprint_index (retrieval side only) ships in the Kaggle dataset wuliaokaola/casmi26-pubchem-popularity-prior: add its folder to PYTHONPATH when needed."
