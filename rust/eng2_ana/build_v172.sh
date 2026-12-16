#!/usr/bin/env bash
# Build and validate against the exact preloaded image, leaving outputs in a new job directory.
set -euo pipefail
if [ "$#" != 4 ]; then
    printf 'Usage: %s JOB_DIR MATURIN_BINARY LIBRARY_INDEX_PICKLE TEST_PARQUET\n' "$0" >&2
    exit 2
fi
image=gcr.io/kaggle-gpu-images/python@sha256:9a6bcfda6d03b2cd9aa347ee8c1bae62043328ed0f4afe9bda014e4f8bbf9435
docker image inspect "$image" >/dev/null
repo="$(cd "$(dirname "$0")/../.." && pwd)"
job="$(realpath "$1")"
maturin="$(realpath "$2")"
library="$(realpath "$3")"
test="$(realpath "$4")"
toolchain="$(dirname "$(dirname "$(rustup which cargo)")")"
registry="$(realpath "${CARGO_HOME:-$HOME/.cargo}/registry")"
mkdir -p "$job"/{cargo,dist,numba}
docker run --pull=never --cpuset-cpus=8-23 --network=none \
    --user "$(id -u):$(id -g)" \
    --mount "type=bind,source=$repo,target=/repo,readonly" \
    --mount "type=bind,source=$job,target=/job" \
    --mount "type=bind,source=$maturin,target=/tool/maturin,readonly" \
    --mount "type=bind,source=$toolchain,target=/tool/rust,readonly" \
    --mount "type=bind,source=$registry,target=/job/cargo/registry,readonly" \
    --mount "type=bind,source=$library,target=/library.pkl,readonly" \
    --mount "type=bind,source=$test,target=/test.parquet,readonly" \
    --mount type=bind,source=/kaggle/fork_snapshot/eng,target=/engine,readonly \
    --entrypoint /bin/bash "$image" -ec '
        export PATH="/tool/rust/bin:$PATH" CARGO_HOME=/job/cargo CARGO_TARGET_DIR=/job/target
        export CARGO_NET_OFFLINE=true PYTHONDONTWRITEBYTECODE=1
        export NUMBA_CACHE_DIR=/job/numba NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
        python --version
        ldd --version | head -1
        /tool/maturin build --release --locked --compatibility linux \
            --manifest-path /repo/rust/eng2_ana/Cargo.toml --interpreter "$(command -v python)" \
            --out /job/dist
        python -m pip install --no-deps --no-index --no-cache-dir --target /job/site /job/dist/eng2_ana-*.whl
        export PYTHONPATH=/job/site
        ENG2_RS_THREADS=2 python /repo/rust/eng2_ana/smoke.py
        python /repo/rust/eng2_ana/benchmark.py /library.pkl /test.parquet --engine /engine --limit 40
    '
