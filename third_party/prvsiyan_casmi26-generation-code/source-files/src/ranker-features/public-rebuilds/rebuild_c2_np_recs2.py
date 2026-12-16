#!/usr/bin/env python3
"""Rebuild c2_np_recs2.pkl from public competition rows, split, and candidate pool.

This is a reconstruction: no retained c2_np_recs*.pkl cache is an input. The
selection contract follows eval_c2.build_val_queries/collect, with source row
indices and collision energies restored from the public train parquet.
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from speclib import neutral_mass


HERE = Path(__file__).resolve().parent
META_COLUMNS = [
    "inchikey14",
    "instrument_type",
    "precursor_mz",
    "adduct",
    "ionization_mode",
    "collision_energy_orig",
]


def collision_energy(value: object) -> float:
    """Mirror the retained writer's mean over the raw public CE tokens."""
    if value is None:
        return -1.0
    numbers = re.findall(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)", str(value))
    return float(np.float32(np.mean([float(number) for number in numbers]))) if numbers else -1.0


def load_pool(pool_dir: Path):
    mass = np.load(pool_dir / "pool_mass.npy", mmap_mode="r")
    with (pool_dir / "pool_meta.pkl").open("rb") as handle:
        meta = pickle.load(handle)
    keys = meta["keys"]
    return mass, {key: index for index, key in enumerate(keys)}


def build(train_path: Path, split_path: Path, pool_dir: Path, max_mols: int, seed: int):
    with split_path.open("rb") as handle:
        split = pickle.load(handle)
    keys = sorted(split["forced"])
    rng_keys = np.random.default_rng(seed)
    if len(keys) > max_mols:
        keys = list(rng_keys.choice(np.asarray(keys), max_mols, replace=False))
    wanted = set(keys)

    parquet = pq.ParquetFile(train_path)
    by_key: dict[str, list[dict]] = defaultdict(list)
    group_starts: list[int] = []
    global_start = 0
    for group_index in range(parquet.metadata.num_row_groups):
        group_starts.append(global_start)
        table = parquet.read_row_group(group_index, columns=META_COLUMNS)
        columns = {name: table.column(name).to_pylist() for name in META_COLUMNS}
        for local_index, key in enumerate(columns["inchikey14"]):
            if key not in wanted:
                continue
            by_key[key].append(
                {
                    "idx": global_start + local_index,
                    "group": group_index,
                    "local": local_index,
                    "instrument": columns["instrument_type"][local_index],
                    "prec": columns["precursor_mz"][local_index],
                    "adduct": columns["adduct"][local_index],
                    "mode_name": columns["ionization_mode"][local_index],
                    "ce_raw": columns["collision_energy_orig"][local_index],
                }
            )
        global_start += parquet.metadata.row_group(group_index).num_rows

    missing_keys = [key for key in keys if key not in by_key]
    if missing_keys:
        raise RuntimeError(f"forced keys absent from public train.parquet: {missing_keys[:8]}")

    rng_rows = np.random.default_rng(seed)
    selected_by_key: dict[str, list[dict]] = {}
    required_groups: set[int] = set()
    for key in keys:
        rows = by_key[key]
        tims = [row for row in rows if row["instrument"] == "timsTOF"]
        use = tims if tims else rows
        if len(use) > 8:
            use = list(rng_rows.choice(np.asarray(use, dtype=object), 8, replace=False))
        selected_by_key[key] = use
        required_groups.update(row["group"] for row in use)

    # Read peak lists only for row groups containing selected public queries.
    spectra: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for group_index in sorted(required_groups):
        table = parquet.read_row_group(
            group_index, columns=["ms2_mzs", "ms2_normalized_intensities"]
        )
        mz_column = table.column("ms2_mzs").combine_chunks()
        it_column = table.column("ms2_normalized_intensities").combine_chunks()
        offsets = mz_column.offsets.to_numpy()
        mz_values = mz_column.values.to_numpy(zero_copy_only=False)
        it_values = it_column.values.to_numpy(zero_copy_only=False)
        for key in keys:
            for row in selected_by_key[key]:
                if row["group"] != group_index:
                    continue
                lo, hi = int(offsets[row["local"]]), int(offsets[row["local"] + 1])
                spectra[row["idx"]] = (
                    np.asarray(mz_values[lo:hi], dtype=np.float32),
                    np.asarray(it_values[lo:hi], dtype=np.float32),
                )

    pool_mass, pool_index = load_pool(pool_dir)
    out = []
    for key in keys:
        use = selected_by_key[key]
        prec = np.asarray([row["prec"] for row in use], dtype=np.float64)
        adduct = np.asarray([row["adduct"] for row in use], dtype=object)
        neutral = neutral_mass(prec, adduct)
        finite = neutral[np.isfinite(neutral)]
        if not len(finite):
            continue
        target = float(np.median(finite))
        lo = int(np.searchsorted(pool_mass, target * (1 - 10.0 / 1e6), side="left"))
        hi = int(np.searchsorted(pool_mass, target * (1 + 10.0 / 1e6), side="right"))
        cand = np.arange(lo, hi)
        if not len(cand):
            continue
        pool_id = pool_index.get(key, -1)
        truth_hits = np.flatnonzero(cand == pool_id)
        out.append(
            {
                "key": key,
                "target": target,
                "cand": cand,
                "truth": int(truth_hits[0]) if len(truth_hits) else -1,
                "spec": [spectra[row["idx"]] for row in use],
                "prec": [float(row["prec"]) for row in use],
                "adduct": [row["adduct"] for row in use],
                "ce": [collision_energy(row["ce_raw"]) for row in use],
                "mode": [1.0 if row["mode_name"] == "positive" else -1.0 for row in use],
                "instr": [row["instrument"] for row in use],
                "idxs": [int(row["idx"]) for row in use],
            }
        )
    return out, {
        "input_train_rows": int(global_start),
        "forced_keys": len(keys),
        "output_records": len(out),
        "source_spectra": sum(len(rows) for rows in selected_by_key.values()),
        "source_row_min": min(row["idx"] for rows in selected_by_key.values() for row in rows),
        "source_row_max": max(row["idx"] for rows in selected_by_key.values() for row in rows),
        "row_groups_with_selected_spectra": sorted(required_groups),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True, help="public train.parquet")
    parser.add_argument("--split", type=Path, required=True, help="public split.pkl")
    parser.add_argument("--pool-dir", type=Path, required=True, help="public pool directory")
    parser.add_argument("--output", type=Path, default=HERE / "c2_np_recs2.public.pkl")
    parser.add_argument("--max-mols", type=int, default=400)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    output = args.output.resolve()
    if not output.is_relative_to(HERE):
        raise ValueError(f"output must be inside {HERE}")
    output.parent.mkdir(parents=True, exist_ok=True)
    records, summary = build(args.train, args.split, args.pool_dir, args.max_mols, args.seed)
    with output.open("wb") as handle:
        pickle.dump(records, handle, protocol=4)
    print(json.dumps({"output": str(output), **summary}, sort_keys=True))


if __name__ == "__main__":
    main()
