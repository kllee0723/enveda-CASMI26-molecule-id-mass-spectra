#!/usr/bin/env python3
"""Regenerate c2_fragscores from public query records and candidate-pool SMILES."""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np

import engine2
import fragscore


HERE = Path(__file__).resolve().parent


def build(records: list[dict], pool_dir: Path) -> list[np.ndarray]:
    with (pool_dir / "pool_meta.pkl").open("rb") as handle:
        pool = pickle.load(handle)
    smiles = pool["smiles"]
    out: list[np.ndarray] = []
    started = time.monotonic()
    for index, record in enumerate(records):
        candidates = record["cand"]
        fragments = [fragscore.fragment_masses(smiles[candidate]) for candidate in candidates]
        peaks = [
            engine2._clean(
                np.asarray(mz, np.float32), np.asarray(intensity, np.float32),
                0.002, 256, 1.0, False,
            )
            for mz, intensity in record["spec"]
        ]
        mode = float(np.mean(record["mode"]))
        scores = np.zeros(len(candidates))
        for candidate_index, fragments_for_candidate in enumerate(fragments):
            scores[candidate_index] = max(
                (fragscore.explain_score(fragments_for_candidate, mz, intensity, mode=mode)
                 for mz, intensity in peaks),
                default=0.0,
            )
        out.append(scores)
        if index % 25 == 0:
            print(f"frags {index + 1}/{len(records)} {time.monotonic() - started:.1f}s", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", type=Path, default=HERE / "c2_np_recs2.public.pkl")
    parser.add_argument("--pool-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=HERE / "c2_fragscores.public.pkl")
    parser.add_argument("--limit", type=int, default=1, help="bounded prefix; defaults to one row")
    parser.add_argument("--full", action="store_true", help="generate all records")
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(HERE):
        raise ValueError(f"output must be inside {HERE}")
    with args.records.open("rb") as handle:
        records = pickle.load(handle)
    if args.full:
        if args.limit != 1:
            raise ValueError("omit --limit when using --full")
    else:
        if args.limit < 1:
            raise ValueError("--limit must be positive")
        records = records[: args.limit]
    scores = build(records, args.pool_dir)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as handle:
        pickle.dump(scores, handle, protocol=4)
    print(json.dumps({"rows": len(scores), "output": str(output)}, sort_keys=True))


if __name__ == "__main__":
    main()
