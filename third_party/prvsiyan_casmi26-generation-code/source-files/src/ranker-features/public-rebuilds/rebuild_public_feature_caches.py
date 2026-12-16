#!/usr/bin/env python3
"""Regenerate c1/c2 analog and library caches from public train.parquet rows.

The full run materializes the public train spectra in memory through the copied
speclib loader, then follows gen_feats.py (c1) and val_unified.py (c2). A
--limit run is intended as a bounded sample before full cache generation.
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np

import engine2
import speclib
import unified


HERE = Path(__file__).resolve().parent
LIB_META_COLUMNS = [
    "ingest_lib",
    "inchikey14",
    "normalized_smiles",
    "molecular_formula",
    "adduct",
    "precursor_mz",
    "instrument_type",
    "ionization_mode",
    "collision_energy_orig",
]


class Library:
    def __init__(self, train_path: Path):
        data = speclib.load_flat(train_path)
        self.off = data["off"]
        self.mz = data["allmz"]
        self.it = data["allin"]
        for name in LIB_META_COLUMNS:
            setattr(self, name, data[name])
        self.nm = speclib.neutral_mass(self.precursor_mz, self.adduct)
        ok = np.isfinite(self.nm)
        self.order = np.argsort(np.where(ok, self.nm, 1e18), kind="mergesort")
        self.snm = self.nm[self.order]
        self.n_ok = int(ok.sum())

    def window(self, target: float, tol: float) -> np.ndarray:
        lo = np.searchsorted(self.snm[: self.n_ok], target - tol, "left")
        hi = np.searchsorted(self.snm[: self.n_ok], target + tol, "right")
        return self.order[lo:hi]


def representative_rows(L: Library, mask_out: np.ndarray):
    peak_counts = np.diff(L.off)
    best: dict[str, int] = {}
    keys = L.inchikey14
    for index, key in enumerate(keys):
        if mask_out[index]:
            continue
        if key and (key not in best or peak_counts[index] > peak_counts[best[key]]):
            best[key] = index
    rep = np.array(sorted(best.values()))
    neutral = L.nm[rep]
    keep = np.isfinite(neutral)
    rep, neutral = rep[keep], neutral[keep]
    key = keys[rep]
    order = np.argsort(neutral)
    return rep[order], key[order], neutral[order]


def features_c1(L: Library, records: list[dict], limit: int | None):
    np_library = L.ingest_lib == "enveda-np-examples"
    rep, rep_key, rep_mass = representative_rows(L, np_library)
    out = []
    started = time.monotonic()
    for n, record in enumerate(records):
        target = record["target"]
        excluded = np_library
        candidates = L.window(target, target * 10.0 / 1e6)
        candidates = candidates[~excluded[candidates]]
        library_scores: dict[str, float] = {}
        for mz, intensity in record["spec"]:
            qm, qp = engine2._clean(
                np.asarray(mz, np.float32), np.asarray(intensity, np.float32),
                0.002, 256, 1.0, True,
            )
            if len(qm) == 0 or len(candidates) == 0:
                continue
            scores = engine2.search(
                qm, qp, candidates, L.off, L.mz, L.it, 0.01, 0.002, 256,
                1.0, True, 1,
            )
            for candidate, score in zip(candidates, scores):
                key = L.inchikey14[candidate]
                if score > library_scores.get(key, -1.0):
                    library_scores[key] = float(score)

        low = np.searchsorted(rep_mass, target - 200.0, "left")
        high = np.searchsorted(rep_mass, target + 200.0, "right")
        analog_candidates = rep[low:high]
        analog_keys = rep_key[low:high]
        analog_scores: dict[str, float] = {}
        if len(analog_candidates):
            shifts = (target - rep_mass[low:high]).astype(np.float32)
            for mz, intensity in record["spec"]:
                qm, qp = engine2._clean(
                    np.asarray(mz, np.float32), np.asarray(intensity, np.float32),
                    0.002, 256, 1.0, True,
                )
                if len(qm) == 0:
                    continue
                scores = engine2.search_shift(
                    qm, qp, analog_candidates, L.off, L.mz, L.it, 0.01,
                    0.002, 256, 1.0, True, 1, shifts,
                )
                for candidate, key, score in zip(analog_candidates, analog_keys, scores):
                    if score > analog_scores.get(key, -1.0):
                        analog_scores[key] = float(score)
        out.append((library_scores, sorted(analog_scores.items(), key=lambda item: -item[1])[:120]))
        if n % 25 == 0:
            print(f"c1 {n + 1}/{len(records)} {time.monotonic() - started:.1f}s", flush=True)
    return out


def features_c2(L: Library, records: list[dict]):
    rep, rep_key, rep_mass = unified.build_rep(L)
    out = []
    started = time.monotonic()
    for n, record in enumerate(records):
        key = record["key"]
        library_scores = unified.lib_sim(
            L, L.mz, L.it, record["spec"], record["target"], 10.0, exclude_key=key
        )
        analog_scores = unified.analog_sim(
            L, L.mz, L.it, record["spec"], record["target"],
            rep, rep_key, rep_mass, 200.0, exclude_key=key,
        )
        out.append((library_scores, sorted(analog_scores.items(), key=lambda item: -item[1])[:80]))
        if n % 25 == 0:
            print(f"c2 {n + 1}/{len(records)} {time.monotonic() - started:.1f}s", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True, help="public train.parquet")
    parser.add_argument("--records", type=Path, default=HERE / "c2_np_recs2.public.pkl")
    parser.add_argument("--output-dir", type=Path, default=HERE / "generated")
    parser.add_argument("--modes", nargs="+", choices=["c1", "c2"], default=["c1", "c2"])
    parser.add_argument("--limit", type=int, default=None, help="generate a bounded leading sample")
    parser.add_argument("--full", action="store_true", help="generate all records; may be expensive")
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    if not output_dir.is_relative_to(HERE):
        raise ValueError(f"output directory must be inside {HERE}")
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.full and args.limit is not None:
        raise ValueError("omit --limit when using --full")
    limit = None if args.full else (args.limit if args.limit is not None else 1)
    with args.records.open("rb") as handle:
        records = pickle.load(handle)
    if limit is not None:
        if limit < 1:
            raise ValueError("--limit must be positive")
        records = records[:limit]

    started = time.monotonic()
    library = Library(args.train)
    suffix = f".sample{len(records)}" if limit is not None else ".public"
    values_by_name = {}
    if "c1" in args.modes:
        values_by_name["feat2_c1"] = features_c1(library, records, limit)
    if "c2" in args.modes:
        values_by_name["feat_c2"] = features_c2(library, records)
    paths = {name: output_dir / f"{name}{suffix}.pkl" for name in values_by_name}
    for name, values in values_by_name.items():
        with paths[name].open("wb") as handle:
            pickle.dump(values, handle, protocol=4)
    print(json.dumps({
        "rows": len(records),
        "output": {key: str(value) for key, value in paths.items()},
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }, sort_keys=True))


if __name__ == "__main__":
    main()
