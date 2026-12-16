#!/usr/bin/env python3
"""Compare a generated c2_np_recs2 reconstruction with its retained reference."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np


def same(a, b) -> bool:
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        try:
            return np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True)
        except TypeError:
            return np.array_equal(np.asarray(a), np.asarray(b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, type(a)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    try:
        return bool(a == b)
    except (TypeError, ValueError):
        return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("generated", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    with args.generated.open("rb") as handle:
        generated = pickle.load(handle)
    with args.reference.open("rb") as handle:
        reference = pickle.load(handle)

    field_counts: dict[str, int] = {}
    first_differences = []
    total = max(len(generated), len(reference))
    keys = sorted(set().union(*(r.keys() for r in generated), *(r.keys() for r in reference)))
    for field in keys:
        exact = 0
        for index in range(min(len(generated), len(reference))):
            left = generated[index].get(field, object())
            right = reference[index].get(field, object())
            if same(left, right):
                exact += 1
            elif len(first_differences) < 12:
                first_differences.append({"record": index, "field": field})
        field_counts[field] = exact

    spectra_pairs = 0
    spectra_exact = 0
    for generated_row, reference_row in zip(generated, reference):
        for left, right in zip(generated_row.get("spec", []), reference_row.get("spec", [])):
            spectra_pairs += 1
            spectra_exact += int(same(left, right))

    result = {
        "generated_records": len(generated),
        "reference_records": len(reference),
        "record_count_equal": len(generated) == len(reference),
        "fields_exact_record_counts": field_counts,
        "spectrum_pairs_exact": spectra_exact,
        "spectrum_pairs_compared": spectra_pairs,
        "first_differences": first_differences,
        "exact_full_parity": len(generated) == len(reference)
        and all(count == len(reference) for count in field_counts.values())
        and spectra_pairs == spectra_exact,
    }
    print(json.dumps(result, sort_keys=True))
    if not result["exact_full_parity"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
