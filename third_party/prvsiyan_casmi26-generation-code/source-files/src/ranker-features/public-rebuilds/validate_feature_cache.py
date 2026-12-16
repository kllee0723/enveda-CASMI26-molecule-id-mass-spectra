#!/usr/bin/env python3
"""Compare a generated feature cache prefix or full cache to a retained reference."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np


def exact(a, b) -> bool:
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        try:
            return bool(np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True))
        except TypeError:
            return bool(np.array_equal(np.asarray(a), np.asarray(b)))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(exact(a[key], b[key]) for key in a)
    if isinstance(a, (list, tuple)) and isinstance(b, type(a)):
        return len(a) == len(b) and all(exact(x, y) for x, y in zip(a, b))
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
    if len(generated) > len(reference):
        raise ValueError("generated cache is longer than the retained reference")

    row_exact = [exact(a, b) for a, b in zip(generated, reference)]
    library_entries = sum(len(row[0]) for row in generated)
    analog_items = sum(len(row[1]) for row in generated)
    result = {
        "generated_rows": len(generated),
        "reference_rows": len(reference),
        "compared_reference_prefix": len(generated),
        "exact_rows": sum(row_exact),
        "first_nonexact_rows": [i for i, value in enumerate(row_exact) if not value][:12],
        "generated_library_entries": library_entries,
        "generated_analog_items": analog_items,
        "exact_prefix_parity": len(generated) > 0 and all(row_exact)
        and (len(generated) == len(reference) or len(generated) < len(reference)),
    }
    print(json.dumps(result, sort_keys=True))
    if not all(row_exact):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
