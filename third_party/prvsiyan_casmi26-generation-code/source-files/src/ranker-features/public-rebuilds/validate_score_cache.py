#!/usr/bin/env python3
"""Compare generated numeric score vectors with a retained reference prefix."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np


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
        raise ValueError("generated cache is longer than the reference")
    diffs = []
    exact = 0
    for left, right in zip(generated, reference):
        left, right = np.asarray(left), np.asarray(right)
        if left.shape != right.shape:
            diffs.append(float("inf"))
            continue
        delta = np.abs(left.astype(np.float64) - right.astype(np.float64))
        diffs.append(float(delta.max()) if delta.size else 0.0)
        exact += int(np.array_equal(left, right))
    result = {
        "generated_rows": len(generated),
        "reference_rows": len(reference),
        "exact_rows": exact,
        "max_abs_difference": max(diffs, default=None),
        "first_nonexact_rows": [i for i, delta in enumerate(diffs) if delta != 0][:12],
        "exact_prefix_parity": len(generated) > 0 and exact == len(generated),
    }
    print(json.dumps(result, sort_keys=True))
    if exact != len(generated):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
