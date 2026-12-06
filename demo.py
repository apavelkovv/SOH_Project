"""Estimate SOH from one prepared CSV charging window."""

import argparse
from pathlib import Path

import numpy as np

from experiment import clean_features, split_cells, train_models
from features import (
    CELLS, RELAXED_GAP_PERCENT, STRICT_GAP_PERCENT, feature, load_windows,
)

EXAMPLE_CELL = "B0018"
EXAMPLE_CSV = Path(__file__).resolve().parent / "data/sample_B0018.csv"
COLUMNS = ("time_s", "voltage_V", "temperature_C")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-cell", choices=CELLS, default=EXAMPLE_CELL)
    parser.add_argument("--sample", type=Path, default=EXAMPLE_CSV)
    parser.add_argument(
        "--gap-limit", type=int, default=STRICT_GAP_PERCENT,
        choices=(STRICT_GAP_PERCENT, RELAXED_GAP_PERCENT),
    )
    args = parser.parse_args()
    samples = np.genfromtxt(
        args.sample, delimiter=",", names=True, encoding="utf-8"
    )
    if not set(COLUMNS).issubset(samples.dtype.names or ()):
        parser.error(f"Required CSV columns: {', '.join(COLUMNS)}")
    window = np.column_stack([np.atleast_1d(samples[key]) for key in COLUMNS])
    predictors = feature(window, args.gap_limit)
    if predictors is None:
        print("Insufficient data")
        return

    windows, cells, reference = load_windows()
    x = clean_features(windows)
    train, val, _ = split_cells(cells, args.test_cell)
    models, _ = train_models(
        x[train], reference[train], x[val], reference[val]
    )
    soh = models["ANFIS"].predict(predictors)[0]
    print(f"ANFIS SOH: {soh:.2f}% (test cell: {args.test_cell})")


if __name__ == "__main__":
    main()
