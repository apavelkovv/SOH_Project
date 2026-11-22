"""Train and compare SOH estimators on real NASA charging windows."""

import argparse
from pathlib import Path

import numpy as np

from features import (
    CELLS,
    MASK_REPEATS,
    SCENARIOS,
    apply_scenario,
    feature,
    load_windows,
)
from models import GA_SEEDS, fit

MODELS = ("Linear", "Fixed", "ANFIS", "GA")
COLUMNS = ("time_s", "voltage_V", "temperature_C", "current_A")


def train(name, x, y):
    roots = GA_SEEDS if name == "GA" else (None,)
    return [fit(name, x, y, seed, premise_dims=2) for seed in roots]


def score(data, cells, y, available, use_current):
    clean = np.stack([feature(w, 25, use_current) for w in data])
    print(f"{len(data)} windows | held-out cells: {', '.join(available)}")
    feature_names = "voltage slope, temperature slope"
    if use_current:
        feature_names += ", mean current"
    print(f"Features: {feature_names}")
    header = (
        f"{'Loss':<10}{'Removed':>9}{'Gap limit':>11}{'Estimated':>13}"
        + "".join(f"{m:>10}" for m in MODELS)
    )
    print("\nMAE (SOH percentage points)\n" + header)
    folds = {}
    for cell in available:
        test = cells == cell
        folds[cell] = (
            test,
            {m: train(m, clean[~test], y[~test]) for m in MODELS},
        )
    for scenario in SCENARIOS:
        kind, rate, limit = scenario
        repeats = 1 if kind == "clean" else MASK_REPEATS
        counts, total = 0, 0
        errors = {name: [] for name in MODELS}
        for test, estimators in folds.values():
            accepted_features, truth = [], []
            for i in np.flatnonzero(test):
                for trial in range(repeats):
                    window = apply_scenario(data[i], i, trial, scenario)
                    predictors = feature(window, limit, use_current)
                    total += 1
                    if predictors is not None:
                        accepted_features.append(predictors)
                        truth.append(y[i])
            counts += len(accepted_features)
            if accepted_features:
                test_features = np.asarray(accepted_features)
                reference = np.asarray(truth)
                for name, runs in estimators.items():
                    run_errors = []
                    for estimator in runs:
                        residual = (
                            estimator.predict(test_features) - reference
                        )
                        run_errors.append(np.mean(np.abs(residual)))
                    errors[name].append(float(np.mean(run_errors)))
        pretty = [
            f"{np.mean(errors[m]):.2f}" if errors[m] else "n/a" for m in MODELS
        ]
        accepted = f"{counts}/{total}"
        print(
            f"{kind:<10}{f'{rate}%':>9}{f'{limit}%':>11}{accepted:>13}"
            + "".join(f"{v:>10}" for v in pretty)
        )


def single(sample, holdout, gap_limit, use_current):
    signals = np.genfromtxt(
        sample, delimiter=",", names=True, encoding="utf-8"
    )
    if signals.dtype.names != COLUMNS:
        raise ValueError(f"Expected CSV columns: {', '.join(COLUMNS)}")
    window = np.column_stack([np.atleast_1d(signals[k]) for k in COLUMNS])
    predictors = feature(window, gap_limit, use_current)
    if (
        predictors is None
        or not 3.85 <= window[0, 1] <= 3.90
        or np.any(window[:, 3] <= 1)
    ):
        print("Insufficient data")
        return
    raw, cells, y = load_windows()
    train_mask = cells != holdout
    train_x = np.stack(
        [feature(raw[i], 25, use_current) for i in np.flatnonzero(train_mask)]
    )
    model = train("ANFIS", train_x, y[train_mask])[0]
    soh = model.predict(predictors)[0]
    print(f"ANFIS SOH: {soh:.2f}% (trained without {holdout})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--test-cell", choices=CELLS
    )
    parser.add_argument(
        "--include-current",
        action="store_true",
        help="add mean current to rule outputs",
    )
    parser.add_argument(
        "--sample",
        type=Path,
        help="estimate a single six-minute CSV window with ANFIS",
    )
    parser.add_argument(
        "--gap-limit",
        type=int,
        choices=(25, 35),
        default=25,
        help="maximum gap in percent of the window for --sample",
    )
    args = parser.parse_args()
    if args.sample is not None:
        single(
            args.sample,
            args.test_cell or "B0018",
            args.gap_limit,
            args.include_current,
        )
        return
    data, cells, y = load_windows()
    available = (args.test_cell,) if args.test_cell else np.unique(cells)
    score(data, cells, y, available, args.include_current)


if __name__ == "__main__":
    main()
