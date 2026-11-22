"""Train SOH models and export metrics, learning histories and figures."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from features import (
    MASK_REPEATS,
    SCENARIOS,
    apply_scenario,
    feature,
    largest_gap,
    load_windows,
)
from models import GA_SEEDS, fit, fuzzy_design, initialization
from neural import fit_mlp

ROOT = Path(__file__).resolve().parent
METHODS = ("Linear", "Fixed", "ANFIS", "GA", "MLP")
PREMISE_INPUTS = 2


def mean_absolute_error(estimators, features, reference):
    errors = [
        np.mean(np.abs(estimator.predict(features) - reference))
        for estimator in estimators
    ]
    return float(np.mean(errors))


def activation(estimator, features):
    normalized = (features - estimator.mean) / estimator.scale
    design = fuzzy_design(normalized[None, :], estimator.premises)
    weights = design.weights[0]
    coefficients = estimator.coefficients.reshape(len(weights), -1)
    outputs = estimator.ymean + estimator.yscale * (
        design.linear_inputs @ coefficients.T
    )[0]
    contributions = weights * outputs
    assert np.isclose(contributions.sum(), estimator.predict(features)[0])
    return {
        "weights": weights.tolist(),
        "outputs": outputs.tolist(),
        "contributions": contributions.tolist(),
    }


def train_models(train_features, train_soh, val_features, val_soh):
    anfis_history = []

    def record_anfis_step(estimator):
        anfis_history.append(
            [
                len(anfis_history),
                mean_absolute_error([estimator], train_features, train_soh),
                mean_absolute_error([estimator], val_features, val_soh),
                estimator.objective,
            ]
        )

    anfis = fit(
        "ANFIS",
        train_features,
        train_soh,
        premise_dims=PREMISE_INPUTS,
        on_step=record_anfis_step,
    )
    mlp, mlp_history, best_epoch = fit_mlp(
        train_features, train_soh, val_features, val_soh
    )
    fixed = fit(
        "Fixed", train_features, train_soh, premise_dims=PREMISE_INPUTS
    )
    ga_runs = [
        fit("GA", train_features, train_soh, seed, premise_dims=PREMISE_INPUTS)
        for seed in GA_SEEDS
    ]
    estimators = {
        "Linear": [fit("Linear", train_features, train_soh)],
        "Fixed": [fixed],
        "ANFIS": [anfis],
        "GA": ga_runs,
        "MLP": [mlp],
    }
    return estimators, anfis_history, mlp_history, best_epoch


def collect_examples(windows, reference, test_indices, estimators):
    positions = np.linspace(0, len(test_indices) - 1, 3, dtype=int)
    examples = []
    for index in test_indices[positions]:
        variants = []
        for scenario in SCENARIOS:
            window = apply_scenario(windows[index], index, 0, scenario)
            gap = largest_gap(window)
            features = feature(window, scenario[2], True)
            predictions = None
            rules = None

            if features is not None:
                predictions = {
                    name: float(
                        np.mean(
                            [
                                estimator.predict(features)[0]
                                for estimator in runs
                            ]
                        )
                    )
                    for name, runs in estimators.items()
                }
                rules = activation(estimators["ANFIS"][0], features)

            variants.append(
                {
                    "points": np.around(window, 8).tolist(),
                    "gap": gap,
                    "features": (
                        None if features is None else features.tolist()
                    ),
                    "predictions": predictions,
                    "rules": rules,
                }
            )
        examples.append({"soh": float(reference[index]), "variants": variants})
    return examples


def evaluate_scenario(
    windows, reference, test_indices, estimators, test_cell, val_cell, scenario
):
    kind, removed_pct, gap_limit = scenario
    repeats = 1 if kind == "clean" else MASK_REPEATS
    accepted_features = []
    accepted_soh = []
    for index in test_indices:
        for repeat in range(repeats):
            window = apply_scenario(windows[index], index, repeat, scenario)
            features = feature(window, gap_limit, True)
            if features is not None:
                accepted_features.append(features)
                accepted_soh.append(reference[index])

    row = {
        "cell": test_cell,
        "validation": val_cell,
        "kind": kind,
        "removed_pct": removed_pct,
        "gap_limit_pct": gap_limit,
        "accepted": len(accepted_features),
        "attempts": len(test_indices) * repeats,
    }
    matrix = np.asarray(accepted_features)
    truth = np.asarray(accepted_soh)
    for name, runs in estimators.items():
        row[name] = (
            mean_absolute_error(runs, matrix, truth) if len(truth) else None
        )
    return row


def summarize_scenarios(rows):
    summaries = []
    for kind, removed_pct, gap_limit in SCENARIOS:
        matching = [
            row
            for row in rows
            if (row["kind"], row["removed_pct"], row["gap_limit_pct"])
            == (kind, removed_pct, gap_limit)
        ]
        summary = {
            "accepted": sum(row["accepted"] for row in matching),
            "attempts": sum(row["attempts"] for row in matching),
        }
        for name in METHODS:
            errors = [row[name] for row in matching if row[name] is not None]
            summary[name] = float(np.mean(errors)) if errors else None
        summaries.append(summary)
    return summaries


def run_experiment():
    windows, cells, reference = load_windows()
    features = np.stack([feature(window, 25, True) for window in windows])
    ordered_cells = list(np.unique(cells))
    fold_details = {}
    rows = []
    for index, test_cell in enumerate(ordered_cells):
        val_cell = ordered_cells[(index + 1) % len(ordered_cells)]
        test_mask = cells == test_cell
        val_mask = cells == val_cell
        train_mask = ~(test_mask | val_mask)
        estimators, anfis_history, mlp_history, best_epoch = train_models(
            features[train_mask],
            reference[train_mask],
            features[val_mask],
            reference[val_mask],
        )
        test_indices = np.flatnonzero(test_mask)
        test_features = features[test_mask]
        fold_details[test_cell] = {
            "validation": val_cell,
            "training": [
                cell
                for cell in ordered_cells
                if cell not in (test_cell, val_cell)
            ],
            "n_train": int(train_mask.sum()),
            "n_val": int(val_mask.sum()),
            "n_test": int(test_mask.sum()),
            "anfis": anfis_history,
            "mlp": mlp_history,
            "best_epoch": best_epoch,
            "initial": initialization(PREMISE_INPUTS).tolist(),
            "learned": estimators["ANFIS"][0].premises.tolist(),
            "examples": collect_examples(
                windows, reference, test_indices, estimators
            ),
            "pred": {
                name: np.mean(
                    [model.predict(test_features) for model in runs], axis=0
                ).tolist()
                for name, runs in estimators.items()
            },
            "truth": reference[test_mask].tolist(),
        }
        for scenario in SCENARIOS:
            rows.append(
                evaluate_scenario(
                    windows,
                    reference,
                    test_indices,
                    estimators,
                    test_cell,
                    val_cell,
                    scenario,
                )
            )
        print(
            f"Test {test_cell}, validation {val_cell}: "
            f"ANFIS {len(anfis_history) - 1} iterations, "
            f"MLP epoch {best_epoch}"
        )

    return {"folds": fold_details, "summary": summarize_scenarios(rows)}, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    payload, rows = run_experiment()

    metrics = args.out / "training_metrics.csv"
    with metrics.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    details = args.out / "training_details.json"
    details.write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")

    from plots import create_figures

    create_figures(payload, args.out)
    print(args.out)


if __name__ == "__main__":
    main()
