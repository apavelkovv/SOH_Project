"""Train and evaluate the SOH models on six-minute NASA windows."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from features import (
    DATASET, SCENARIOS, STRICT_GAP_PERCENT, apply_scenario, feature,
    largest_gap, load_windows,
)
from models import fit, fuzzy_design, initialization
from neural import fit_mlp
from training import ValidationProgress, mean_absolute_error

ROOT = Path(__file__).resolve().parent
MODEL_LABELS = {
    "Linear": "Линейная регрессия",
    "Fixed": "Сугено, фикс. функции",
    "ANFIS": "ANFIS",
    "MLP": "MLP",
}
ANFIS_PATIENCE = 8
ERROR_PERCENTILE = 90


def activation(estimator, features):
    normalized = estimator.inputs.transform(features)
    design = fuzzy_design(normalized[None, :], estimator.premises)
    weights = design.weights[0]
    coefficients = estimator.coefficients.reshape(len(weights), -1)
    outputs = estimator.target.inverse(
        (design.linear_inputs @ coefficients.T)[0]
    )
    return {
        "weights": weights.tolist(),
        "outputs": outputs.tolist(),
        "contributions": (weights * outputs).tolist(),
    }


def train_models(train_x, train_y, val_x, val_y):
    states = []
    anfis_history = []
    progress = ValidationProgress(ANFIS_PATIENCE)

    def observe(estimator):
        step = len(states)
        val_error = mean_absolute_error(estimator.predict(val_x), val_y)
        states.append(estimator)
        anfis_history.append((
            step, mean_absolute_error(estimator.predict(train_x), train_y),
            val_error, estimator.objective,
        ))
        if progress.should_stop(step, val_error):
            raise StopIteration

    fit("ANFIS", train_x, train_y, on_step=observe)
    best_iteration = min(
        range(len(states)), key=lambda index: anfis_history[index][2]
    )
    mlp, mlp_history, best_epoch = fit_mlp(train_x, train_y, val_x, val_y)
    estimators = {
        "Linear": fit("Linear", train_x, train_y),
        "Fixed": fit("Fixed", train_x, train_y),
        "ANFIS": states[best_iteration],
        "MLP": mlp,
    }
    details = {
        "anfis": anfis_history,
        "mlp": mlp_history,
        "best_iteration": best_iteration,
        "best_epoch": best_epoch,
    }
    return estimators, details


def split_cells(cells, test_cell):
    ordered = list(np.unique(cells))
    val_cell = ordered[(ordered.index(test_cell) + 1) % len(ordered)]
    test = cells == test_cell
    validation = cells == val_cell
    return ~(test | validation), validation, test


def clean_features(windows):
    features = [feature(window, STRICT_GAP_PERCENT) for window in windows]
    if any(values is None for values in features):
        raise ValueError("A clean window failed the feature checks")
    return np.stack(features)


def collect_example(windows, reference, index, estimators):
    variants = []
    for scenario in SCENARIOS:
        window = apply_scenario(windows[index], index, 0, scenario)
        features = feature(window, scenario.gap_limit)
        variants.append({
            "kind": scenario.kind,
            "gap_limit_pct": scenario.gap_limit,
            "points": window[:, :3].tolist(),
            "gap": largest_gap(window),
            "features": None if features is None else features.tolist(),
            "predictions": None if features is None else {
                name: float(estimator.predict(features)[0])
                for name, estimator in estimators.items()
            },
            "rules": None if features is None else activation(
                estimators["ANFIS"], features
            ),
        })
    return {"soh": float(reference[index]), "variants": variants}


def evaluate_scenario(windows, clean, reference, indices, models, scenario):
    accepted, original, truth = [], [], []
    for index in indices:
        for repeat in range(scenario.repeats):
            window = apply_scenario(windows[index], index, repeat, scenario)
            features = feature(window, scenario.gap_limit)
            if features is not None:
                accepted.append(features)
                original.append(clean[index])
                truth.append(reference[index])

    row = {
        "kind": scenario.kind,
        "removed_pct": scenario.removed_pct,
        "gap_limit_pct": scenario.gap_limit,
        "accepted": len(accepted),
        "attempts": len(indices) * scenario.repeats,
    }
    for name, estimator in models.items():
        errors = (
            np.abs(estimator.predict(accepted) - truth) if accepted else []
        )
        row[name] = float(np.mean(errors)) if accepted else None
        row[f"{name}_p90"] = (
            float(np.percentile(errors, ERROR_PERCENTILE))
            if accepted else None
        )
        row[f"{name}_matched_clean"] = (
            mean_absolute_error(estimator.predict(original), truth)
            if accepted else None
        )
    return row


def summarize_scenarios(rows):
    summaries = []
    for scenario in SCENARIOS:
        matching = [
            row for row in rows
            if (row["kind"], row["removed_pct"], row["gap_limit_pct"])
            == tuple(scenario)
        ]
        summary = {
            "kind": scenario.kind,
            "removed_pct": scenario.removed_pct,
            "gap_limit_pct": scenario.gap_limit,
            "accepted": sum(row["accepted"] for row in matching),
            "attempts": sum(row["attempts"] for row in matching),
        }
        for name in MODEL_LABELS:
            for column in (name, f"{name}_p90", f"{name}_matched_clean"):
                values = [
                    row[column] for row in matching if row[column] is not None
                ]
                summary[column] = float(np.mean(values)) if values else None
        summaries.append(summary)
    return summaries


def run_experiment(dataset=DATASET):
    windows, cells, reference = load_windows(dataset)
    features = clean_features(windows)
    folds, rows = {}, []
    for cell in np.unique(cells):
        train, validation, test = split_cells(cells, cell)
        estimators, training = train_models(
            features[train], reference[train],
            features[validation], reference[validation],
        )
        model = estimators["ANFIS"]
        indices = np.flatnonzero(test)
        folds[cell] = {
            "training": np.unique(cells[train]).tolist(),
            "validation": cells[validation][0],
            "n_train": int(train.sum()),
            "n_val": int(validation.sum()),
            "n_test": int(test.sum()),
            **training,
            "initial": initialization(features.shape[1]).tolist(),
            "learned": model.premises.tolist(),
            "coefficients": model.coefficients.tolist(),
            "feature_mean": model.inputs.mean.tolist(),
            "feature_scale": model.inputs.scale.tolist(),
            "soh_mean": float(model.target.mean),
            "soh_scale": float(model.target.scale),
            "example": collect_example(
                windows, reference, indices[0], estimators
            ),
            "pred": {
                name: estimator.predict(features[test]).tolist()
                for name, estimator in estimators.items()
            },
            "truth": reference[test].tolist(),
        }
        for scenario in SCENARIOS:
            row = evaluate_scenario(
                windows, features, reference, indices, estimators, scenario
            )
            rows.append({"cell": cell, **row})
        print(
            f"{cell}: ANFIS {training['best_iteration']}/"
            f"{len(training['anfis']) - 1}, MLP {training['best_epoch']}/"
            f"{len(training['mlp']) - 1} (selected / completed)"
        )

    return {"folds": folds, "summary": summarize_scenarios(rows)}, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--dataset", type=Path, default=DATASET)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    details, rows = run_experiment(args.dataset)

    with (args.out / "training_metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "training_details.json").write_text(
        json.dumps(details, allow_nan=False, indent=2), encoding="utf-8"
    )

    from plots import create_figures

    create_figures(details, MODEL_LABELS, args.out)
    print(args.out)


if __name__ == "__main__":
    main()
