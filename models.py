from dataclasses import dataclass
from itertools import product
from typing import NamedTuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax

from training import Standardization

RIDGE = 0.02
PREMISE_PENALTY = 0.005
INITIAL_CENTER = 0.8
INITIAL_WIDTH = 1.0
CENTER_BOUNDS = ((-2.5, -0.05), (0.05, 2.5))
LOG_WIDTH_BOUNDS = (-0.8, 0.7)
OPTIMIZER_OPTIONS = {"maxiter": 100, "ftol": 1e-10, "gtol": 1e-6}


@dataclass
class Estimator:
    inputs: Standardization
    target: Standardization
    coefficients: np.ndarray
    premises: np.ndarray | None = None
    objective: float | None = None

    def predict(self, x):
        z = self.inputs.transform(np.atleast_2d(x))
        design = (
            linear_design(z)
            if self.premises is None
            else fuzzy_design(z, self.premises).matrix
        )
        return self.target.inverse(design @ self.coefficients)


def linear_design(z):
    return np.column_stack((np.ones(len(z)), z))


def rule_indices(d):
    return np.array(list(product((0, 1), repeat=d)))


def initialization(d):
    return np.repeat(
        [-INITIAL_CENTER, INITIAL_CENTER, *([np.log(INITIAL_WIDTH)] * 2)], d
    )


def bounds(d):
    return np.array(
        [bound for bound in CENTER_BOUNDS for _ in range(d)]
        + [LOG_WIDTH_BOUNDS] * (2 * d)
    )


class RuleDesign(NamedTuple):
    matrix: np.ndarray
    weights: np.ndarray
    linear_inputs: np.ndarray
    rules: np.ndarray
    center_gradient: np.ndarray
    log_width_gradient: np.ndarray


def fuzzy_design(normalized, premises):
    premise_dims = normalized.shape[1]
    rules = rule_indices(premise_dims)
    centers, log_widths = premises.reshape(2, 2, premise_dims)
    columns = np.arange(premise_dims)

    displacement = normalized[:, None, :] - centers[rules, columns]
    inverse_variance = np.exp(-2 * log_widths[rules, columns])
    squared_distance = displacement**2 * inverse_variance
    weights = softmax(-0.5 * squared_distance.sum(axis=2), axis=1)
    augmented = linear_design(normalized)
    design = (weights[:, :, None] * augmented[:, None, :]).reshape(
        len(normalized), -1
    )
    return RuleDesign(
        design,
        weights,
        augmented,
        rules,
        displacement * inverse_variance,
        squared_distance,
    )


def profiled(normalized, target, premises, initial, gradient=False):
    design, weights, augmented, rules, center_grad, width_grad = fuzzy_design(
        normalized, premises
    )
    count = len(target)
    gram = design.T @ design / count + RIDGE * np.eye(design.shape[1])
    coefficients = np.linalg.solve(gram, design.T @ target / count)
    predicted = design @ coefficients
    residual = predicted - target
    loss = (
        residual @ residual / count
        + RIDGE * (coefficients @ coefficients)
        + PREMISE_PENALTY * np.mean((premises - initial) ** 2)
    )
    if not gradient:
        return float(loss), coefficients

    rule_outputs = augmented @ coefficients.reshape(len(rules), -1).T
    sensitivity = (
        (2 / count)
        * residual[:, None]
        * weights
        * (rule_outputs - predicted[:, None])
    )
    premise_dims = normalized.shape[1]
    derivative = np.zeros((2, 2, premise_dims))
    for dim in range(premise_dims):
        for term in range(2):
            active = rules[:, dim] == term
            derivative[0, term, dim] = np.sum(
                sensitivity[:, active] * center_grad[:, active, dim]
            )
            derivative[1, term, dim] = np.sum(
                sensitivity[:, active] * width_grad[:, active, dim]
            )
    regularization = 2 * PREMISE_PENALTY * (premises - initial) / len(premises)
    return float(loss), derivative.ravel() + regularization


def fit(model, x, y, *, on_step=None):
    inputs = Standardization.fit(x)
    target = Standardization.fit(y)
    normalized = inputs.transform(x)
    reference = target.transform(y)

    if model == "Linear":
        coefficients = np.linalg.lstsq(
            linear_design(normalized), reference, rcond=None
        )[0]
        return Estimator(inputs, target, coefficients)

    n_features = x.shape[1]
    initial = initialization(n_features)

    def estimator(premises):
        loss, coefficients = profiled(
            normalized, reference, premises, initial
        )
        return Estimator(inputs, target, coefficients, premises.copy(), loss)

    if model == "Fixed":
        return estimator(initial)
    if model != "ANFIS":
        raise ValueError(f"Unknown model: {model}")

    def objective(premises):
        return profiled(
            normalized, reference, premises, initial, gradient=True
        )

    def observe(premises):
        on_step(estimator(premises))

    if on_step is not None:
        observe(initial)
    result = minimize(
        objective,
        initial,
        jac=True,
        method="L-BFGS-B",
        bounds=bounds(n_features),
        callback=observe if on_step is not None else None,
        options=OPTIMIZER_OPTIONS,
    )
    if not np.isfinite(result.fun):
        raise RuntimeError(result.message)
    return estimator(result.x)
