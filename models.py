from dataclasses import dataclass
from itertools import product
from typing import NamedTuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax

RIDGE = 0.02
PREMISE_PENALTY = 0.005
GA_SEEDS = (13, 29, 47)


@dataclass
class Estimator:
    mean: np.ndarray
    scale: np.ndarray
    ymean: float
    yscale: float
    coefficients: np.ndarray
    premises: np.ndarray | None = None
    objective: float | None = None

    def predict(self, x):
        z = (
            np.atleast_2d(np.asarray(x, dtype=float)) - self.mean
        ) / self.scale
        design = (
            linear_design(z)
            if self.premises is None
            else fuzzy_design(z, self.premises).matrix
        )
        return self.ymean + self.yscale * (design @ self.coefficients)


def linear_design(z):
    return np.column_stack((np.ones(len(z)), z))


def rule_indices(d):
    return np.array(list(product((0, 1), repeat=d)))


def initialization(d):
    return np.array([[-0.8] * d, [0.8] * d, [0.0] * d, [0.0] * d]).ravel()


def bounds(d):
    return np.array(
        [(-2.5, -0.05)] * d + [(0.05, 2.5)] * d + [(-0.8, 0.7)] * (2 * d)
    )


class RuleDesign(NamedTuple):
    matrix: np.ndarray
    weights: np.ndarray
    linear_inputs: np.ndarray
    rules: np.ndarray
    center_gradient: np.ndarray
    log_width_gradient: np.ndarray


def fuzzy_design(normalized, premises):
    premise_dims = len(premises) // 4
    rules = rule_indices(premise_dims)
    centers, log_widths = premises.reshape(2, 2, premise_dims)
    columns = np.arange(premise_dims)

    displacement = normalized[:, None, :premise_dims] - centers[rules, columns]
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

    # At the least-squares solution, the derivative through b cancels.
    rule_outputs = augmented @ coefficients.reshape(len(rules), -1).T
    sensitivity = (
        (2 / count)
        * residual[:, None]
        * weights
        * (rule_outputs - predicted[:, None])
    )
    premise_dims = len(premises) // 4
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


def genetic(
    features, target, initial, limits, seed, generations=24, population=18
):
    rng = np.random.default_rng(seed)
    lower, upper = limits.T
    pool = np.clip(
        initial + rng.normal(0, 0.40, (population, len(initial))),
        lower,
        upper,
    )
    pool[0] = initial
    scores = np.array([
        profiled(features, target, member, initial)[0] for member in pool
    ])
    children_count = population - 2

    for generation in range(generations):
        elite_indices = scores.argsort()[:2]
        tournaments = rng.integers(0, population, (children_count, 2, 3))
        winning_slots = scores[tournaments].argmin(axis=2, keepdims=True)
        parents = np.take_along_axis(tournaments, winning_slots, axis=2)
        first_parent = pool[parents[:, 0, 0]]
        second_parent = pool[parents[:, 1, 0]]
        mix = rng.uniform(-0.15, 1.15, first_parent.shape)
        children = mix * first_parent + (1 - mix) * second_parent

        mutation = rng.random(children.shape) < 0.25
        mutation_scale = 0.30 * (1 - 0.7 * generation / generations)
        children += mutation * rng.normal(0, mutation_scale, children.shape)
        children = np.clip(children, lower, upper)
        child_scores = np.array([
            profiled(features, target, member, initial)[0]
            for member in children
        ])
        pool = np.vstack((pool[elite_indices], children))
        scores = np.r_[scores[elite_indices], child_scores]

    return pool[scores.argmin()]


def fit(model, x, y, seed=None, *, premise_dims=None, on_step=None):
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale = np.where(scale > 1e-10, scale, 1.0)
    target_mean = float(np.mean(y))
    target_scale = float(np.std(y)) or 1.0
    features = (x - mean) / scale
    target = (y - target_mean) / target_scale

    if model == "Linear":
        coefficients = np.linalg.lstsq(
            linear_design(features), target, rcond=None
        )[0]
        return Estimator(mean, scale, target_mean, target_scale, coefficients)

    n_rule_inputs = x.shape[1] if premise_dims is None else premise_dims
    if not 1 <= n_rule_inputs <= x.shape[1]:
        raise ValueError("Invalid number of premise inputs")
    initial = initialization(n_rule_inputs)
    limits = bounds(n_rule_inputs)

    if model == "Fixed":
        premises = initial
    elif model == "ANFIS":

        def observe(premises):
            loss, coefficients = profiled(features, target, premises, initial)
            on_step(Estimator(
                mean, scale, target_mean, target_scale, coefficients,
                premises.copy(), loss,
            ))

        def objective(premises):
            return profiled(
                features, target, premises, initial, gradient=True
            )

        if on_step is not None:
            observe(initial)
        result = minimize(
            objective,
            initial,
            jac=True,
            method="L-BFGS-B",
            bounds=limits,
            callback=observe if on_step is not None else None,
            options={"maxiter": 100, "ftol": 1e-10, "gtol": 1e-6},
        )
        if not np.isfinite(result.fun):
            raise RuntimeError(result.message)
        premises = result.x
    elif model == "GA":
        premises = genetic(features, target, initial, limits, seed)
    else:
        raise ValueError(f"Unknown model: {model}")

    loss, coefficients = profiled(features, target, premises, initial)
    initial_loss, _ = profiled(features, target, initial, initial)
    if loss > initial_loss + 1e-10:
        raise RuntimeError(
            "Training objective worsened relative to initialization"
        )
    return Estimator(
        mean, scale, target_mean, target_scale, coefficients, premises, loss
    )
