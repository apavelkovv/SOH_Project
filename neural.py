from dataclasses import dataclass

import numpy as np

HIDDEN_UNITS = 12
LEARNING_RATE = 0.015
L2 = 0.002


@dataclass
class MLP:
    mean: np.ndarray
    scale: np.ndarray
    center: float
    spread: float
    params: list[np.ndarray]

    def predict(self, features):
        weights, bias, output_weights, output_bias = self.params
        normalized = (np.atleast_2d(features) - self.mean) / self.scale
        hidden = np.tanh(normalized @ weights + bias)
        output = hidden @ output_weights + output_bias[0]
        return self.center + self.spread * output


def gradients(features, target, params, l2):
    weights, bias, output_weights, output_bias = params
    hidden = np.tanh(features @ weights + bias)
    residual = hidden @ output_weights + output_bias[0] - target
    output_delta = 2 * residual / len(target)
    hidden_delta = (
        output_delta[:, None] * output_weights[None, :] * (1 - hidden * hidden)
    )
    return [
        features.T @ hidden_delta + 2 * l2 * weights,
        hidden_delta.sum(0),
        hidden.T @ output_delta + 2 * l2 * output_weights,
        np.array([output_delta.sum()]),
    ]


def fit_mlp(
    features, target, val_features, val_target, *, epochs=300, seed=17
):
    rng = np.random.default_rng(seed)
    mean = features.mean(0)
    scale = np.maximum(features.std(0), 1e-9)
    target_mean = float(target.mean())
    target_scale = max(float(target.std()), 1e-9)
    normalized = (features - mean) / scale
    normalized_target = (target - target_mean) / target_scale
    n_features = features.shape[1]
    params = [
        rng.normal(0, 1 / np.sqrt(n_features), (n_features, HIDDEN_UNITS)),
        np.zeros(HIDDEN_UNITS),
        rng.normal(0, 1 / np.sqrt(HIDDEN_UNITS), HIDDEN_UNITS),
        np.zeros(1),
    ]
    network = MLP(mean, scale, target_mean, target_scale, params)
    first_moment = [np.zeros_like(param) for param in params]
    second_moment = [np.zeros_like(param) for param in params]
    history = []
    best_error = np.inf
    best_epoch = 0
    best_params = [param.copy() for param in params]
    for epoch in range(epochs + 1):
        train_error = float(
            np.mean(np.abs(network.predict(features) - target))
        )
        val_error = float(
            np.mean(np.abs(network.predict(val_features) - val_target))
        )
        history.append((epoch, train_error, val_error))
        if val_error < best_error:
            best_error = val_error
            best_epoch = epoch
            best_params = [param.copy() for param in params]
        if epoch == epochs:
            break

        derivatives = gradients(normalized, normalized_target, params, L2)
        for i, derivative in enumerate(derivatives):
            first_moment[i] = 0.9 * first_moment[i] + 0.1 * derivative
            second_moment[i] = (
                0.999 * second_moment[i] + 0.001 * derivative * derivative
            )
            corrected_first = first_moment[i] / (1 - 0.9 ** (epoch + 1))
            corrected_second = second_moment[i] / (1 - 0.999 ** (epoch + 1))
            params[i] -= (
                LEARNING_RATE * corrected_first
                / (np.sqrt(corrected_second) + 1e-8)
            )

    network.params = best_params
    return network, history, best_epoch
