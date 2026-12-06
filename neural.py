from dataclasses import dataclass

import numpy as np

from training import Standardization, ValidationProgress, mean_absolute_error

HIDDEN_UNITS = 12
LEARNING_RATE = 0.015
L2 = 0.002
MAX_EPOCHS = 300
MLP_PATIENCE = 30
INITIALIZATION_SEED = 17
ADAM_BETA1 = 0.9
ADAM_BETA2 = 0.999
ADAM_EPSILON = 1e-8


@dataclass
class MLP:
    inputs: Standardization
    target: Standardization
    params: list[np.ndarray]

    def predict(self, features):
        weights, bias, output_weights, output_bias = self.params
        normalized = self.inputs.transform(np.atleast_2d(features))
        hidden = np.tanh(normalized @ weights + bias)
        output = hidden @ output_weights + output_bias[0]
        return self.target.inverse(output)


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
    features, target, val_features, val_target, *,
    epochs=MAX_EPOCHS, seed=INITIALIZATION_SEED,
):
    rng = np.random.default_rng(seed)
    input_scaler = Standardization.fit(features)
    target_scaler = Standardization.fit(target)
    normalized = input_scaler.transform(features)
    normalized_target = target_scaler.transform(target)
    n_features = features.shape[1]
    params = [
        rng.normal(0, 1 / np.sqrt(n_features), (n_features, HIDDEN_UNITS)),
        np.zeros(HIDDEN_UNITS),
        rng.normal(0, 1 / np.sqrt(HIDDEN_UNITS), HIDDEN_UNITS),
        np.zeros(1),
    ]
    network = MLP(input_scaler, target_scaler, params)
    first_moment = [np.zeros_like(param) for param in params]
    second_moment = [np.zeros_like(param) for param in params]
    validation = ValidationProgress(MLP_PATIENCE)
    history = []
    best_error = np.inf
    best_epoch = 0
    best_params = [param.copy() for param in params]
    for epoch in range(epochs + 1):
        train_error = mean_absolute_error(network.predict(features), target)
        val_error = mean_absolute_error(
            network.predict(val_features), val_target
        )
        history.append((epoch, train_error, val_error))
        if val_error < best_error:
            best_error = val_error
            best_epoch = epoch
            best_params = [param.copy() for param in params]
        if validation.should_stop(epoch, val_error) or epoch == epochs:
            break

        derivatives = gradients(normalized, normalized_target, params, L2)
        for i, derivative in enumerate(derivatives):
            first_moment[i] = (
                ADAM_BETA1 * first_moment[i] + (1 - ADAM_BETA1) * derivative
            )
            second_moment[i] = (
                ADAM_BETA2 * second_moment[i]
                + (1 - ADAM_BETA2) * derivative ** 2
            )
            corrected_first = first_moment[i] / (
                1 - ADAM_BETA1 ** (epoch + 1)
            )
            corrected_second = second_moment[i] / (
                1 - ADAM_BETA2 ** (epoch + 1)
            )
            params[i] -= (
                LEARNING_RATE * corrected_first
                / (np.sqrt(corrected_second) + ADAM_EPSILON)
            )

    network.params = best_params
    return network, history, best_epoch
