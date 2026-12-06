from dataclasses import dataclass

import numpy as np

MIN_SCALE = 1e-10
VALIDATION_MIN_DELTA = 0.001


def mean_absolute_error(prediction, reference):
    return float(np.mean(np.abs(prediction - reference)))


@dataclass
class Standardization:
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, values):
        scale = np.std(values, axis=0)
        return cls(
            np.mean(values, axis=0), np.where(scale > MIN_SCALE, scale, 1)
        )

    def transform(self, values):
        return (values - self.mean) / self.scale

    def inverse(self, values):
        return self.mean + self.scale * values


@dataclass
class ValidationProgress:
    patience: int
    significant_best: float = float("inf")
    last_improvement: int = 0

    def should_stop(self, step, error):
        if error < self.significant_best - VALIDATION_MIN_DELTA:
            self.significant_best = error
            self.last_improvement = step
        return step - self.last_improvement >= self.patience
