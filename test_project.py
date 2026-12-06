import unittest

import numpy as np
from scipy.optimize import check_grad

from experiment import activation, run_experiment
from features import SCENARIOS, apply_scenario, feature, load_windows
from training import ValidationProgress
from models import fit
from neural import gradients


class ProjectTests(unittest.TestCase):
    def test_labels_and_fixed_seed_gap_cases(self):
        raw, cells, y = load_windows()
        self.assertEqual(len(raw), 624)
        self.assertEqual(set(cells), {"B0005", "B0006", "B0007", "B0018"})
        self.assertTrue(np.isfinite(y).all())
        i = np.flatnonzero(cells == "B0018")[0]
        strict, relaxed = SCENARIOS[-2:]
        g = apply_scenario(raw[i], i, 0, strict)
        np.testing.assert_array_equal(
            g, apply_scenario(raw[i], i, 0, relaxed)
        )
        self.assertIsNone(feature(g, strict.gap_limit))
        self.assertEqual(feature(g, relaxed.gap_limit).shape, (2,))
        recording = raw[i].copy()
        recording[:, 3] *= 2
        np.testing.assert_array_equal(
            feature(recording, strict.gap_limit),
            feature(raw[i], strict.gap_limit),
        )

    def test_rule_outputs_sum_to_the_forecast(self):
        rng = np.random.default_rng(16)
        x = rng.normal(size=(75, 2))
        y = 85 + 2 * x[:, 0] * x[:, 1]
        est = fit("ANFIS", x[:-1], y[:-1])
        a = activation(est, x[-1])
        self.assertAlmostEqual(sum(a["weights"]), 1.0)
        self.assertAlmostEqual(sum(a["contributions"]), est.predict(x[-1])[0])

    def test_mlp_gradient_against_finite_differences(self):
        rng = np.random.default_rng(4)
        z = rng.normal(size=(20, 3))
        y = rng.normal(size=20)
        shapes = [(3, 12), (12,), (12,), (1,)]
        offsets = np.r_[0, np.cumsum([int(np.prod(s)) for s in shapes])]

        def unpack(a):
            return [
                a[i:j].reshape(s)
                for i, j, s in zip(offsets[:-1], offsets[1:], shapes)
            ]

        def f(a):
            w, b, v, c = unpack(a)
            return np.mean(
                (np.tanh(z @ w + b) @ v + c[0] - y) ** 2
            ) + 0.002 * ((w * w).sum() + (v * v).sum())

        def g(a):
            return np.concatenate(
                [v.ravel() for v in gradients(z, y, unpack(a), 0.002)]
            )

        self.assertLess(
            check_grad(f, g, rng.normal(0, 0.2, offsets[-1])), 1e-6
        )

    def test_training_validation_and_test_remain_separate(self):
        payload, rows = run_experiment()
        for test, fold in payload["folds"].items():
            self.assertNotEqual(test, fold["validation"])
            self.assertNotIn(test, fold["training"])
            self.assertNotIn(fold["validation"], fold["training"])
            self.assertEqual(
                sum(fold[k] for k in ("n_train", "n_val", "n_test")), 624
            )
            self.assertEqual(
                fold["mlp"][fold["best_epoch"]][2],
                min(v[2] for v in fold["mlp"]),
            )
            self.assertEqual(
                fold["anfis"][fold["best_iteration"]][2],
                min(item[2] for item in fold["anfis"]),
            )
            self.assertLessEqual(
                fold["anfis"][-1][3], fold["anfis"][0][3]
            )
        strict = payload["summary"][2]
        self.assertEqual(strict["accepted"], 0)
        self.assertIsNone(strict["ANFIS"])
        self.assertIsNone(strict["ANFIS_p90"])
        self.assertEqual(len(rows), 16)

    def test_early_stopping_waits_after_an_improvement(self):
        monitor = ValidationProgress(patience=2)
        self.assertFalse(monitor.should_stop(0, 3.0))
        self.assertFalse(monitor.should_stop(1, 2.0))
        self.assertFalse(monitor.should_stop(2, 2.0))
        self.assertTrue(monitor.should_stop(3, 2.1))


if __name__ == "__main__":
    unittest.main()
