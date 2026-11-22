import unittest

import numpy as np
from scipy.optimize import check_grad

from experiment import activation, run_experiment
from features import feature, load_windows, mask
from models import fit
from neural import gradients


class ProjectTests(unittest.TestCase):
    def test_labels_and_fixed_seed_gap_cases(self):
        raw, cells, y = load_windows()
        self.assertEqual(len(raw), 624)
        self.assertEqual(set(cells), {"B0005", "B0006", "B0007", "B0018"})
        self.assertTrue(np.isfinite(y).all())
        i = np.flatnonzero(cells == "B0018")[0]
        rng = np.random.default_rng(
            np.random.SeedSequence([283, int(i), 0, 360, 30, 1])
        )
        g = mask(raw[i], "block", 30, rng)
        self.assertIsNone(feature(g, 25, True))
        self.assertIsNotNone(feature(g, 35, True))

    def test_rule_outputs_sum_to_the_forecast(self):
        rng = np.random.default_rng(16)
        x = rng.normal(size=(75, 3))
        y = 85 + 2 * x[:, 0] * x[:, 1] + x[:, 2]
        est = fit("ANFIS", x[:-1], y[:-1], premise_dims=2)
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
            self.assertLess(fold["anfis"][-1][3], fold["anfis"][0][3])
        self.assertEqual(len(rows), 16)


if __name__ == "__main__":
    unittest.main()
