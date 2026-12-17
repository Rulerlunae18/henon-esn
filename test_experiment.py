"""Перевірки протоколу. Виконати: python -m unittest -v"""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
import numpy as np
from henon_esn import Protocol, Reservoir, TrainedModels, fit, henon, metrics, split
from experiment import read_table, run


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = Protocol()
        cls.x = henon(cls.p)[:, 0]
        cls.w = split(cls.x, cls.p)
        cls.r = Reservoir.create(cls.p, 0)
        cls.trained = TrainedModels(cls.w, cls.r, cls.p)

    def test_equation(self):
        np.testing.assert_allclose(self.x[:4], [0., 1., -.4, 1.076])
        np.testing.assert_allclose(self.x[2:], 1 - 1.4 * self.x[1:-1]**2 + .3*self.x[:-2],
                                   rtol=0, atol=1e-15)

    def test_split_and_alignment(self):
        w = self.w
        self.assertEqual(w.first_test_t, 1200)
        np.testing.assert_array_equal(w.warm, self.x[1000:1100])
        np.testing.assert_array_equal(w.train, self.x[1100:1200])
        np.testing.assert_array_equal(w.train_target, self.x[1101:1201])
        np.testing.assert_array_equal(w.test, self.x[1200:1300])
        np.testing.assert_array_equal(w.test_target, self.x[1201:1301])
        self.assertEqual(split(self.x, self.p, 1).start, 1301)

    def test_radius_and_seeds(self):
        self.assertAlmostEqual(max(abs(np.linalg.eigvals(self.r.w))), .9, places=11)
        np.testing.assert_array_equal(self.r.w, Reservoir.create(self.p, 0).w)
        self.assertFalse(np.array_equal(self.r.w, Reservoir.create(self.p, 1).w))

    def test_metrics(self):
        y = np.array([0., 2.])
        self.assertEqual(metrics(y, y), (1., 0.))
        self.assertEqual(metrics(y, np.ones(2)), (0., 1.))
        self.assertEqual(metrics(y, 2-y), (-3., 2.))
        with self.assertRaises(ValueError):
            metrics(np.zeros(2), y)

    def test_known_coefficients(self):
        model = self.trained.readouts["quadratic"]
        np.testing.assert_allclose(model.weights, [-1.4, .3], atol=1e-12)
        self.assertAlmostEqual(model.intercept, 1., places=12)
        yhat = self.trained.predict(self.w.test)["quadratic"]
        self.assertLess(np.max(abs(yhat - self.w.test_target)), 1e-12)

    def test_no_lookahead(self):
        # Зміни майбутніх значень не можуть змінити вже отримані прогнози.
        changed = self.x.copy()
        changed[1220:] += 1000
        altered = split(changed, self.p)
        other = TrainedModels(altered, self.r, self.p)
        original = self.trained.predict(self.w.test)
        alternative = other.predict(altered.test)
        self.assertEqual(other.mu, self.w.train.mean())
        self.assertEqual(other.sigma, self.w.train.std())
        for key in original:
            np.testing.assert_allclose(original[key][:20], alternative[key][:20],
                                       rtol=0, atol=1e-12)

    def test_state_continuity_and_reset(self):
        w = self.w
        inputs = np.r_[w.warm, w.train, w.test]
        states = self.r.states((inputs - self.trained.mu) / self.trained.sigma)
        yhat = self.trained.readouts["esn"](states[-self.p.test:])
        self.trained.predict(w.test + .2)
        np.testing.assert_allclose(self.trained.predict(w.test)["esn"], yhat, atol=1e-12)

    def test_static_is_zero_recurrence(self):
        zero = replace(self.r, w=np.zeros_like(self.r.w))
        np.testing.assert_allclose(zero.states(self.w.test), self.r.static(self.w.test))

    def test_ridge_independent_solver(self):
        # Незалежна звірка з нормальною системою рівнянь без штрафу на зсув.
        x = self.r.static(self.w.train)
        y = self.w.train_target
        augmented = np.column_stack((np.ones(len(x)), x))
        penalty = np.diag([0.] + [.1]*x.shape[1])
        beta = np.linalg.solve(augmented.T @ augmented + penalty, augmented.T @ y)
        np.testing.assert_allclose(fit(x, y, .1)(x), augmented @ beta, atol=1e-10)

    def test_output_and_noise(self):
        p = replace(self.p, runs=2, windows=2)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            rows, windows = run(out, p)
            self.assertEqual(len(windows), p.windows * 5)
            self.assertEqual(len(rows), len(p.noise_pct) * 5)
            preds = read_table(out / "predictions.csv")
            self.assertEqual(len(preds), p.runs * p.test * len(p.noise_pct))
            for pct in p.noise_pct:
                one = [r for r in preds if int(r["noise_pct"]) == pct and r["seed"] == "0"]
                z = np.random.Generator(np.random.PCG64(10000)).standard_normal(p.test)
                np.testing.assert_allclose([float(r["x_observed"]) for r in one],
                                           self.w.test + self.w.train.std() * (pct/100) * z)
                np.testing.assert_array_equal([float(r["target"]) for r in one], self.w.test_target)
                rmse = np.sqrt(np.mean([(float(r["target"]) - float(r["esn"]))**2 for r in one]))
                matched = [r for r in read_table(out / "metrics.csv")
                           if r["seed"] == "0" and r["model"] == "esn" and int(r["noise_pct"]) == pct]
                self.assertAlmostEqual(float(matched[0]["rmse"]), rmse, places=12)


if __name__ == "__main__":
    unittest.main()
