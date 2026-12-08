import sys, tempfile, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.mlp import MLP, MLPConfig, Adam, class_weights_balanced, save_model, load_model, softmax
from model.metrics import confusion_matrix, per_class_report, macro_f1, accuracy


class TestMLP(unittest.TestCase):
    def test_softmax_rows_sum_to_one(self):
        p = softmax(np.array([[1000.0, 1001.0, 999.0], [0, 0, 0]]))
        self.assertTrue(np.allclose(p.sum(axis=1), 1.0))
        self.assertTrue(np.isfinite(p).all())

    def test_gradient_check(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(12, 6)); y = rng.integers(0, 3, 12)
        m = MLP(MLPConfig(6, (5, 4), 3, dropout=0.0, l2=1e-3, seed=1))
        w = class_weights_balanced(y, 3)
        _, gW, gb = m.loss_and_grads(X, y, w, training=False)
        eps = 1e-6
        for l in range(len(m.W)):
            for (i, j) in [(0, 0), (1, 1), (2, 0)]:
                if i >= m.W[l].shape[0] or j >= m.W[l].shape[1]:
                    continue
                old = m.W[l][i, j]
                m.W[l][i, j] = old + eps; lp, _, _ = m.loss_and_grads(X, y, w, training=False)
                m.W[l][i, j] = old - eps; lm, _, _ = m.loss_and_grads(X, y, w, training=False)
                m.W[l][i, j] = old
                self.assertAlmostEqual(gW[l][i, j], (lp - lm) / (2 * eps), places=5)
            old = m.b[l][0]
            m.b[l][0] = old + eps; lp, _, _ = m.loss_and_grads(X, y, w, training=False)
            m.b[l][0] = old - eps; lm, _, _ = m.loss_and_grads(X, y, w, training=False)
            m.b[l][0] = old
            self.assertAlmostEqual(gb[l][0], (lp - lm) / (2 * eps), places=5)

    def test_learns_xor(self):
        X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]] * 20, dtype=float)
        y = np.array([0, 1, 1, 0] * 20)
        m = MLP(MLPConfig(2, (16,), 2, dropout=0.0, l2=0.0, seed=0))
        opt = Adam(m, lr=0.02)
        for _ in range(400):
            _, gW, gb = m.loss_and_grads(X, y, None, training=False)
            opt.step(gW, gb)
        self.assertEqual((m.predict(X) == y).mean(), 1.0)

    def test_save_load_roundtrip(self):
        m = MLP(MLPConfig(4, (3,), 2, seed=3))
        X = np.random.default_rng(0).normal(size=(5, 4))
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "m.npz"
            save_model(p, m, {"classes": ["a", "b"]}, extra={"norm_mean": np.zeros(4)})
            m2, meta = load_model(p)
        self.assertTrue(np.allclose(m.predict_proba(X), m2.predict_proba(X)))
        self.assertIn("norm_mean", meta)

    def test_invalid_config(self):
        with self.assertRaises(ValueError):
            MLPConfig(0)
        with self.assertRaises(ValueError):
            MLPConfig(3, dropout=1.0)

    def test_class_weights_zero_for_absent_class(self):
        w = class_weights_balanced(np.array([0, 0, 1]), 3)
        self.assertEqual(w[2], 0.0)
        self.assertGreater(w[1], w[0])


class TestMetrics(unittest.TestCase):
    def test_perfect_and_mixed(self):
        cm = confusion_matrix([0, 0, 1, 1], [0, 1, 1, 1], 2)
        self.assertEqual(cm.tolist(), [[1, 1], [0, 2]])
        self.assertAlmostEqual(accuracy(cm), 0.75)
        rep = per_class_report(cm, ["a", "b"])
        self.assertAlmostEqual(rep["a"]["recall"], 0.5)
        self.assertAlmostEqual(rep["b"]["precision"], 2 / 3)
        self.assertAlmostEqual(macro_f1(cm, ["a", "b"]), (2 / 3 + 0.8) / 2)


if __name__ == "__main__":
    unittest.main()
