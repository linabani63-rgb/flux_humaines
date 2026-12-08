import sys, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.synthetic import make_sequence
from model.sequences import (INPUT_DIM, assign_split, iter_windows, mirror, window_features)


class TestSequences(unittest.TestCase):
    def test_shape_and_finite(self):
        w = list(iter_windows(make_sequence("walk")))
        self.assertGreater(len(w), 10)
        for _, v in w:
            self.assertEqual(v.shape, (INPUT_DIM,))
            self.assertTrue(np.isfinite(v).all())

    def test_fps_invariance(self):
        a = window_features(make_sequence("walk", fps=25, noise_px=0), 1.0)
        b = window_features(make_sequence("walk", fps=60, noise_px=0), 1.0)
        self.assertLess(np.abs(a - b).max(), 0.35)

    def test_mirror_involution_and_velocity_sign(self):
        v = window_features(make_sequence("walk"), 1.0)
        self.assertTrue(np.allclose(mirror(mirror(v)), v))
        self.assertTrue(np.allclose(mirror(v)[28 - 2::28], -v[28 - 2::28]))

    def test_speed_channel_separates_behaviors(self):
        def mean_speed(kind, dur):
            v = window_features(make_sequence(kind, duration=dur), 0.5).reshape(30, 28)
            return float(np.hypot(v[:, 26], v[:, 27]).mean())
        self.assertLess(mean_speed("immobile", 3), 0.3)
        self.assertGreater(mean_speed("run", 2.6), 2 * mean_speed("walk", 3))

    def test_window_rejected_without_hips(self):
        seq = make_sequence("walk")
        seq.landmarks[:, [23, 24], 3] = 0.0
        self.assertIsNone(window_features(seq, 1.0))

    def test_split_is_deterministic_and_respects_suffix(self):
        self.assertEqual(assign_split("moi_IMG_1_test_05", "CHUTE"), "test")
        self.assertEqual(assign_split("x_val_01", "MARCHE"), "val")
        self.assertEqual(assign_split("urfd_fall-01", "CHUTE"), assign_split("urfd_fall-01", "CHUTE"))
        splits = {assign_split(f"v{i}", "MARCHE") for i in range(200)}
        self.assertEqual(splits, {"train", "val", "test"})


if __name__ == "__main__":
    unittest.main()
