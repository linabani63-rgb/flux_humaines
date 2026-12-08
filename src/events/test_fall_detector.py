import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.synthetic import make_sequence
from events.fall_detector import FallConfig, detect_falls, fall_mask


class TestFall(unittest.TestCase):
    def test_no_false_alarm(self):
        for kind, d in (("immobile", 6), ("walk", 6), ("run", 2.6), ("bend", 6)):
            self.assertEqual(detect_falls(make_sequence(kind, duration=d)), [], kind)

    def test_fall_detected_at_all_fps(self):
        for fps in (25, 30, 60):
            ev = detect_falls(make_sequence("fall", fps=fps, duration=3.5, fall_time=1.2))
            self.assertEqual(len(ev), 1, fps)
            self.assertGreater(ev[0].hip_drop_ratio, 0.5)
            self.assertFalse(ev[0].recovered)
            self.assertLess(abs(ev[0].t_start - 1.5), 0.6)

    def test_slow_lying_down_is_not_a_fall(self):
        seq = make_sequence("fall", fall_duration=4.0, fall_profile="linear", duration=8, fall_time=1.5)
        self.assertEqual(detect_falls(seq), [])

    def test_survives_detection_gaps(self):
        seq = make_sequence("fall", duration=4, fall_time=1.2)
        seq.landmarks[40:43] = float("nan")
        self.assertEqual(len(detect_falls(seq)), 1)

    def test_mask_covers_event(self):
        seq = make_sequence("fall", duration=4, fall_time=1.2)
        m = fall_mask(detect_falls(seq), seq.timestamps)
        self.assertFalse(m[0]); self.assertTrue(m[-1])

    def test_invalid_config(self):
        with self.assertRaises(ValueError):
            FallConfig(angle_upright_deg=60, angle_down_deg=50)


if __name__ == "__main__":
    unittest.main()
