import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.synthetic import make_front_fall, make_pickup, make_sequence
from surveillance import StreamAnalyzer, SurveillanceConfig
from zones.multi_zone import ZoneSet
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

    # ------------------------------------------------------------------
    # Chute vers la caméra : l'angle 2D du tronc reste faible, seul son
    # écrasement vertical trahit la chute.
    # ------------------------------------------------------------------
    def test_frontal_fall_detected_at_all_fps(self):
        for fps in (15, 25, 30, 60):
            ev = detect_falls(make_front_fall(fps=fps))
            self.assertEqual(len(ev), 1, fps)
            self.assertTrue(ev[0].foreshortened, fps)
            self.assertFalse(ev[0].recovered, fps)
            self.assertGreater(ev[0].hip_drop_ratio, 0.5)
            self.assertLess(abs(ev[0].t_start - 1.6), 0.6)

    def test_frontal_fall_robust_to_sway_and_camera_pitch(self):
        for kw in ({"sway_px": 15.0}, {"pitch": 0.2}, {"fall_duration": 0.9}):
            self.assertEqual(len(detect_falls(make_front_fall(**kw))), 1, kw)

    def test_frontal_fall_was_missed_by_angle_only_logic(self):
        legacy = FallConfig(use_collapse_cue=False, max_lying_leg_ratio=None)
        self.assertEqual(detect_falls(make_front_fall(), legacy), [])

    def test_frontal_fall_with_gaps_and_long_lying(self):
        seq = make_front_fall(duration=30.0)          # reste au sol 28 s
        seq.landmarks[60:64] = float("nan")
        ev = detect_falls(seq)
        self.assertEqual(len(ev), 1)
        self.assertFalse(ev[0].recovered)             # jamais « relevé » à tort

    def test_frontal_fall_then_stand_up_is_recovered(self):
        ev = detect_falls(make_front_fall(duration=8.0, stand_up_time=4.0))
        self.assertEqual(len(ev), 1)
        self.assertTrue(ev[0].recovered)
        self.assertGreater(ev[0].t_end, 4.0)

    def test_picking_up_an_object_is_not_a_fall(self):
        for lean, drop in ((70, 84), (85, 84), (85, 120)):
            seq = make_pickup(lean_deg=lean, hip_drop_px=drop)
            self.assertEqual(detect_falls(seq), [], (lean, drop))

    def test_pickup_was_a_false_alarm_without_the_leg_gate(self):
        legacy = FallConfig(use_collapse_cue=False, max_lying_leg_ratio=None)
        seq = make_pickup(lean_deg=85, hip_drop_px=120)
        self.assertEqual(len(detect_falls(seq, legacy)), 1)

    def test_walking_and_running_are_not_frontal_falls(self):
        for kind, d in (("walk", 8), ("run", 4)):
            self.assertEqual(detect_falls(make_sequence(kind, duration=d)), [], kind)

    # ------------------------------------------------------------------
    # Mode webcam : l'alerte doit rester active tant que la personne est au sol.
    # ------------------------------------------------------------------
    @staticmethod
    def _stream_flags(seq):
        an = StreamAnalyzer(seq.width, seq.height, seq.fps, ZoneSet([], []),
                            SurveillanceConfig())
        return [an.push(row, float(t)).label == "CHUTE"
                for row, t in zip(seq.landmarks, seq.timestamps)]

    def test_stream_frontal_fall_stays_active(self):
        flags = self._stream_flags(make_front_fall(duration=8.0))
        starts = sum(1 for a, b in zip([False] + flags, flags) if b and not a)
        self.assertEqual(starts, 1, "l'alerte ne doit pas clignoter")
        self.assertTrue(flags[-1])

    def test_stream_frontal_fall_clears_after_stand_up(self):
        flags = self._stream_flags(make_front_fall(duration=9.0, stand_up_time=4.5))
        self.assertTrue(any(flags))
        self.assertFalse(flags[-1])

    def test_stream_no_false_alarm_on_pickup(self):
        self.assertFalse(any(self._stream_flags(make_pickup(lean_deg=85, hip_drop_px=120))))

    def test_invalid_collapse_config(self):
        with self.assertRaises(ValueError):
            FallConfig(collapse_ratio_max=0.8, upright_ratio_min=0.6)
        with self.assertRaises(ValueError):
            FallConfig(max_lying_leg_ratio=-0.1)


if __name__ == "__main__":
    unittest.main()
