"""Unit tests for behavior classification and segmentation.

Run with:
    python src/events/test_event_detector.py -v
or:
    cd src && python -m unittest events.test_event_detector -v
"""

import sys
import unittest
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from behavior.feature_extractor import WindowFeatures  # noqa: E402
from events.event_detector import (  # noqa: E402
    COURSE,
    IMMOBILE,
    INCONNU,
    MARCHE,
    DetectorConfig,
    apply_hysteresis,
    classify_window,
    detect_behaviors,
    majority_filter,
)


def make_window(
    center,
    speed=0.0,
    energy=0.0,
    lower_energy=None,
    usable=True,
    valid_ratio=0.9,
    reason="",
):
    return WindowFeatures(
        center_timestamp=center,
        start_timestamp=max(0.0, center - 0.5),
        end_timestamp=center + 0.5,
        n_frames=25,
        n_valid=int(round(25 * valid_ratio)),
        valid_ratio=valid_ratio,
        mean_key_visibility=0.9,
        torso_length_px=72.0,
        hip_speed_px_s=72.0 * speed,
        hip_speed_norm=speed,
        body_energy_norm=energy,
        lower_body_energy_norm=(
            energy if lower_energy is None else lower_energy
        ),
        torso_angle_deg=0.0,
        confidence=valid_ratio,
        usable=usable,
        reason=reason,
    )


class ClassificationTest(unittest.TestCase):

    def test_immobile(self):
        window = make_window(0.0, speed=0.10, energy=0.10)
        self.assertEqual(classify_window(window, DetectorConfig()), IMMOBILE)

    def test_immobile_accepts_moderate_body_energy(self):
        # Calibration on genuine immobility clips showed that standing
        # people can still have moderate whole-body motion energy.
        window = make_window(0.0, speed=0.20, energy=0.40)
        self.assertEqual(classify_window(window, DetectorConfig()), IMMOBILE)

    def test_immobile_speed_ceiling_stays_conservative(self):
        window = make_window(0.0, speed=0.30, energy=0.40)
        self.assertEqual(classify_window(window, DetectorConfig()), INCONNU)

    def test_moderate_gesture_energy_is_not_immobile(self):
        window = make_window(0.0, speed=0.15, energy=0.60)
        self.assertEqual(classify_window(window, DetectorConfig()), INCONNU)

    def test_walking(self):
        window = make_window(0.0, speed=0.80, energy=0.80)
        self.assertEqual(classify_window(window, DetectorConfig()), MARCHE)

    def test_running(self):
        window = make_window(0.0, speed=3.00, energy=2.00)
        self.assertEqual(classify_window(window, DetectorConfig()), COURSE)

    def test_running_can_use_lower_body_energy(self):
        window = make_window(
            0.0, speed=3.00, energy=0.10, lower_energy=2.00
        )
        self.assertEqual(classify_window(window, DetectorConfig()), COURSE)

    def test_unusable_window_is_unknown(self):
        window = make_window(
            0.0,
            speed=0.0,
            energy=0.0,
            usable=False,
            valid_ratio=0.2,
            reason="Couverture insuffisante.",
        )
        self.assertEqual(classify_window(window, DetectorConfig()), INCONNU)

    def test_intermediate_motion_is_unknown(self):
        window = make_window(0.0, speed=0.32, energy=0.80)
        self.assertEqual(classify_window(window, DetectorConfig()), INCONNU)

    def test_low_speed_high_energy_is_unknown(self):
        window = make_window(0.0, speed=0.10, energy=0.80)
        self.assertEqual(classify_window(window, DetectorConfig()), INCONNU)

    def test_handwaving_like_motion_is_never_immobile(self):
        # Low hip speed but strong arm/body movement: this is handwaving
        # or another upper-body gesture, never immobility.
        window = make_window(
            0.0, speed=0.10, energy=1.20, lower_energy=0.10
        )
        label = classify_window(window, DetectorConfig())
        self.assertEqual(label, INCONNU)
        self.assertNotEqual(label, IMMOBILE)

    def test_missing_speed_is_unknown(self):
        window = replace(
            make_window(0.0, speed=0.0, energy=0.0),
            hip_speed_norm=None,
        )
        self.assertEqual(classify_window(window, DetectorConfig()), INCONNU)


class FilteringTest(unittest.TestCase):

    def test_majority_filter_removes_isolated_label(self):
        labels = [IMMOBILE, IMMOBILE, COURSE, IMMOBILE, IMMOBILE]
        self.assertEqual(
            majority_filter(labels, 3),
            [IMMOBILE] * 5,
        )

    def test_majority_filter_is_noop_for_short_sequences(self):
        labels = [IMMOBILE, COURSE]
        self.assertEqual(majority_filter(labels, 3), labels)

    def test_hysteresis_requires_consecutive_windows(self):
        labels = [IMMOBILE, MARCHE, IMMOBILE, IMMOBILE]
        self.assertEqual(
            apply_hysteresis(labels, 2),
            [IMMOBILE, IMMOBILE, IMMOBILE, IMMOBILE],
        )

    def test_hysteresis_switches_after_two_windows(self):
        labels = [IMMOBILE, MARCHE, MARCHE, IMMOBILE]
        self.assertEqual(
            apply_hysteresis(labels, 2),
            [IMMOBILE, IMMOBILE, MARCHE, MARCHE],
        )


class SegmentationTest(unittest.TestCase):

    def test_segments_cover_the_complete_video(self):
        windows = [
            make_window(index * 0.25, speed=0.1, energy=0.1)
            for index in range(41)
        ]
        segments = detect_behaviors(windows, 10.0)

        self.assertEqual(len(segments), 1)
        segment = segments[0]
        self.assertEqual(segment.behavior, IMMOBILE)
        self.assertAlmostEqual(segment.start_seconds, 0.0)
        self.assertAlmostEqual(segment.end_seconds, 10.0)
        self.assertAlmostEqual(segment.duration_seconds, 10.0)
        self.assertEqual(segment.n_windows, 41)
        self.assertAlmostEqual(
            sum(item.duration_seconds for item in segments), 10.0
        )

    def test_empty_windows_produce_one_unknown_segment(self):
        segments = detect_behaviors([], 4.0)

        self.assertEqual(len(segments), 1)
        self.assertEqual(segments[0].behavior, INCONNU)
        self.assertAlmostEqual(segments[0].start_seconds, 0.0)
        self.assertAlmostEqual(segments[0].end_seconds, 4.0)
        self.assertEqual(segments[0].confidence, 0.0)
        self.assertTrue(segments[0].notes)

    def test_short_segment_is_merged(self):
        config = DetectorConfig(
            smoothing_windows=1,
            hysteresis_windows=1,
            min_segment_seconds=0.75,
        )
        windows = []
        for index in range(16):
            behavior_speed = 3.0 if index == 8 else 0.1
            behavior_energy = 2.0 if index == 8 else 0.1
            windows.append(
                make_window(
                    index * 0.25,
                    speed=behavior_speed,
                    energy=behavior_energy,
                )
            )

        segments = detect_behaviors(windows, 4.0, config)

        self.assertEqual(len(segments), 1)
        self.assertEqual(segments[0].behavior, IMMOBILE)
        self.assertAlmostEqual(segments[0].start_seconds, 0.0)
        self.assertAlmostEqual(segments[0].end_seconds, 4.0)

    def test_transition_produces_variable_duration_segments(self):
        windows = []
        for index in range(41):
            if index < 20:
                windows.append(
                    make_window(
                        index * 0.25, speed=0.1, energy=0.1
                    )
                )
            else:
                windows.append(
                    make_window(
                        index * 0.25, speed=0.8, energy=0.8
                    )
                )

        segments = detect_behaviors(windows, 10.0)

        self.assertGreaterEqual(len(segments), 2)
        self.assertEqual(segments[0].behavior, IMMOBILE)
        self.assertEqual(segments[-1].behavior, MARCHE)
        self.assertAlmostEqual(segments[0].start_seconds, 0.0)
        self.assertAlmostEqual(segments[-1].end_seconds, 10.0)
        self.assertAlmostEqual(
            sum(item.duration_seconds for item in segments), 10.0
        )

        boundary = segments[0].end_seconds
        self.assertGreaterEqual(boundary, 4.0)
        self.assertLessEqual(boundary, 6.0)

    def test_invalid_duration_is_rejected(self):
        with self.assertRaises(ValueError):
            detect_behaviors([], 0.0)

    def test_configuration_validation(self):
        with self.assertRaises(ValueError):
            DetectorConfig(walk_speed_enter=0.2)
        with self.assertRaises(ValueError):
            DetectorConfig(run_speed_enter=0.3)
        with self.assertRaises(ValueError):
            DetectorConfig(smoothing_windows=0)
        with self.assertRaises(ValueError):
            DetectorConfig(hysteresis_windows=0)
        with self.assertRaises(ValueError):
            DetectorConfig(min_segment_seconds=-1.0)

    def test_french_notes_are_generated(self):
        windows = [
            make_window(index * 0.25, speed=0.1, energy=0.1)
            for index in range(8)
        ]
        segment = detect_behaviors(windows, 2.0)[0]
        self.assertIn("Mouvement", segment.notes)


if __name__ == "__main__":
    unittest.main()
