"""Unit tests for the behavior feature extractor.

Run with:
    python src/behavior/test_feature_extractor.py -v
or:
    cd src && python -m unittest behavior.test_feature_extractor -v
"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from behavior.feature_extractor import (  # noqa: E402
    FeatureConfig,
    FeatureExtractor,
)
from dataset.landmark_extractor import FrameLandmarks  # noqa: E402


FRAME_WIDTH = 640
FRAME_HEIGHT = 480
FPS = 25.0
TORSO_PX = 0.15 * FRAME_HEIGHT  # 72 px between shoulder and hip centers.

# Minimal synthetic skeleton. Every motion joint is present so that the
# body-energy feature can be checked deterministically.
BASE_POINTS = {
    11: (0.45, 0.35),
    12: (0.55, 0.35),
    13: (0.42, 0.42),
    14: (0.58, 0.42),
    15: (0.40, 0.48),
    16: (0.60, 0.48),
    23: (0.48, 0.50),
    24: (0.52, 0.50),
    25: (0.48, 0.62),
    26: (0.52, 0.62),
    27: (0.48, 0.74),
    28: (0.52, 0.74),
}


def make_frame(dx=0.0, missing_pose=False):
    """Build a synthetic ``FrameLandmarks`` shifted by ``dx``."""

    landmarks = np.full((33, 4), np.nan, dtype=np.float32)
    mask = np.zeros(33, dtype=np.uint8)

    if missing_pose:
        return FrameLandmarks(
            landmarks=landmarks,
            mask=mask,
            pose_detected=False,
            frame_valid=False,
            n_key_joints_visible=0,
            mean_key_visibility=float("nan"),
            group_visibility={},
            group_visible_ratio={},
        )

    for index, (x, y) in BASE_POINTS.items():
        landmarks[index] = [x + dx, y, 0.0, 0.9]
        mask[index] = 1

    return FrameLandmarks(
        landmarks=landmarks,
        mask=mask,
        pose_detected=True,
        frame_valid=True,
        n_key_joints_visible=8,
        mean_key_visibility=0.9,
        group_visibility={},
        group_visible_ratio={},
    )


def feed(extractor, frames=26, dx_per_frame=0.0, missing=None):
    missing = missing or set()
    for index in range(frames):
        extractor.add_frame(
            make_frame(
                dx=dx_per_frame * index,
                missing_pose=index in missing,
            ),
            index,
            index / FPS,
            FRAME_WIDTH,
            FRAME_HEIGHT,
        )


class FeatureExtractorTest(unittest.TestCase):

    # ------------------------------------------------------------------
    # Frame-level features
    # ------------------------------------------------------------------
    def test_frame_sample_uses_hip_center_and_torso(self):
        extractor = FeatureExtractor()
        sample = extractor.add_frame(
            make_frame(),
            0,
            0.0,
            FRAME_WIDTH,
            FRAME_HEIGHT,
        )

        self.assertTrue(sample.pose_detected)
        self.assertTrue(sample.valid)
        self.assertAlmostEqual(sample.hip_x_norm, 0.5)
        self.assertAlmostEqual(sample.hip_y_norm, 0.5)
        self.assertAlmostEqual(sample.hip_x_px, 320.0, delta=1e-3)
        self.assertAlmostEqual(sample.hip_y_px, 240.0, delta=1e-3)
        self.assertAlmostEqual(
            sample.torso_length_px, TORSO_PX, delta=1e-3
        )
        self.assertAlmostEqual(
            sample.torso_angle_deg, 0.0, delta=1e-3
        )
        self.assertEqual(sample.n_key_joints_visible, 8)
        self.assertAlmostEqual(sample.mean_key_visibility, 0.9)

    def test_missing_pose_never_fabricates_coordinates(self):
        extractor = FeatureExtractor()
        sample = extractor.add_frame(
            make_frame(missing_pose=True),
            0,
            0.0,
            FRAME_WIDTH,
            FRAME_HEIGHT,
        )

        self.assertFalse(sample.pose_detected)
        self.assertFalse(sample.valid)
        self.assertIsNone(sample.hip_x_norm)
        self.assertIsNone(sample.hip_y_norm)
        self.assertIsNone(sample.hip_x_px)
        self.assertIsNone(sample.hip_y_px)
        self.assertIsNone(sample.hip_speed_px_s)
        self.assertIsNone(sample.torso_length_px)
        self.assertFalse(bool(np.any(sample.joint_valid)))

    def test_invalid_dimensions_are_rejected(self):
        extractor = FeatureExtractor()
        with self.assertRaises(ValueError):
            extractor.add_frame(make_frame(), 0, 0.0, 0, 480)

    # ------------------------------------------------------------------
    # Window features
    # ------------------------------------------------------------------
    def test_stationary_window_is_usable_and_immobile_like(self):
        extractor = FeatureExtractor()
        feed(extractor, frames=26)
        windows = extractor.build_windows(1.0)

        self.assertTrue(windows)
        for window in windows:
            self.assertTrue(window.usable)
            self.assertAlmostEqual(window.valid_ratio, 1.0)
            self.assertIsNotNone(window.hip_speed_norm)
            self.assertAlmostEqual(window.hip_speed_norm, 0.0)
            self.assertIsNotNone(window.body_energy_norm)
            self.assertAlmostEqual(window.body_energy_norm, 0.0)
            self.assertAlmostEqual(window.lower_body_energy_norm, 0.0)

    def test_walking_window_has_expected_normalized_speed(self):
        dx_per_frame = 0.002  # 32 px/s at 25 fps.
        extractor = FeatureExtractor()
        feed(extractor, frames=26, dx_per_frame=dx_per_frame)
        windows = extractor.build_windows(1.0)
        window = next(
            item
            for item in windows
            if abs(item.center_timestamp - 0.5) < 1e-9
        )

        expected_speed = dx_per_frame * FRAME_WIDTH * FPS
        self.assertAlmostEqual(
            window.hip_speed_px_s, expected_speed, places=4
        )
        self.assertAlmostEqual(
            window.hip_speed_norm,
            expected_speed / TORSO_PX,
            places=4,
        )
        self.assertAlmostEqual(
            window.body_energy_norm,
            expected_speed / TORSO_PX,
            places=4,
        )

    def test_window_centers_and_coverage(self):
        extractor = FeatureExtractor()
        feed(extractor, frames=26)
        windows = extractor.build_windows(1.0)

        centers = [window.center_timestamp for window in windows]
        self.assertEqual(
            centers,
            [0.0, 0.25, 0.5, 0.75, 1.0],
        )
        self.assertAlmostEqual(windows[0].start_timestamp, 0.0)
        self.assertAlmostEqual(windows[-1].end_timestamp, 1.0)
        for window in windows:
            self.assertLessEqual(
                window.start_timestamp, window.center_timestamp
            )
            self.assertGreaterEqual(
                window.end_timestamp, window.center_timestamp
            )

    def test_low_coverage_window_is_unusable(self):
        extractor = FeatureExtractor()
        missing = set(range(3, 26))
        feed(extractor, frames=26, missing=missing)
        windows = extractor.build_windows(1.0)

        self.assertTrue(windows)
        for window in windows:
            self.assertFalse(window.usable)
            self.assertLess(
                window.valid_ratio,
                extractor.config.min_window_valid_ratio,
            )
            self.assertTrue(window.reason)

    def test_large_gap_makes_window_unusable(self):
        extractor = FeatureExtractor()
        extractor.add_frame(
            make_frame(), 0, 0.0, FRAME_WIDTH, FRAME_HEIGHT
        )
        extractor.add_frame(
            make_frame(), 1, 1.0, FRAME_WIDTH, FRAME_HEIGHT
        )

        windows = extractor.build_windows(1.0)
        window = next(
            item
            for item in windows
            if abs(item.center_timestamp - 0.5) < 1e-9
        )

        self.assertFalse(window.usable)
        self.assertIsNone(window.hip_speed_norm)

    def test_build_windows_rejects_empty_sequence(self):
        extractor = FeatureExtractor()
        self.assertEqual(extractor.build_windows(1.0), [])
        self.assertEqual(extractor.build_windows(0.0), [])

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    def test_summary_counts_frames_and_estimates_fps(self):
        extractor = FeatureExtractor()
        feed(extractor, frames=10, missing={3, 4})
        summary = extractor.summary()

        self.assertEqual(summary.n_frames, 10)
        self.assertEqual(summary.n_pose_frames, 8)
        self.assertEqual(summary.n_valid_frames, 8)
        self.assertEqual(summary.n_no_pose_frames, 2)
        self.assertAlmostEqual(summary.valid_ratio, 0.8)
        self.assertAlmostEqual(summary.mean_key_visibility, 0.9)
        self.assertAlmostEqual(summary.duration_seconds, 0.36)
        self.assertAlmostEqual(summary.fps_estimate, 25.0)

    def test_empty_summary_is_safe(self):
        summary = FeatureExtractor().summary()
        self.assertEqual(summary.n_frames, 0)
        self.assertEqual(summary.duration_seconds, 0.0)
        self.assertIsNone(summary.fps_estimate)
        self.assertIsNone(summary.mean_key_visibility)

    # ------------------------------------------------------------------
    # Configuration
    # ------------------------------------------------------------------
    def test_configuration_validation(self):
        with self.assertRaises(ValueError):
            FeatureConfig(window_seconds=0.0)
        with self.assertRaises(ValueError):
            FeatureConfig(window_seconds=0.5, hop_seconds=1.0)
        with self.assertRaises(ValueError):
            FeatureConfig(min_window_valid_ratio=1.5)
        with self.assertRaises(ValueError):
            FeatureConfig(detection_gap_timeout=0.0)
        with self.assertRaises(ValueError):
            FeatureConfig(max_pair_gap_seconds=0.0)

    def test_estimated_frame_interval(self):
        extractor = FeatureExtractor()
        feed(extractor, frames=10)
        self.assertAlmostEqual(
            extractor.estimated_frame_interval(), 1.0 / FPS
        )

    def test_median_ignores_nan_and_none(self):
        values = [None, float("nan"), 1.0, 3.0, 2.0]
        self.assertAlmostEqual(
            FeatureExtractor._median(values), 2.0
        )
        self.assertIsNone(
            FeatureExtractor._median(
                [None, float("nan")]
            )
        )


if __name__ == "__main__":
    unittest.main()
