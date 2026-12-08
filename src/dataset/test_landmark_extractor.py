"""Unit tests for the landmark extractor (STEP 1)."""

import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataset.landmark_extractor import (  # noqa: E402
    KEY_JOINT_GROUPS,
    NUM_COLUMNS,
    NUM_LANDMARKS,
    LandmarkExtractor,
)


def make_landmark(x, y, z, visibility=0.9):
    return SimpleNamespace(x=x, y=y, z=z, visibility=visibility)


def make_results(count=33, visibility=0.9, missing_pose=False):
    if missing_pose:
        return SimpleNamespace(pose_landmarks=None)

    landmarks = [
        make_landmark(
            x=index * 0.01,
            y=index * 0.02,
            z=index * 0.001,
            visibility=visibility,
        )
        for index in range(count)
    ]
    return SimpleNamespace(
        pose_landmarks=SimpleNamespace(landmark=landmarks)
    )


class LandmarkExtractorTest(unittest.TestCase):

    def test_extracts_all_33_landmarks(self):
        extractor = LandmarkExtractor(visibility_threshold=0.5)
        frame = extractor.extract(make_results())

        self.assertEqual(frame.landmarks.shape, (33, 4))
        self.assertEqual(frame.landmarks.dtype, np.float32)
        self.assertEqual(frame.mask.shape, (33,))
        self.assertEqual(frame.mask.dtype, np.uint8)

        self.assertTrue(frame.pose_detected)
        self.assertTrue(frame.frame_valid)
        self.assertEqual(int(frame.mask.sum()), 33)
        self.assertEqual(frame.n_key_joints_visible, 8)

        self.assertAlmostEqual(float(frame.landmarks[0, 0]), 0.0)
        self.assertAlmostEqual(float(frame.landmarks[1, 0]), 0.01)
        self.assertAlmostEqual(float(frame.landmarks[1, 1]), 0.02)
        self.assertAlmostEqual(float(frame.landmarks[1, 2]), 0.001)
        self.assertAlmostEqual(float(frame.landmarks[1, 3]), 0.9)

        for group_name in KEY_JOINT_GROUPS:
            self.assertAlmostEqual(frame.group_visibility[group_name], 0.9)
            self.assertAlmostEqual(
                frame.group_visible_ratio[group_name], 1.0
            )

    def test_missing_pose_is_stored_as_nan(self):
        extractor = LandmarkExtractor()
        frame = extractor.extract(make_results(missing_pose=True))

        self.assertFalse(frame.pose_detected)
        self.assertFalse(frame.frame_valid)
        self.assertEqual(int(frame.mask.sum()), 0)
        self.assertTrue(np.isnan(frame.landmarks).all())
        self.assertEqual(frame.landmarks.shape, (33, 4))
        self.assertEqual(frame.n_key_joints_visible, 0)
        self.assertTrue(math.isnan(frame.mean_key_visibility))

        for group_name in KEY_JOINT_GROUPS:
            self.assertTrue(
                math.isnan(frame.group_visibility[group_name])
            )
            self.assertEqual(frame.group_visible_ratio[group_name], 0.0)

    def test_low_visibility_landmark_is_masked(self):
        extractor = LandmarkExtractor(visibility_threshold=0.5)
        results = make_results()
        results.pose_landmarks.landmark[25].visibility = 0.2

        frame = extractor.extract(results)

        self.assertEqual(int(frame.mask[25]), 0)
        self.assertEqual(int(frame.mask[26]), 1)
        self.assertAlmostEqual(float(frame.landmarks[25, 0]), 0.25)
        self.assertAlmostEqual(float(frame.landmarks[25, 3]), 0.2)
        self.assertTrue(frame.frame_valid)
        self.assertEqual(frame.n_key_joints_visible, 7)
        self.assertAlmostEqual(
            frame.group_visible_ratio["knees"], 0.5
        )

        expected_mean = (7 * 0.9 + 0.2) / 8
        self.assertAlmostEqual(
            frame.mean_key_visibility, expected_mean
        )

    def test_incorrect_landmark_count_is_completed_with_nan(self):
        extractor = LandmarkExtractor()
        frame = extractor.extract(make_results(count=10))

        self.assertTrue(frame.pose_detected)
        self.assertFalse(frame.frame_valid)  # hips are missing
        self.assertEqual(int(frame.mask[:10].sum()), 10)
        self.assertEqual(int(frame.mask[10:].sum()), 0)
        self.assertTrue(np.isnan(frame.landmarks[10:, :]).all())
        self.assertEqual(frame.landmarks.shape, (33, 4))

    def test_nan_coordinate_is_masked(self):
        extractor = LandmarkExtractor()
        results = make_results()
        results.pose_landmarks.landmark[23].x = float("nan")

        frame = extractor.extract(results)

        self.assertEqual(int(frame.mask[23]), 0)
        self.assertFalse(frame.frame_valid)
        self.assertTrue(math.isnan(float(frame.landmarks[23, 0])))

    def test_missing_visibility_is_masked(self):
        extractor = LandmarkExtractor()
        results = make_results()
        results.pose_landmarks.landmark[23] = SimpleNamespace(
            x=0.1, y=0.2, z=0.0
        )

        frame = extractor.extract(results)

        self.assertEqual(int(frame.mask[23]), 0)
        self.assertFalse(frame.frame_valid)
        self.assertTrue(math.isnan(float(frame.landmarks[23, 3])))

    def test_empty_landmark_list_is_handled(self):
        extractor = LandmarkExtractor()
        results = SimpleNamespace(
            pose_landmarks=SimpleNamespace(landmark=[])
        )

        frame = extractor.extract(results)

        self.assertFalse(frame.pose_detected)
        self.assertFalse(frame.frame_valid)
        self.assertTrue(np.isnan(frame.landmarks).all())
        self.assertEqual(int(frame.mask.sum()), 0)

    def test_visibility_threshold_is_configurable(self):
        extractor = LandmarkExtractor(visibility_threshold=0.95)
        frame = extractor.extract(make_results(visibility=0.9))

        self.assertEqual(int(frame.mask.sum()), 0)
        self.assertFalse(frame.frame_valid)

    def test_poor_leg_quality_is_reported(self):
        extractor = LandmarkExtractor()
        results = make_results()
        for index in (25, 26, 27, 28):
            results.pose_landmarks.landmark[index].visibility = 0.1

        frame = extractor.extract(results)

        self.assertTrue(frame.frame_valid)
        self.assertEqual(frame.n_key_joints_visible, 4)
        self.assertAlmostEqual(
            frame.group_visible_ratio["hips"], 1.0
        )
        self.assertAlmostEqual(
            frame.group_visible_ratio["knees"], 0.0
        )
        self.assertAlmostEqual(
            frame.group_visible_ratio["ankles"], 0.0
        )


if __name__ == "__main__":
    unittest.main()
