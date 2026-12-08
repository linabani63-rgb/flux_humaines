"""Unit tests for the WP3 motion analyzer.

Run with:
    python src/kinematics/test_motion.py -v
or:
    cd src && python -m unittest kinematics.test_motion -v
"""

import sys
import unittest
from pathlib import Path

# Allow "python src/kinematics/test_motion.py" from the project root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kinematics.motion_analyzer import MotionAnalyzer  # noqa: E402


FRAME_WIDTH = 640
FRAME_HEIGHT = 480


def make_analyzer(**overrides):
    params = {
        "max_trajectory_points": 60,
        "moving_average_window": 5,
        "direction_threshold_px": 5.0,
        "pixels_per_meter": None,
        "detection_gap_timeout": 2.0,
    }
    params.update(overrides)
    return MotionAnalyzer(**params)


def step(analyzer, x, y, timestamp, inside_zone=False,
         width=FRAME_WIDTH, height=FRAME_HEIGHT):
    return analyzer.update(
        x,
        y,
        width,
        height,
        inside_zone,
        timestamp=timestamp,
    )


class MotionAnalyzerTest(unittest.TestCase):

    # ------------------------------------------------------------------
    # 1. Initial position
    # ------------------------------------------------------------------
    def test_initial_position(self):
        analyzer = make_analyzer()
        state = step(analyzer, 0.5, 0.5, timestamp=100.0)

        self.assertEqual(state.x_pixel, 320)
        self.assertEqual(state.y_pixel, 240)
        self.assertAlmostEqual(state.x_normalized, 0.5)
        self.assertAlmostEqual(state.y_normalized, 0.5)
        self.assertIsNone(state.distance_px)
        self.assertIsNone(state.velocity_px_s)
        self.assertIsNone(state.acceleration_px_s2)
        self.assertIsNone(state.velocity_m_s)
        self.assertEqual(state.direction, "STATIONARY")
        self.assertEqual(state.dwell_time_seconds, 0.0)
        self.assertEqual(analyzer.trajectory_points, [(320, 240)])

    # ------------------------------------------------------------------
    # 2. Movement to the right
    # ------------------------------------------------------------------
    def test_move_right(self):
        analyzer = make_analyzer()
        step(analyzer, 0.25, 0.5, timestamp=100.0)
        state = step(analyzer, 0.35, 0.5, timestamp=101.0)

        self.assertAlmostEqual(state.distance_px, 64.0)
        self.assertAlmostEqual(state.velocity_px_s, 64.0)
        self.assertEqual(state.direction, "RIGHT")

    # ------------------------------------------------------------------
    # 3. Movement to the left
    # ------------------------------------------------------------------
    def test_move_left(self):
        analyzer = make_analyzer()
        step(analyzer, 0.35, 0.5, timestamp=100.0)
        state = step(analyzer, 0.25, 0.5, timestamp=101.0)

        self.assertAlmostEqual(state.distance_px, 64.0)
        self.assertAlmostEqual(state.velocity_px_s, 64.0)
        self.assertEqual(state.direction, "LEFT")

    # ------------------------------------------------------------------
    # 4. Stationary person
    # ------------------------------------------------------------------
    def test_stationary_person(self):
        analyzer = make_analyzer()
        step(analyzer, 0.5, 0.5, timestamp=100.0)
        state = step(analyzer, 0.5, 0.5, timestamp=101.0)

        self.assertAlmostEqual(state.distance_px, 0.0)
        self.assertAlmostEqual(state.velocity_px_s, 0.0)
        self.assertEqual(state.direction, "STATIONARY")

    # ------------------------------------------------------------------
    # 5. Acceleration
    # ------------------------------------------------------------------
    def test_acceleration(self):
        analyzer = make_analyzer()
        step(analyzer, 0.1, 0.5, timestamp=0.0)

        first_move = step(analyzer, 0.2, 0.5, timestamp=1.0)
        self.assertAlmostEqual(first_move.velocity_px_s, 64.0)
        self.assertIsNone(first_move.acceleration_px_s2)

        second_move = step(analyzer, 0.4, 0.5, timestamp=2.0)
        self.assertAlmostEqual(second_move.velocity_px_s, 128.0)
        self.assertAlmostEqual(second_move.acceleration_px_s2, 64.0)

    # ------------------------------------------------------------------
    # 6. Moving average
    # ------------------------------------------------------------------
    def test_moving_average(self):
        analyzer = make_analyzer(moving_average_window=3)
        step(analyzer, 0.1, 0.5, timestamp=0.0, width=100, height=100)
        step(analyzer, 0.2, 0.5, timestamp=1.0, width=100, height=100)
        step(analyzer, 0.4, 0.5, timestamp=2.0, width=100, height=100)
        state = step(analyzer, 0.7, 0.5, timestamp=3.0,
                     width=100, height=100)

        # Instantaneous velocities: 10, 20 and 30 px/s -> mean = 20 px/s.
        self.assertAlmostEqual(state.velocity_px_s, 30.0)
        self.assertAlmostEqual(state.average_velocity_px_s, 20.0)

    # ------------------------------------------------------------------
    # 7. Entering the restricted zone
    # ------------------------------------------------------------------
    def test_enter_restricted_zone(self):
        analyzer = make_analyzer()
        entry = step(analyzer, 0.5, 0.5, timestamp=5.0, inside_zone=True)
        self.assertTrue(entry.inside_zone)
        self.assertEqual(entry.dwell_time_seconds, 0.0)

        # Continuous updates (1-second gaps) accumulate dwell time.
        step(analyzer, 0.5, 0.5, timestamp=6.0, inside_zone=True)
        step(analyzer, 0.5, 0.5, timestamp=7.0, inside_zone=True)

        later = step(analyzer, 0.5, 0.5, timestamp=8.0, inside_zone=True)
        self.assertTrue(later.inside_zone)
        self.assertAlmostEqual(later.dwell_time_seconds, 3.0)

    # ------------------------------------------------------------------
    # 8. Leaving the restricted zone
    # ------------------------------------------------------------------
    def test_leave_restricted_zone(self):
        analyzer = make_analyzer()
        step(analyzer, 0.5, 0.5, timestamp=5.0, inside_zone=True)
        inside = step(analyzer, 0.5, 0.5, timestamp=6.0, inside_zone=True)
        self.assertAlmostEqual(inside.dwell_time_seconds, 1.0)

        outside = step(analyzer, 0.5, 0.5, timestamp=7.0, inside_zone=False)
        self.assertFalse(outside.inside_zone)
        self.assertEqual(outside.dwell_time_seconds, 0.0)

    # ------------------------------------------------------------------
    # 9. Dwell timer resets on re-entry
    # ------------------------------------------------------------------
    def test_dwell_resets_on_reentry(self):
        analyzer = make_analyzer()
        step(analyzer, 0.5, 0.5, timestamp=0.0, inside_zone=True)
        step(analyzer, 0.5, 0.5, timestamp=2.5, inside_zone=True)
        step(analyzer, 0.5, 0.5, timestamp=3.0, inside_zone=False)
        reentry = step(analyzer, 0.5, 0.5, timestamp=10.0, inside_zone=True)
        self.assertEqual(reentry.dwell_time_seconds, 0.0)

        later = step(analyzer, 0.5, 0.5, timestamp=11.0, inside_zone=True)
        self.assertAlmostEqual(later.dwell_time_seconds, 1.0)

    # ------------------------------------------------------------------
    # 10. Invalid timestamps
    # ------------------------------------------------------------------
    def test_duplicate_timestamp_is_rejected(self):
        analyzer = make_analyzer()
        step(analyzer, 0.2, 0.5, timestamp=10.0)
        state = step(analyzer, 0.25, 0.5, timestamp=10.0)

        self.assertIsNone(state.distance_px)
        self.assertIsNone(state.velocity_px_s)
        self.assertIsNone(state.acceleration_px_s2)
        self.assertEqual(state.direction, "STATIONARY")

    def test_decreasing_timestamp_is_rejected(self):
        analyzer = make_analyzer()
        step(analyzer, 0.2, 0.5, timestamp=10.0)
        state = step(analyzer, 0.25, 0.5, timestamp=9.0)

        self.assertIsNone(state.velocity_px_s)
        self.assertIsNone(state.acceleration_px_s2)

    def test_recovery_after_invalid_timestamp(self):
        analyzer = make_analyzer()
        step(analyzer, 0.2, 0.5, timestamp=10.0)
        step(analyzer, 0.25, 0.5, timestamp=10.0)
        state = step(analyzer, 0.3, 0.5, timestamp=11.0)

        # The last valid reference was (0.2, t=10), so dx = 64 px.
        self.assertAlmostEqual(state.velocity_px_s, 64.0)
        self.assertIsNone(state.acceleration_px_s2)
        self.assertEqual(state.direction, "RIGHT")

    def test_non_finite_timestamp_is_safe(self):
        analyzer = make_analyzer()
        state = step(analyzer, 0.2, 0.5, timestamp=float("nan"))

        self.assertIsNone(state.velocity_px_s)
        self.assertIsNone(state.acceleration_px_s2)
        self.assertEqual(state.direction, "STATIONARY")

    # ------------------------------------------------------------------
    # 11. Physical speed calibration
    # ------------------------------------------------------------------
    def test_physical_speed_with_calibration(self):
        analyzer = make_analyzer(pixels_per_meter=100.0)
        step(analyzer, 0.1, 0.5, timestamp=0.0)
        state = step(analyzer, 0.2, 0.5, timestamp=1.0)

        self.assertAlmostEqual(state.velocity_px_s, 64.0)
        self.assertAlmostEqual(state.velocity_m_s, 0.64)

    def test_physical_speed_without_calibration(self):
        analyzer = make_analyzer(pixels_per_meter=None)
        step(analyzer, 0.1, 0.5, timestamp=0.0)
        state = step(analyzer, 0.2, 0.5, timestamp=1.0)

        self.assertIsNone(state.velocity_m_s)

    # ------------------------------------------------------------------
    # 12. Bounded trajectory
    # ------------------------------------------------------------------
    def test_trajectory_is_bounded(self):
        analyzer = make_analyzer(max_trajectory_points=5)
        for index in range(10):
            step(
                analyzer,
                0.1 + index * 0.01,
                0.5,
                timestamp=float(index),
            )

        self.assertEqual(len(analyzer.trajectory_points), 5)

    # ------------------------------------------------------------------
    # 13. Long detection gap
    # ------------------------------------------------------------------
    def test_long_gap_resets_motion_but_keeps_trajectory(self):
        analyzer = make_analyzer(detection_gap_timeout=2.0)
        step(analyzer, 0.1, 0.5, timestamp=0.0)
        step(analyzer, 0.2, 0.5, timestamp=1.0)

        after_gap = step(analyzer, 0.9, 0.5, timestamp=5.0)

        # No velocity/acceleration across a 4-second occlusion.
        self.assertIsNone(after_gap.distance_px)
        self.assertIsNone(after_gap.velocity_px_s)
        self.assertIsNone(after_gap.acceleration_px_s2)
        self.assertEqual(after_gap.direction, "STATIONARY")
        self.assertEqual(len(analyzer.trajectory_points), 3)

        # The next sample starts a new, valid motion reference.
        next_state = step(analyzer, 0.9, 0.5, timestamp=6.0)
        self.assertAlmostEqual(next_state.velocity_px_s, 0.0)
        self.assertAlmostEqual(next_state.distance_px, 0.0)

    def test_short_gap_still_computes_velocity(self):
        analyzer = make_analyzer(detection_gap_timeout=2.0)
        step(analyzer, 0.1, 0.5, timestamp=0.0)
        state = step(analyzer, 0.2, 0.5, timestamp=1.5)

        self.assertAlmostEqual(state.velocity_px_s, 64.0 / 1.5)
        self.assertEqual(state.direction, "RIGHT")

    # ------------------------------------------------------------------
    # 14. Detection loss invalidates dwell time
    # ------------------------------------------------------------------
    def test_missing_pose_resets_dwell_after_timeout(self):
        analyzer = make_analyzer(detection_gap_timeout=2.0)
        step(analyzer, 0.5, 0.5, timestamp=0.0, inside_zone=True)
        inside = step(analyzer, 0.5, 0.5, timestamp=2.0, inside_zone=True)
        self.assertAlmostEqual(inside.dwell_time_seconds, 2.0)

        # The person is no longer detected for 3 seconds.
        analyzer.register_missing(timestamp=5.0)

        reappeared = step(
            analyzer,
            0.5,
            0.5,
            timestamp=5.5,
            inside_zone=True,
        )
        self.assertTrue(reappeared.inside_zone)
        self.assertEqual(reappeared.dwell_time_seconds, 0.0)
        self.assertIsNone(reappeared.velocity_px_s)

        later = step(analyzer, 0.5, 0.5, timestamp=6.5, inside_zone=True)
        self.assertAlmostEqual(later.dwell_time_seconds, 1.0)

    def test_missing_pose_short_gap_keeps_dwell(self):
        analyzer = make_analyzer(detection_gap_timeout=2.0)
        step(analyzer, 0.5, 0.5, timestamp=0.0, inside_zone=True)

        # 1 second without detection is below the timeout: occupancy is
        # presumed continuous.
        analyzer.register_missing(timestamp=1.0)
        state = step(analyzer, 0.5, 0.5, timestamp=2.0, inside_zone=True)

        self.assertAlmostEqual(state.dwell_time_seconds, 2.0)

    # ------------------------------------------------------------------
    # 15. Trajectory segmentation
    # ------------------------------------------------------------------
    def test_trajectory_is_split_across_long_gap(self):
        analyzer = make_analyzer(detection_gap_timeout=2.0)
        step(analyzer, 0.1, 0.5, timestamp=0.0)
        step(analyzer, 0.2, 0.5, timestamp=1.0)
        step(analyzer, 0.8, 0.5, timestamp=10.0)

        segments = analyzer.trajectory_segments
        self.assertEqual(len(segments), 2)
        self.assertEqual(len(segments[0]), 2)
        self.assertEqual(len(segments[1]), 1)
        self.assertEqual(len(analyzer.trajectory_points), 3)


if __name__ == "__main__":
    unittest.main()
