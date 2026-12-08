"""Kinematic analysis for the Human Flow Analysis project (WP3).

The analyzer receives the normalized hip-center coordinates produced by
MediaPipe, converts them to pixels using the current frame resolution, and
computes position, trajectory, velocity, acceleration, direction, smoothed
velocity and restricted-zone dwell time.

All elapsed-time calculations rely on a monotonic clock. Callers may pass an
explicit timestamp (useful for unit tests); otherwise ``time.perf_counter()``
is used.

Detection gaps
--------------
If two valid samples are separated by more than ``detection_gap_timeout``
seconds, the motion reference is reset before processing the new sample. This
prevents computing velocity or acceleration across a long occlusion. The
trajectory history and any external CSV log are not cleared. The same gap
invalidates the current restricted-zone occupancy timer: a person re-detected
inside the zone starts a new dwell measurement at zero.
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Optional, Tuple


@dataclass(frozen=True)
class KinematicsState:
    """Snapshot of the kinematic measurements for one valid pose sample."""

    timestamp: float
    x_pixel: int
    y_pixel: int
    x_normalized: float
    y_normalized: float
    distance_px: Optional[float]
    velocity_px_s: Optional[float]
    velocity_m_s: Optional[float]
    acceleration_px_s2: Optional[float]
    direction: str
    average_velocity_px_s: Optional[float]
    inside_zone: bool
    dwell_time_seconds: float


class MotionAnalyzer:
    """Compute kinematics from successive hip-center positions.

    Parameters
    ----------
    max_trajectory_points:
        Maximum number of points kept for the trajectory (bounded memory).
    moving_average_window:
        Number of instantaneous velocity samples used by the moving average.
    direction_threshold_px:
        Displacement below this value is considered ``STATIONARY`` to avoid
        direction flicker caused by MediaPipe landmark jitter.
    pixels_per_meter:
        Optional calibration factor. When ``None`` or invalid, physical speed
        is unavailable. The value is never guessed.
    detection_gap_timeout:
        Maximum tolerated delay between two valid samples. A longer gap resets
        the motion reference and invalidates the zone occupancy timer.
    """

    _MIN_DELTA_TIME = 1e-6

    def __init__(
        self,
        max_trajectory_points: int = 60,
        moving_average_window: int = 5,
        direction_threshold_px: float = 5.0,
        pixels_per_meter: Optional[float] = None,
        detection_gap_timeout: float = 2.0,
    ) -> None:
        if max_trajectory_points < 1:
            raise ValueError("max_trajectory_points must be >= 1")
        if moving_average_window < 1:
            raise ValueError("moving_average_window must be >= 1")
        if direction_threshold_px < 0:
            raise ValueError("direction_threshold_px must be >= 0")
        if pixels_per_meter is not None and pixels_per_meter <= 0:
            raise ValueError("pixels_per_meter must be > 0 or None")
        if detection_gap_timeout <= 0:
            raise ValueError("detection_gap_timeout must be > 0")

        self.max_trajectory_points = max_trajectory_points
        self.moving_average_window = moving_average_window
        self.direction_threshold_px = direction_threshold_px
        self.pixels_per_meter = pixels_per_meter
        self.detection_gap_timeout = detection_gap_timeout

        # Each entry is (timestamp, x_pixel_float, y_pixel_float).
        self._trajectory: Deque[Tuple[float, float, float]] = deque(
            maxlen=max_trajectory_points
        )
        self._velocity_window: Deque[float] = deque(
            maxlen=moving_average_window
        )

        # Motion reference: last valid measurement used for derivatives.
        self._last_x_px: Optional[float] = None
        self._last_y_px: Optional[float] = None
        self._last_timestamp: Optional[float] = None
        self._last_velocity: Optional[float] = None

        # Restricted-zone occupancy.
        self._inside_zone = False
        self._dwell_start: Optional[float] = None
        self._dwell_time = 0.0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    @property
    def trajectory_points(self) -> List[Tuple[int, int]]:
        """Return the bounded trajectory history as integer pixel points."""
        return [
            (int(round(x)), int(round(y)))
            for _, x, y in self._trajectory
        ]

    @property
    def trajectory_segments(self) -> List[List[Tuple[int, int]]]:
        """Return trajectory segments split at detection gaps.

        Splitting avoids drawing a straight line across a long period during
        which the pose was not detected. The history itself is preserved.
        """
        segments: List[List[Tuple[int, int]]] = []
        current_segment: List[Tuple[int, int]] = []
        previous_timestamp: Optional[float] = None

        for timestamp, x, y in self._trajectory:
            if (
                previous_timestamp is not None
                and timestamp - previous_timestamp > self.detection_gap_timeout
            ):
                if current_segment:
                    segments.append(current_segment)
                current_segment = []

            current_segment.append((int(round(x)), int(round(y))))
            previous_timestamp = timestamp

        if current_segment:
            segments.append(current_segment)

        return segments

    def update(
        self,
        x_normalized: float,
        y_normalized: float,
        frame_width: int,
        frame_height: int,
        inside_zone: bool,
        timestamp: Optional[float] = None,
    ) -> KinematicsState:
        """Process one valid hip position and return the current state.

        The position is recorded even when the supplied timestamp is invalid,
        but no derivative is calculated in that case. Invalid timestamps never
        raise and never divide by zero.
        """
        if frame_width <= 0 or frame_height <= 0:
            raise ValueError("frame dimensions must be positive")
        if not (math.isfinite(x_normalized) and math.isfinite(y_normalized)):
            raise ValueError("normalized coordinates must be finite")

        if timestamp is None:
            timestamp = time.perf_counter()

        timestamp_valid = math.isfinite(timestamp)

        # Keep the point inside the frame and keep float precision for
        # distance calculations.
        x_px = min(max(x_normalized * frame_width, 0.0), frame_width - 1.0)
        y_px = min(max(y_normalized * frame_height, 0.0), frame_height - 1.0)
        x_pixel = int(round(x_px))
        y_pixel = int(round(y_px))

        self._trajectory.append((timestamp, x_px, y_px))

        # A long gap means tracking was lost: do not compute derivatives
        # across the gap and invalidate the previous zone occupancy.
        if (
            timestamp_valid
            and self._last_timestamp is not None
            and timestamp - self._last_timestamp > self.detection_gap_timeout
        ):
            self._reset_motion_reference()
            self._reset_occupancy()

        dwell_time = self._update_dwell(
            inside_zone,
            timestamp,
            timestamp_valid,
        )

        if not timestamp_valid:
            return self._build_state(
                timestamp=timestamp,
                x_pixel=x_pixel,
                y_pixel=y_pixel,
                x_normalized=x_normalized,
                y_normalized=y_normalized,
                distance_px=None,
                velocity_px_s=None,
                acceleration_px_s2=None,
                direction="STATIONARY",
                average_velocity=self._average_velocity(),
                inside_zone=inside_zone,
                dwell_time=dwell_time,
            )

        # First valid sample since startup or since a long detection gap.
        if self._last_timestamp is None:
            self._set_motion_reference(x_px, y_px, timestamp)
            return self._build_state(
                timestamp=timestamp,
                x_pixel=x_pixel,
                y_pixel=y_pixel,
                x_normalized=x_normalized,
                y_normalized=y_normalized,
                distance_px=None,
                velocity_px_s=None,
                acceleration_px_s2=None,
                direction="STATIONARY",
                average_velocity=self._average_velocity(),
                inside_zone=inside_zone,
                dwell_time=dwell_time,
            )

        delta_time = timestamp - self._last_timestamp

        # Duplicate or decreasing timestamps: keep the previous reference and
        # skip the derivative for this frame.
        if delta_time <= self._MIN_DELTA_TIME:
            return self._build_state(
                timestamp=timestamp,
                x_pixel=x_pixel,
                y_pixel=y_pixel,
                x_normalized=x_normalized,
                y_normalized=y_normalized,
                distance_px=None,
                velocity_px_s=None,
                acceleration_px_s2=None,
                direction="STATIONARY",
                average_velocity=self._average_velocity(),
                inside_zone=inside_zone,
                dwell_time=dwell_time,
            )

        delta_x = x_px - self._last_x_px
        delta_y = y_px - self._last_y_px
        distance_px = math.hypot(delta_x, delta_y)
        velocity_px_s = distance_px / delta_time

        acceleration_px_s2 = None
        if self._last_velocity is not None:
            acceleration_px_s2 = (
                velocity_px_s - self._last_velocity
            ) / delta_time

        direction = self._classify_direction(
            delta_x,
            delta_y,
            distance_px,
        )

        self._velocity_window.append(velocity_px_s)
        average_velocity = self._average_velocity()

        self._set_motion_reference(x_px, y_px, timestamp)
        self._last_velocity = velocity_px_s

        return self._build_state(
            timestamp=timestamp,
            x_pixel=x_pixel,
            y_pixel=y_pixel,
            x_normalized=x_normalized,
            y_normalized=y_normalized,
            distance_px=distance_px,
            velocity_px_s=velocity_px_s,
            acceleration_px_s2=acceleration_px_s2,
            direction=direction,
            average_velocity=average_velocity,
            inside_zone=inside_zone,
            dwell_time=dwell_time,
        )

    def register_missing(self, timestamp: Optional[float] = None) -> None:
        """Notify the analyzer that no valid hip position was available.

        Once the time since the last valid sample exceeds the gap timeout, the
        motion reference and the occupancy timer are invalidated. Trajectory
        history and the CSV log are preserved. This method can be called every
        frame while the pose is lost; it is idempotent after a reset.
        """
        if self._last_timestamp is None:
            return

        if timestamp is None:
            timestamp = time.perf_counter()
        if not math.isfinite(timestamp):
            return

        if timestamp - self._last_timestamp > self.detection_gap_timeout:
            self._reset_motion_reference()
            self._reset_occupancy()

    def reset(self) -> None:
        """Clear every internal reference, including the trajectory."""
        self._trajectory.clear()
        self._velocity_window.clear()
        self._reset_motion_reference()
        self._reset_occupancy()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _set_motion_reference(
        self,
        x_px: float,
        y_px: float,
        timestamp: float,
    ) -> None:
        self._last_x_px = x_px
        self._last_y_px = y_px
        self._last_timestamp = timestamp

    def _reset_motion_reference(self) -> None:
        self._last_x_px = None
        self._last_y_px = None
        self._last_timestamp = None
        self._last_velocity = None
        self._velocity_window.clear()

    def _reset_occupancy(self) -> None:
        self._inside_zone = False
        self._dwell_start = None
        self._dwell_time = 0.0

    def _update_dwell(
        self,
        inside_zone: bool,
        timestamp: float,
        timestamp_valid: bool,
    ) -> float:
        if inside_zone:
            if not self._inside_zone or self._dwell_start is None:
                # New occupancy: the timer starts at the current timestamp.
                self._dwell_start = timestamp if timestamp_valid else None
                self._dwell_time = 0.0
            elif timestamp_valid:
                self._dwell_time = max(
                    0.0,
                    timestamp - self._dwell_start,
                )
        else:
            self._reset_occupancy()

        self._inside_zone = inside_zone
        return self._dwell_time

    def _average_velocity(self) -> Optional[float]:
        if not self._velocity_window:
            return None
        return sum(self._velocity_window) / len(self._velocity_window)

    def _classify_direction(
        self,
        delta_x: float,
        delta_y: float,
        distance_px: float,
    ) -> str:
        if distance_px <= self.direction_threshold_px:
            return "STATIONARY"

        if abs(delta_x) >= abs(delta_y):
            return "RIGHT" if delta_x > 0 else "LEFT"

        # Image coordinates: y increases downwards.
        return "DOWN" if delta_y > 0 else "UP"

    def _build_state(
        self,
        timestamp: float,
        x_pixel: int,
        y_pixel: int,
        x_normalized: float,
        y_normalized: float,
        distance_px: Optional[float],
        velocity_px_s: Optional[float],
        acceleration_px_s2: Optional[float],
        direction: str,
        average_velocity: Optional[float],
        inside_zone: bool,
        dwell_time: float,
    ) -> KinematicsState:
        velocity_m_s = None
        if (
            velocity_px_s is not None
            and self.pixels_per_meter is not None
        ):
            velocity_m_s = velocity_px_s / self.pixels_per_meter

        return KinematicsState(
            timestamp=timestamp,
            x_pixel=x_pixel,
            y_pixel=y_pixel,
            x_normalized=x_normalized,
            y_normalized=y_normalized,
            distance_px=distance_px,
            velocity_px_s=velocity_px_s,
            velocity_m_s=velocity_m_s,
            acceleration_px_s2=acceleration_px_s2,
            direction=direction,
            average_velocity_px_s=average_velocity,
            inside_zone=inside_zone,
            dwell_time_seconds=dwell_time,
        )
