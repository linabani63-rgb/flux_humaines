"""Frame-level and sliding-window features for offline behavior analysis.

This module consumes the per-frame output of
``dataset.landmark_extractor``. It does not read videos or run MediaPipe.

All pixel coordinates are derived from the normalized MediaPipe landmarks
using the current frame size. Missing landmarks stay ``NaN`` and are never
fabricated. Hip kinematics are delegated to the existing WP3
``MotionAnalyzer`` so that detection-gap handling is not duplicated.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from dataset.landmark_extractor import FrameLandmarks
from kinematics.motion_analyzer import KinematicsState, MotionAnalyzer


NUM_LANDMARKS = 33

# Joints used for the motion-energy feature. Wrists and elbows are included
# because they contribute to overall body movement even when hips are stable.
MOTION_JOINT_INDICES: Tuple[int, ...] = (
    11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28,
)
LOWER_BODY_MOTION_INDICES: Tuple[int, ...] = (25, 26, 27, 28)

MOTION_INDEX_MAP = {
    landmark: position
    for position, landmark in enumerate(MOTION_JOINT_INDICES)
}
LOWER_POSITIONS: Tuple[int, ...] = tuple(
    MOTION_INDEX_MAP[index] for index in LOWER_BODY_MOTION_INDICES
)
ALL_POSITIONS: Tuple[int, ...] = tuple(
    range(len(MOTION_JOINT_INDICES))
)


@dataclass(frozen=True)
class FeatureConfig:
    """Configuration for frame and window feature extraction."""

    window_seconds: float = 1.0
    hop_seconds: float = 0.25
    min_window_valid_ratio: float = 0.60
    detection_gap_timeout: float = 0.50
    max_pair_gap_seconds: float = 0.30
    min_torso_length_px: float = 5.0

    def __post_init__(self) -> None:
        if self.window_seconds <= 0:
            raise ValueError("window_seconds must be > 0")
        if self.hop_seconds <= 0:
            raise ValueError("hop_seconds must be > 0")
        if self.hop_seconds > self.window_seconds:
            raise ValueError("hop_seconds must be <= window_seconds")
        if not 0.0 <= self.min_window_valid_ratio <= 1.0:
            raise ValueError(
                "min_window_valid_ratio must be between 0 and 1"
            )
        if self.detection_gap_timeout <= 0:
            raise ValueError("detection_gap_timeout must be > 0")
        if self.max_pair_gap_seconds <= 0:
            raise ValueError("max_pair_gap_seconds must be > 0")
        if self.min_torso_length_px <= 0:
            raise ValueError("min_torso_length_px must be > 0")


@dataclass
class FrameSample:
    """Features and raw positions for one video frame."""

    frame_index: int
    timestamp: float
    pose_detected: bool
    valid: bool
    hip_x_norm: Optional[float]
    hip_y_norm: Optional[float]
    hip_x_px: Optional[float]
    hip_y_px: Optional[float]
    hip_speed_px_s: Optional[float]
    hip_average_speed_px_s: Optional[float]
    hip_acceleration_px_s2: Optional[float]
    hip_direction: str
    torso_length_px: Optional[float]
    torso_angle_deg: Optional[float]
    joint_positions_px: np.ndarray
    joint_valid: np.ndarray
    n_key_joints_visible: int
    mean_key_visibility: Optional[float]


@dataclass(frozen=True)
class WindowFeatures:
    """Robust features computed over one sliding temporal window."""

    center_timestamp: float
    start_timestamp: float
    end_timestamp: float
    n_frames: int
    n_valid: int
    valid_ratio: float
    mean_key_visibility: Optional[float]
    torso_length_px: Optional[float]
    hip_speed_px_s: Optional[float]
    hip_speed_norm: Optional[float]
    body_energy_norm: Optional[float]
    lower_body_energy_norm: Optional[float]
    torso_angle_deg: Optional[float]
    confidence: float
    usable: bool
    reason: str = ""


@dataclass(frozen=True)
class FeatureSummary:
    """Aggregate information over the whole analyzed sequence."""

    n_frames: int
    n_pose_frames: int
    n_valid_frames: int
    n_no_pose_frames: int
    valid_ratio: float
    mean_key_visibility: Optional[float]
    duration_seconds: float
    fps_estimate: Optional[float]


class FeatureExtractor:
    """Accumulate frame samples and compute sliding-window features."""

    def __init__(self, config: Optional[FeatureConfig] = None) -> None:
        self.config = config or FeatureConfig()
        self.samples: List[FrameSample] = []
        self._motion = MotionAnalyzer(
            max_trajectory_points=60,
            moving_average_window=5,
            direction_threshold_px=5.0,
            pixels_per_meter=None,
            detection_gap_timeout=self.config.detection_gap_timeout,
        )

    def add_frame(
        self,
        extracted: FrameLandmarks,
        frame_index: int,
        timestamp: float,
        frame_width: int,
        frame_height: int,
    ) -> FrameSample:
        """Convert one extracted frame into a ``FrameSample``."""

        if frame_width <= 0 or frame_height <= 0:
            raise ValueError("frame dimensions must be positive")

        landmarks = np.asarray(extracted.landmarks, dtype=np.float64)
        mask = np.asarray(extracted.mask)
        if landmarks.shape != (NUM_LANDMARKS, 4):
            raise ValueError(
                "landmarks must have shape (33, 4); "
                f"got {landmarks.shape}"
            )
        if mask.shape != (NUM_LANDMARKS,):
            raise ValueError(
                "mask must have shape (33,); "
                f"got {mask.shape}"
            )

        valid = bool(extracted.frame_valid)
        hip_x_norm: Optional[float] = None
        hip_y_norm: Optional[float] = None
        hip_x_px: Optional[float] = None
        hip_y_px: Optional[float] = None

        if valid:
            left_x, left_y = landmarks[23, 0], landmarks[23, 1]
            right_x, right_y = landmarks[24, 0], landmarks[24, 1]
            if all(
                math.isfinite(float(value))
                for value in (left_x, left_y, right_x, right_y)
            ):
                hip_x_norm = float((left_x + right_x) / 2.0)
                hip_y_norm = float((left_y + right_y) / 2.0)
                hip_x_px = hip_x_norm * frame_width
                hip_y_px = hip_y_norm * frame_height
            else:
                valid = False

        state: Optional[KinematicsState] = None
        if hip_x_norm is not None and hip_y_norm is not None:
            try:
                state = self._motion.update(
                    hip_x_norm,
                    hip_y_norm,
                    frame_width,
                    frame_height,
                    False,
                    timestamp=float(timestamp),
                )
            except ValueError:
                state = None

        if state is None:
            try:
                self._motion.register_missing(float(timestamp))
            except (TypeError, ValueError):
                pass

        joint_positions = np.full(
            (len(MOTION_JOINT_INDICES), 2), np.nan, dtype=np.float64
        )
        joint_valid = np.zeros(
            len(MOTION_JOINT_INDICES), dtype=bool
        )
        for position, landmark_index in enumerate(
            MOTION_JOINT_INDICES
        ):
            if int(mask[landmark_index]) != 1:
                continue
            x_value = landmarks[landmark_index, 0]
            y_value = landmarks[landmark_index, 1]
            if not (
                math.isfinite(float(x_value))
                and math.isfinite(float(y_value))
            ):
                continue
            joint_positions[position, 0] = x_value * frame_width
            joint_positions[position, 1] = y_value * frame_height
            joint_valid[position] = True

        torso_length: Optional[float] = None
        torso_angle: Optional[float] = None
        if hip_x_px is not None and hip_y_px is not None:
            shoulders_visible = (
                int(mask[11]) == 1 and int(mask[12]) == 1
            )
            if shoulders_visible:
                shoulder_x = (
                    landmarks[11, 0] + landmarks[12, 0]
                ) / 2.0 * frame_width
                shoulder_y = (
                    landmarks[11, 1] + landmarks[12, 1]
                ) / 2.0 * frame_height
                if (
                    math.isfinite(float(shoulder_x))
                    and math.isfinite(float(shoulder_y))
                ):
                    dx = shoulder_x - hip_x_px
                    dy = shoulder_y - hip_y_px
                    length = math.hypot(dx, dy)
                    if length >= self.config.min_torso_length_px:
                        torso_length = float(length)
                        # 0 degrees = upright torso.
                        torso_angle = float(
                            math.degrees(
                                math.atan2(abs(dx), abs(dy))
                            )
                        )

        mean_visibility_raw = getattr(
            extracted, "mean_key_visibility", float("nan")
        )
        mean_visibility: Optional[float] = None
        if mean_visibility_raw is not None:
            try:
                converted = float(mean_visibility_raw)
            except (TypeError, ValueError):
                converted = float("nan")
            if math.isfinite(converted):
                mean_visibility = converted

        sample = FrameSample(
            frame_index=int(frame_index),
            timestamp=float(timestamp),
            pose_detected=bool(extracted.pose_detected),
            valid=valid,
            hip_x_norm=hip_x_norm,
            hip_y_norm=hip_y_norm,
            hip_x_px=hip_x_px,
            hip_y_px=hip_y_px,
            hip_speed_px_s=(
                state.velocity_px_s if state is not None else None
            ),
            hip_average_speed_px_s=(
                state.average_velocity_px_s
                if state is not None
                else None
            ),
            hip_acceleration_px_s2=(
                state.acceleration_px_s2
                if state is not None
                else None
            ),
            hip_direction=(
                state.direction if state is not None else "STATIONARY"
            ),
            torso_length_px=torso_length,
            torso_angle_deg=torso_angle,
            joint_positions_px=joint_positions,
            joint_valid=joint_valid,
            n_key_joints_visible=int(
                getattr(extracted, "n_key_joints_visible", 0)
            ),
            mean_key_visibility=mean_visibility,
        )
        self.samples.append(sample)
        return sample

    def summary(self) -> FeatureSummary:
        """Return aggregate statistics over the accumulated samples."""

        n_frames = len(self.samples)
        if n_frames == 0:
            return FeatureSummary(
                n_frames=0,
                n_pose_frames=0,
                n_valid_frames=0,
                n_no_pose_frames=0,
                valid_ratio=0.0,
                mean_key_visibility=None,
                duration_seconds=0.0,
                fps_estimate=None,
            )

        n_pose = sum(
            1 for sample in self.samples if sample.pose_detected
        )
        n_valid = sum(1 for sample in self.samples if sample.valid)
        n_no_pose = n_frames - n_pose
        valid_ratio = n_valid / n_frames

        visibility_values = [
            sample.mean_key_visibility
            for sample in self.samples
            if sample.mean_key_visibility is not None
        ]
        mean_visibility = (
            float(sum(visibility_values) / len(visibility_values))
            if visibility_values
            else None
        )

        finite_times = [
            sample.timestamp
            for sample in self.samples
            if math.isfinite(sample.timestamp)
        ]
        duration = 0.0
        fps_estimate: Optional[float] = None
        if len(finite_times) >= 2:
            duration = max(finite_times) - min(finite_times)
            if duration > 0:
                fps_estimate = (len(finite_times) - 1) / duration

        return FeatureSummary(
            n_frames=n_frames,
            n_pose_frames=n_pose,
            n_valid_frames=n_valid,
            n_no_pose_frames=n_no_pose,
            valid_ratio=valid_ratio,
            mean_key_visibility=mean_visibility,
            duration_seconds=duration,
            fps_estimate=fps_estimate,
        )

    def estimated_frame_interval(self) -> Optional[float]:
        """Return the median positive timestamp difference, if available."""

        differences: List[float] = []
        for previous, current in zip(self.samples, self.samples[1:]):
            delta = current.timestamp - previous.timestamp
            if math.isfinite(delta) and delta > 0:
                differences.append(delta)
        if not differences:
            return None
        return float(np.median(differences))

    def build_windows(
        self,
        duration_seconds: float,
    ) -> List[WindowFeatures]:
        """Compute sliding-window features over the analyzed sequence."""

        if duration_seconds <= 0 or not self.samples:
            return []

        indexed = [
            (sample.timestamp, sample)
            for sample in self.samples
            if math.isfinite(sample.timestamp)
        ]
        if not indexed:
            return []

        indexed.sort(key=lambda item: item[0])
        times = np.asarray(
            [item[0] for item in indexed], dtype=np.float64
        )
        ordered_samples = [item[1] for item in indexed]

        centers = self._window_centers(duration_seconds)
        windows: List[WindowFeatures] = []
        half_window = self.config.window_seconds / 2.0

        for center in centers:
            start = max(0.0, center - half_window)
            end = min(duration_seconds, center + half_window)
            left = int(np.searchsorted(times, start, side="left"))
            right = int(np.searchsorted(times, end, side="right"))
            selected = ordered_samples[left:right]
            windows.append(
                self._window_features(center, start, end, selected)
            )

        return windows

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _window_centers(self, duration_seconds: float) -> List[float]:
        centers: List[float] = []
        center = 0.0
        epsilon = 1e-9
        while center < duration_seconds - epsilon:
            centers.append(float(center))
            center += self.config.hop_seconds
        if not centers:
            centers.append(0.0)
        if centers[-1] < duration_seconds - epsilon:
            centers.append(float(duration_seconds))
        return centers

    def _window_features(
        self,
        center: float,
        start: float,
        end: float,
        selected: Sequence[FrameSample],
    ) -> WindowFeatures:
        n_frames = len(selected)
        if n_frames == 0:
            return WindowFeatures(
                center_timestamp=center,
                start_timestamp=start,
                end_timestamp=end,
                n_frames=0,
                n_valid=0,
                valid_ratio=0.0,
                mean_key_visibility=None,
                torso_length_px=None,
                hip_speed_px_s=None,
                hip_speed_norm=None,
                body_energy_norm=None,
                lower_body_energy_norm=None,
                torso_angle_deg=None,
                confidence=0.0,
                usable=False,
                reason="Aucune frame dans la fenêtre.",
            )

        valid_samples = [
            sample for sample in selected if sample.valid
        ]
        n_valid = len(valid_samples)
        valid_ratio = n_valid / n_frames

        visibility_values = [
            sample.mean_key_visibility
            for sample in selected
            if sample.mean_key_visibility is not None
        ]
        mean_visibility = self._median(visibility_values)

        torso_length = self._median(
            [
                sample.torso_length_px
                for sample in valid_samples
                if sample.torso_length_px is not None
            ]
        )

        speed_px = self._window_speed(valid_samples)
        speed_norm: Optional[float] = None
        if (
            speed_px is not None
            and torso_length is not None
            and torso_length > 0
        ):
            speed_norm = float(speed_px / torso_length)

        body_energy = self._energy(
            selected,
            torso_length,
            ALL_POSITIONS,
            self.config.max_pair_gap_seconds,
        )
        lower_energy = self._energy(
            selected,
            torso_length,
            LOWER_POSITIONS,
            self.config.max_pair_gap_seconds,
        )
        torso_angle = self._median(
            [
                sample.torso_angle_deg
                for sample in valid_samples
                if sample.torso_angle_deg is not None
            ]
        )

        usable = (
            n_valid >= 2
            and valid_ratio >= self.config.min_window_valid_ratio
            and speed_norm is not None
        )

        reason = ""
        if not usable:
            if n_valid < 2:
                reason = "Moins de deux frames valides dans la fenêtre."
            elif valid_ratio < self.config.min_window_valid_ratio:
                reason = (
                    "Couverture de pose insuffisante "
                    f"({valid_ratio * 100.0:.1f} %)."
                )
            elif speed_norm is None:
                reason = "Vitesse indisponible."

        return WindowFeatures(
            center_timestamp=center,
            start_timestamp=start,
            end_timestamp=end,
            n_frames=n_frames,
            n_valid=n_valid,
            valid_ratio=float(valid_ratio),
            mean_key_visibility=mean_visibility,
            torso_length_px=torso_length,
            hip_speed_px_s=speed_px,
            hip_speed_norm=speed_norm,
            body_energy_norm=body_energy,
            lower_body_energy_norm=lower_energy,
            torso_angle_deg=torso_angle,
            confidence=float(valid_ratio),
            usable=usable,
            reason=reason,
        )

    def _window_speed(
        self,
        valid_samples: Sequence[FrameSample],
    ) -> Optional[float]:
        average_speeds = [
            sample.hip_average_speed_px_s
            for sample in valid_samples
            if sample.hip_average_speed_px_s is not None
            and math.isfinite(sample.hip_average_speed_px_s)
        ]
        speed = self._median(average_speeds)
        if speed is not None:
            return speed

        instantaneous = [
            sample.hip_speed_px_s
            for sample in valid_samples
            if sample.hip_speed_px_s is not None
            and math.isfinite(sample.hip_speed_px_s)
        ]
        speed = self._median(instantaneous)
        if speed is not None:
            return speed

        return self._displacement_speed(valid_samples)

    def _displacement_speed(
        self,
        samples: Sequence[FrameSample],
    ) -> Optional[float]:
        points = [
            (
                sample.timestamp,
                sample.hip_x_px,
                sample.hip_y_px,
            )
            for sample in samples
            if sample.hip_x_px is not None
            and sample.hip_y_px is not None
            and math.isfinite(sample.timestamp)
        ]
        if len(points) < 2:
            return None

        path_length = 0.0
        total_time = 0.0
        for previous, current in zip(points, points[1:]):
            delta_time = current[0] - previous[0]
            if not (
                math.isfinite(delta_time)
                and 0 < delta_time
                <= self.config.max_pair_gap_seconds
            ):
                return None
            path_length += math.hypot(
                current[1] - previous[1],
                current[2] - previous[2],
            )
            total_time += delta_time

        if total_time <= 0:
            return None
        return float(path_length / total_time)

    def _energy(
        self,
        samples: Sequence[FrameSample],
        torso_length: Optional[float],
        positions: Sequence[int],
        max_gap: float,
    ) -> Optional[float]:
        if (
            torso_length is None
            or torso_length <= 0
            or len(samples) < 2
        ):
            return None

        position_list = list(positions)
        energies: List[float] = []
        for previous, current in zip(samples, samples[1:]):
            delta_time = current.timestamp - previous.timestamp
            if not (
                math.isfinite(delta_time)
                and 0 < delta_time <= max_gap
            ):
                continue

            previous_valid = previous.joint_valid[position_list]
            current_valid = current.joint_valid[position_list]
            common = previous_valid & current_valid
            if not bool(np.any(common)):
                continue

            delta = (
                current.joint_positions_px[position_list][common]
                - previous.joint_positions_px[position_list][common]
            )
            displacements = np.linalg.norm(delta, axis=1)
            mean_displacement = float(np.mean(displacements))
            if not math.isfinite(mean_displacement):
                continue
            energies.append(
                float(
                    mean_displacement
                    / delta_time
                    / torso_length
                )
            )

        return self._median(energies)

    @staticmethod
    def _median(values: Sequence[Optional[float]]) -> Optional[float]:
        finite_values = [
            float(value)
            for value in values
            if value is not None
            and math.isfinite(float(value))
        ]
        if not finite_values:
            return None
        return float(np.median(finite_values))
