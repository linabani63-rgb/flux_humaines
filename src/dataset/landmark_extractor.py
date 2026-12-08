"""Extraction of the 33 MediaPipe Pose landmarks for gait dataset recording.

This module does not run MediaPipe itself: it consumes the ``results`` object
returned by the existing ``src/pose/pose_detector.py`` functions and converts
it into fixed-size NumPy arrays.

Raw normalized coordinates are preserved. Missing landmarks are stored as
``NaN`` and flagged with a zero mask; coordinates are never fabricated.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Tuple

import numpy as np


NUM_LANDMARKS = 33
NUM_COLUMNS = 4  # x, y, z, visibility

# MediaPipe Pose landmark names, index 0 to 32.
LANDMARK_NAMES: Tuple[str, ...] = (
    "nose",
    "left_eye_inner",
    "left_eye",
    "left_eye_outer",
    "right_eye_inner",
    "right_eye",
    "right_eye_outer",
    "left_ear",
    "right_ear",
    "mouth_left",
    "mouth_right",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_pinky",
    "right_pinky",
    "left_index",
    "right_index",
    "left_thumb",
    "right_thumb",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "left_heel",
    "right_heel",
    "left_foot_index",
    "right_foot_index",
)

SHOULDER_INDICES = (11, 12)
HIP_INDICES = (23, 24)
KNEE_INDICES = (25, 26)
ANKLE_INDICES = (27, 28)

# Groups reported separately by the quality control.
KEY_JOINT_GROUPS: Dict[str, Tuple[int, ...]] = {
    "shoulders": SHOULDER_INDICES,
    "hips": HIP_INDICES,
    "knees": KNEE_INDICES,
    "ankles": ANKLE_INDICES,
}

KEY_JOINT_INDICES: Tuple[int, ...] = tuple(
    sorted({index for indices in KEY_JOINT_GROUPS.values() for index in indices})
)

# Configuration used by create_pose_detector() in WP1. It is copied into the
# dataset metadata so that recordings remain self-describing.
DETECTOR_CONFIG: Dict[str, Any] = {
    "model_complexity": 1,
    "smooth_landmarks": True,
    "min_detection_confidence": 0.5,
    "min_tracking_confidence": 0.5,
}


@dataclass(frozen=True)
class FrameLandmarks:
    """Landmarks and quality indicators for one video frame."""

    landmarks: np.ndarray
    mask: np.ndarray
    pose_detected: bool
    frame_valid: bool
    n_key_joints_visible: int
    mean_key_visibility: float
    group_visibility: Dict[str, float]
    group_visible_ratio: Dict[str, float]


def _safe_float(value: Any) -> float:
    """Convert a value to float, returning NaN when unavailable."""

    if value is None:
        return float("nan")
    try:
        converted = float(value)
    except (TypeError, ValueError):
        return float("nan")
    if not math.isfinite(converted):
        return float("nan")
    return converted


def _finite_mean(values: Iterable[float]) -> float:
    finite_values = [value for value in values if math.isfinite(value)]
    if not finite_values:
        return float("nan")
    return float(sum(finite_values) / len(finite_values))


class LandmarkExtractor:
    """Convert MediaPipe Pose results into 33-landmark arrays.

    Parameters
    ----------
    visibility_threshold:
        Minimum visibility for a landmark to be considered valid in ``mask``.
        Raw visibility values are always stored, so the threshold can be
        changed later without re-extracting the videos.
    """

    def __init__(self, visibility_threshold: float = 0.5) -> None:
        if not 0.0 <= visibility_threshold <= 1.0:
            raise ValueError("visibility_threshold must be between 0 and 1")
        self.visibility_threshold = visibility_threshold

    def extract(self, results: Any) -> FrameLandmarks:
        """Extract one frame from a MediaPipe ``results`` object.

        A missing pose produces a full ``NaN`` row with a zero mask. Frame
        indices and timestamps are managed by the caller, so a failed pose is
        still recorded as a row in the sequence.
        """

        landmarks = np.full(
            (NUM_LANDMARKS, NUM_COLUMNS),
            np.nan,
            dtype=np.float32,
        )
        mask = np.zeros(NUM_LANDMARKS, dtype=np.uint8)

        pose_landmarks = getattr(results, "pose_landmarks", None)
        if pose_landmarks is None:
            return self._build_frame(
                landmarks=landmarks,
                mask=mask,
                pose_detected=False,
            )

        landmark_list = getattr(pose_landmarks, "landmark", None) or []
        pose_detected = len(landmark_list) > 0

        for index, landmark in enumerate(list(landmark_list)[:NUM_LANDMARKS]):
            x_value = _safe_float(getattr(landmark, "x", None))
            y_value = _safe_float(getattr(landmark, "y", None))
            z_value = _safe_float(getattr(landmark, "z", None))
            visibility_value = _safe_float(
                getattr(landmark, "visibility", None)
            )

            landmarks[index, 0] = x_value
            landmarks[index, 1] = y_value
            landmarks[index, 2] = z_value
            landmarks[index, 3] = visibility_value

            coordinates_valid = all(
                math.isfinite(value)
                for value in (x_value, y_value, z_value)
            )
            visibility_valid = (
                math.isfinite(visibility_value)
                and visibility_value >= self.visibility_threshold
            )

            if coordinates_valid and visibility_valid:
                mask[index] = 1

        return self._build_frame(
            landmarks=landmarks,
            mask=mask,
            pose_detected=pose_detected,
        )

    def _build_frame(
        self,
        landmarks: np.ndarray,
        mask: np.ndarray,
        pose_detected: bool,
    ) -> FrameLandmarks:
        group_visibility: Dict[str, float] = {}
        group_visible_ratio: Dict[str, float] = {}

        for group_name, indices in KEY_JOINT_GROUPS.items():
            group_visibility[group_name] = _finite_mean(
                landmarks[index, 3] for index in indices
            )
            group_visible_ratio[group_name] = float(
                sum(int(mask[index]) for index in indices) / len(indices)
            )

        n_key_joints_visible = int(
            sum(int(mask[index]) for index in KEY_JOINT_INDICES)
        )
        mean_key_visibility = _finite_mean(
            landmarks[index, 3] for index in KEY_JOINT_INDICES
        )

        # A frame is usable for hip-centered analysis only when both hips are
        # visible. Leg quality is reported separately so that lateral views
        # with partially hidden legs are not silently discarded.
        frame_valid = bool(
            pose_detected
            and mask[HIP_INDICES[0]]
            and mask[HIP_INDICES[1]]
        )

        return FrameLandmarks(
            landmarks=landmarks,
            mask=mask,
            pose_detected=pose_detected,
            frame_valid=frame_valid,
            n_key_joints_visible=n_key_joints_visible,
            mean_key_visibility=mean_key_visibility,
            group_visibility=group_visibility,
            group_visible_ratio=group_visible_ratio,
        )
