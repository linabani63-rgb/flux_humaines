"""Rejoue le pipeline de règles existant à partir de landmarks déjà extraits.

Évite de relancer MediaPipe : on reconstruit des ``FrameLandmarks`` à partir
d'un tableau (T, 33, 4) puis on réutilise ``FeatureExtractor`` et
``detect_behaviors`` sans les modifier.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from behavior.feature_extractor import FeatureConfig, FeatureExtractor, WindowFeatures
from common.skeleton import LandmarkSequence
from dataset.landmark_extractor import (
    FrameLandmarks, HIP_INDICES, KEY_JOINT_GROUPS, KEY_JOINT_INDICES, NUM_LANDMARKS,
)
from events.event_detector import BehaviorSegment, DetectorConfig, INCONNU, detect_behaviors


def frame_from_row(row: np.ndarray, visibility_threshold: float = 0.5) -> FrameLandmarks:
    landmarks = np.asarray(row, dtype=np.float32)
    coords_ok = np.isfinite(landmarks[:, :3]).all(axis=1)
    vis = landmarks[:, 3]
    mask = (coords_ok & np.isfinite(vis) & (vis >= visibility_threshold)).astype(np.uint8)
    pose_detected = bool(np.isfinite(vis).any())

    def finite_mean(values: np.ndarray) -> float:
        values = values[np.isfinite(values)]
        return float(values.mean()) if values.size else float("nan")

    group_vis = {g: finite_mean(landmarks[list(idx), 3]) for g, idx in KEY_JOINT_GROUPS.items()}
    group_ratio = {g: float(mask[list(idx)].mean()) for g, idx in KEY_JOINT_GROUPS.items()}
    return FrameLandmarks(
        landmarks=landmarks,
        mask=mask,
        pose_detected=pose_detected,
        frame_valid=bool(pose_detected and mask[HIP_INDICES[0]] and mask[HIP_INDICES[1]]),
        n_key_joints_visible=int(mask[list(KEY_JOINT_INDICES)].sum()),
        mean_key_visibility=finite_mean(landmarks[list(KEY_JOINT_INDICES), 3]),
        group_visibility=group_vis,
        group_visible_ratio=group_ratio,
    )


def replay_windows(
    seq: LandmarkSequence, feature_config: Optional[FeatureConfig] = None
) -> Tuple[List[WindowFeatures], float]:
    extractor = FeatureExtractor(feature_config or FeatureConfig())
    for i in range(seq.n_frames):
        extractor.add_frame(
            frame_from_row(seq.landmarks[i]),
            i,
            float(seq.timestamps[i] - seq.timestamps[0]),
            seq.width,
            seq.height,
        )
    duration = max(seq.duration, 1.0 / max(seq.fps, 1.0))
    return extractor.build_windows(duration), duration


def replay_rules(
    seq: LandmarkSequence,
    feature_config: Optional[FeatureConfig] = None,
    detector_config: Optional[DetectorConfig] = None,
) -> List[BehaviorSegment]:
    windows, duration = replay_windows(seq, feature_config)
    return detect_behaviors(windows, duration, detector_config)


def label_at(segments: List[BehaviorSegment], t_rel: float, default: str = INCONNU) -> str:
    """Étiquette du segment contenant l'instant ``t_rel`` (relatif au début)."""

    for seg in segments:
        if seg.start_seconds <= t_rel <= seg.end_seconds:
            return seg.behavior
    return default
