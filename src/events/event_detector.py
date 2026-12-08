"""Temporal behavior classification and variable-duration segmentation.

The detector is rule-based and intentionally transparent. It receives
sliding-window features from ``behavior.feature_extractor`` and returns
segments covering the complete analyzed duration. Missing or ambiguous
evidence is labelled ``INCONNU`` instead of being guessed.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from behavior.feature_extractor import WindowFeatures


IMMOBILE = "IMMOBILE"
MARCHE = "MARCHE"
COURSE = "COURSE"
INCONNU = "INCONNU"

BEHAVIORS: Tuple[str, ...] = (IMMOBILE, MARCHE, COURSE, INCONNU)


@dataclass(frozen=True)
class DetectorConfig:
    """Configurable heuristic thresholds.

    The defaults are heuristic. They were checked against the project's
    OK-only clips using folder labels as an approximate reference, but they
    have not been scientifically validated on frame-level annotations and
    must be tuned for a given camera setup.
    """

    immobile_speed_max: float = 0.25
    immobile_energy_max: float = 0.45
    walk_speed_enter: float = 0.35
    walk_energy_enter: float = 0.35
    run_speed_enter: float = 2.50
    run_energy_enter: float = 1.50
    smoothing_windows: int = 3
    hysteresis_windows: int = 2
    min_segment_seconds: float = 0.50

    def __post_init__(self) -> None:
        if self.immobile_speed_max < 0:
            raise ValueError("immobile_speed_max must be >= 0")
        if self.immobile_energy_max < 0:
            raise ValueError("immobile_energy_max must be >= 0")
        if self.walk_speed_enter <= self.immobile_speed_max:
            raise ValueError(
                "walk_speed_enter must be > immobile_speed_max"
            )
        if self.walk_energy_enter < 0:
            raise ValueError("walk_energy_enter must be >= 0")
        if self.run_speed_enter <= self.walk_speed_enter:
            raise ValueError(
                "run_speed_enter must be > walk_speed_enter"
            )
        if self.run_energy_enter < 0:
            raise ValueError("run_energy_enter must be >= 0")
        if self.smoothing_windows < 1:
            raise ValueError("smoothing_windows must be >= 1")
        if self.hysteresis_windows < 1:
            raise ValueError("hysteresis_windows must be >= 1")
        if self.min_segment_seconds < 0:
            raise ValueError("min_segment_seconds must be >= 0")


@dataclass(frozen=True)
class BehaviorSegment:
    """One detected behavior interval."""

    start_seconds: float
    end_seconds: float
    behavior: str
    confidence: float
    valid_ratio: float
    mean_speed_norm: Optional[float]
    mean_speed_px_s: Optional[float]
    mean_body_energy: Optional[float]
    mean_lower_body_energy: Optional[float]
    mean_torso_angle_deg: Optional[float]
    mean_key_visibility: Optional[float]
    n_windows: int
    notes: str

    @property
    def duration_seconds(self) -> float:
        return max(0.0, self.end_seconds - self.start_seconds)


def _at_least(value: Optional[float], threshold: float) -> bool:
    return value is not None and math.isfinite(value) and value >= threshold


def _at_most(value: Optional[float], threshold: float) -> bool:
    return value is not None and math.isfinite(value) and value <= threshold


def classify_window(
    features: WindowFeatures,
    config: DetectorConfig,
) -> str:
    """Classify one sliding window with transparent rules."""

    if not features.usable:
        return INCONNU

    speed = features.hip_speed_norm
    if speed is None or not math.isfinite(speed):
        return INCONNU

    energy = features.body_energy_norm
    lower_energy = features.lower_body_energy_norm

    if speed >= config.run_speed_enter and (
        _at_least(lower_energy, config.run_energy_enter)
        or _at_least(energy, config.run_energy_enter)
    ):
        return COURSE

    if speed >= config.walk_speed_enter and _at_least(
        energy, config.walk_energy_enter
    ):
        return MARCHE

    if speed <= config.immobile_speed_max and _at_most(
        energy, config.immobile_energy_max
    ):
        return IMMOBILE

    return INCONNU


def majority_filter(
    labels: Sequence[str],
    window_size: int,
) -> List[str]:
    """Replace each label with the majority label in a centered window."""

    if window_size <= 1 or len(labels) < 3:
        return list(labels)

    size = window_size if window_size % 2 == 1 else window_size + 1
    half = size // 2
    filtered: List[str] = []

    for index, label in enumerate(labels):
        start = max(0, index - half)
        end = min(len(labels), index + half + 1)
        counts = Counter(labels[start:end])
        best_count = max(counts.values())
        candidates = sorted(
            candidate
            for candidate, count in counts.items()
            if count == best_count
        )
        if label in candidates:
            filtered.append(label)
        else:
            filtered.append(candidates[0])

    return filtered


def apply_hysteresis(
    labels: Sequence[str],
    min_consecutive: int,
) -> List[str]:
    """Require several consecutive windows before changing behavior."""

    if min_consecutive <= 1 or not labels:
        return list(labels)

    stable: List[str] = [labels[0]]
    current = labels[0]
    pending: Optional[str] = None
    pending_count = 0

    for label in labels[1:]:
        if label == current:
            pending = None
            pending_count = 0
            stable.append(current)
            continue

        if label == pending:
            pending_count += 1
        else:
            pending = label
            pending_count = 1

        if pending_count >= min_consecutive:
            current = label
            pending = None
            pending_count = 0

        stable.append(current)

    return stable


def _provisional_ranges(
    windows: Sequence[WindowFeatures],
    labels: Sequence[str],
    duration: float,
) -> List[List[object]]:
    ranges: List[List[object]] = []
    n_windows = len(windows)

    for index, label in enumerate(labels):
        center = windows[index].center_timestamp
        if index == 0:
            start = 0.0
        else:
            start = (
                windows[index - 1].center_timestamp + center
            ) / 2.0
        if index == n_windows - 1:
            end = duration
        else:
            end = (
                center + windows[index + 1].center_timestamp
            ) / 2.0

        start = min(max(start, 0.0), duration)
        end = min(max(end, 0.0), duration)
        if end <= start:
            continue

        if ranges and ranges[-1][2] == label:
            ranges[-1][1] = end
        else:
            ranges.append([start, end, label])

    return ranges


def _coalesce_ranges(
    ranges: List[List[object]],
) -> List[List[object]]:
    """Merge adjacent ranges that carry the same behavior label."""

    coalesced: List[List[object]] = []
    for item in ranges:
        if coalesced and coalesced[-1][2] == item[2]:
            coalesced[-1][1] = item[1]
        else:
            coalesced.append([item[0], item[1], item[2]])
    return coalesced


def _merge_short_ranges(
    ranges: List[List[object]],
    min_duration: float,
) -> List[List[object]]:
    if min_duration <= 0:
        return _coalesce_ranges(ranges)

    while len(ranges) > 1:
        short_index: Optional[int] = None
        for index, item in enumerate(ranges):
            duration = float(item[1]) - float(item[0])
            if duration < min_duration:
                short_index = index
                break
        if short_index is None:
            break

        index = short_index
        if index > 0 and index + 1 < len(ranges):
            left = ranges[index - 1]
            right = ranges[index + 1]
            current = ranges[index]
            if left[2] == current[2]:
                target = index - 1
            elif right[2] == current[2]:
                target = index + 1
            else:
                left_duration = float(left[1]) - float(left[0])
                right_duration = float(right[1]) - float(right[0])
                target = (
                    index - 1
                    if left_duration >= right_duration
                    else index + 1
                )
        elif index > 0:
            target = index - 1
        else:
            target = index + 1

        if target < index:
            merged = [
                float(ranges[target][0]),
                float(ranges[index][1]),
                ranges[target][2],
            ]
            insert_at = target
            del ranges[index]
            del ranges[target]
        else:
            merged = [
                float(ranges[index][0]),
                float(ranges[target][1]),
                ranges[target][2],
            ]
            insert_at = index
            del ranges[target]
            del ranges[index]

        ranges.insert(insert_at, merged)

    return _coalesce_ranges(ranges)


def _ensure_coverage(
    ranges: List[List[object]],
    duration: float,
) -> List[List[object]]:
    if not ranges:
        return [[0.0, duration, INCONNU]]

    ranges[0][0] = 0.0
    ranges[-1][1] = duration

    covered: List[List[object]] = []
    previous_end = 0.0
    for item in ranges:
        start = float(item[0])
        end = float(item[1])
        if start > previous_end + 1e-9:
            covered.append([previous_end, start, INCONNU])
        if end > start:
            covered.append([start, end, item[2]])
            previous_end = end

    if previous_end < duration - 1e-9:
        covered.append([previous_end, duration, INCONNU])

    return covered


def _mean(values: Sequence[Optional[float]]) -> Optional[float]:
    finite = [
        float(value)
        for value in values
        if value is not None and math.isfinite(float(value))
    ]
    if not finite:
        return None
    return float(sum(finite) / len(finite))


def _segment_notes(behavior: str, windows: Sequence[WindowFeatures]) -> str:
    if behavior == INCONNU:
        reasons = [
            window.reason for window in windows if window.reason
        ]
        if reasons:
            counts = Counter(reasons)
            return counts.most_common(1)[0][0]
        return "Couverture ou caractéristiques insuffisantes."

    if behavior == IMMOBILE:
        return "Mouvement corporel faible et vitesse réduite."
    if behavior == MARCHE:
        return "Vitesse et mouvement corporel modérés."
    if behavior == COURSE:
        return "Vitesse et mouvement corporel élevés."
    return ""


def detect_behaviors(
    windows: Sequence[WindowFeatures],
    duration_seconds: float,
    config: Optional[DetectorConfig] = None,
) -> List[BehaviorSegment]:
    """Classify windows and return contiguous behavior segments."""

    if duration_seconds <= 0:
        raise ValueError("duration_seconds must be > 0")

    detector_config = config or DetectorConfig()
    if not windows:
        return [
            BehaviorSegment(
                start_seconds=0.0,
                end_seconds=duration_seconds,
                behavior=INCONNU,
                confidence=0.0,
                valid_ratio=0.0,
                mean_speed_norm=None,
                mean_speed_px_s=None,
                mean_body_energy=None,
                mean_lower_body_energy=None,
                mean_torso_angle_deg=None,
                mean_key_visibility=None,
                n_windows=0,
                notes="Aucune fenêtre d'analyse disponible.",
            )
        ]

    raw_labels = [
        classify_window(window, detector_config)
        for window in windows
    ]
    smoothed = majority_filter(
        raw_labels, detector_config.smoothing_windows
    )
    stable = apply_hysteresis(
        smoothed, detector_config.hysteresis_windows
    )

    ranges = _provisional_ranges(
        windows, stable, duration_seconds
    )
    ranges = _merge_short_ranges(
        ranges, detector_config.min_segment_seconds
    )
    ranges = _ensure_coverage(ranges, duration_seconds)

    segments: List[BehaviorSegment] = []
    for start, end, behavior in ranges:
        start_value = float(start)
        end_value = float(end)
        selected = [
            window
            for window in windows
            if start_value <= window.center_timestamp <= end_value
        ]
        if not selected:
            nearest = min(
                windows,
                key=lambda window: min(
                    abs(window.center_timestamp - start_value),
                    abs(window.center_timestamp - end_value),
                ),
            )
            selected = [nearest]

        segments.append(
            BehaviorSegment(
                start_seconds=start_value,
                end_seconds=end_value,
                behavior=str(behavior),
                confidence=_mean(
                    [window.confidence for window in selected]
                )
                or 0.0,
                valid_ratio=_mean(
                    [window.valid_ratio for window in selected]
                )
                or 0.0,
                mean_speed_norm=_mean(
                    [window.hip_speed_norm for window in selected]
                ),
                mean_speed_px_s=_mean(
                    [window.hip_speed_px_s for window in selected]
                ),
                mean_body_energy=_mean(
                    [window.body_energy_norm for window in selected]
                ),
                mean_lower_body_energy=_mean(
                    [
                        window.lower_body_energy_norm
                        for window in selected
                    ]
                ),
                mean_torso_angle_deg=_mean(
                    [window.torso_angle_deg for window in selected]
                ),
                mean_key_visibility=_mean(
                    [
                        window.mean_key_visibility
                        for window in selected
                    ]
                ),
                n_windows=len(selected),
                notes=_segment_notes(str(behavior), selected),
            )
        )

    return segments
