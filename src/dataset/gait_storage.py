"""Storage, metadata and quality control for the gait dataset (STEP 1).

This module centralises:

- participant/session/walk identifier validation;
- sequence identifiers and output paths;
- atomic NPZ/JSON persistence;
- per-session manifests;
- per-sequence quality control;
- the recording summary CSV.

No preprocessing (normalization, windowing, splitting) is performed here.
Raw normalized MediaPipe coordinates are stored as-is.
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from dataset.landmark_extractor import (
    FrameLandmarks,
    KEY_JOINT_GROUPS,
    KEY_JOINT_INDICES,
    NUM_COLUMNS,
    NUM_LANDMARKS,
)


SCHEMA_VERSION = "1.0"
PROTOCOL_VERSION = "1.0"

PARTICIPANT_PATTERN = re.compile(r"^P\d{2,3}$")
SESSION_PATTERN = re.compile(r"^S\d{2}$")
WALK_PATTERN = re.compile(r"^W\d{2,3}$")
SEQUENCE_PATTERN = re.compile(
    r"^(P\d{2,3})_(S\d{2})_(LAT|FRT)_(W\d{2,3})_(LR|RL)$"
)

VIEWS: Tuple[str, ...] = ("LAT", "FRT")
DIRECTIONS: Tuple[str, ...] = ("LR", "RL")

MIN_SEQUENCE_FRAMES = 15
QC_OK_RATIO = 0.90
QC_REVIEW_RATIO = 0.70
LEG_WARNING_HIP_RATIO = 0.80
LEG_WARNING_LEG_RATIO = 0.50

SUMMARY_FIELDS: Tuple[str, ...] = (
    "sequence_id",
    "participant_id",
    "session_id",
    "view",
    "walk_id",
    "direction",
    "recorded_at",
    "n_frames",
    "n_valid_frames",
    "valid_frame_ratio",
    "shoulder_visibility_ratio",
    "hip_visibility_ratio",
    "knee_visibility_ratio",
    "ankle_visibility_ratio",
    "mean_key_visibility",
    "qc_status",
    "warnings",
    "interrupted",
    "video_path",
    "landmarks_path",
)

VIDEO_POLICY = (
    "Raw videos are stored locally, excluded from Git, and must be deleted "
    "or archived securely after landmark extraction and quality review."
)


@dataclass(frozen=True)
class SequenceId:
    """Parsed sequence identifier."""

    participant_id: str
    session_id: str
    view: str
    walk_id: str
    direction: str

    @property
    def value(self) -> str:
        return (
            f"{self.participant_id}_{self.session_id}_{self.view}_"
            f"{self.walk_id}_{self.direction}"
        )


@dataclass(frozen=True)
class SequenceQC:
    """Quality-control result for one recorded sequence."""

    n_frames: int
    n_valid_frames: int
    valid_frame_ratio: float
    shoulder_visibility_ratio: float
    hip_visibility_ratio: float
    knee_visibility_ratio: float
    ankle_visibility_ratio: float
    mean_key_visibility: float
    qc_status: str
    warnings: Tuple[str, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_frames": self.n_frames,
            "n_valid_frames": self.n_valid_frames,
            "valid_frame_ratio": self.valid_frame_ratio,
            "shoulder_visibility_ratio": self.shoulder_visibility_ratio,
            "hip_visibility_ratio": self.hip_visibility_ratio,
            "knee_visibility_ratio": self.knee_visibility_ratio,
            "ankle_visibility_ratio": self.ankle_visibility_ratio,
            "mean_key_visibility": _finite_or_none(
                self.mean_key_visibility
            ),
            "qc_status": self.qc_status,
            "warnings": list(self.warnings),
        }


def validate_participant_id(participant_id: str) -> str:
    value = str(participant_id).strip().upper()
    if not PARTICIPANT_PATTERN.match(value):
        raise ValueError(
            f"Invalid participant ID {participant_id!r}; expected P01, P02..."
        )
    return value


def validate_session_id(session_id: str) -> str:
    value = str(session_id).strip().upper()
    if not SESSION_PATTERN.match(value):
        raise ValueError(
            f"Invalid session ID {session_id!r}; expected S01, S02..."
        )
    return value


def validate_walk_id(walk_id: str) -> str:
    value = str(walk_id).strip().upper()
    if not WALK_PATTERN.match(value):
        raise ValueError(
            f"Invalid walk ID {walk_id!r}; expected W01, W02..."
        )
    return value


def validate_view(view: str) -> str:
    value = str(view).strip().upper()
    if value not in VIEWS:
        raise ValueError(
            f"Invalid view {view!r}; expected one of {VIEWS}"
        )
    return value


def validate_direction(direction: str) -> str:
    value = str(direction).strip().upper()
    if value not in DIRECTIONS:
        raise ValueError(
            f"Invalid direction {direction!r}; expected one of {DIRECTIONS}"
        )
    return value


def build_sequence_id(
    participant_id: str,
    session_id: str,
    view: str,
    walk_id: str,
    direction: str,
) -> str:
    return SequenceId(
        participant_id=validate_participant_id(participant_id),
        session_id=validate_session_id(session_id),
        view=validate_view(view),
        walk_id=validate_walk_id(walk_id),
        direction=validate_direction(direction),
    ).value


def parse_sequence_id(value: str) -> Optional[SequenceId]:
    """Parse a filename or stem such as ``P01_S01_LAT_W01_LR``."""

    stem = Path(str(value)).stem
    match = SEQUENCE_PATTERN.match(stem)
    if not match:
        return None
    return SequenceId(
        participant_id=match.group(1),
        session_id=match.group(2),
        view=match.group(3),
        walk_id=match.group(4),
        direction=match.group(5),
    )


def next_walk_id(
    landmark_root: Path,
    video_root: Optional[Path],
    participant_id: str,
    session_id: str,
    view: str,
) -> str:
    """Return the next free walk identifier for a participant/session/view.

    Both landmark and video roots are scanned so that a failed save cannot
    silently cause a later recording to reuse an existing identifier.
    """

    participant_id = validate_participant_id(participant_id)
    session_id = validate_session_id(session_id)
    view = validate_view(view)

    used_numbers: List[int] = []
    for root in (landmark_root, video_root):
        if root is None:
            continue
        root_path = Path(root)
        if not root_path.exists():
            continue
        for path in root_path.rglob("*"):
            if not path.is_file():
                continue
            parsed = parse_sequence_id(path.stem)
            if parsed is None:
                continue
            if (
                parsed.participant_id == participant_id
                and parsed.session_id == session_id
                and parsed.view == view
            ):
                used_numbers.append(int(parsed.walk_id[1:]))

    next_number = max(used_numbers, default=0) + 1
    return f"W{next_number:02d}"


def build_sequence_arrays(
    frames: Sequence[FrameLandmarks],
    frame_indices: Sequence[int],
    timestamps: Sequence[float],
) -> Dict[str, np.ndarray]:
    """Build the arrays stored in the per-sequence NPZ file.

    Rows are kept even when pose detection failed, so frame indices and
    timestamps always remain aligned with the video.
    """

    if len(frames) != len(frame_indices) or len(frames) != len(timestamps):
        raise ValueError(
            "frames, frame_indices and timestamps must have the same length"
        )

    timestamp_array = np.asarray(timestamps, dtype=np.float64)
    if not np.all(np.isfinite(timestamp_array)):
        raise ValueError("timestamps must be finite numbers")

    if not frames:
        return {
            "landmarks": np.empty(
                (0, NUM_LANDMARKS, NUM_COLUMNS), dtype=np.float32
            ),
            "mask": np.empty((0, NUM_LANDMARKS), dtype=np.uint8),
            "frame_valid": np.empty((0,), dtype=np.uint8),
            "frame_indices": np.empty((0,), dtype=np.int32),
            "timestamps": np.empty((0,), dtype=np.float64),
        }

    landmarks_rows: List[np.ndarray] = []
    mask_rows: List[np.ndarray] = []
    frame_valid_rows: List[int] = []

    for frame in frames:
        landmarks = np.asarray(frame.landmarks, dtype=np.float32)
        mask = np.asarray(frame.mask, dtype=np.uint8)

        if landmarks.shape != (NUM_LANDMARKS, NUM_COLUMNS):
            raise ValueError(
                "Each frame must have landmarks shaped "
                f"({NUM_LANDMARKS}, {NUM_COLUMNS}); got {landmarks.shape}"
            )
        if mask.shape != (NUM_LANDMARKS,):
            raise ValueError(
                f"Each frame must have a mask shaped ({NUM_LANDMARKS},); "
                f"got {mask.shape}"
            )

        landmarks_rows.append(landmarks)
        mask_rows.append(mask)
        frame_valid_rows.append(1 if frame.frame_valid else 0)

    return {
        "landmarks": np.stack(landmarks_rows).astype(np.float32),
        "mask": np.stack(mask_rows).astype(np.uint8),
        "frame_valid": np.asarray(frame_valid_rows, dtype=np.uint8),
        "frame_indices": np.asarray(frame_indices, dtype=np.int32),
        "timestamps": timestamp_array,
    }


def _group_visible_ratio(
    mask: np.ndarray,
    indices: Tuple[int, ...],
) -> float:
    if mask.shape[0] == 0:
        return 0.0
    group_mask = mask[:, list(indices)] == 1
    return float(np.mean(np.all(group_mask, axis=1)))


def _group_mean_visibility(
    landmarks: np.ndarray,
    indices: Tuple[int, ...],
) -> float:
    if landmarks.shape[0] == 0:
        return float("nan")
    values = landmarks[:, list(indices), 3].reshape(-1)
    finite_values = values[np.isfinite(values)]
    if finite_values.size == 0:
        return float("nan")
    return float(finite_values.mean())


def compute_sequence_qc(
    landmarks: np.ndarray,
    mask: np.ndarray,
    frame_valid: np.ndarray,
    interrupted: bool = False,
) -> SequenceQC:
    """Compute quality-control metrics and warnings for one sequence."""

    landmarks = np.asarray(landmarks)
    mask = np.asarray(mask)
    frame_valid = np.asarray(frame_valid)

    n_frames = int(mask.shape[0])
    if landmarks.shape != (n_frames, NUM_LANDMARKS, NUM_COLUMNS):
        raise ValueError(
            "landmarks must have shape "
            f"(T, {NUM_LANDMARKS}, {NUM_COLUMNS})"
        )
    if frame_valid.shape != (n_frames,):
        raise ValueError("frame_valid must have shape (T,)")

    n_valid_frames = int(np.sum(frame_valid == 1))
    valid_frame_ratio = (
        float(n_valid_frames / n_frames) if n_frames else 0.0
    )

    shoulder_ratio = _group_visible_ratio(
        mask, KEY_JOINT_GROUPS["shoulders"]
    )
    hip_ratio = _group_visible_ratio(mask, KEY_JOINT_GROUPS["hips"])
    knee_ratio = _group_visible_ratio(mask, KEY_JOINT_GROUPS["knees"])
    ankle_ratio = _group_visible_ratio(mask, KEY_JOINT_GROUPS["ankles"])
    mean_key_visibility = _group_mean_visibility(
        landmarks, KEY_JOINT_INDICES
    )

    warnings: List[str] = []
    if interrupted:
        warnings.append("interrupted_recording")
    if n_frames < MIN_SEQUENCE_FRAMES:
        warnings.append("short_sequence")
    if valid_frame_ratio < QC_REVIEW_RATIO:
        warnings.append("low_valid_frame_ratio")
    if (
        hip_ratio >= LEG_WARNING_HIP_RATIO
        and (
            knee_ratio < LEG_WARNING_LEG_RATIO
            or ankle_ratio < LEG_WARNING_LEG_RATIO
        )
    ):
        warnings.append("poor_leg_visibility")

    if n_frames < MIN_SEQUENCE_FRAMES or valid_frame_ratio < QC_REVIEW_RATIO:
        qc_status = "reject"
    elif valid_frame_ratio < QC_OK_RATIO or warnings:
        qc_status = "review"
    else:
        qc_status = "ok"

    return SequenceQC(
        n_frames=n_frames,
        n_valid_frames=n_valid_frames,
        valid_frame_ratio=valid_frame_ratio,
        shoulder_visibility_ratio=shoulder_ratio,
        hip_visibility_ratio=hip_ratio,
        knee_visibility_ratio=knee_ratio,
        ankle_visibility_ratio=ankle_ratio,
        mean_key_visibility=mean_key_visibility,
        qc_status=qc_status,
        warnings=tuple(warnings),
    )


def build_sequence_metadata(
    *,
    sequence_id: str,
    participant_id: str,
    session_id: str,
    view: str,
    walk_id: str,
    direction: str,
    recorded_at: str,
    nominal_fps: float,
    frame_width: int,
    frame_height: int,
    arrays: Mapping[str, np.ndarray],
    qc: SequenceQC,
    visibility_threshold: float,
    video_path: Optional[str],
    landmarks_path: str,
    detector: Mapping[str, Any],
    interrupted: bool,
    notes: str = "",
    timestamp_source: str = "perf_counter",
) -> Dict[str, Any]:
    """Build the JSON metadata dictionary for one sequence."""

    timestamps = np.asarray(arrays["timestamps"], dtype=np.float64)
    n_frames = int(timestamps.shape[0])

    if n_frames > 1:
        duration_seconds = float(timestamps[-1] - timestamps[0])
    else:
        duration_seconds = 0.0

    if duration_seconds > 0 and n_frames > 1:
        measured_fps = float((n_frames - 1) / duration_seconds)
    else:
        measured_fps = float(nominal_fps)

    return {
        "schema_version": SCHEMA_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "sequence_id": sequence_id,
        "participant_id": participant_id,
        "session_id": session_id,
        "view": view,
        "walk_id": walk_id,
        "direction": direction,
        "recorded_at": recorded_at,
        "duration_seconds": round(duration_seconds, 3),
        "nominal_fps": round(float(nominal_fps), 2),
        "measured_fps": round(measured_fps, 2),
        "frame_width": int(frame_width),
        "frame_height": int(frame_height),
        "n_frames": n_frames,
        "n_valid_frames": qc.n_valid_frames,
        "valid_frame_ratio": round(qc.valid_frame_ratio, 4),
        "shoulder_visibility_ratio": round(
            qc.shoulder_visibility_ratio, 4
        ),
        "hip_visibility_ratio": round(qc.hip_visibility_ratio, 4),
        "knee_visibility_ratio": round(qc.knee_visibility_ratio, 4),
        "ankle_visibility_ratio": round(qc.ankle_visibility_ratio, 4),
        "mean_key_visibility": _finite_or_none(
            round(qc.mean_key_visibility, 4)
            if math.isfinite(qc.mean_key_visibility)
            else float("nan")
        ),
        "visibility_threshold": float(visibility_threshold),
        "qc_status": qc.qc_status,
        "warnings": list(qc.warnings),
        "interrupted": bool(interrupted),
        "timestamp_source": timestamp_source,
        "video_path": video_path,
        "landmarks_path": landmarks_path,
        "detector": dict(detector),
        "notes": notes,
    }


def save_sequence_atomic(
    landmarks_path: Path,
    metadata_path: Path,
    arrays: Mapping[str, np.ndarray],
    metadata: Mapping[str, Any],
    overwrite: bool = False,
) -> Tuple[Path, Path]:
    """Write the NPZ and JSON files atomically.

    Existing files are never overwritten unless ``overwrite=True``.
    """

    landmarks_path = Path(landmarks_path)
    metadata_path = Path(metadata_path)

    if not overwrite and (
        landmarks_path.exists() or metadata_path.exists()
    ):
        raise FileExistsError(
            f"Sequence already exists: {landmarks_path} or {metadata_path}"
        )

    _write_npz_atomic(landmarks_path, arrays)
    _write_json_atomic(metadata_path, metadata)

    return landmarks_path, metadata_path


def _write_npz_atomic(
    path: Path,
    arrays: Mapping[str, np.ndarray],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.stem}.",
        suffix=".npz",
        dir=str(path.parent),
    )
    os.close(file_descriptor)
    temporary_path = Path(temporary_name)

    try:
        with open(temporary_path, "wb") as handle:
            np.savez_compressed(handle, **arrays)
        os.replace(temporary_path, path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def _write_json_atomic(
    path: Path,
    data: Mapping[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.stem}.",
        suffix=".json",
        dir=str(path.parent),
    )
    os.close(file_descriptor)
    temporary_path = Path(temporary_name)

    try:
        with open(temporary_path, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def load_sequence_arrays(path: Path) -> Dict[str, np.ndarray]:
    """Load an NPZ sequence into a dictionary of arrays."""

    with np.load(Path(path)) as data:
        return {key: data[key] for key in data.files}


def load_metadata(path: Path) -> Dict[str, Any]:
    with open(Path(path), "r", encoding="utf-8") as handle:
        return json.load(handle)


def ensure_session_manifest(
    manifest_path: Path,
    *,
    participant_id: str,
    session_id: str,
    view: str,
    camera: Mapping[str, Any],
    detector: Mapping[str, Any],
    consent_reference: str = "",
    notes: str = "",
) -> Dict[str, Any]:
    """Create or update the manifest for a recording session."""

    participant_id = validate_participant_id(participant_id)
    session_id = validate_session_id(session_id)
    view = validate_view(view)
    manifest_path = Path(manifest_path)
    now = datetime.now().isoformat(timespec="seconds")

    if manifest_path.exists():
        manifest = load_metadata(manifest_path)
        for key, expected in (
            ("participant_id", participant_id),
            ("session_id", session_id),
            ("view", view),
        ):
            if manifest.get(key) != expected:
                raise ValueError(
                    f"Session manifest mismatch for {key}: "
                    f"{manifest.get(key)!r} != {expected!r}"
                )
        manifest["updated_at"] = now
        manifest["camera"] = dict(camera)
        manifest["detector"] = dict(detector)
        if consent_reference:
            manifest["consent_reference"] = consent_reference
        if notes:
            manifest["notes"] = notes
        _write_json_atomic(manifest_path, manifest)
        return manifest

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "participant_id": participant_id,
        "session_id": session_id,
        "view": view,
        "created_at": now,
        "updated_at": now,
        "camera": dict(camera),
        "detector": dict(detector),
        "consent_reference": consent_reference,
        "notes": notes,
        "video_policy": VIDEO_POLICY,
        "sequences": [],
    }
    _write_json_atomic(manifest_path, manifest)
    return manifest


def add_sequence_to_manifest(
    manifest_path: Path,
    sequence_id: str,
) -> Dict[str, Any]:
    """Append a sequence identifier to an existing session manifest."""

    manifest_path = Path(manifest_path)
    if not manifest_path.exists():
        raise FileNotFoundError(f"Session manifest not found: {manifest_path}")

    manifest = load_metadata(manifest_path)
    sequences = manifest.setdefault("sequences", [])
    if sequence_id not in sequences:
        sequences.append(sequence_id)
    manifest["updated_at"] = datetime.now().isoformat(timespec="seconds")
    _write_json_atomic(manifest_path, manifest)
    return manifest


def rebuild_recording_summary(
    landmark_root: Path,
    summary_path: Path,
) -> int:
    """Rebuild the recording summary CSV from all sequence metadata files."""

    landmark_root = Path(landmark_root)
    summary_path = Path(summary_path)

    rows: List[Dict[str, Any]] = []
    if landmark_root.exists():
        for metadata_path in sorted(landmark_root.rglob("*.json")):
            if metadata_path.name == "session.json":
                continue
            try:
                metadata = load_metadata(metadata_path)
            except (OSError, json.JSONDecodeError):
                continue
            if "sequence_id" not in metadata:
                continue
            rows.append(_summary_row(metadata))

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{summary_path.stem}.",
        suffix=".csv",
        dir=str(summary_path.parent),
    )
    os.close(file_descriptor)
    temporary_path = Path(temporary_name)

    try:
        with open(
            temporary_path,
            "w",
            newline="",
            encoding="utf-8",
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, summary_path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise

    return len(rows)


def _summary_row(metadata: Mapping[str, Any]) -> Dict[str, Any]:
    warnings = metadata.get("warnings") or []
    if isinstance(warnings, (list, tuple)):
        warnings_text = ";".join(str(warning) for warning in warnings)
    else:
        warnings_text = str(warnings)

    return {
        "sequence_id": metadata.get("sequence_id", ""),
        "participant_id": metadata.get("participant_id", ""),
        "session_id": metadata.get("session_id", ""),
        "view": metadata.get("view", ""),
        "walk_id": metadata.get("walk_id", ""),
        "direction": metadata.get("direction", ""),
        "recorded_at": metadata.get("recorded_at", ""),
        "n_frames": metadata.get("n_frames", ""),
        "n_valid_frames": metadata.get("n_valid_frames", ""),
        "valid_frame_ratio": metadata.get("valid_frame_ratio", ""),
        "shoulder_visibility_ratio": metadata.get(
            "shoulder_visibility_ratio", ""
        ),
        "hip_visibility_ratio": metadata.get(
            "hip_visibility_ratio", ""
        ),
        "knee_visibility_ratio": metadata.get(
            "knee_visibility_ratio", ""
        ),
        "ankle_visibility_ratio": metadata.get(
            "ankle_visibility_ratio", ""
        ),
        "mean_key_visibility": metadata.get("mean_key_visibility", ""),
        "qc_status": metadata.get("qc_status", ""),
        "warnings": warnings_text,
        "interrupted": metadata.get("interrupted", ""),
        "video_path": metadata.get("video_path") or "",
        "landmarks_path": metadata.get("landmarks_path", ""),
    }


def relative_to_project(path: Optional[Path], project_root: Path) -> Optional[str]:
    """Return a portable project-relative POSIX path for metadata."""

    if path is None:
        return None
    path = Path(path)
    try:
        return path.resolve().relative_to(
            Path(project_root).resolve()
        ).as_posix()
    except ValueError:
        return path.as_posix()


def _finite_or_none(value: float) -> Optional[float]:
    if value is None or not math.isfinite(float(value)):
        return None
    return float(value)
