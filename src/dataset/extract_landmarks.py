"""Batch landmark extraction from existing gait videos (STEP 1).

This tool reuses the exact same MediaPipe detector and LandmarkExtractor as
the live recorder. It is useful when videos were recorded without live
landmark extraction, or when a sequence must be reprocessed.

The raw video is never deleted or modified.
"""

from __future__ import annotations

import argparse
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from pose.pose_detector import (  # noqa: E402
    create_pose_detector,
    detect_pose,
)
from dataset.landmark_extractor import (  # noqa: E402
    DETECTOR_CONFIG,
    LandmarkExtractor,
)
from dataset.gait_storage import (  # noqa: E402
    SequenceId,
    add_sequence_to_manifest,
    build_sequence_arrays,
    build_sequence_metadata,
    compute_sequence_qc,
    ensure_session_manifest,
    parse_sequence_id,
    rebuild_recording_summary,
    relative_to_project,
    save_sequence_atomic,
    validate_participant_id,
    validate_session_id,
)


VIDEO_SUFFIXES = (".mp4", ".avi")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Extract MediaPipe landmarks from existing gait videos "
            "(STEP 1)."
        )
    )
    parser.add_argument(
        "--video-root",
        default=str(PROJECT_ROOT / "data" / "raw" / "videos"),
        help="Root folder containing raw videos.",
    )
    parser.add_argument(
        "--landmark-root",
        default=str(PROJECT_ROOT / "data" / "raw" / "landmarks"),
        help="Root folder for generated NPZ/JSON files.",
    )
    parser.add_argument(
        "--participant",
        default=None,
        help="Only process this participant ID.",
    )
    parser.add_argument(
        "--session",
        default=None,
        help="Only process this session ID.",
    )
    parser.add_argument(
        "--visibility-threshold",
        type=float,
        default=0.5,
        help="Minimum landmark visibility for the validity mask.",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=30.0,
        help="Fallback FPS when the video does not report one.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Reprocess sequences even when NPZ/JSON already exist.",
    )
    parser.add_argument(
        "--notes",
        default="",
        help="Optional notes stored in sequence metadata.",
    )
    parser.add_argument(
        "--summary-path",
        default=str(
            PROJECT_ROOT
            / "outputs"
            / "reports"
            / "dataset_recording_summary.csv"
        ),
        help="Recording summary CSV path.",
    )
    return parser


def validate_args(args: argparse.Namespace) -> None:
    if args.participant is not None:
        args.participant = validate_participant_id(args.participant)
    if args.session is not None:
        args.session = validate_session_id(args.session)
    if not 0.0 <= args.visibility_threshold <= 1.0:
        raise ValueError(
            "--visibility-threshold must be between 0 and 1"
        )
    if args.fps <= 0:
        raise ValueError("--fps must be > 0")


def find_videos(
    video_root: Path,
    participant: Optional[str],
    session: Optional[str],
) -> List[Tuple[Path, SequenceId]]:
    videos: List[Tuple[Path, SequenceId]] = []
    if not video_root.exists():
        return videos

    for path in sorted(video_root.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() not in VIDEO_SUFFIXES:
            continue
        parsed = parse_sequence_id(path.stem)
        if parsed is None:
            print(f"Skipping unrecognised filename: {path}")
            continue
        if participant is not None and parsed.participant_id != participant:
            continue
        if session is not None and parsed.session_id != session:
            continue
        videos.append((path, parsed))

    return videos


def extract_one_video(
    video_path: Path,
    parsed: SequenceId,
    args: argparse.Namespace,
    pose,
    extractor: LandmarkExtractor,
    landmark_root: Path,
) -> str:
    landmark_dir = (
        landmark_root / parsed.participant_id / parsed.session_id
    )
    landmarks_path = landmark_dir / f"{parsed.value}.npz"
    metadata_path = landmark_dir / f"{parsed.value}.json"
    manifest_path = landmark_dir / "session.json"

    if not args.overwrite and (
        landmarks_path.exists() or metadata_path.exists()
    ):
        print(f"Skipping existing sequence: {parsed.value}")
        return "skipped"

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        print(f"Cannot open video: {video_path}")
        return "failed"

    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(fps) or not 0 < fps <= 240:
            fps = float(args.fps)

        frame_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

        frames = []
        frame_indices = []
        timestamps = []
        frame_index = 0

        while True:
            success, frame = capture.read()
            if not success:
                break

            if frame_width <= 0 or frame_height <= 0:
                frame_height, frame_width = frame.shape[:2]

            results = detect_pose(frame, pose)
            extracted = extractor.extract(results)
            frames.append(extracted)
            frame_indices.append(frame_index)
            timestamps.append(frame_index / fps)
            frame_index += 1

        if not frames:
            print(f"No frames read from: {video_path}")
            return "failed"

        arrays = build_sequence_arrays(
            frames, frame_indices, timestamps
        )
        qc = compute_sequence_qc(
            arrays["landmarks"],
            arrays["mask"],
            arrays["frame_valid"],
        )

        recorded_at = datetime.fromtimestamp(
            video_path.stat().st_mtime
        ).isoformat(timespec="seconds")

        metadata = build_sequence_metadata(
            sequence_id=parsed.value,
            participant_id=parsed.participant_id,
            session_id=parsed.session_id,
            view=parsed.view,
            walk_id=parsed.walk_id,
            direction=parsed.direction,
            recorded_at=recorded_at,
            nominal_fps=fps,
            frame_width=frame_width,
            frame_height=frame_height,
            arrays=arrays,
            qc=qc,
            visibility_threshold=args.visibility_threshold,
            video_path=relative_to_project(video_path, PROJECT_ROOT),
            landmarks_path=relative_to_project(
                landmarks_path, PROJECT_ROOT
            ) or "",
            detector=DETECTOR_CONFIG,
            interrupted=False,
            notes=args.notes or "Batch extraction from existing video.",
            timestamp_source="video_fps",
        )

        save_sequence_atomic(
            landmarks_path,
            metadata_path,
            arrays,
            metadata,
            overwrite=args.overwrite,
        )

        ensure_session_manifest(
            manifest_path,
            participant_id=parsed.participant_id,
            session_id=parsed.session_id,
            view=parsed.view,
            camera={
                "index": None,
                "width": frame_width,
                "height": frame_height,
                "fps": round(fps, 2),
            },
            detector=DETECTOR_CONFIG,
            notes=args.notes or "Batch extraction session.",
        )
        add_sequence_to_manifest(manifest_path, parsed.value)

        print(
            f"Extracted {parsed.value}: {qc.n_frames} frames, "
            f"valid {qc.valid_frame_ratio * 100:.1f}%, "
            f"QC {qc.qc_status}"
        )
        for warning in qc.warnings:
            print(f"  warning: {warning}")
        return "processed"

    except Exception as error:
        print(f"Error processing {video_path}: {error}")
        return "failed"
    finally:
        capture.release()


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()

    try:
        validate_args(args)
    except ValueError as error:
        print(f"Argument error: {error}")
        return 2

    video_root = Path(args.video_root)
    landmark_root = Path(args.landmark_root)
    summary_path = Path(args.summary_path)

    videos = find_videos(
        video_root,
        args.participant,
        args.session,
    )
    if not videos:
        print(f"No matching videos found in: {video_root}")
        return 0

    try:
        pose = create_pose_detector()
    except Exception as error:
        print(f"MediaPipe initialization error: {error}")
        return 1

    extractor = LandmarkExtractor(args.visibility_threshold)
    processed = 0
    skipped = 0
    failed = 0

    try:
        for video_path, parsed in videos:
            status = extract_one_video(
                video_path,
                parsed,
                args,
                pose,
                extractor,
                landmark_root,
            )
            if status == "processed":
                processed += 1
            elif status == "skipped":
                skipped += 1
            else:
                failed += 1
    finally:
        pose.close()

    try:
        row_count = rebuild_recording_summary(
            landmark_root, summary_path
        )
        print(f"Recording summary updated: {summary_path} ({row_count} rows)")
    except Exception as error:
        print(f"Summary error: {error}")

    print(
        f"Done. Processed: {processed}, skipped: {skipped}, "
        f"failed: {failed}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
