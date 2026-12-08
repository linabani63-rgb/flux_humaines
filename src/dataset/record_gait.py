"""Interactive webcam recorder for the gait dataset (STEP 1).

The recorder saves:

- a temporary raw video per walking sequence (optional);
- one NPZ file with 33 landmarks per frame (x, y, z, visibility);
- one JSON metadata file per sequence;
- one JSON manifest per participant/session;
- a CSV summary of all recordings.

The video is written from the original frame, without overlays. Overlays are
only drawn in the preview window.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from pose.pose_detector import (  # noqa: E402
    create_pose_detector,
    detect_pose,
    draw_skeleton,
)
from dataset.landmark_extractor import (  # noqa: E402
    DETECTOR_CONFIG,
    KEY_JOINT_GROUPS,
    FrameLandmarks,
    LandmarkExtractor,
)
from dataset.gait_storage import (  # noqa: E402
    DIRECTIONS,
    VIEWS,
    add_sequence_to_manifest,
    build_sequence_arrays,
    build_sequence_id,
    build_sequence_metadata,
    compute_sequence_qc,
    ensure_session_manifest,
    next_walk_id,
    rebuild_recording_summary,
    relative_to_project,
    save_sequence_atomic,
    validate_direction,
    validate_participant_id,
    validate_session_id,
    validate_view,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Record webcam walking sequences and extract MediaPipe "
            "landmarks for the gait dataset (STEP 1)."
        )
    )
    parser.add_argument(
        "--participant",
        required=True,
        help="Stable pseudonymous participant ID, e.g. P01.",
    )
    parser.add_argument(
        "--session",
        required=True,
        help="Session ID, e.g. S01.",
    )
    parser.add_argument(
        "--direction",
        choices=DIRECTIONS,
        default="LR",
        help="Walking direction: LR (left-to-right) or RL.",
    )
    parser.add_argument(
        "--view",
        choices=VIEWS,
        default="LAT",
        help="Camera view: LAT (lateral) or FRT (frontal, later).",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="OpenCV camera index (default: 0).",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=0,
        help="Requested camera width (0 = camera default).",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=0,
        help="Requested camera height (0 = camera default).",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=30.0,
        help="Nominal video FPS when the camera does not report one.",
    )
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=8.0,
        help="Automatic recording stop after this duration.",
    )
    parser.add_argument(
        "--countdown-seconds",
        type=float,
        default=3.0,
        help="Countdown before recording starts.",
    )
    parser.add_argument(
        "--visibility-threshold",
        type=float,
        default=0.5,
        help="Minimum landmark visibility for the validity mask.",
    )
    parser.add_argument(
        "--no-video",
        action="store_true",
        help="Do not save the raw video; store landmarks only.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing an existing sequence (disabled by default).",
    )
    parser.add_argument(
        "--notes",
        default="",
        help="Optional session/sequence notes.",
    )
    parser.add_argument(
        "--consent-reference",
        default="",
        help="Pseudonymous consent form reference.",
    )
    parser.add_argument(
        "--landmarks-root",
        default=str(PROJECT_ROOT / "data" / "raw" / "landmarks"),
        help="Root folder for landmark NPZ/JSON files.",
    )
    parser.add_argument(
        "--videos-root",
        default=str(PROJECT_ROOT / "data" / "raw" / "videos"),
        help="Root folder for temporary raw videos.",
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
    parser.add_argument(
        "--window-name",
        default="Gait Dataset Recorder - STEP 1",
        help="OpenCV preview window title.",
    )
    return parser


def validate_args(args: argparse.Namespace) -> None:
    args.participant = validate_participant_id(args.participant)
    args.session = validate_session_id(args.session)
    args.view = validate_view(args.view)
    args.direction = validate_direction(args.direction)

    if args.max_seconds <= 0:
        raise ValueError("--max-seconds must be > 0")
    if args.countdown_seconds < 0:
        raise ValueError("--countdown-seconds must be >= 0")
    if not 0.0 <= args.visibility_threshold <= 1.0:
        raise ValueError(
            "--visibility-threshold must be between 0 and 1"
        )
    if args.fps <= 0:
        raise ValueError("--fps must be > 0")
    if args.width < 0 or args.height < 0:
        raise ValueError("--width and --height must be >= 0")


def open_camera(
    args: argparse.Namespace,
) -> Tuple[cv2.VideoCapture, int, int, float]:
    capture = cv2.VideoCapture(args.camera)
    if not capture.isOpened():
        raise RuntimeError(
            f"Cannot open camera index {args.camera}"
        )

    if args.width > 0:
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    if args.height > 0:
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    success, frame = capture.read()
    if not success:
        capture.release()
        raise RuntimeError("Cannot read a frame from the camera")

    frame_height, frame_width = frame.shape[:2]
    camera_fps = float(capture.get(cv2.CAP_PROP_FPS))
    if not math.isfinite(camera_fps) or not 0 < camera_fps <= 240:
        camera_fps = float(args.fps)

    return capture, frame_width, frame_height, camera_fps


def create_video_writer(
    base_path: Path,
    fps: float,
    width: int,
    height: int,
) -> Tuple[cv2.VideoWriter, Path]:
    """Create a video writer, trying MP4 first and AVI/MJPG as fallback."""

    base_path.parent.mkdir(parents=True, exist_ok=True)

    attempts = (
        (".mp4", "mp4v"),
        (".avi", "MJPG"),
    )
    for suffix, codec in attempts:
        video_path = base_path.with_suffix(suffix)
        writer = cv2.VideoWriter(
            str(video_path),
            cv2.VideoWriter_fourcc(*codec),
            fps,
            (width, height),
        )
        if writer.isOpened():
            return writer, video_path
        writer.release()

    raise RuntimeError(
        "No video codec available (tried mp4v and MJPG)"
    )


def draw_info_panel(
    frame: np.ndarray,
    lines: List[str],
    origin: Tuple[int, int] = (10, 10),
    alpha: float = 0.60,
) -> None:
    if not lines:
        return

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    thickness = 1
    line_height = 22
    padding = 8

    text_sizes = [
        cv2.getTextSize(line, font, font_scale, thickness)[0]
        for line in lines
    ]
    panel_width = max(width for width, _ in text_sizes) + 2 * padding
    panel_height = line_height * len(lines) + 2 * padding
    x, y = origin

    overlay = frame.copy()
    cv2.rectangle(
        overlay,
        (x, y),
        (x + panel_width, y + panel_height),
        (0, 0, 0),
        -1,
    )
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

    for index, line in enumerate(lines):
        text_y = y + padding + line_height * (index + 1) - 6
        cv2.putText(
            frame,
            line,
            (x + padding, text_y),
            font,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )


def live_valid_ratio(frames: List[FrameLandmarks]) -> float:
    if not frames:
        return 0.0
    return float(sum(1 for frame in frames if frame.frame_valid) / len(frames))


def live_group_ratios(
    frames: List[FrameLandmarks],
) -> dict:
    ratios = {}
    for group_name, indices in KEY_JOINT_GROUPS.items():
        if not frames:
            ratios[group_name] = 0.0
            continue
        visible = sum(
            1
            for frame in frames
            if all(int(frame.mask[index]) == 1 for index in indices)
        )
        ratios[group_name] = float(visible / len(frames))
    return ratios


def format_percent(value: float) -> str:
    return f"{value * 100:.0f}%"


def draw_preview(
    frame: np.ndarray,
    args: argparse.Namespace,
    walk_id: str,
    direction: str,
    recording: bool,
    elapsed_seconds: float,
    frames: List[FrameLandmarks],
    extracted: FrameLandmarks,
    results,
    countdown_remaining: Optional[float],
    message: str,
) -> np.ndarray:
    display = frame.copy()

    if extracted.pose_detected:
        draw_skeleton(display, results)

    valid_ratio = live_valid_ratio(frames)
    group_ratios = live_group_ratios(frames)
    state = "RECORDING" if recording else "READY"
    state_color = (0, 0, 255) if recording else (0, 200, 0)

    lines = [
        f"Participant {args.participant} | Session {args.session} | View {args.view}",
        f"Walk {walk_id} | Direction {direction} | {state}",
        (
            f"Time {elapsed_seconds:.1f}/{args.max_seconds:.1f}s"
            f" | Frames {len(frames)} | Valid {format_percent(valid_ratio)}"
        ),
        (
            f"Shoulders {format_percent(group_ratios['shoulders'])}"
            f" | Hips {format_percent(group_ratios['hips'])}"
            f" | Knees {format_percent(group_ratios['knees'])}"
            f" | Ankles {format_percent(group_ratios['ankles'])}"
        ),
        (
            f"Pose: {'YES' if extracted.pose_detected else 'NO'}"
            f" | Key joints {extracted.n_key_joints_visible}/8"
        ),
    ]
    draw_info_panel(display, lines)

    cv2.putText(
        display,
        state,
        (10, 160),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        state_color,
        2,
    )

    if message:
        cv2.putText(
            display,
            message,
            (10, display.shape[0] - 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )

    cv2.putText(
        display,
        "SPACE start/stop | D direction | Q quit",
        (10, display.shape[0] - 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    if countdown_remaining is not None:
        countdown_value = max(1, int(math.ceil(countdown_remaining)))
        text = str(countdown_value)
        text_size = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, 3.0, 6
        )[0]
        text_x = (display.shape[1] - text_size[0]) // 2
        text_y = (display.shape[0] + text_size[1]) // 2
        cv2.putText(
            display,
            text,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            3.0,
            (0, 0, 255),
            6,
            cv2.LINE_AA,
        )

    return display


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()

    try:
        validate_args(args)
    except ValueError as error:
        print(f"Argument error: {error}")
        return 2

    landmarks_root = Path(args.landmarks_root)
    videos_root = Path(args.videos_root)
    summary_path = Path(args.summary_path)

    try:
        capture, frame_width, frame_height, camera_fps = open_camera(args)
    except RuntimeError as error:
        print(f"Camera error: {error}")
        return 1

    landmark_session_dir = (
        landmarks_root / args.participant / args.session
    )
    video_session_dir = videos_root / args.participant / args.session
    manifest_path = landmark_session_dir / "session.json"

    camera_info = {
        "index": args.camera,
        "width": frame_width,
        "height": frame_height,
        "fps": round(camera_fps, 2),
    }

    try:
        ensure_session_manifest(
            manifest_path,
            participant_id=args.participant,
            session_id=args.session,
            view=args.view,
            camera=camera_info,
            detector=DETECTOR_CONFIG,
            consent_reference=args.consent_reference,
            notes=args.notes,
        )
    except Exception as error:
        print(f"Session manifest error: {error}")
        capture.release()
        return 1

    try:
        pose = create_pose_detector()
    except Exception as error:
        print(f"MediaPipe initialization error: {error}")
        capture.release()
        return 1

    extractor = LandmarkExtractor(args.visibility_threshold)
    walk_id = next_walk_id(
        landmarks_root,
        videos_root,
        args.participant,
        args.session,
        args.view,
    )
    direction = args.direction

    frames: List[FrameLandmarks] = []
    frame_indices: List[int] = []
    timestamps: List[float] = []
    recording = False
    recording_start: Optional[float] = None
    video_writer: Optional[cv2.VideoWriter] = None
    video_path: Optional[Path] = None
    frame_counter = 0
    countdown_start: Optional[float] = None
    message = "Ready. Press SPACE to start."

    def start_recording() -> bool:
        nonlocal video_writer, video_path, frames, frame_indices, timestamps
        nonlocal recording, recording_start, message

        sequence_id = build_sequence_id(
            args.participant,
            args.session,
            args.view,
            walk_id,
            direction,
        )
        landmarks_path = landmark_session_dir / f"{sequence_id}.npz"
        metadata_path = landmark_session_dir / f"{sequence_id}.json"

        candidates = [landmarks_path, metadata_path]
        if not args.no_video:
            candidates.extend([
                video_session_dir / f"{sequence_id}.mp4",
                video_session_dir / f"{sequence_id}.avi",
            ])
        existing = [path for path in candidates if path.exists()]
        if existing and not args.overwrite:
            message = (
                f"Cannot start: {existing[0].name} exists "
                "(use --overwrite)"
            )
            print(message)
            return False

        writer = None
        selected_video_path = None
        if not args.no_video:
            try:
                writer, selected_video_path = create_video_writer(
                    video_session_dir / sequence_id,
                    camera_fps,
                    frame_width,
                    frame_height,
                )
            except RuntimeError as error:
                message = f"Video writer error: {error}"
                print(message)
                return False

        frames = []
        frame_indices = []
        timestamps = []
        recording_start = None
        video_writer = writer
        video_path = selected_video_path
        recording = True
        message = f"Recording {sequence_id}"
        print(message)
        return True

    def stop_recording(interrupted: bool = False) -> None:
        nonlocal video_writer, video_path, recording, recording_start
        nonlocal frames, frame_indices, timestamps, walk_id, message

        if video_writer is not None:
            video_writer.release()
            video_writer = None

        if not frames:
            message = "No frames recorded; nothing saved."
            print(message)
            recording = False
            recording_start = None
            video_path = None
            return

        sequence_id = build_sequence_id(
            args.participant,
            args.session,
            args.view,
            walk_id,
            direction,
        )
        landmarks_path = landmark_session_dir / f"{sequence_id}.npz"
        metadata_path = landmark_session_dir / f"{sequence_id}.json"

        try:
            arrays = build_sequence_arrays(
                frames, frame_indices, timestamps
            )
            qc = compute_sequence_qc(
                arrays["landmarks"],
                arrays["mask"],
                arrays["frame_valid"],
                interrupted=interrupted,
            )
            metadata = build_sequence_metadata(
                sequence_id=sequence_id,
                participant_id=args.participant,
                session_id=args.session,
                view=args.view,
                walk_id=walk_id,
                direction=direction,
                recorded_at=datetime.now().isoformat(
                    timespec="seconds"
                ),
                nominal_fps=args.fps,
                frame_width=frame_width,
                frame_height=frame_height,
                arrays=arrays,
                qc=qc,
                visibility_threshold=args.visibility_threshold,
                video_path=relative_to_project(
                    video_path, PROJECT_ROOT
                ),
                landmarks_path=relative_to_project(
                    landmarks_path, PROJECT_ROOT
                ) or "",
                detector=DETECTOR_CONFIG,
                interrupted=interrupted,
                notes=args.notes,
                timestamp_source="perf_counter",
            )
            save_sequence_atomic(
                landmarks_path,
                metadata_path,
                arrays,
                metadata,
                overwrite=args.overwrite,
            )
            add_sequence_to_manifest(manifest_path, sequence_id)
        except Exception as error:
            message = (
                f"Save error: {error}. Raw files kept for inspection."
            )
            print(message)
        else:
            try:
                rebuild_recording_summary(
                    landmarks_root, summary_path
                )
            except Exception as error:
                print(f"Summary warning: {error}")

            message = (
                f"Saved {sequence_id} | QC {qc.qc_status} | "
                f"valid {qc.valid_frame_ratio * 100:.1f}%"
            )
            print(message)
            for warning in qc.warnings:
                print(f"  warning: {warning}")
        finally:
            recording = False
            recording_start = None
            frames = []
            frame_indices = []
            timestamps = []
            video_path = None
            walk_id = next_walk_id(
                landmarks_root,
                videos_root,
                args.participant,
                args.session,
                args.view,
            )

    print("\nGait dataset recorder (STEP 1)")
    print(f"Participant: {args.participant}")
    print(f"Session: {args.session}")
    print(f"View: {args.view}")
    print(f"Next walk: {walk_id}")
    print(f"Landmarks: {landmark_session_dir}")
    print(f"Videos: {video_session_dir}")
    print(f"Summary: {summary_path}")
    print("\nControls:")
    print("  SPACE  start countdown / stop recording")
    print("  D      toggle walking direction")
    print("  Q      quit")
    print("\nThe raw video is saved without overlays.")

    try:
        while True:
            success, frame = capture.read()
            if not success:
                print("Camera read error.")
                if recording:
                    stop_recording(interrupted=True)
                break

            frame_counter += 1
            results = detect_pose(frame, pose)
            extracted = extractor.extract(results)
            now = time.perf_counter()

            if countdown_start is not None:
                if now - countdown_start >= args.countdown_seconds:
                    countdown_start = None
                    start_recording()

            if recording:
                if recording_start is None:
                    recording_start = now
                elapsed = now - recording_start
                frames.append(extracted)
                frame_indices.append(frame_counter)
                timestamps.append(elapsed)

                if video_writer is not None:
                    # Original frame, before any preview overlay.
                    video_writer.write(frame)

                if elapsed >= args.max_seconds:
                    stop_recording()

            elapsed_display = 0.0
            if recording and recording_start is not None:
                elapsed_display = now - recording_start

            countdown_remaining = None
            if countdown_start is not None:
                countdown_remaining = max(
                    0.0,
                    args.countdown_seconds - (now - countdown_start),
                )

            preview = draw_preview(
                frame,
                args,
                walk_id,
                direction,
                recording,
                elapsed_display,
                frames,
                extracted,
                results,
                countdown_remaining,
                message,
            )
            cv2.imshow(args.window_name, preview)

            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                if recording:
                    stop_recording()
                elif countdown_start is not None:
                    countdown_start = None
                    message = "Countdown cancelled."
                else:
                    countdown_start = time.perf_counter()
                    message = "Get ready..."
            elif key in (ord("d"), ord("D")):
                if not recording and countdown_start is None:
                    direction = "RL" if direction == "LR" else "LR"
                    message = f"Direction set to {direction}."
            elif key in (ord("q"), 27):
                if recording:
                    stop_recording(interrupted=True)
                break

    except KeyboardInterrupt:
        print("\nInterrupted by user.")
        if recording:
            stop_recording(interrupted=True)
    finally:
        if video_writer is not None:
            video_writer.release()
        capture.release()
        pose.close()
        cv2.destroyAllWindows()

        try:
            rebuild_recording_summary(landmarks_root, summary_path)
        except Exception as error:
            print(f"Summary error: {error}")

        print("Recorder stopped.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
