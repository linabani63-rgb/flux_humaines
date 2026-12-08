
import csv
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from kinematics.motion_analyzer import KinematicsState, MotionAnalyzer

from pose.pose_detector import (
    create_pose_detector,
    detect_pose,
    draw_skeleton,
    get_hip_center
)

from zones.zone_manager import (
    load_zone,
    is_inside_zone,
    draw_zone
)


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
CSV_LOG_PATH = PROJECT_ROOT / "outputs" / "reports" / "kinematics_log.csv"


# ==========================================
# WP3 CONFIGURATION
# ==========================================

# Number of pixels representing one metre in the camera scene.
# Leave None when the scene has not been calibrated: physical speed is then
# reported as unavailable instead of being estimated.
PIXELS_PER_METER = None

# A gap longer than this (seconds) between two valid hip samples resets the
# motion reference and invalidates the restricted-zone occupancy timer.
DETECTION_GAP_TIMEOUT_S = 2.0

MAX_TRAJECTORY_POINTS = 60
MOVING_AVERAGE_WINDOW = 5
DIRECTION_THRESHOLD_PX = 5.0

# Flush the CSV every N recorded samples to limit disk writes per frame.
CSV_FLUSH_EVERY = 30

CSV_FIELDS = [
    "timestamp",
    "x_pixel",
    "y_pixel",
    "x_normalized",
    "y_normalized",
    "distance_px",
    "velocity_px_s",
    "velocity_m_s",
    "acceleration_px_s2",
    "direction",
    "average_velocity_px_s",
    "inside_zone",
    "dwell_time_seconds",
]


def open_kinematics_log(path):
    """Create/overwrite the CSV log and return (file, DictWriter)."""

    path.parent.mkdir(parents=True, exist_ok=True)

    log_file = open(path, "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(log_file, fieldnames=CSV_FIELDS)
    writer.writeheader()

    return log_file, writer


def _rounded(value, digits=2):
    """Round a value for the CSV, using an empty cell when unavailable."""

    return "" if value is None else round(value, digits)


def write_kinematics_row(writer, state: KinematicsState):
    """Append one valid measurement to the CSV log."""

    writer.writerow({
        "timestamp": datetime.now().isoformat(timespec="milliseconds"),
        "x_pixel": state.x_pixel,
        "y_pixel": state.y_pixel,
        "x_normalized": round(state.x_normalized, 6),
        "y_normalized": round(state.y_normalized, 6),
        "distance_px": _rounded(state.distance_px),
        "velocity_px_s": _rounded(state.velocity_px_s),
        "velocity_m_s": _rounded(state.velocity_m_s, 4),
        "acceleration_px_s2": _rounded(state.acceleration_px_s2),
        "direction": state.direction,
        "average_velocity_px_s": _rounded(
            state.average_velocity_px_s
        ),
        "inside_zone": state.inside_zone,
        "dwell_time_seconds": round(state.dwell_time_seconds, 2),
    })


def _format_number(value, digits=1):
    return "N/A" if value is None else f"{value:.{digits}f}"


def build_kinematics_lines(state: KinematicsState):
    """Build the text lines of the real-time kinematics overlay."""

    if state.velocity_m_s is None:
        physical_speed = "N/A (not calibrated)"
    else:
        physical_speed = f"{state.velocity_m_s:.2f} m/s"

    return [
        f"Pos: ({state.x_pixel}, {state.y_pixel})",
        f"V inst: {_format_number(state.velocity_px_s)} px/s",
        f"V avg: {_format_number(state.average_velocity_px_s)} px/s",
        f"V phys: {physical_speed}",
        f"Accel: {_format_number(state.acceleration_px_s2)} px/s2",
        f"Dir: {state.direction}",
        f"Dwell in zone: {state.dwell_time_seconds:.1f} s",
    ]


def draw_info_panel(frame, lines, origin=(10, 45), alpha=0.55):
    """Draw a semi-transparent panel containing white text lines."""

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
        -1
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
            cv2.LINE_AA
        )


def draw_trajectory(frame, analyzer: MotionAnalyzer):
    """Draw the trajectory, split at detection gaps."""

    for segment in analyzer.trajectory_segments:
        if len(segment) < 2:
            continue

        points = np.array(segment, dtype=np.int32)
        cv2.polylines(
            frame,
            [points],
            False,
            (255, 0, 255),
            2
        )

    points = analyzer.trajectory_points
    if points:
        cv2.circle(frame, points[-1], 4, (255, 0, 255), -1)


def main():

    # ==========================================
    # 1. OPEN WEBCAM
    # ==========================================

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Cannot open webcam.")
        return

    # Read first frame to get resolution
    ret, frame = cap.read()

    if not ret:
        print("Error: Cannot read webcam.")
        cap.release()
        return

    height, width, _ = frame.shape

    print(f"Webcam resolution: {width}x{height}")

    # ==========================================
    # 2. LOAD RESTRICTED ZONE
    # ==========================================

    try:
        polygon = load_zone(width, height)
        print("Restricted zone loaded successfully.")

    except (FileNotFoundError, KeyError, ValueError) as error:
        print(f"Zone loading error: {error}")
        cap.release()
        return

    # ==========================================
    # 3. INITIALIZE MEDIAPIPE AND ANALYZERS
    # ==========================================

    pose = create_pose_detector()

    analyzer = MotionAnalyzer(
        max_trajectory_points=MAX_TRAJECTORY_POINTS,
        moving_average_window=MOVING_AVERAGE_WINDOW,
        direction_threshold_px=DIRECTION_THRESHOLD_PX,
        pixels_per_meter=PIXELS_PER_METER,
        detection_gap_timeout=DETECTION_GAP_TIMEOUT_S
    )

    try:
        csv_file, csv_writer = open_kinematics_log(CSV_LOG_PATH)
    except OSError as error:
        print(f"CSV log error: {error}")
        pose.close()
        cap.release()
        return

    rows_since_flush = 0

    print("\nHuman Flow Analysis started.")
    print(f"Kinematics CSV log: {CSV_LOG_PATH}")
    print("Press Q to quit.")

    # ==========================================
    # 4. MAIN LOOP
    # ==========================================

    try:

        while True:

            ret, frame = cap.read()

            if not ret:
                print("Webcam reading error.")
                break

            height, width, _ = frame.shape

            # Detect human pose
            results = detect_pose(frame, pose)

            # Draw restricted zone (WP2)
            draw_zone(frame, polygon)

            # Default status
            status = "NO PERSON DETECTED"
            status_color = (0, 165, 255)
            state = None

            # ==================================
            # 5. KINEMATICS (WP3)
            # ==================================

            hip_center = get_hip_center(results)

            if hip_center is not None:

                hip_x, hip_y = hip_center

                # Normalized coordinates -> pixels
                hip_pixel_x = int(round(hip_x * width))
                hip_pixel_y = int(round(hip_y * height))

                point = (hip_pixel_x, hip_pixel_y)

                # Check if person is inside restricted zone (WP2)
                inside = is_inside_zone(point, polygon)

                if inside:
                    status = "INTRUSION DETECTED!"
                    status_color = (0, 0, 255)
                else:
                    status = "AUTHORIZED"
                    status_color = (0, 255, 0)

                # Kinematic measurements (WP3)
                state = analyzer.update(
                    hip_x,
                    hip_y,
                    width,
                    height,
                    inside,
                    timestamp=time.perf_counter()
                )

                # Record only valid hip measurements
                write_kinematics_row(csv_writer, state)
                rows_since_flush += 1

                if rows_since_flush >= CSV_FLUSH_EVERY:
                    csv_file.flush()
                    rows_since_flush = 0

                draw_trajectory(frame, analyzer)

                # Draw hip center
                cv2.circle(frame, point, 8, (255, 0, 255), -1)

            else:
                # No valid pose: pause kinematics and let the analyzer
                # invalidate stale references after the configured timeout.
                analyzer.register_missing(time.perf_counter())

            # ==================================
            # 6. DRAW SKELETON
            # ==================================

            draw_skeleton(frame, results)

            # ==================================
            # 7. DISPLAY STATUS AND METRICS
            # ==================================

            if state is not None:
                draw_info_panel(frame, build_kinematics_lines(state))
            else:
                draw_info_panel(
                    frame,
                    ["No valid pose - kinematics paused"]
                )

            cv2.putText(
                frame,
                status,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                status_color,
                2
            )

            cv2.imshow(
                "Human Flow Analysis - Intrusion Detection",
                frame
            )

            # Quit with Q
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:

        pose.close()
        cap.release()
        cv2.destroyAllWindows()
        csv_file.close()

        print("System stopped successfully.")


if __name__ == "__main__":
    main()
