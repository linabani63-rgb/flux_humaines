
import cv2
import json
import numpy as np
from pathlib import Path


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

ZONE_FILE = PROJECT_ROOT / "data" / "zones" / "restricted_zone.json"


def load_zone(frame_width, frame_height):

    if not ZONE_FILE.exists():
        raise FileNotFoundError(
            f"Zone file not found: {ZONE_FILE}"
        )

    with open(ZONE_FILE, "r", encoding="utf-8") as file:
        zone_data = json.load(file)

    normalized_points = zone_data["points"]

    # Convert normalized coordinates into current frame pixels
    polygon = np.array(
        [
            [
                round(point["x"] * frame_width),
                round(point["y"] * frame_height)
            ]
            for point in normalized_points
        ],
        dtype=np.int32
    )

    return polygon


def is_inside_zone(point, polygon):

    result = cv2.pointPolygonTest(
        polygon,
        point,
        False
    )

    return result >= 0


def draw_zone(frame, polygon):

    overlay = frame.copy()

    cv2.fillPoly(
        overlay,
        [polygon],
        (0, 255, 0)
    )

    cv2.addWeighted(
        overlay,
        0.20,
        frame,
        0.80,
        0,
        frame
    )

    cv2.polylines(
        frame,
        [polygon],
        True,
        (0, 255, 0),
        2
    )

    return frame
