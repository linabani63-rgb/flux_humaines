"""Annotation des images : squelette, boîte englobante, étiquette, zones, alerte.

Chaque personne est identifiée par son **squelette** (33 points) et un numéro
de piste ``P1``, ``P2``... Aucun visage n'est reconnu. La boîte englobante est
calculée à partir des points articulaires.

Le texte OpenCV (police Hershey) ne gère pas les accents : tout texte affiché
est converti en ASCII (« INTERDITE », « AUTORISEE »...).

Modes de confidentialité (``privacy``) :

* ``none``     : image d'origine + annotations ;
* ``blur``     : la boîte de la personne est floutée (le squelette reste visible) ;
* ``skeleton`` : fond noir, seuls zones, squelette et textes sont dessinés.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from common.skeleton import SKELETON_CONNECTIONS, skeleton_bbox
from zones.multi_zone import AUTHORIZED, BLIND, DETECTABLE, FORBIDDEN, RULE_KINDS, ZoneSet

# Couleurs BGR
LABEL_COLORS: Dict[str, Tuple[int, int, int]] = {
    "IMMOBILE": (200, 160, 60),
    "MARCHE": (80, 200, 80),
    "COURSE": (0, 150, 255),
    "CHUTE": (60, 60, 255),
    "AUTRE": (200, 120, 200),
    "INCONNU": (160, 160, 160),
}
ZONE_COLORS = {
    FORBIDDEN: (60, 60, 230),
    AUTHORIZED: (70, 200, 70),
    BLIND: (150, 150, 150),
    DETECTABLE: (220, 190, 60),
}
ZONE_TAGS = {
    FORBIDDEN: "INTERDITE",
    AUTHORIZED: "AUTORISEE",
    BLIND: "AVEUGLE",
    DETECTABLE: "DETECTABLE",
}
LEVEL_COLORS = {
    "AVERTISSEMENT": (0, 165, 255),
    "ALERTE": (40, 40, 220),
    "CRITIQUE": (30, 30, 190),
}
FONT = cv2.FONT_HERSHEY_SIMPLEX


def ascii_text(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")


@dataclass
class PersonOverlay:
    person_id: str = "P1"
    label: str = "INCONNU"
    confidence: Optional[float] = None
    speed_norm: Optional[float] = None
    zone_state: str = "HORS_ZONES"
    zone_name: str = ""
    alert_text: str = ""
    alert_level: str = ""


def draw_zones(frame: np.ndarray, zone_set: ZoneSet, highlighted: Sequence[str] = ()) -> None:
    h, w = frame.shape[:2]
    overlay = frame.copy()
    for zone in zone_set.zones:
        if zone.kind not in RULE_KINDS:
            continue                       # aveugle / détectable : contour seul
        poly = zone.polygon_px(w, h)
        cv2.fillPoly(overlay, [poly], ZONE_COLORS[zone.kind])
    alpha = 0.18
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    for zone in zone_set.zones:
        poly = zone.polygon_px(w, h)
        thick = 4 if zone.zone_id in highlighted else 2
        cv2.polylines(frame, [poly], True, ZONE_COLORS[zone.kind], thick)
        tag = f"{zone.name} ({ZONE_TAGS[zone.kind]})"
        x, y = int(poly[:, 0].min()), int(poly[:, 1].min())
        cv2.putText(frame, ascii_text(tag), (x + 4, max(14, y - 6)), FONT, 0.5,
                    ZONE_COLORS[zone.kind], 1, cv2.LINE_AA)
    for line in zone_set.lines:
        p1 = (int(line.p1_norm[0] * w), int(line.p1_norm[1] * h))
        p2 = (int(line.p2_norm[0] * w), int(line.p2_norm[1] * h))
        cv2.line(frame, p1, p2, (0, 215, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, ascii_text(line.name), (p1[0] + 4, p1[1] + 16), FONT, 0.45,
                    (0, 215, 255), 1, cv2.LINE_AA)


def draw_skeleton(frame: np.ndarray, row: np.ndarray, color: Tuple[int, int, int],
                  min_vis: float = 0.3) -> None:
    h, w = frame.shape[:2]
    pts: Dict[int, Tuple[int, int]] = {}
    for i in range(33):
        x, y, _, v = row[i]
        if np.isfinite(x) and np.isfinite(y) and np.isfinite(v) and v >= min_vis:
            pts[i] = (int(x * w), int(y * h))
    for a, b in SKELETON_CONNECTIONS:
        if a in pts and b in pts:
            cv2.line(frame, pts[a], pts[b], color, 2, cv2.LINE_AA)
    for p in pts.values():
        cv2.circle(frame, p, 3, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(frame, p, 3, color, 1, cv2.LINE_AA)


def _text_box(frame: np.ndarray, lines: Sequence[str], origin: Tuple[int, int],
              color: Tuple[int, int, int], scale: float = 0.5) -> None:
    x, y = origin
    sizes = [cv2.getTextSize(ascii_text(l), FONT, scale, 1)[0] for l in lines]
    box_w = max(s[0] for s in sizes) + 8
    line_h = max(s[1] for s in sizes) + 7
    box_h = line_h * len(lines) + 4
    y0 = max(0, y - box_h)
    x0 = min(max(0, x), max(0, frame.shape[1] - box_w))
    cv2.rectangle(frame, (x0, y0), (x0 + box_w, y0 + box_h), color, -1)
    for k, line in enumerate(lines):
        cv2.putText(frame, ascii_text(line), (x0 + 4, y0 + (k + 1) * line_h - 2), FONT, scale,
                    (255, 255, 255), 1, cv2.LINE_AA)


def draw_banner(frame: np.ndarray, text: str, level: str, blink_on: bool = True) -> None:
    if not text:
        return
    color = LEVEL_COLORS.get(level, (40, 40, 220))
    if not blink_on:
        color = tuple(int(c * 0.55) for c in color)
    w = frame.shape[1]
    cv2.rectangle(frame, (0, 0), (w, 38), color, -1)
    cv2.putText(frame, ascii_text(text), (12, 27), FONT, 0.8, (255, 255, 255), 2, cv2.LINE_AA)


def draw_panel(frame: np.ndarray, lines: Sequence[str]) -> None:
    if not lines:
        return
    h = frame.shape[0]
    _text_box(frame, lines, (8, h - 8), (35, 35, 35), 0.5)


def annotate_frame(
    frame: np.ndarray,
    row: Optional[np.ndarray],
    info: PersonOverlay,
    zone_set: Optional[ZoneSet] = None,
    privacy: str = "none",
    panel_lines: Sequence[str] = (),
    time_s: float = 0.0,
    highlighted_zones: Sequence[str] = (),
) -> np.ndarray:
    """Retourne l'image annotée (la copie d'entrée n'est pas modifiée)."""

    if privacy not in ("none", "blur", "skeleton"):
        raise ValueError(f"mode de confidentialité inconnu : {privacy}")
    out = np.zeros_like(frame) if privacy == "skeleton" else frame.copy()
    h, w = out.shape[:2]
    color = LABEL_COLORS.get(info.label, LABEL_COLORS["INCONNU"])

    bbox = skeleton_bbox(row, w, h) if row is not None else None
    if privacy == "blur" and bbox is not None:
        x1, y1, x2, y2 = bbox
        roi = out[y1:y2, x1:x2]
        if roi.size:
            k = max(3, (min(roi.shape[:2]) // 3) | 1)
            out[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (k, k), 0)

    if zone_set is not None:
        draw_zones(out, zone_set, highlighted_zones)

    if row is not None:
        draw_skeleton(out, row, color)
    if bbox is not None:
        x1, y1, x2, y2 = bbox
        thick = 3 if info.alert_level else 2
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thick)
        parts = [info.person_id, info.label]
        if info.confidence is not None:
            parts[-1] += f" {info.confidence * 100:.0f}%"
        lines = [" | ".join(parts)]
        second = []
        if info.speed_norm is not None and np.isfinite(info.speed_norm):
            second.append(f"v={info.speed_norm:.1f} tr/s")
        second.append(f"zone: {info.zone_state}")
        lines.append("  ".join(second))
        _text_box(out, lines, (x1, y1), color)

    blink_on = int(time_s * 2) % 2 == 0
    draw_banner(out, info.alert_text, info.alert_level, blink_on)
    draw_panel(out, panel_lines)
    return out
