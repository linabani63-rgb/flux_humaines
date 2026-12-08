#!/usr/bin/env python3
"""Dessin interactif des zones et lignes sur une image de la vidéo (WP2).

    python src/zones/draw_zones.py data/raw/videos/test.mp4
    python src/zones/draw_zones.py --webcam 0

Commandes (fenêtre OpenCV) :
    clic gauche   ajoute un sommet (polygone) ou un point (ligne)
    F             termine le polygone courant comme zone INTERDITE
    A             termine le polygone courant comme zone AUTORISEE
    L             bascule en mode « ligne » (2 clics) / retour au mode polygone
    U             annule le dernier point
    S             enregistre dans data/zones/zones.json
    Q / Echap     quitte

Coordonnées enregistrées normalisées (0..1) : valables pour toute résolution.
Interface graphique : à tester à la main (non couverte par les tests automatiques).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from visualization.video_annotator import draw_zones  # noqa: E402
from zones.multi_zone import (  # noqa: E402
    AUTHORIZED, DEFAULT_ZONES_FILE, FORBIDDEN, VirtualLine, Zone, ZoneSet, save_zone_set,
)


def grab_frame(args) -> Optional["cv2.typing.MatLike"]:
    cap = cv2.VideoCapture(args.webcam if args.webcam is not None else str(args.video))
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("video", nargs="?", type=Path)
    p.add_argument("--webcam", type=int, default=None)
    p.add_argument("--out", type=Path, default=DEFAULT_ZONES_FILE)
    args = p.parse_args(argv)
    if args.video is None and args.webcam is None:
        p.error("fournir une vidéo ou --webcam")

    frame = grab_frame(args)
    if frame is None:
        print("Impossible de lire une image.")
        return 1
    h, w = frame.shape[:2]
    zones: List[Zone] = []
    lines: List[VirtualLine] = []
    current: List[Tuple[float, float]] = []
    line_mode = False

    def on_mouse(event, x, y, *_):
        nonlocal current
        if event == cv2.EVENT_LBUTTONDOWN:
            current.append((x / w, y / h))
            if line_mode and len(current) == 2:
                n = len(lines) + 1
                lines.append(VirtualLine(f"L{n}", f"Ligne {n}", current[0], current[1]))
                current = []

    cv2.namedWindow("Zones")
    cv2.setMouseCallback("Zones", on_mouse)
    while True:
        view = frame.copy()
        draw_zones(view, ZoneSet(zones, lines))
        for i, (x, y) in enumerate(current):
            cv2.circle(view, (int(x * w), int(y * h)), 4, (0, 255, 255), -1)
            if i:
                cv2.line(view, (int(current[i - 1][0] * w), int(current[i - 1][1] * h)),
                         (int(x * w), int(y * h)), (0, 255, 255), 1)
        mode = "LIGNE" if line_mode else "POLYGONE"
        cv2.putText(view, f"{mode} | F interdite  A autorisee  L mode  U annuler  S sauver  Q quitter",
                    (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow("Zones", view)
        key = cv2.waitKey(30) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            break
        if key in (ord("l"), ord("L")):
            line_mode, current = not line_mode, []
        elif key in (ord("u"), ord("U")) and current:
            current.pop()
        elif key in (ord("f"), ord("F"), ord("a"), ord("A")) and not line_mode and len(current) >= 3:
            kind = FORBIDDEN if key in (ord("f"), ord("F")) else AUTHORIZED
            n = len(zones) + 1
            zones.append(Zone(f"Z{n}", f"Zone {n}", kind, tuple(current)))
            current = []
        elif key in (ord("s"), ord("S")):
            print(f"Enregistré : {save_zone_set(ZoneSet(zones, lines), args.out)}")
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
