#!/usr/bin/env python3
"""Dessin interactif des zones et lignes sur une image de la vidéo (WP2).

    python src/zones/draw_zones.py data/raw/videos/test.mp4
    python src/zones/draw_zones.py --webcam 0
    python src/zones/draw_zones.py ma_video.mp4 --load      # reprendre zones.json

Commandes (fenêtre OpenCV) :
    clic gauche   ajoute un sommet (polygone) ou un point (ligne)
    F             termine le polygone courant : zone INTERDITE   (alertes)
    A             termine le polygone courant : zone AUTORISEE   (alertes)
    B             termine le polygone courant : zone AVEUGLE     (rien n'y est vu)
    D             termine le polygone courant : zone DETECTABLE  (tout le reste devient aveugle)
    M             aperçu : montre exactement ce que le logiciel verra (zones cachées en noir)
    L             bascule en mode « ligne » (2 clics) / retour au mode polygone
    U             annule le dernier point
    X             supprime la dernière zone
    S             enregistre dans data/zones/zones.json
    Q / Echap     quitte

Zones aveugles et détectables : voir ``zones/visibility.py``. Dès qu'une zone
détectable existe, tout ce qui est hors de ces zones est aveugle ; une zone
aveugle prime sur une zone détectable qui la recouvre.

Cet outil affiche l'image complète pour que vous puissiez placer les zones ;
cette image n'est jamais enregistrée (seul ``zones.json`` l'est).

Coordonnées enregistrées normalisées (0..1) : valables pour toute résolution.
La logique de dessin (``DrawState``) est testée ; la fenêtre OpenCV est à tester
à la main.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from visualization.video_annotator import draw_zones  # noqa: E402
from zones.multi_zone import (  # noqa: E402
    AUTHORIZED, BLIND, DEFAULT_ZONES_FILE, DETECTABLE, FORBIDDEN,
    VirtualLine, Zone, ZoneSet, load_zone_set, save_zone_set,
)
from zones.visibility import VisibilityMask  # noqa: E402

Point = Tuple[float, float]

# touche -> type de zone
KEY_KINDS = {
    ord("f"): FORBIDDEN, ord("F"): FORBIDDEN,
    ord("a"): AUTHORIZED, ord("A"): AUTHORIZED,
    ord("b"): BLIND, ord("B"): BLIND,
    ord("d"): DETECTABLE, ord("D"): DETECTABLE,
}

_ID_PREFIX = {FORBIDDEN: "Z", AUTHORIZED: "Z", BLIND: "B", DETECTABLE: "D"}
_NAME = {
    FORBIDDEN: "Zone", AUTHORIZED: "Zone",
    BLIND: "Zone aveugle", DETECTABLE: "Zone détectable",
}


@dataclass
class DrawState:
    """État du dessin, indépendant d'OpenCV (donc testable)."""

    zones: List[Zone] = field(default_factory=list)
    lines: List[VirtualLine] = field(default_factory=list)
    current: List[Point] = field(default_factory=list)
    line_mode: bool = False

    @classmethod
    def from_zone_set(cls, zone_set: ZoneSet) -> "DrawState":
        return cls(zones=list(zone_set.zones), lines=list(zone_set.lines))

    def zone_set(self) -> ZoneSet:
        return ZoneSet(list(self.zones), list(self.lines))

    # -- identifiants uniques, même après suppression de zones ----------
    def _next_number(self, prefix: str, existing: Sequence[str]) -> int:
        taken = {i for i in existing if i.startswith(prefix)}
        n = 1
        while f"{prefix}{n}" in taken:
            n += 1
        return n

    # -- actions ---------------------------------------------------------
    def add_point(self, x: float, y: float) -> None:
        """Ajoute un sommet (coordonnées normalisées) ; 2 points = une ligne."""

        self.current.append((float(x), float(y)))
        if self.line_mode and len(self.current) == 2:
            n = self._next_number("L", [ln.line_id for ln in self.lines])
            self.lines.append(
                VirtualLine(f"L{n}", f"Ligne {n}", self.current[0], self.current[1])
            )
            self.current = []

    def toggle_line_mode(self) -> None:
        self.line_mode = not self.line_mode
        self.current = []

    def undo_point(self) -> None:
        if self.current:
            self.current.pop()

    def finish_zone(self, kind: str) -> Optional[Zone]:
        """Termine le polygone courant (>= 3 sommets, hors mode ligne)."""

        if self.line_mode or len(self.current) < 3:
            return None
        prefix = _ID_PREFIX[kind]
        n = self._next_number(prefix, [z.zone_id for z in self.zones])
        label = _NAME[kind]
        # numérotation des noms par type pour rester lisible
        same = sum(1 for z in self.zones if _NAME[z.kind] == label) + 1
        zone = Zone(f"{prefix}{n}", f"{label} {same}", kind, tuple(self.current))
        self.zones.append(zone)
        self.current = []
        return zone

    def delete_last_zone(self) -> Optional[Zone]:
        return self.zones.pop() if self.zones else None


def grab_frame(args) -> Optional["cv2.typing.MatLike"]:
    cap = cv2.VideoCapture(args.webcam if args.webcam is not None else str(args.video))
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


HELP_1 = "F interdite  A autorisee  B aveugle  D detectable  M apercu"
HELP_2 = "L ligne  U annuler pt  X suppr. zone  S sauver  Q quitter"


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("video", nargs="?", type=Path)
    p.add_argument("--webcam", type=int, default=None)
    p.add_argument("--out", type=Path, default=DEFAULT_ZONES_FILE)
    p.add_argument("--load", action="store_true",
                   help="repartir des zones déjà enregistrées dans --out")
    args = p.parse_args(argv)
    if args.video is None and args.webcam is None:
        p.error("fournir une vidéo ou --webcam")

    frame = grab_frame(args)
    if frame is None:
        print("Impossible de lire une image.")
        return 1
    h, w = frame.shape[:2]

    state = DrawState()
    if args.load:
        if args.out.exists():
            state = DrawState.from_zone_set(load_zone_set(args.out))
            print(f"{len(state.zones)} zone(s) et {len(state.lines)} ligne(s) chargées.")
        else:
            print(f"Rien à charger : {args.out} n'existe pas encore.")
    preview = False

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            state.add_point(x / w, y / h)

    cv2.namedWindow("Zones")
    cv2.setMouseCallback("Zones", on_mouse)
    while True:
        zone_set = state.zone_set()
        # En aperçu, on voit exactement ce que le logiciel verra.
        view = VisibilityMask(zone_set).apply(frame).copy() if preview else frame.copy()
        draw_zones(view, zone_set)
        cur = state.current
        for i, (x, y) in enumerate(cur):
            cv2.circle(view, (int(x * w), int(y * h)), 4, (0, 255, 255), -1)
            if i:
                cv2.line(view, (int(cur[i - 1][0] * w), int(cur[i - 1][1] * h)),
                         (int(x * w), int(y * h)), (0, 255, 255), 1)
        mode = "LIGNE" if state.line_mode else "POLYGONE"
        if preview:
            mode += " | APERCU : ce que le logiciel voit"
        cv2.putText(view, f"{mode} | {HELP_1}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(view, HELP_2, (8, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow("Zones", view)
        key = cv2.waitKey(30) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            break
        elif key in (ord("l"), ord("L")):
            state.toggle_line_mode()
        elif key in (ord("u"), ord("U")):
            state.undo_point()
        elif key in (ord("x"), ord("X")):
            state.delete_last_zone()
        elif key in (ord("m"), ord("M")):
            preview = not preview
        elif key in KEY_KINDS:
            state.finish_zone(KEY_KINDS[key])
        elif key in (ord("s"), ord("S")):
            print(f"Enregistré : {save_zone_set(state.zone_set(), args.out)}")
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
