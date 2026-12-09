"""Zones multiples (interdites / autorisées / aveugles / détectables) et lignes virtuelles.

Format du fichier ``data/zones/zones.json`` (coordonnées normalisées 0..1) :

    {
      "version": 1,
      "zones": [
        {"id": "Z1", "name": "Local technique", "type": "forbidden",
         "points": [{"x": 0.6, "y": 0.2}, ...]},
        {"id": "Z2", "name": "Couloir", "type": "authorized", "points": [...]}
      ],
      "lines": [
        {"id": "L1", "name": "Porte",
         "p1": {"x": 0.5, "y": 0.1}, "p2": {"x": 0.5, "y": 0.9}}
      ]
    }

Quatre types de zones (``type``) :

* ``forbidden`` / ``authorized`` : zones **de règles** (alertes d'intrusion,
  stationnement). La personne y est évaluée par la position de ses hanches ;
* ``blind`` : zone **aveugle**. Le logiciel ne doit rien y voir : l'image y est
  noircie *avant* toute analyse (voir ``zones/visibility.py``) ;
* ``detectable`` : zone **surveillée**. Dès qu'au moins une zone détectable
  existe, tout ce qui est en dehors est aveugle. Une zone aveugle prime sur
  une zone détectable qui la recouvre.

Règles :

* une zone ``forbidden`` prime sur une zone ``authorized`` qui la recouvre ;
* les zones ``blind`` / ``detectable`` ne déclenchent aucune alerte : elles
  ne décident que de ce que le logiciel a le droit de voir ;
* hors de toute zone de règles, l'état est ``HORS_ZONES`` (neutre, aucune
  alerte) ;
* l'ancien fichier ``restricted_zone.json`` (un seul polygone) reste lisible
  via ``load_zone_set`` : il devient une zone interdite ``Z1``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

FORBIDDEN = "forbidden"
AUTHORIZED = "authorized"
BLIND = "blind"
DETECTABLE = "detectable"

RULE_KINDS = (FORBIDDEN, AUTHORIZED)         # zones qui déclenchent des alertes
VISIBILITY_KINDS = (BLIND, DETECTABLE)       # zones qui décident de ce qui est vu
ALL_KINDS = RULE_KINDS + VISIBILITY_KINDS

ETAT_INTERDIT = "INTERDITE"
ETAT_AUTORISE = "AUTORISEE"
ETAT_HORS = "HORS_ZONES"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ZONES_FILE = PROJECT_ROOT / "data" / "zones" / "zones.json"
LEGACY_ZONE_FILE = PROJECT_ROOT / "data" / "zones" / "restricted_zone.json"


@dataclass(frozen=True)
class Zone:
    zone_id: str
    name: str
    kind: str                      # FORBIDDEN ou AUTHORIZED
    points_norm: Tuple[Tuple[float, float], ...]

    def polygon_px(self, width: int, height: int) -> np.ndarray:
        return np.array(
            [[round(x * width), round(y * height)] for x, y in self.points_norm],
            dtype=np.int32,
        )


@dataclass(frozen=True)
class VirtualLine:
    line_id: str
    name: str
    p1_norm: Tuple[float, float]
    p2_norm: Tuple[float, float]


@dataclass
class ZoneSet:
    zones: List[Zone] = field(default_factory=list)
    lines: List[VirtualLine] = field(default_factory=list)

    @property
    def rule_zones(self) -> List[Zone]:
        """Zones interdites / autorisées (celles qui déclenchent des alertes)."""
        return [z for z in self.zones if z.kind in RULE_KINDS]

    @property
    def blind_zones(self) -> List[Zone]:
        return [z for z in self.zones if z.kind == BLIND]

    @property
    def detectable_zones(self) -> List[Zone]:
        return [z for z in self.zones if z.kind == DETECTABLE]

    @property
    def has_visibility_rules(self) -> bool:
        """Vrai si une partie de l'image doit être cachée au logiciel."""
        return bool(self.zones) and any(z.kind in VISIBILITY_KINDS for z in self.zones)

    def to_dict(self) -> dict:
        return {
            "version": 1,
            "zones": [
                {
                    "id": z.zone_id,
                    "name": z.name,
                    "type": z.kind,
                    "points": [{"x": x, "y": y} for x, y in z.points_norm],
                }
                for z in self.zones
            ],
            "lines": [
                {
                    "id": ln.line_id,
                    "name": ln.name,
                    "p1": {"x": ln.p1_norm[0], "y": ln.p1_norm[1]},
                    "p2": {"x": ln.p2_norm[0], "y": ln.p2_norm[1]},
                }
                for ln in self.lines
            ],
        }


def _read_points(raw: Sequence[dict]) -> Tuple[Tuple[float, float], ...]:
    pts = tuple((float(p["x"]), float(p["y"])) for p in raw)
    if len(pts) < 3:
        raise ValueError("un polygone doit avoir au moins 3 points")
    for x, y in pts:
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            raise ValueError(
                f"coordonnée hors de [0, 1] : ({x}, {y}). "
                "Les zones sont normalisées."
            )
    return pts


def load_zone_set(path: Optional[Path] = None) -> ZoneSet:
    """Charge ``zones.json`` ou, à défaut, l'ancien ``restricted_zone.json``."""

    path = Path(path) if path else DEFAULT_ZONES_FILE
    if not path.exists() and path == DEFAULT_ZONES_FILE and LEGACY_ZONE_FILE.exists():
        path = LEGACY_ZONE_FILE
    if not path.exists():
        raise FileNotFoundError(f"Fichier de zones introuvable : {path}")

    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)

    if "zones" not in data and "points" in data:  # ancien format
        return ZoneSet(
            zones=[Zone("Z1", "Zone restreinte", FORBIDDEN, _read_points(data["points"]))]
        )

    zones: List[Zone] = []
    seen = set()
    for raw in data.get("zones", []):
        zid = str(raw["id"])
        if zid in seen:
            raise ValueError(f"identifiant de zone dupliqué : {zid}")
        seen.add(zid)
        kind = str(raw.get("type", FORBIDDEN))
        if kind not in ALL_KINDS:
            raise ValueError(
                f"type de zone inconnu : {kind} (attendu : {', '.join(ALL_KINDS)})"
            )
        zones.append(
            Zone(zid, str(raw.get("name", zid)), kind, _read_points(raw["points"]))
        )

    lines: List[VirtualLine] = []
    for raw in data.get("lines", []):
        p1 = (float(raw["p1"]["x"]), float(raw["p1"]["y"]))
        p2 = (float(raw["p2"]["x"]), float(raw["p2"]["y"]))
        if p1 == p2:
            raise ValueError(f"ligne {raw['id']} : p1 et p2 identiques")
        lines.append(VirtualLine(str(raw["id"]), str(raw.get("name", raw["id"])), p1, p2))
    return ZoneSet(zones=zones, lines=lines)


def save_zone_set(zone_set: ZoneSet, path: Optional[Path] = None) -> Path:
    path = Path(path) if path else DEFAULT_ZONES_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(zone_set.to_dict(), handle, indent=2, ensure_ascii=False)
    tmp.replace(path)
    return path


def point_in_polygon(x: float, y: float, polygon: np.ndarray) -> bool:
    """Test point-dans-polygone (lancer de rayon), bord inclus."""

    pts = np.asarray(polygon, dtype=np.float64)
    n = len(pts)
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = pts[i]
        xj, yj = pts[j]
        # sur un sommet / une arête : inclus
        cross = (x - xi) * (yj - yi) - (y - yi) * (xj - xi)
        if abs(cross) < 1e-9 and min(xi, xj) - 1e-9 <= x <= max(xi, xj) + 1e-9 \
                and min(yi, yj) - 1e-9 <= y <= max(yi, yj) + 1e-9:
            return True
        if (yi > y) != (yj > y):
            x_cross = (xj - xi) * (y - yi) / (yj - yi) + xi
            if x < x_cross:
                inside = not inside
        j = i
    return inside


def _side(p: Tuple[float, float], a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def segment_crosses_line(
    p_prev: Tuple[float, float],
    p_cur: Tuple[float, float],
    a: Tuple[float, float],
    b: Tuple[float, float],
) -> int:
    """Franchissement du *segment fini* [a, b] par le déplacement p_prev→p_cur.

    Retourne +1 (passage du côté négatif au côté positif), -1 (inverse) ou 0.
    Le signe dépend de l'orientation a→b : côté positif = à gauche de a→b en
    repère image (y vers le bas : à droite visuellement).
    """

    s0 = _side(p_prev, a, b)
    s1 = _side(p_cur, a, b)
    before_positive = s0 > 0
    after_positive = s1 > 0
    if before_positive == after_positive:
        return 0
    # le déplacement doit aussi couper le segment fini [a, b]
    t0 = _side(a, p_prev, p_cur)
    t1 = _side(b, p_prev, p_cur)
    if (t0 > 0 and t1 > 0) or (t0 < 0 and t1 < 0):
        return 0
    return 1 if after_positive else -1


@dataclass(frozen=True)
class ZoneEvent:
    timestamp: float
    kind: str          # ENTREE_ZONE, SORTIE_ZONE, INTRUSION, STATIONNEMENT, FRANCHISSEMENT
    zone_id: str
    zone_name: str
    details: str = ""


@dataclass
class ZoneStatus:
    state: str                          # ETAT_INTERDIT / ETAT_AUTORISE / ETAT_HORS
    zone_ids: Tuple[str, ...]           # zones contenant le point
    forbidden_ids: Tuple[str, ...]
    dwell_s: Dict[str, float]           # durée continue par zone occupée


@dataclass
class DwellRecord:
    zone_id: str
    entered_at: float
    confirmed: bool = False
    loiter_fired: bool = False


class ZoneMonitor:
    """Machine à états zones / lignes pour UNE personne.

    Paramètres
    ----------
    enter_debounce_s:
        Une entrée n'est validée (et ``INTRUSION`` émise pour une zone
        interdite) qu'après cette durée de présence continue, pour filtrer
        le bruit de MediaPipe en bordure de zone.
    loiter_seconds:
        Durée continue dans une zone interdite au-delà de laquelle un
        ``STATIONNEMENT`` est émis (une fois par séjour).
    gap_timeout_s:
        Au-delà de ce trou de détection, les séjours en cours sont fermés
        (cohérent avec ``MotionAnalyzer``) et aucune durée n'est cumulée.
    """

    def __init__(
        self,
        zone_set: ZoneSet,
        width: int,
        height: int,
        enter_debounce_s: float = 0.2,
        loiter_seconds: float = 5.0,
        gap_timeout_s: float = 2.0,
    ) -> None:
        if enter_debounce_s < 0 or loiter_seconds <= 0 or gap_timeout_s <= 0:
            raise ValueError("durées invalides")
        self.zone_set = zone_set
        self.width = width
        self.height = height
        self.enter_debounce_s = enter_debounce_s
        self.loiter_seconds = loiter_seconds
        self.gap_timeout_s = gap_timeout_s

        # Seules les zones de règles comptent ici : les zones aveugles et
        # détectables décident de ce qui est *vu*, pas de ce qui est *interdit*.
        rules = zone_set.rule_zones
        self._polygons = {
            z.zone_id: z.polygon_px(width, height).astype(np.float64)
            for z in rules
        }
        self._by_id = {z.zone_id: z for z in rules}
        self._lines_px = {
            ln.line_id: (
                (ln.p1_norm[0] * width, ln.p1_norm[1] * height),
                (ln.p2_norm[0] * width, ln.p2_norm[1] * height),
            )
            for ln in zone_set.lines
        }
        self._records: Dict[str, DwellRecord] = {}
        self._last_t: Optional[float] = None
        self._last_point: Optional[Tuple[float, float]] = None
        self.line_counts: Dict[str, Dict[str, int]] = {
            ln.line_id: {"positif": 0, "negatif": 0} for ln in zone_set.lines
        }
        self.total_dwell_s: Dict[str, float] = {z.zone_id: 0.0 for z in rules}
        self.intrusion_count = 0

    # ------------------------------------------------------------------
    def classify(self, point: Tuple[float, float]) -> Tuple[str, Tuple[str, ...], Tuple[str, ...]]:
        inside = tuple(
            zid
            for zid, poly in self._polygons.items()
            if point_in_polygon(point[0], point[1], poly)
        )
        forbidden = tuple(z for z in inside if self._by_id[z].kind == FORBIDDEN)
        if forbidden:
            return ETAT_INTERDIT, inside, forbidden
        if inside:
            return ETAT_AUTORISE, inside, forbidden
        return ETAT_HORS, inside, forbidden

    def _close_all(self, t: float, events: List[ZoneEvent]) -> None:
        for zid, rec in list(self._records.items()):
            if rec.confirmed:
                zone = self._by_id[zid]
                events.append(
                    ZoneEvent(t, "SORTIE_ZONE", zid, zone.name, "détection perdue")
                )
        self._records.clear()

    def update(
        self, timestamp: float, point: Optional[Tuple[float, float]]
    ) -> Tuple[Optional[ZoneStatus], List[ZoneEvent]]:
        """Met à jour avec la position (px) du centre des hanches, ou ``None``."""

        events: List[ZoneEvent] = []

        if point is None:
            if self._last_t is not None and timestamp - self._last_t > self.gap_timeout_s:
                self._close_all(timestamp, events)
                self._last_point = None
            return None, events

        if self._last_t is not None and timestamp - self._last_t > self.gap_timeout_s:
            self._close_all(timestamp, events)
            self._last_point = None

        dt = 0.0 if self._last_t is None else max(0.0, timestamp - self._last_t)
        state, inside, forbidden = self.classify(point)

        # sorties
        for zid in list(self._records):
            if zid not in inside:
                rec = self._records.pop(zid)
                if rec.confirmed:
                    zone = self._by_id[zid]
                    events.append(
                        ZoneEvent(
                            timestamp, "SORTIE_ZONE", zid, zone.name,
                            f"séjour {timestamp - rec.entered_at:.1f} s",
                        )
                    )

        # entrées / séjours
        dwell: Dict[str, float] = {}
        for zid in inside:
            zone = self._by_id[zid]
            rec = self._records.get(zid)
            if rec is None:
                rec = DwellRecord(zid, timestamp)
                self._records[zid] = rec
            elapsed = timestamp - rec.entered_at
            if not rec.confirmed and elapsed >= self.enter_debounce_s:
                rec.confirmed = True
                events.append(ZoneEvent(timestamp, "ENTREE_ZONE", zid, zone.name))
                if zone.kind == FORBIDDEN:
                    self.intrusion_count += 1
                    events.append(
                        ZoneEvent(timestamp, "INTRUSION", zid, zone.name,
                                  "présence en zone interdite")
                    )
            if rec.confirmed:
                self.total_dwell_s[zid] += dt
                dwell[zid] = elapsed
                if (
                    zone.kind == FORBIDDEN
                    and not rec.loiter_fired
                    and elapsed >= self.loiter_seconds
                ):
                    rec.loiter_fired = True
                    events.append(
                        ZoneEvent(timestamp, "STATIONNEMENT", zid, zone.name,
                                  f"présence continue ≥ {self.loiter_seconds:g} s")
                    )

        # lignes virtuelles
        if self._last_point is not None:
            for lid, (a, b) in self._lines_px.items():
                crossing = segment_crosses_line(self._last_point, point, a, b)
                if crossing != 0:
                    key = "positif" if crossing > 0 else "negatif"
                    self.line_counts[lid][key] += 1
                    name = next(l.name for l in self.zone_set.lines if l.line_id == lid)
                    events.append(
                        ZoneEvent(timestamp, "FRANCHISSEMENT", lid, name,
                                  f"sens {key}")
                    )

        self._last_t = timestamp
        self._last_point = point
        return ZoneStatus(state, inside, forbidden, dwell), events
