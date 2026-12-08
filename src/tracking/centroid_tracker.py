"""Suivi simple de plusieurs personnes par plus proche voisin (centres de hanches).

Extension « plusieurs personnes » : MediaPipe Pose historique ne suit qu'une
personne. Avec ``PoseLandmarker`` (API Tasks, ``num_poses > 1``) ou avec un
détecteur de personnes (YOLOv8) suivi d'un recadrage, on obtient plusieurs
squelettes par image ; ce module leur attribue des identifiants stables
``P1``, ``P2``... d'une image à l'autre.

Il n'est pas câblé dans ``run_surveillance.py`` (une seule personne).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


@dataclass
class Track:
    track_id: int
    position: Tuple[float, float]
    last_seen: float

    @property
    def label(self) -> str:
        return f"P{self.track_id}"


class CentroidTracker:
    """Association gloutonne par distance, avec perte après ``max_missing_s``."""

    def __init__(self, max_distance_px: float = 150.0, max_missing_s: float = 1.0):
        if max_distance_px <= 0 or max_missing_s <= 0:
            raise ValueError("max_distance_px et max_missing_s doivent être > 0")
        self.max_distance_px = max_distance_px
        self.max_missing_s = max_missing_s
        self._tracks: Dict[int, Track] = {}
        self._next_id = 1

    def update(
        self, timestamp: float, centers: Sequence[Tuple[float, float]]
    ) -> List[Tuple[int, Tuple[float, float]]]:
        """Retourne ``[(track_id, centre), ...]`` dans l'ordre de ``centers``."""

        stale = [
            tid
            for tid, tr in self._tracks.items()
            if timestamp - tr.last_seen > self.max_missing_s
        ]
        for tid in stale:
            del self._tracks[tid]

        pairs: List[Tuple[float, int, int]] = []
        for ci, (cx, cy) in enumerate(centers):
            for tid, tr in self._tracks.items():
                dist = ((cx - tr.position[0]) ** 2 + (cy - tr.position[1]) ** 2) ** 0.5
                if dist <= self.max_distance_px:
                    pairs.append((dist, ci, tid))
        pairs.sort()

        assigned: Dict[int, int] = {}
        used_tracks = set()
        for _, ci, tid in pairs:
            if ci in assigned or tid in used_tracks:
                continue
            assigned[ci] = tid
            used_tracks.add(tid)

        result: List[Tuple[int, Tuple[float, float]]] = []
        for ci, center in enumerate(centers):
            tid = assigned.get(ci)
            if tid is None:
                tid = self._next_id
                self._next_id += 1
                self._tracks[tid] = Track(tid, center, timestamp)
            else:
                self._tracks[tid].position = center
                self._tracks[tid].last_seen = timestamp
            result.append((tid, center))
        return result
