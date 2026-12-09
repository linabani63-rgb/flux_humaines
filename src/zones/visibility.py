"""Zones aveugles / détectables : ce que le logiciel a le droit de « voir ».

Deux types de zones (``zones.json``) décident de la visibilité :

* ``blind``      : zone aveugle. Rien n'y est analysé, affiché ni enregistré ;
* ``detectable`` : zone surveillée. Dès qu'il en existe au moins une, tout ce
  qui est **en dehors** de l'ensemble des zones détectables est aveugle.

Une zone aveugle prime toujours sur une zone détectable qui la recouvre.
Sans aucune zone de ce type, toute l'image est visible (comportement d'origine).

Garantie de confidentialité
---------------------------
Le masquage a lieu **avant** MediaPipe : les pixels cachés sont mis à zéro
(noir) dans l'image donnée à la détection de pose, à l'affichage et à la vidéo
annotée. Une image noircie n'est pas récupérable.

MediaPipe peut malgré tout *deviner* des articulations dans une région noire
(par exemple le bras d'une personne dont le corps est à moitié caché). Ces
points seraient une information sur ce qui se passe dans la zone aveugle :
``filter_landmarks`` les supprime (``NaN``) à la sortie de la détection.

Conséquence assumée : une personne qui entre dans une zone aveugle disparaît
(plus de squelette, donc plus d'événements) ; une chute qui s'y produit n'est
pas détectée.

Les coordonnées des zones sont normalisées (0..1) : le masque s'adapte à
n'importe quelle résolution.
"""

from __future__ import annotations

from typing import Dict, Tuple

import cv2
import numpy as np

from zones.multi_zone import ZoneSet

VISIBLE = 255
HIDDEN = 0


class VisibilityMask:
    """Masque de visibilité dérivé d'un ``ZoneSet``.

    >>> vis = VisibilityMask(zone_set)
    >>> frame = vis.apply(frame)                       # AVANT la détection
    >>> row = vis.filter_landmarks(row, width, height)  # APRÈS la détection
    """

    def __init__(self, zone_set: ZoneSet) -> None:
        self._blind = zone_set.blind_zones
        self._detectable = zone_set.detectable_zones
        self._cache: Dict[Tuple[int, int], np.ndarray] = {}

    # ------------------------------------------------------------------
    @property
    def active(self) -> bool:
        """Vrai si une partie de l'image est cachée."""
        return bool(self._blind or self._detectable)

    @property
    def blind_count(self) -> int:
        return len(self._blind)

    @property
    def detectable_count(self) -> int:
        return len(self._detectable)

    def describe(self) -> str:
        if not self.active:
            return "aucune zone aveugle ni détectable : toute l'image est analysée"
        parts = []
        if self._detectable:
            parts.append(
                f"{len(self._detectable)} zone(s) détectable(s) "
                "(tout le reste est aveugle)"
            )
        if self._blind:
            parts.append(f"{len(self._blind)} zone(s) aveugle(s)")
        return " + ".join(parts)

    # ------------------------------------------------------------------
    def mask(self, width: int, height: int) -> np.ndarray:
        """Masque uint8 ``(height, width)`` : 255 = visible, 0 = caché."""

        key = (int(width), int(height))
        cached = self._cache.get(key)
        if cached is not None:
            return cached

        if self._detectable:
            mask = np.full((key[1], key[0]), HIDDEN, dtype=np.uint8)
            for zone in self._detectable:
                cv2.fillPoly(mask, [zone.polygon_px(*key)], VISIBLE)
        else:
            mask = np.full((key[1], key[0]), VISIBLE, dtype=np.uint8)

        # Les zones aveugles passent en dernier : elles priment sur tout.
        for zone in self._blind:
            cv2.fillPoly(mask, [zone.polygon_px(*key)], HIDDEN)

        self._cache[key] = mask
        return mask

    # ------------------------------------------------------------------
    def apply(self, frame: np.ndarray) -> np.ndarray:
        """Retourne une **copie** de l'image dont les zones cachées sont noires.

        L'image d'origine n'est pas modifiée. Sans zone cachée, l'image est
        retournée telle quelle (aucune copie).
        """

        if not self.active:
            return frame
        height, width = frame.shape[:2]
        return cv2.bitwise_and(frame, frame, mask=self.mask(width, height))

    # ------------------------------------------------------------------
    def hidden_fraction(self, width: int, height: int) -> float:
        """Part de l'image (0..1) qui est cachée."""

        if not self.active:
            return 0.0
        return float((self.mask(width, height) == HIDDEN).mean())

    def filter_landmarks(
        self, landmarks: np.ndarray, width: int, height: int
    ) -> np.ndarray:
        """Supprime (``NaN``) les articulations situées dans une zone cachée.

        ``landmarks`` : ``(..., 33, 4)`` en coordonnées normalisées
        ``x, y, z, visibilité``. Un point entièrement mis à ``NaN`` est traité
        comme « non détecté » par tout le reste du projet. Les points hors de
        l'image (coordonnées hors de ``[0, 1)``) sont conservés. Le tableau
        d'entrée n'est pas modifié.
        """

        out = np.array(landmarks, dtype=np.float64, copy=True)
        if not self.active or out.size == 0:
            return out

        x = out[..., 0]
        y = out[..., 1]
        with np.errstate(invalid="ignore"):
            inside = (
                np.isfinite(x) & np.isfinite(y)
                & (x >= 0.0) & (x < 1.0) & (y >= 0.0) & (y < 1.0)
            )
        col = np.minimum((np.where(inside, x, 0.0) * width).astype(int), width - 1)
        row = np.minimum((np.where(inside, y, 0.0) * height).astype(int), height - 1)
        hidden = inside & (self.mask(width, height)[row, col] == HIDDEN)
        out[hidden] = np.nan
        return out
