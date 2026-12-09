"""Squelettes synthétiques pour les tests (aucune vidéo, aucun MediaPipe).

Génère des séquences ``LandmarkSequence`` de personnes qui restent immobiles,
marchent, courent ou tombent. Ce ne sont PAS des données réelles : elles ne
servent qu'à vérifier la logique du code (tests unitaires, démonstration).
"""

from __future__ import annotations

import numpy as np

from common.skeleton import LandmarkSequence

# Position de chaque point par rapport au centre des hanches, en pixels
# (y vers le bas). Longueur du tronc : 120 px.
_BASE = {
    0: (0, -165),
    11: (-35, -120), 12: (35, -120),
    13: (-45, -60), 14: (45, -60),
    15: (-45, 0), 16: (45, 0),
    23: (-25, 0), 24: (25, 0),
    25: (-25, 110), 26: (25, 110),
    27: (-25, 220), 28: (25, 220),
    29: (-25, 230), 30: (25, 230),
    31: (-10, 235), 32: (40, 235),
}
FOOT_OFFSET = 220.0


def _row(points: dict, width: int, height: int, vis: float = 0.95) -> np.ndarray:
    out = np.full((33, 4), np.nan, dtype=np.float64)
    for idx in range(33):
        # points non définis (visage détaillé, doigts) : proches du nez/poignet
        if idx in points:
            x, y = points[idx]
        elif idx < 11:
            x, y = points[0]
        else:
            x, y = points[15 if idx % 2 else 16]
        out[idx] = (x / width, y / height, 0.0, vis)
    return out


def make_sequence(
    kind: str,
    fps: float = 30.0,
    duration: float = 6.0,
    width: int = 1280,
    height: int = 720,
    seed: int = 0,
    fall_time: float = 2.5,
    fall_duration: float = 0.6,
    noise_px: float = 0.3,
    fall_profile: str = "quadratic",
    speed_scale: float = 1.0,
) -> LandmarkSequence:
    """``kind`` : ``immobile``, ``walk``, ``run``, ``fall`` ou ``bend``."""

    if kind not in ("immobile", "walk", "run", "fall", "bend"):
        raise ValueError(f"type inconnu : {kind}")
    rng = np.random.default_rng(seed)
    n = int(round(fps * duration))
    t = np.arange(n) / fps
    frames = np.empty((n, 33, 4), dtype=np.float64)

    speeds = {"immobile": 0.0, "walk": 1.0 * 120, "run": 3.6 * 120,
              "fall": 0.8 * 120, "bend": 0.0}
    swing = {"immobile": 0.0, "walk": 35.0, "run": 80.0, "fall": 30.0, "bend": 0.0}
    freq = {"immobile": 1.0, "walk": 1.8, "run": 2.8, "fall": 1.8, "bend": 1.0}
    vx = speeds[kind] * speed_scale
    amp = swing[kind] * speed_scale
    omega = 2 * np.pi * freq[kind]

    x0 = width * 0.25 if vx > 0 else width * 0.4
    ground_y = height * 0.88
    for i, ti in enumerate(t):
        if kind == "fall" and ti >= fall_time:
            x_hip = x0 + vx * fall_time
        else:
            x_hip = x0 + vx * ti
        hip_y = ground_y - FOOT_OFFSET
        bob = 0.0 if amp == 0 else 6.0 * abs(np.sin(omega * ti))
        pts = {}
        for idx, (dx, dy) in _BASE.items():
            px, py = float(dx), float(dy)
            phase = np.sin(omega * ti)
            if idx in (25, 27, 29, 31):      # jambe gauche
                px += 0.5 * amp * phase * (1.0 if idx == 25 else 2.0)
            if idx in (26, 28, 30, 32):      # jambe droite
                px -= 0.5 * amp * phase * (1.0 if idx == 26 else 2.0)
            if idx in (15, 13):              # bras
                px -= 0.4 * amp * phase
            if idx in (16, 14):
                px += 0.4 * amp * phase
            pts[idx] = [px, py - bob]

        if kind == "fall" and ti >= fall_time:
            tau = min(1.0, (ti - fall_time) / fall_duration)
            theta = (np.pi / 2) * (tau if fall_profile == "linear" else tau * tau)
            pivot = np.array([0.0, FOOT_OFFSET])
            rot = np.array([[np.cos(theta), -np.sin(theta)],
                            [np.sin(theta), np.cos(theta)]])
            for idx in pts:
                rel = np.array(pts[idx]) - pivot
                pts[idx] = list(rot @ rel + pivot)
        elif kind == "bend":
            # penchement avant lent (torse), les hanches restent en place
            tau = np.clip((ti - 2.0) / 1.5, 0.0, 1.0) - np.clip((ti - 4.0) / 1.0, 0.0, 1.0)
            theta = (np.pi / 2.2) * tau
            rot = np.array([[np.cos(theta), -np.sin(theta)],
                            [np.sin(theta), np.cos(theta)]])
            for idx in (0, 11, 12, 13, 14, 15, 16):
                pts[idx] = list(rot @ np.array(pts[idx]))

        abs_pts = {
            idx: (x_hip + p[0] + rng.normal(0, noise_px),
                  hip_y + p[1] + rng.normal(0, noise_px))
            for idx, p in pts.items()
        }
        frames[i] = _row(abs_pts, width, height)

    return LandmarkSequence(frames, t, fps, width, height, source=f"synthetic_{kind}")


def make_front_fall(
    fps: float = 30.0,
    duration: float = 4.0,
    width: int = 1280,
    height: int = 720,
    seed: int = 0,
    fall_time: float = 1.2,
    fall_duration: float = 0.6,
    stand_up_time: float | None = None,
    pitch: float = 0.08,
    sway_px: float = 4.0,
    noise_px: float = 0.3,
) -> LandmarkSequence:
    """Chute **vers la caméra** : le corps s'écrase verticalement dans l'image.

    Les points gardent leur abscisse (l'angle 2D du tronc reste ~0°) mais
    leur hauteur au-dessus des chevilles est multipliée par cos(theta).
    ``pitch`` simule une caméra légèrement plongeante ; ``sway_px`` un
    balancement latéral de la tête et des épaules. Si ``stand_up_time`` est
    donné, la personne se relève à partir de cet instant (en 0,8 s).
    """

    rng = np.random.default_rng(seed)
    n = int(round(fps * duration))
    t = np.arange(n) / fps
    frames = np.empty((n, 33, 4), dtype=np.float64)
    x_hip = width * 0.5
    hip_y0 = height * 0.88 - FOOT_OFFSET

    for i, ti in enumerate(t):
        tau = float(np.clip((ti - fall_time) / fall_duration, 0.0, 1.0))
        if stand_up_time is not None and ti >= stand_up_time:
            tau = max(0.0, 1.0 - (ti - stand_up_time) / 0.8) ** 0.5
        theta = (np.pi / 2) * tau * tau
        pts = {}
        for idx, (dx, dy) in _BASE.items():
            h = FOOT_OFFSET - dy                     # hauteur au-dessus des chevilles
            y = FOOT_OFFSET - h * np.cos(theta) + pitch * h * np.sin(theta)
            x = dx + (sway_px * np.sin(3 * ti) if idx in (0, 11, 12) else 0.0)
            pts[idx] = (
                x_hip + x + rng.normal(0, noise_px),
                hip_y0 + y + rng.normal(0, noise_px),
            )
        frames[i] = _row(pts, width, height)

    return LandmarkSequence(frames, t, fps, width, height, source="synthetic_fall_front")


def make_pickup(
    fps: float = 30.0,
    duration: float = 6.0,
    width: int = 1280,
    height: int = 720,
    seed: int = 1,
    start: float = 1.5,
    down_s: float = 0.8,
    hold_s: float = 1.0,
    lean_deg: float = 70.0,
    hip_drop_px: float = 84.0,
    noise_px: float = 0.3,
) -> LandmarkSequence:
    """Personne qui se penche (genoux fléchis) pour ramasser un objet au sol.

    Le tronc s'incline de ``lean_deg`` et les hanches descendent de
    ``hip_drop_px`` : un détecteur qui ne regarde que l'angle et la descente
    des hanches y voit une chute. Les chevilles restent au sol et les hanches
    nettement au-dessus d'elles.
    """

    rng = np.random.default_rng(seed)
    n = int(round(fps * duration))
    t = np.arange(n) / fps
    frames = np.empty((n, 33, 4), dtype=np.float64)
    x0 = width * 0.4
    hip_y0 = height * 0.88 - FOOT_OFFSET
    upper = (0, 11, 12, 13, 14, 15, 16)

    for i, ti in enumerate(t):
        if ti < start:
            s = 0.0
        elif ti < start + down_s:
            s = (ti - start) / down_s
        elif ti < start + down_s + hold_s:
            s = 1.0
        elif ti < start + 2 * down_s + hold_s:
            s = 1.0 - (ti - start - down_s - hold_s) / down_s
        else:
            s = 0.0
        s = s * s * (3 - 2 * s)
        th = np.radians(lean_deg) * s
        rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        hip_abs = np.array([x0 - 30.0 * s, hip_y0 + hip_drop_px * s])
        pts = {}
        for idx, (dx, dy) in _BASE.items():
            if idx in upper:
                pts[idx] = hip_abs + rot @ np.array([float(dx), float(dy)])
            elif idx in (23, 24):
                pts[idx] = hip_abs + np.array([float(dx), 0.0])
            elif idx in (25, 26):          # genoux : à mi-chemin, poussés vers l'avant
                ankle = np.array([x0 + dx, hip_y0 + FOOT_OFFSET])
                pts[idx] = (hip_abs + ankle) / 2 + np.array([40.0 * s, 0.0])
            else:                          # chevilles et pieds : restent au sol
                extra = 10.0 if idx >= 29 else 0.0
                pts[idx] = np.array([x0 + dx, hip_y0 + FOOT_OFFSET + extra])
        pts = {k: (v[0] + rng.normal(0, noise_px), v[1] + rng.normal(0, noise_px))
               for k, v in pts.items()}
        frames[i] = _row(pts, width, height)

    return LandmarkSequence(frames, t, fps, width, height, source="synthetic_pickup")
