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
