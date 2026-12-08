"""Utilitaires squelette (33 points MediaPipe Pose) partagés par tout le projet.

Le « identifiant » d'une personne dans ce projet est son squelette : 33
points articulaires (x, y, z, visibilité) + un numéro de piste (P1, P2...).
Aucun visage n'est conservé ni analysé.

Les fonctions travaillent sur des tableaux NumPy ``(T, 33, 4)`` (T images),
au format déjà produit par ``src/dataset`` : coordonnées normalisées 0..1,
``NaN`` quand la pose est absente.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

NUM_LANDMARKS = 33

NOSE = 0
L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW, R_ELBOW = 13, 14
L_WRIST, R_WRIST = 15, 16
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26
L_ANKLE, R_ANKLE = 27, 28

# Articulations utilisées par le MLP (13 points : nez + corps, sans les mains
# ni le visage détaillé).
MODEL_JOINTS: Tuple[int, ...] = (
    NOSE, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28,
)

# Paires gauche/droite : sert à l'augmentation par miroir horizontal.
MIRROR_PAIRS: Tuple[Tuple[int, int], ...] = (
    (1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14),
    (15, 16), (17, 18), (19, 20), (21, 22), (23, 24), (25, 26),
    (27, 28), (29, 30), (31, 32),
)

# Connexions dessinées (sans le détail du visage).
SKELETON_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    (0, 11), (0, 12),
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (24, 26), (26, 28),
    (27, 29), (29, 31), (27, 31), (28, 30), (30, 32), (28, 32),
)

VISIBILITY_THRESHOLD = 0.5


@dataclass
class LandmarkSequence:
    """Séquence de landmarks d'une vidéo (ou d'un flux webcam)."""

    landmarks: np.ndarray   # (T, 33, 4)
    timestamps: np.ndarray  # (T,) secondes
    fps: float
    width: int
    height: int
    source: str = ""

    def __post_init__(self) -> None:
        self.landmarks = np.asarray(self.landmarks, dtype=np.float64)
        self.timestamps = np.asarray(self.timestamps, dtype=np.float64)
        if self.landmarks.ndim != 3 or self.landmarks.shape[1:] != (33, 4):
            raise ValueError(
                f"landmarks doit avoir la forme (T, 33, 4), reçu "
                f"{self.landmarks.shape}"
            )
        if self.timestamps.shape != (self.landmarks.shape[0],):
            raise ValueError("timestamps doit avoir une valeur par image")
        if self.width <= 0 or self.height <= 0:
            raise ValueError("width et height doivent être > 0")

    @property
    def n_frames(self) -> int:
        return int(self.landmarks.shape[0])

    @property
    def duration(self) -> float:
        if self.n_frames == 0:
            return 0.0
        step = 1.0 / self.fps if self.fps > 0 else 0.0
        return float(self.timestamps[-1] - self.timestamps[0] + step)


def save_sequence(path: Path, seq: LandmarkSequence) -> None:
    """Écrit la séquence en NPZ (atomique)."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        landmarks=seq.landmarks.astype(np.float32),
        timestamps=seq.timestamps,
        fps=np.float64(seq.fps),
        width=np.int32(seq.width),
        height=np.int32(seq.height),
        source=np.array(seq.source),
    )
    tmp.replace(path)


def load_sequence(
    path: Path,
    width: Optional[int] = None,
    height: Optional[int] = None,
    fps: Optional[float] = None,
) -> LandmarkSequence:
    """Charge un NPZ du cache de ce module OU du pipeline STEP 1.

    Les NPZ STEP 1 (``src/dataset``) ne stockent ni la taille d'image ni les
    FPS : ``width``, ``height`` et ``fps`` peuvent alors être fournis.
    """

    with np.load(Path(path), allow_pickle=False) as data:
        landmarks = data["landmarks"]
        timestamps = data["timestamps"].astype(np.float64)
        w = int(data["width"]) if "width" in data.files else width
        h = int(data["height"]) if "height" in data.files else height
        f = float(data["fps"]) if "fps" in data.files else fps
        source = str(data["source"]) if "source" in data.files else ""
    if w is None or h is None:
        w, h = 1280, 720
    if f is None or f <= 0:
        if len(timestamps) > 1 and timestamps[-1] > timestamps[0]:
            f = (len(timestamps) - 1) / (timestamps[-1] - timestamps[0])
        else:
            f = 30.0
    return LandmarkSequence(
        landmarks=landmarks,
        timestamps=timestamps,
        fps=float(f),
        width=int(w),
        height=int(h),
        source=source or Path(path).stem,
    )


def to_pixels(
    landmarks: np.ndarray, width: int, height: int
) -> np.ndarray:
    """Convertit (…, 33, 4) normalisé en pixels (x, y) : (…, 33, 2)."""

    xy = np.array(landmarks[..., :2], dtype=np.float64, copy=True)
    xy[..., 0] *= width
    xy[..., 1] *= height
    return xy


def joint_ok(landmarks: np.ndarray, index: int, thr: float) -> np.ndarray:
    """Vrai si les coordonnées sont finies et la visibilité >= thr."""

    xy = landmarks[:, index, :2]
    vis = landmarks[:, index, 3]
    return np.isfinite(xy).all(axis=1) & np.isfinite(vis) & (vis >= thr)


def frame_midpoints(
    seq: LandmarkSequence, thr: float = VISIBILITY_THRESHOLD
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Milieux des hanches et des épaules (pixels) et validité par image."""

    px = to_pixels(seq.landmarks, seq.width, seq.height)
    lm = seq.landmarks
    hips_ok = joint_ok(lm, L_HIP, thr) & joint_ok(lm, R_HIP, thr)
    sh_ok = joint_ok(lm, L_SHOULDER, thr) & joint_ok(lm, R_SHOULDER, thr)
    hip = (px[:, L_HIP] + px[:, R_HIP]) / 2.0
    shoulder = (px[:, L_SHOULDER] + px[:, R_SHOULDER]) / 2.0
    hip[~hips_ok] = np.nan
    shoulder[~sh_ok] = np.nan
    return hip, shoulder, hips_ok


def torso_length_and_angle(
    hip: np.ndarray, shoulder: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Longueur du tronc (px) et inclinaison par rapport à la verticale.

    L'angle vaut 0° pour un tronc vertical et 90° pour un tronc horizontal.
    """

    vec = shoulder - hip
    length = np.hypot(vec[:, 0], vec[:, 1])
    angle = np.degrees(np.arctan2(np.abs(vec[:, 0]), np.abs(vec[:, 1])))
    angle[~np.isfinite(length)] = np.nan
    return length, angle


def skeleton_bbox(
    landmarks_row: np.ndarray,
    width: int,
    height: int,
    min_visibility: float = 0.3,
    margin: float = 0.08,
) -> Optional[Tuple[int, int, int, int]]:
    """Boîte englobante (x1, y1, x2, y2) en pixels, calculée sur le squelette.

    ``None`` si moins de 4 points sont exploitables. Une marge relative est
    ajoutée, la boîte est bornée à l'image.
    """

    xy = landmarks_row[:, :2]
    vis = landmarks_row[:, 3]
    ok = np.isfinite(xy).all(axis=1) & np.isfinite(vis) & (vis >= min_visibility)
    if int(ok.sum()) < 4:
        return None
    xs = xy[ok, 0] * width
    ys = xy[ok, 1] * height
    x1, x2 = float(xs.min()), float(xs.max())
    y1, y2 = float(ys.min()), float(ys.max())
    mx = (x2 - x1) * margin + 4
    my = (y2 - y1) * margin + 4
    x1 = max(0.0, x1 - mx)
    y1 = max(0.0, y1 - my)
    x2 = min(float(width - 1), x2 + mx)
    y2 = min(float(height - 1), y2 + my)
    return int(x1), int(y1), int(x2), int(y2)


def interpolate_nans(values: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Interpolation linéaire des NaN (colonne par colonne), bords constants.

    Une colonne entièrement NaN est remplacée par 0.
    """

    out = np.array(values, dtype=np.float64, copy=True)
    flat = out.reshape(out.shape[0], -1)
    for col in range(flat.shape[1]):
        series = flat[:, col]
        good = np.isfinite(series)
        if good.all():
            continue
        if not good.any():
            flat[:, col] = 0.0
            continue
        flat[:, col] = np.interp(times, times[good], series[good])
    return flat.reshape(out.shape)
