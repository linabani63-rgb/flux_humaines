"""Construction des séquences de 30 images pour le MLP (WP5).

Chaque fenêtre dure ``WINDOW_S`` secondes (1,0 s) et est rééchantillonnée à
``N_STEPS`` = 30 pas, quelle que soit la cadence de la vidéo (25, 30 ou 60 fps).

Vecteur par pas de temps (28 valeurs) :

* 13 articulations (nez, épaules, coudes, poignets, hanches, genoux, chevilles)
  × (x, y), **centrées sur le centre des hanches** et **mises à l'échelle par
  la longueur du tronc** (médiane sur la fenêtre) ;
* la vitesse du centre des hanches (dx, dy) en longueurs de tronc par seconde
  — sans elle, marche, course et immobilité seraient indiscernables puisque
  le centrage supprime le déplacement global.

Total : 30 × 28 = 840 entrées.
"""

from __future__ import annotations

import csv
import re
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np

from common.skeleton import (
    L_HIP, L_SHOULDER, MIRROR_PAIRS, MODEL_JOINTS, R_HIP, R_SHOULDER,
    LandmarkSequence, interpolate_nans, to_pixels,
)

WINDOW_S = 1.0
HOP_S = 0.25
N_STEPS = 30
N_JOINTS = len(MODEL_JOINTS)
STEP_DIM = N_JOINTS * 2 + 2
INPUT_DIM = N_STEPS * STEP_DIM

JOINT_VIS_THRESHOLD = 0.3     # un point peu visible est interpolé
MIN_VALID_RATIO = 0.60        # part minimale d'images avec hanches visibles
MIN_TORSO_PX = 5.0

CLASSES_4 = ("IMMOBILE", "MARCHE", "COURSE", "CHUTE")
CLASS_AUTRE = "AUTRE"         # option : HANDWAVING comme exemple négatif


def window_features(
    seq: LandmarkSequence,
    t0: float,
    window_s: float = WINDOW_S,
    n_steps: int = N_STEPS,
) -> Optional[np.ndarray]:
    """Vecteur (n_steps * STEP_DIM,) pour la fenêtre [t0, t0 + window_s].

    Retourne ``None`` si la fenêtre est inexploitable (trop peu d'images avec
    les deux hanches visibles, tronc trop court).
    """

    t = seq.timestamps
    sel = np.where((t >= t0) & (t <= t0 + window_s))[0]
    if sel.size < 3:
        return None
    lm = seq.landmarks[sel]
    times = t[sel]

    px = to_pixels(lm, seq.width, seq.height)            # (F, 33, 2)
    vis = lm[:, :, 3]
    joints = px[:, MODEL_JOINTS, :].copy()               # (F, K, 2)
    jvis = vis[:, MODEL_JOINTS]
    bad = ~(np.isfinite(joints).all(axis=2) & np.isfinite(jvis) & (jvis >= JOINT_VIS_THRESHOLD))
    joints[bad] = np.nan

    hips_ok = (
        np.isfinite(px[:, L_HIP]).all(axis=1) & np.isfinite(px[:, R_HIP]).all(axis=1)
        & (vis[:, L_HIP] >= 0.5) & (vis[:, R_HIP] >= 0.5)
    )
    if hips_ok.mean() < MIN_VALID_RATIO:
        return None

    joints = interpolate_nans(joints.reshape(len(sel), -1), times).reshape(len(sel), N_JOINTS, 2)

    ih = MODEL_JOINTS.index(L_HIP), MODEL_JOINTS.index(R_HIP)
    isl, isr = MODEL_JOINTS.index(L_SHOULDER), MODEL_JOINTS.index(R_SHOULDER)
    hip = (joints[:, ih[0]] + joints[:, ih[1]]) / 2.0
    sh = (joints[:, isl] + joints[:, isr]) / 2.0
    torso = float(np.median(np.hypot(*(sh - hip).T)))
    if not np.isfinite(torso) or torso < MIN_TORSO_PX:
        return None

    grid = np.linspace(t0, t0 + window_s, n_steps)
    # clip : on ne extrapole pas au-delà des images disponibles (valeur du bord)
    rel = (joints - hip[:, None, :]) / torso
    rel_rs = np.empty((n_steps, N_JOINTS, 2))
    hip_rs = np.empty((n_steps, 2))
    for k in range(N_JOINTS):
        for c in range(2):
            rel_rs[:, k, c] = np.interp(grid, times, rel[:, k, c])
    for c in range(2):
        hip_rs[:, c] = np.interp(grid, times, hip[:, c])
    step_dt = window_s / (n_steps - 1)
    vel = np.gradient(hip_rs, step_dt, axis=0) / torso   # longueurs de tronc / s

    out = np.concatenate([rel_rs.reshape(n_steps, -1), vel], axis=1)
    if not np.isfinite(out).all():
        return None
    return out.reshape(-1)


def iter_windows(
    seq: LandmarkSequence,
    window_s: float = WINDOW_S,
    hop_s: float = HOP_S,
) -> Iterator[Tuple[float, np.ndarray]]:
    """Fenêtres glissantes valides : ``(t_centre, vecteur)``."""

    if seq.n_frames < 3:
        return
    start = float(seq.timestamps[0])
    end = float(seq.timestamps[-1])
    t0 = start
    while t0 + window_s <= end + 1e-9:
        feat = window_features(seq, t0, window_s)
        if feat is not None:
            yield t0 + window_s / 2.0, feat
        t0 += hop_s


def mirror(X: np.ndarray) -> np.ndarray:
    """Miroir horizontal (gauche ↔ droite), pour l'augmentation de données.

    Rend le modèle indépendant du sens de déplacement (LR / RL).
    """

    X = np.asarray(X, dtype=np.float64)
    single = X.ndim == 1
    A = X.reshape(-1, N_STEPS, STEP_DIM).copy()
    pos = A[:, :, : N_JOINTS * 2].reshape(-1, N_STEPS, N_JOINTS, 2)
    pos[..., 0] *= -1.0
    pos_sw = pos.copy()
    for a, b in MIRROR_PAIRS:
        if a in MODEL_JOINTS and b in MODEL_JOINTS:
            ia, ib = MODEL_JOINTS.index(a), MODEL_JOINTS.index(b)
            pos_sw[:, :, ia] = pos[:, :, ib]
            pos_sw[:, :, ib] = pos[:, :, ia]
    A[:, :, : N_JOINTS * 2] = pos_sw.reshape(-1, N_STEPS, N_JOINTS * 2)
    A[:, :, N_JOINTS * 2] *= -1.0          # vitesse horizontale
    out = A.reshape(-1, INPUT_DIM)
    return out[0] if single else out


# ----------------------------------------------------------------------
# Découpage train / val / test : toujours PAR VIDÉO (jamais par fenêtre)
# ----------------------------------------------------------------------
_SPLIT_RE = re.compile(r"_(train|val|test)_\d+", re.IGNORECASE)


def assign_split(stem: str, class_name: str) -> str:
    """Découpage reproductible.

    * Si le nom contient ``_train_``, ``_val_`` ou ``_test_`` (clips déjà
      découpés par l'équipe), ce découpage est respecté.
    * Sinon : repli déterministe par hachage du nom (70 % / 15 % / 15 %).

    Toutes les fenêtres d'une même vidéo vont dans le même sous-ensemble, pour
    éviter la fuite de données entre fenêtres qui se chevauchent.
    """

    match = _SPLIT_RE.search(stem)
    if match:
        return match.group(1).lower()
    bucket = zlib.crc32(f"{class_name}/{stem}".encode("utf-8")) % 100
    if bucket < 70:
        return "train"
    if bucket < 85:
        return "val"
    return "test"


@dataclass
class IndexRow:
    npz_path: Path
    class_name: str
    stem: str
    split: str
    quality: str


INDEX_FIELDS = ("npz_path", "classe", "stem", "split", "statut_qualite")


def write_index(rows: List[IndexRow], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(INDEX_FIELDS)
        for r in rows:
            writer.writerow([str(r.npz_path), r.class_name, r.stem, r.split, r.quality])


def read_index(path: Path) -> List[IndexRow]:
    with open(path, "r", encoding="utf-8-sig", newline="") as handle:
        return [
            IndexRow(Path(r["npz_path"]), r["classe"], r["stem"], r["split"], r["statut_qualite"])
            for r in csv.DictReader(handle)
        ]


def load_fall_annotations(path: Path) -> Dict[str, Tuple[float, float]]:
    """CSV optionnel ``stem,t_start,t_end`` : intervalle réel de la chute.

    Sans annotation, toute fenêtre d'une vidéo CHUTE est étiquetée CHUTE, y
    compris celles où la personne est encore debout (bruit d'étiquette).
    """

    out: Dict[str, Tuple[float, float]] = {}
    if not path.exists():
        return out
    with open(path, "r", encoding="utf-8-sig", newline="") as handle:
        for r in csv.DictReader(handle):
            out[r["stem"]] = (float(r["t_start"]), float(r["t_end"]))
    return out
