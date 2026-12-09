
"""Détection de chute par règles, à partir du squelette MediaPipe.

Principe :
1. Transition rapide de la position debout vers la position couchée.
2. Descente suffisante des hanches.
3. Maintien de la position couchée pendant une durée minimale.
4. Les hanches finissent près de la hauteur des chevilles (on se penche pour
   ramasser un objet : les hanches restent nettement plus hautes que les pieds).

« Couché » est mesuré de deux façons complémentaires :
- l'inclinaison 2D du tronc (chute de profil) ;
- l'**écrasement vertical** du tronc par rapport à une référence debout
  récente (chute vers ou à l'opposé de la caméra). Dans ce cas le tronc
  s'écrase dans l'image : sa longueur verticale tombe vers 0 alors que son
  angle 2D reste proche de 0° (et devient du bruit quand il est très court).

Limites connues :
- Mesure 2D : une chute exactement dans l'axe optique reste moins fiable
  qu'une chute de profil, même si elle est désormais détectée.
- Une personne qui s'allonge rapidement peut être considérée comme une chute.
- Les seuils doivent être validés sur des vidéos annotées.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from common.skeleton import (
    L_ANKLE,
    R_ANKLE,
    LandmarkSequence,
    VISIBILITY_THRESHOLD,
    frame_midpoints,
    joint_ok,
    to_pixels,
    torso_length_and_angle,
)


@dataclass(frozen=True)
class FallConfig:
    visibility_threshold: float = VISIBILITY_THRESHOLD

    angle_upright_deg: float = 25.0
    angle_down_deg: float = 55.0

    # Durée maximale entre la dernière position debout
    # et la première position couchée.
    max_transition_s: float = 1.2

    # Vitesse angulaire moyenne minimale du tronc.
    min_angular_speed_deg_s: float = 50.0

    # Durée minimale pendant laquelle la personne reste couchée.
    min_lying_s: float = 0.4

    # Interruption maximale tolérée pendant une période couchée.
    max_lying_gap_s: float = 1.2

    # Descente minimale des hanches, exprimée en longueur du tronc.
    drop_ratio_min: float = 0.5

    # Angle sous lequel on considère que la personne s'est relevée.
    recover_angle_deg: float = 40.0
    recover_s: float = 0.5

    smooth_frames: int = 5
    max_gap_s: float = 0.3

    # --- Chute vers / à l'opposé de la caméra (écrasement vertical) ---------
    # Longueur verticale du tronc / longueur de référence debout.
    # En dessous de collapse_ratio_max : tronc « écrasé » = couché.
    use_collapse_cue: bool = True
    collapse_ratio_max: float = 0.35
    # Au-dessus de ce rapport (et angle 2D faible) : debout.
    upright_ratio_min: float = 0.6
    # Fenêtre glissante de la référence debout (percentile 90 des longueurs).
    ref_window_s: float = 3.0
    # Rapport minimal pour considérer la personne « relevée ».
    recover_ratio_min: float = 0.6

    # --- Hanches proches du sol -------------------------------------------
    # (hauteur chevilles - hanches) / sa valeur debout. Une personne au sol a
    # les hanches au niveau des pieds ; en se penchant pour ramasser un objet
    # elles restent bien plus hautes. ``None`` désactive le test. Ignoré si les
    # chevilles ne sont pas visibles.
    max_lying_leg_ratio: Optional[float] = 0.35

    def __post_init__(self) -> None:
        if not 0 < self.angle_upright_deg < self.angle_down_deg <= 90:
            raise ValueError(
                "angles incohérents (0 < upright < down <= 90)"
            )

        if self.max_transition_s <= 0 or self.min_lying_s <= 0:
            raise ValueError("durées invalides")

        if self.max_lying_gap_s <= 0:
            raise ValueError("max_lying_gap_s doit être > 0")

        if self.min_angular_speed_deg_s <= 0:
            raise ValueError(
                "min_angular_speed_deg_s doit être > 0"
            )

        if self.drop_ratio_min < 0:
            raise ValueError("drop_ratio_min doit être >= 0")

        if self.smooth_frames < 1:
            raise ValueError("smooth_frames doit être >= 1")

        if not 0 < self.collapse_ratio_max < self.upright_ratio_min <= 1:
            raise ValueError(
                "rapports incohérents (0 < collapse_ratio_max < "
                "upright_ratio_min <= 1)"
            )

        if self.ref_window_s <= 0:
            raise ValueError("ref_window_s doit être > 0")

        if not 0 < self.recover_ratio_min <= 1:
            raise ValueError("recover_ratio_min doit être dans ]0, 1]")

        if self.max_lying_leg_ratio is not None and self.max_lying_leg_ratio < 0:
            raise ValueError("max_lying_leg_ratio doit être >= 0 ou None")


@dataclass(frozen=True)
class FallEvent:
    t_start: float
    t_lying: float
    t_confirmed: float
    t_end: float
    max_angle_deg: float
    hip_drop_ratio: float
    recovered: bool
    # Longueur de tronc debout (px) servant de référence à cet événement.
    ref_torso_px: float = float("nan")
    # Vrai si l'inclinaison 2D seule n'aurait pas suffi (chute vers la caméra).
    foreshortened: bool = False


def _nan_median(values: np.ndarray, k: int) -> np.ndarray:
    if k <= 1:
        return values.copy()

    half = k // 2
    out = np.full_like(values, np.nan)

    for i in range(len(values)):
        window = values[
            max(0, i - half): i + half + 1
        ]

        window = window[np.isfinite(window)]

        if window.size:
            out[i] = float(np.median(window))

    return out


def _fill_short_gaps(
    values: np.ndarray,
    times: np.ndarray,
    max_gap_s: float
) -> np.ndarray:
    """Interpole les trous NaN de durée <= max_gap_s."""

    out = values.copy()
    n = len(out)
    i = 0

    while i < n:
        if np.isfinite(out[i]):
            i += 1
            continue

        j = i

        while j < n and not np.isfinite(out[j]):
            j += 1

        if (
            i > 0
            and j < n
            and times[j] - times[i - 1] <= max_gap_s
        ):
            out[i:j] = np.interp(
                times[i:j],
                [times[i - 1], times[j]],
                [out[i - 1], out[j]]
            )

        i = j

    return out


def _rolling_reference(
    length: np.ndarray,
    angle: np.ndarray,
    t: np.ndarray,
    window_s: float,
    upright_deg: float,
    percentile: float = 90.0,
) -> np.ndarray:
    """Longueur de tronc « debout » récente (causale, percentile élevé).

    Seules les images dont l'angle 2D est faible sont retenues, puis on prend
    un percentile élevé : quelques images écrasées (début de chute) ne
    tirent pas la référence vers le bas.
    """

    n = len(t)
    ref = np.full(n, np.nan)
    ok = np.isfinite(length) & np.isfinite(angle) & (angle <= upright_deg)
    lo = 0

    for i in range(n):
        while lo < i and t[lo] < t[i] - window_s:
            lo += 1

        pool = length[lo:i][ok[lo:i]]

        if pool.size >= 3:
            ref[i] = float(np.percentile(pool, percentile))

    return ref


def _ankle_y(seq: LandmarkSequence, thr: float) -> np.ndarray:
    """Hauteur image (px) du milieu des chevilles visibles, NaN sinon."""

    px = to_pixels(seq.landmarks, seq.width, seq.height)
    lm = seq.landmarks
    left = np.where(joint_ok(lm, L_ANKLE, thr), px[:, L_ANKLE, 1], np.nan)
    right = np.where(joint_ok(lm, R_ANKLE, thr), px[:, R_ANKLE, 1], np.nan)
    both = np.stack([left, right])
    out = np.full(left.shape, np.nan)
    has = np.isfinite(both).any(axis=0)
    out[has] = np.nanmean(both[:, has], axis=0)
    return out


def detect_falls(
    seq: LandmarkSequence,
    config: Optional[FallConfig] = None
) -> List[FallEvent]:

    cfg = config or FallConfig()

    if seq.n_frames < 3:
        return []

    t = seq.timestamps

    hip, shoulder, _ = frame_midpoints(
        seq,
        cfg.visibility_threshold
    )

    length, angle = torso_length_and_angle(hip, shoulder)

    # Lissage des mesures.
    angle = _fill_short_gaps(
        angle, t, cfg.max_gap_s
    )
    angle = _nan_median(
        angle, cfg.smooth_frames
    )

    hip_y = _fill_short_gaps(
        hip[:, 1], t, cfg.max_gap_s
    )
    hip_y = _nan_median(
        hip_y, cfg.smooth_frames
    )

    length = _fill_short_gaps(
        length, t, cfg.max_gap_s
    )

    shoulder_y = _fill_short_gaps(
        shoulder[:, 1], t, cfg.max_gap_s
    )
    shoulder_y = _nan_median(
        shoulder_y, cfg.smooth_frames
    )

    ankle_y = _fill_short_gaps(
        _ankle_y(seq, cfg.visibility_threshold),
        t,
        cfg.max_gap_s
    )
    ankle_y = _nan_median(
        ankle_y, cfg.smooth_frames
    )

    # Longueur verticale du tronc (px) : > 0 quand les épaules sont
    # au-dessus des hanches. Elle s'écrase dans une chute vers la caméra.
    vert = hip_y - shoulder_y

    angle_2d = angle
    not_standing = np.zeros(len(t), dtype=bool)

    if cfg.use_collapse_cue:
        ref = _rolling_reference(
            _nan_median(length, cfg.smooth_frames),
            angle_2d,
            t,
            cfg.ref_window_s,
            cfg.angle_upright_deg,
        )

        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = vert / ref

        collapsed = (
            np.isfinite(ratio)
            & (ratio <= cfg.collapse_ratio_max)
        )

        # Un tronc écrasé équivaut à un tronc couché : on le traduit en un
        # angle équivalent pour réutiliser les mêmes seuils.
        angle = angle_2d.copy()
        angle[collapsed] = np.fmax(
            angle_2d[collapsed],
            np.degrees(
                np.arccos(np.clip(ratio[collapsed], 0.0, 1.0))
            ),
        )

        not_standing = (
            np.isfinite(ratio)
            & (ratio < cfg.upright_ratio_min)
        )

    upright = (
        np.isfinite(angle)
        & (angle <= cfg.angle_upright_deg)
        & ~not_standing
    )

    lying = (
        np.isfinite(angle)
        & (angle >= cfg.angle_down_deg)
    )

    n = len(t)
    events: List[FallEvent] = []

    i = 0

    while i < n:

        if not lying[i] or (i > 0 and lying[i - 1]):
            i += 1
            continue

        # Début d'une plage couchée.
        run_start = i
        run_end = i
        k = i

        # Regrouper les plages couchées séparées par une courte
        # fluctuation de l'angle ou une absence temporaire de points.
        while k < n:

            if lying[k]:
                run_end = k

            else:
                gap_duration = t[k] - t[run_end]

                if not np.isfinite(angle[k]):
                    # Tolérer les petites absences de points.
                    if gap_duration > cfg.max_gap_s:
                        break

                elif (
                  not upright[k]
                  and gap_duration <= cfg.max_lying_gap_s
                  ):
                    pass

                else:
                    # Position debout retrouvée ou interruption trop longue.
                    break

            k += 1

        # 1. Rechercher la dernière position debout.
        window = (
            (t >= t[run_start] - cfg.max_transition_s)
            & (np.arange(n) < run_start)
        )

        candidates = np.where(
            window & upright
        )[0]

        if candidates.size == 0:
            i = run_end + 1
            continue

        idx_start = int(candidates[-1])

        # 2. Vérifier la vitesse angulaire moyenne.
        transition_duration = (
            t[run_start] - t[idx_start]
        )

        if transition_duration <= 0:
            i = run_end + 1
            continue

        angular_speed = (
            angle[run_start] - angle[idx_start]
        ) / transition_duration

        if (
            angular_speed
            < cfg.min_angular_speed_deg_s
        ):
            i = run_end + 1
            continue

        # 3. Vérifier le maintien en position couchée.
        lying_duration = (
            t[run_end] - t[run_start]
        )

        reached_end = run_end >= n - 1

        if lying_duration < cfg.min_lying_s and not (
            reached_end
            and lying_duration >= cfg.min_lying_s * 0.5
        ):
            i = run_end + 1
            continue

        # 4. Vérifier la descente des hanches.
        ref_pool = length[
            : idx_start + 1
        ][upright[: idx_start + 1]]

        ref_pool = ref_pool[
            np.isfinite(ref_pool)
        ]

        ref_len = (
            float(np.median(ref_pool[-30:]))
            if ref_pool.size
            else np.nan
        )

        if not np.isfinite(ref_len) or ref_len <= 0:
            i = run_end + 1
            continue

        y_start = hip_y[idx_start]

        y_after = hip_y[
            run_start: run_end + 1
        ]

        y_after = y_after[
            np.isfinite(y_after)
        ]

        if not np.isfinite(y_start) or y_after.size == 0:
            i = run_end + 1
            continue

        drop = float(
            (np.median(y_after) - y_start) / ref_len
        )

        if drop < cfg.drop_ratio_min:
            i = run_end + 1
            continue

        # 4b. Les hanches doivent finir près de la hauteur des chevilles :
        # c'est ce qui distingue une personne au sol d'une personne qui se
        # penche très bas (ramasser un objet). Test ignoré si les chevilles
        # ne sont pas visibles.
        if cfg.max_lying_leg_ratio is not None:
            leg = ankle_y - hip_y

            leg_pool = leg[
                : idx_start + 1
            ][upright[: idx_start + 1]]

            leg_pool = leg_pool[np.isfinite(leg_pool)]

            leg_after = leg[run_start: run_end + 1]
            leg_seen = np.isfinite(leg_after)

            if leg_pool.size and leg_seen.mean() >= 0.5:
                leg_ref = float(np.median(leg_pool[-30:]))

                if (
                    leg_ref > 0
                    and float(np.median(leg_after[leg_seen])) / leg_ref
                    > cfg.max_lying_leg_ratio
                ):
                    i = run_end + 1
                    continue

        # 5. Détecter un éventuel relevé.
        recovered = False
        t_end = float(t[-1])

        recover_mask = (
            np.isfinite(angle)
            & (angle < cfg.recover_angle_deg)
        )

        if cfg.use_collapse_cue:
            # Pour être « relevé », le tronc doit aussi avoir retrouvé sa
            # hauteur debout (sinon une chute vers la caméra, dont l'angle
            # 2D reste faible, serait aussitôt considérée comme terminée).
            with np.errstate(invalid="ignore", divide="ignore"):
                ratio_rec = vert / ref_len

            recover_mask &= (
                np.isfinite(ratio_rec)
                & (ratio_rec >= cfg.recover_ratio_min)
            )

        j = run_end + 1

        while j < n:

            if recover_mask[j]:

                j2 = j

                while j2 < n and recover_mask[j2]:
                    j2 += 1

                if (
                    t[min(j2, n) - 1] - t[j]
                    >= cfg.recover_s
                ):
                    recovered = True
                    t_end = float(t[j])
                    break

                j = j2

            else:
                j += 1

        # 6. Enregistrer l'événement.
        angle_run = angle_2d[run_start: run_end + 1]
        angle_run = angle_run[np.isfinite(angle_run)]

        events.append(
            FallEvent(
                t_start=float(t[idx_start]),
                t_lying=float(t[run_start]),
                t_confirmed=float(
                    min(
                        t[run_start] + cfg.min_lying_s,
                        t[-1]
                    )
                ),
                t_end=t_end,
                max_angle_deg=float(
                    np.nanmax(
                        angle[run_start: run_end + 1]
                    )
                ),
                hip_drop_ratio=drop,
                recovered=recovered,
                ref_torso_px=ref_len,
                foreshortened=bool(
                    angle_run.size > 0
                    and float(np.median(angle_run))
                    < cfg.angle_down_deg
                ),
            )
        )

        i = max(
            run_end + 1,
            int(np.searchsorted(t, t_end)) + 1
        )

    return events


def fall_mask(
    events: List[FallEvent],
    timestamps: np.ndarray
) -> np.ndarray:
    """Vrai pour les images comprises entre le début et le relevé."""

    mask = np.zeros(
        len(timestamps),
        dtype=bool
    )

    for ev in events:
        mask |= (
            (timestamps >= ev.t_start)
            & (timestamps <= ev.t_end)
        )

    return mask
