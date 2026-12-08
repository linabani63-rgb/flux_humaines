
"""Détection de chute par règles, à partir du squelette MediaPipe.

Principe :
1. Transition rapide de la position debout vers la position couchée.
2. Descente suffisante des hanches.
3. Maintien de la position couchée pendant une durée minimale.

Limites connues :
- L'angle est mesuré en 2D dans l'image. Les chutes vers ou à l'opposé
  de la caméra sont moins bien détectées.
- Une personne qui s'allonge rapidement peut être considérée comme une chute.
- Les seuils doivent être validés sur des vidéos annotées.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from common.skeleton import (
    LandmarkSequence,
    VISIBILITY_THRESHOLD,
    frame_midpoints,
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


@dataclass(frozen=True)
class FallEvent:
    t_start: float
    t_lying: float
    t_confirmed: float
    t_end: float
    max_angle_deg: float
    hip_drop_ratio: float
    recovered: bool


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

    upright = (
        np.isfinite(angle)
        & (angle <= cfg.angle_upright_deg)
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
                  angle[k] >= cfg.angle_upright_deg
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

        # 5. Détecter un éventuel relevé.
        recovered = False
        t_end = float(t[-1])

        recover_mask = (
            np.isfinite(angle)
            & (angle < cfg.recover_angle_deg)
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
