"""Carte de chaleur des positions et figure « rapport de flux »."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence

import cv2
import numpy as np


def build_heatmap(
    points_px: np.ndarray,
    width: int,
    height: int,
    background: Optional[np.ndarray] = None,
    sigma_px: Optional[float] = None,
    alpha: float = 0.6,
    cell_px: int = 8,
) -> np.ndarray:
    """Carte de fréquentation des centres de hanches (BGR, taille de l'image)."""

    pts = np.asarray(points_px, dtype=np.float64).reshape(-1, 2)
    pts = pts[np.isfinite(pts).all(axis=1)]
    base = (
        background.copy() if background is not None
        else np.full((height, width, 3), 30, dtype=np.uint8)
    )
    if pts.size == 0:
        return base
    gw, gh = max(1, width // cell_px), max(1, height // cell_px)
    hist, _, _ = np.histogram2d(
        pts[:, 1], pts[:, 0], bins=[gh, gw], range=[[0, height], [0, width]]
    )
    sigma = sigma_px if sigma_px is not None else max(width, height) / 40.0
    k = int(sigma / cell_px * 6) | 1
    hist = cv2.GaussianBlur(hist.astype(np.float32), (max(3, k), max(3, k)),
                            sigma / cell_px)
    if hist.max() <= 0:
        return base
    heat = np.clip(hist / hist.max() * 255.0, 0, 255).astype(np.uint8)
    heat = cv2.resize(heat, (width, height), interpolation=cv2.INTER_CUBIC)
    colored = cv2.applyColorMap(heat, cv2.COLORMAP_JET)
    weight = (heat.astype(np.float32) / 255.0 * alpha)[..., None]
    return np.clip(base * (1 - weight) + colored * weight, 0, 255).astype(np.uint8)


def save_flow_figure(
    path: Path,
    t: np.ndarray,
    speed: np.ndarray,
    torso_angle: np.ndarray,
    labels: Sequence[str],
    zone_states: Sequence[str],
    colors: Dict[str, Sequence[float]],
    title: str,
) -> None:
    """Figure à 4 bandes : vitesse, inclinaison du tronc, comportement, zone."""

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def bgr_to_rgb(c):
        return (c[2] / 255.0, c[1] / 255.0, c[0] / 255.0)

    fig, axes = plt.subplots(4, 1, figsize=(11, 7), sharex=True,
                             gridspec_kw={"height_ratios": [3, 3, 1, 1]})
    axes[0].plot(t, speed, color="#1f77b4", lw=1)
    axes[0].set_ylabel("Vitesse\n(longueurs de tronc/s)")
    axes[1].plot(t, torso_angle, color="#d62728", lw=1)
    axes[1].axhline(55, color="gray", ls="--", lw=0.8)
    axes[1].set_ylabel("Inclinaison du\ntronc (°)")
    axes[1].set_ylim(0, 95)

    def band(ax, values, palette, ylabel):
        start = 0
        for i in range(1, len(values) + 1):
            if i == len(values) or values[i] != values[start]:
                ax.axvspan(t[start], t[min(i, len(t) - 1)], color=palette(values[start]))
                start = i
        ax.set_yticks([])
        ax.set_ylabel(ylabel, rotation=0, ha="right", va="center")

    band(axes[2], list(labels), lambda v: bgr_to_rgb(colors.get(v, (160, 160, 160))),
         "Comportement")
    zone_palette = {"INTERDITE": "#d62728", "AUTORISEE": "#2ca02c"}
    band(axes[3], list(zone_states), lambda v: zone_palette.get(v, "#dddddd"), "Zone")
    axes[3].set_xlabel("Temps (s)")
    seen = sorted(set(labels))
    handles = [plt.Rectangle((0, 0), 1, 1, color=bgr_to_rgb(colors.get(s, (160, 160, 160))))
               for s in seen]
    axes[2].legend(handles, seen, loc="upper right", ncol=len(seen), fontsize=7, frameon=False)
    fig.suptitle(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
