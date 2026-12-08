"""Classifieur de comportement MLP utilisable à l'exécution (inférence)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np

from common.skeleton import LandmarkSequence
from model.mlp import MLP, load_model
from model.sequences import HOP_S, INPUT_DIM, WINDOW_S, iter_windows


@dataclass(frozen=True)
class PredictedSegment:
    start: float
    end: float
    label: str
    confidence: float   # probabilité moyenne de la classe retenue (softmax)


class BehaviorClassifier:
    def __init__(self, model: MLP, meta: dict) -> None:
        self.model = model
        self.classes: List[str] = list(meta["classes"])
        self.mean = np.asarray(meta["norm_mean"], dtype=np.float64)
        self.std = np.asarray(meta["norm_std"], dtype=np.float64)
        self.window_s = float(meta.get("window_s", WINDOW_S))
        if self.mean.shape != (INPUT_DIM,) or self.model.config.input_dim != INPUT_DIM:
            raise ValueError("modèle incompatible avec la dimension d'entrée actuelle")

    @classmethod
    def load(cls, path: Path) -> "BehaviorClassifier":
        model, meta = load_model(path)
        return cls(model, meta)

    def predict_windows(
        self, seq: LandmarkSequence, hop_s: float = HOP_S
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Retourne (centres de fenêtres, probabilités (W, K))."""

        centers: List[float] = []
        feats: List[np.ndarray] = []
        for center, vec in iter_windows(seq, self.window_s, hop_s):
            centers.append(center)
            feats.append(vec)
        if not feats:
            return np.zeros(0), np.zeros((0, len(self.classes)))
        X = (np.stack(feats) - self.mean) / self.std
        return np.asarray(centers), self.model.predict_proba(X)

    def predict_segments(
        self,
        seq: LandmarkSequence,
        hop_s: float = HOP_S,
        smoothing: int = 3,
        min_segment_s: float = 0.5,
    ) -> List[PredictedSegment]:
        centers, probs = self.predict_windows(seq, hop_s)
        if centers.size == 0:
            return []
        t_begin = float(seq.timestamps[0])
        t_end = float(seq.timestamps[-1]) + 1.0 / max(seq.fps, 1.0)
        labels = probs.argmax(axis=1)
        labels = _majority(labels, smoothing)
        conf = probs[np.arange(len(labels)), labels]

        segments: List[PredictedSegment] = []
        start_idx = 0
        for i in range(1, len(labels) + 1):
            if i == len(labels) or labels[i] != labels[start_idx]:
                lo = t_begin if start_idx == 0 else (centers[start_idx - 1] + centers[start_idx]) / 2
                hi = t_end if i == len(labels) else (centers[i - 1] + centers[i]) / 2
                segments.append(
                    PredictedSegment(lo, hi, self.classes[labels[start_idx]],
                                     float(conf[start_idx:i].mean()))
                )
                start_idx = i
        return _merge_short(segments, min_segment_s)


def _majority(labels: np.ndarray, size: int) -> np.ndarray:
    if size <= 1:
        return labels.copy()
    half = size // 2
    out = labels.copy()
    for i in range(len(labels)):
        window = labels[max(0, i - half): i + half + 1]
        values, counts = np.unique(window, return_counts=True)
        out[i] = values[counts.argmax()]
    return out


def _merge_short(segments: Sequence[PredictedSegment], min_s: float) -> List[PredictedSegment]:
    segs = list(segments)
    changed = True
    while changed and len(segs) > 1:
        changed = False
        for i, seg in enumerate(segs):
            if seg.end - seg.start < min_s:
                j = i - 1 if i > 0 else i + 1
                other = segs[j]
                merged = PredictedSegment(
                    min(seg.start, other.start), max(seg.end, other.end),
                    other.label, other.confidence,
                )
                lo = min(i, j)
                segs[lo: lo + 2] = [merged]
                changed = True
                break
    # fusionne les voisins de même étiquette
    out: List[PredictedSegment] = []
    for seg in segs:
        if out and out[-1].label == seg.label:
            prev = out[-1]
            out[-1] = PredictedSegment(prev.start, seg.end, prev.label,
                                       (prev.confidence + seg.confidence) / 2)
        else:
            out.append(seg)
    return out
