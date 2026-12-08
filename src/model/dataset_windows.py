"""Fenêtres étiquetées (X, y, groupes) construites depuis l'index du cache."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from common.skeleton import load_sequence
from model.sequences import (
    CLASS_AUTRE, CLASSES_4, INPUT_DIM, IndexRow, iter_windows, read_index,
)


@dataclass
class WindowSet:
    X: np.ndarray = field(default_factory=lambda: np.zeros((0, INPUT_DIM)))
    y: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    stems: List[str] = field(default_factory=list)
    centers: List[float] = field(default_factory=list)


def class_names(include_handwaving: bool) -> Tuple[str, ...]:
    return CLASSES_4 + ((CLASS_AUTRE,) if include_handwaving else ())


def build_window_sets(
    index_path: Path,
    include_handwaving: bool = False,
    fall_annotations: Optional[Dict[str, Tuple[float, float]]] = None,
    hop_s: float = 0.25,
    only_splits: Optional[Sequence[str]] = None,
) -> Tuple[Dict[str, WindowSet], Tuple[str, ...], List[IndexRow]]:
    """Retourne ({split: WindowSet}, noms de classes, lignes d'index utilisées)."""

    names = class_names(include_handwaving)
    to_id = {n: i for i, n in enumerate(names)}
    fall_annotations = fall_annotations or {}
    buckets: Dict[str, Dict[str, list]] = {
        s: {"X": [], "y": [], "stems": [], "centers": []} for s in ("train", "val", "test")
    }
    used: List[IndexRow] = []

    for row in read_index(index_path):
        label_name = CLASS_AUTRE if row.class_name == "HANDWAVING" else row.class_name
        if label_name not in to_id:
            continue
        if only_splits is not None and row.split not in only_splits:
            continue
        seq = load_sequence(row.npz_path)
        t_base = float(seq.timestamps[0])
        used.append(row)
        for center, vec in iter_windows(seq, hop_s=hop_s):
            if label_name == "CHUTE" and row.stem in fall_annotations:
                lo, hi = fall_annotations[row.stem]
                if not (lo <= center - t_base <= hi):
                    continue  # fenêtre hors de la chute annotée : ni positive ni négative
            b = buckets[row.split]
            b["X"].append(vec)
            b["y"].append(to_id[label_name])
            b["stems"].append(row.stem)
            b["centers"].append(center)

    sets: Dict[str, WindowSet] = {}
    for split, b in buckets.items():
        if b["X"]:
            sets[split] = WindowSet(
                X=np.stack(b["X"]), y=np.asarray(b["y"], dtype=np.int64),
                stems=b["stems"], centers=b["centers"],
            )
        else:
            sets[split] = WindowSet()
    return sets, names, used


def counts_table(sets: Dict[str, WindowSet], names: Sequence[str]) -> str:
    lines = ["classe        " + "".join(f"{s:>9}" for s in ("train", "val", "test"))]
    for i, name in enumerate(names):
        lines.append(
            f"{name:<13} "
            + "".join(f"{int((sets[s].y == i).sum()):>9}" for s in ("train", "val", "test"))
        )
    return "\n".join(lines)
