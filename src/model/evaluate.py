#!/usr/bin/env python3
"""Évalue le MLP sur le jeu de TEST et le compare au détecteur à règles.

    python src/model/evaluate.py --model models/behavior_mlp.npz

Le détecteur à règles est ``events/event_detector.py`` + ``events/fall_detector.py``
rejoués sur les mêmes landmarks. Une fenêtre prédite ``INCONNU`` par les règles
compte comme une erreur (colonne dédiée dans la matrice).

Évaluation par fenêtre de 1 s ET par vidéo (vote majoritaire).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from behavior.replay import label_at, replay_rules  # noqa: E402
from common.skeleton import load_sequence  # noqa: E402
from events.fall_detector import detect_falls  # noqa: E402
from model.classifier import BehaviorClassifier  # noqa: E402
from model.dataset_windows import build_window_sets, counts_table  # noqa: E402
from model.metrics import (  # noqa: E402
    accuracy, confusion_matrix, macro_f1, per_class_report, plot_confusion,
)
from model.sequences import load_fall_annotations, read_index  # noqa: E402

PROJECT_ROOT = SRC_DIR.parent


def rules_predictions(index_path: Path, names: Sequence[str], windows) -> np.ndarray:
    """Étiquette « règles » (indice, ou len(names) pour INCONNU) de chaque fenêtre test."""

    rows = {r.stem: r for r in read_index(index_path)}
    cache: Dict[str, tuple] = {}
    to_id = {n: i for i, n in enumerate(names)}
    unknown = len(names)
    out = np.full(len(windows.y), unknown, dtype=np.int64)
    for k, (stem, center) in enumerate(zip(windows.stems, windows.centers)):
        if stem not in cache:
            seq = load_sequence(rows[stem].npz_path)
            cache[stem] = (seq, replay_rules(seq), detect_falls(seq))
        seq, segments, falls = cache[stem]
        t_rel = center - float(seq.timestamps[0])
        label = label_at(segments, t_rel)
        if any(ev.t_start <= center <= ev.t_end for ev in falls):
            label = "CHUTE"
        out[k] = to_id.get(label, unknown)
    return out


def summarize(cm: np.ndarray, names: Sequence[str]) -> dict:
    rep = per_class_report(cm, names)
    return {
        "accuracy": accuracy(cm),
        "macro_f1": macro_f1(cm, names),
        "par_classe": rep,
    }


def video_level(stems: List[str], y_true: np.ndarray, y_pred: np.ndarray, n: int):
    truth, pred = {}, {}
    for stem, t, p in zip(stems, y_true, y_pred):
        truth[stem] = int(t)
        pred.setdefault(stem, []).append(int(p))
    vt = np.array([truth[s] for s in pred], dtype=np.int64)
    vp = np.array([np.bincount(pred[s], minlength=n + 1).argmax() for s in pred], dtype=np.int64)
    return vt, vp


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", type=Path, default=PROJECT_ROOT / "models/behavior_mlp.npz")
    p.add_argument("--index", type=Path,
                   default=PROJECT_ROOT / "data/processed/landmarks/index.csv")
    p.add_argument("--report-dir", type=Path, default=PROJECT_ROOT / "outputs/reports/model")
    p.add_argument("--fall-annotations", type=Path,
                   default=PROJECT_ROOT / "data/annotations/fall_intervals.csv")
    args = p.parse_args(argv)

    clf = BehaviorClassifier.load(args.model)
    names = tuple(clf.classes)
    sets, _, used = build_window_sets(
        args.index, "AUTRE" in names, load_fall_annotations(args.fall_annotations),
        only_splits=("test",),
    )
    test = sets["test"]
    if len(test.y) == 0:
        print("Aucune fenêtre de test.")
        return 1
    print(counts_table(sets, names), "\n")

    n = len(names)
    names_ext = list(names) + ["INCONNU"]
    y_mlp = clf.model.predict((test.X - clf.mean) / clf.std)
    y_rules = rules_predictions(args.index, names, test)

    results = {}
    for tag, pred in (("MLP", y_mlp), ("Regles", y_rules)):
        cm = confusion_matrix(test.y, pred, n + 1)
        vt, vp = video_level(test.stems, test.y, pred, n)
        cm_v = confusion_matrix(vt, vp, n + 1)
        results[tag] = {
            "fenetres": summarize(cm, names_ext),
            "videos": {**summarize(cm_v, names_ext), "n_videos": int(len(vt))},
        }
        plot_confusion(cm, names_ext, args.report_dir / f"confusion_test_{tag}.png",
                       f"Test ({tag}) — par fenêtre")

    args.report_dir.mkdir(parents=True, exist_ok=True)
    with open(args.report_dir / "evaluation_test.json", "w", encoding="utf-8") as h:
        json.dump(results, h, indent=2, ensure_ascii=False, default=float)

    lines = ["# Évaluation sur le jeu de test", "",
             f"Vidéos de test : {len({s for s in test.stems})} — fenêtres : {len(test.y)}", "",
             "| Méthode | Niveau | Accuracy | F1 macro |", "|---|---|---:|---:|"]
    for tag in results:
        for level in ("fenetres", "videos"):
            r = results[tag][level]
            lines.append(f"| {tag} | {level} | {r['accuracy']:.3f} | {r['macro_f1']:.3f} |")
    lines += ["", "## F1 par classe (fenêtres)", "",
              "| Classe | MLP | Règles | Support |", "|---|---:|---:|---:|"]
    for name in names:
        a = results["MLP"]["fenetres"]["par_classe"][name]
        b = results["Regles"]["fenetres"]["par_classe"][name]
        lines.append(f"| {name} | {a['f1']:.3f} | {b['f1']:.3f} | {int(a['support'])} |")
    lines += ["", "Cible du cahier des charges : F1 ≥ 0,85. Les étiquettes proviennent des "
              "dossiers (pas d'annotation image par image) : les scores sont indicatifs."]
    (args.report_dir / "EVALUATION_TEST.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
