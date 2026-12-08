#!/usr/bin/env python3
"""Entraîne le MLP « from scratch » (NumPy) sur des séquences de 30 images.

    python src/model/train.py --index data/processed/landmarks/index.csv

Sorties :
    models/behavior_mlp.npz / .json        poids + normalisation + métadonnées
    outputs/reports/model/training_history.csv
    outputs/reports/model/confusion_val.png

Le choix du meilleur modèle se fait sur le **F1 macro de validation**, pas sur
le test. Le test n'est utilisé qu'une fois, par ``evaluate.py``.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from model.dataset_windows import build_window_sets, counts_table  # noqa: E402
from model.metrics import confusion_matrix, macro_f1, plot_confusion  # noqa: E402
from model.mlp import (  # noqa: E402
    Adam, MLP, MLPConfig, class_weights_balanced, save_model,
)
from model.sequences import (  # noqa: E402
    HOP_S, INPUT_DIM, N_STEPS, WINDOW_S, load_fall_annotations, mirror,
)

PROJECT_ROOT = SRC_DIR.parent


def train_model(
    Xtr: np.ndarray, ytr: np.ndarray, Xva: np.ndarray, yva: np.ndarray,
    names: Sequence[str], hidden=(128, 64), epochs: int = 150, batch: int = 128,
    lr: float = 1e-3, l2: float = 1e-4, dropout: float = 0.2, patience: int = 20,
    seed: int = 42, augment_mirror: bool = True, verbose: bool = True,
):
    """Boucle d'entraînement. Retourne (modèle, mean, std, historique)."""

    rng = np.random.default_rng(seed)
    if augment_mirror:
        Xtr = np.concatenate([Xtr, mirror(Xtr)])
        ytr = np.concatenate([ytr, ytr])

    mean = Xtr.mean(axis=0)
    std = Xtr.std(axis=0)
    std[std < 1e-6] = 1.0
    Ztr = (Xtr - mean) / std
    Zva = (Xva - mean) / std if len(Xva) else Xva

    n_classes = len(names)
    model = MLP(MLPConfig(Xtr.shape[1], tuple(hidden), n_classes, dropout, l2, seed))
    opt = Adam(model, lr=lr)
    weights = class_weights_balanced(ytr, n_classes)

    best_f1, best_state, best_epoch, stale = -1.0, model.state(), 0, 0
    history = []
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(Ztr))
        losses = []
        for start in range(0, len(order), batch):
            idx = order[start: start + batch]
            loss, gW, gb = model.loss_and_grads(Ztr[idx], ytr[idx], weights, training=True)
            opt.step(gW, gb)
            losses.append(loss)

        tr_cm = confusion_matrix(ytr, model.predict(Ztr), n_classes)
        tr_f1 = macro_f1(tr_cm, names)
        if len(Zva):
            va_cm = confusion_matrix(yva, model.predict(Zva), n_classes)
            va_f1 = macro_f1(va_cm, names)
            va_loss, _, _ = model.loss_and_grads(Zva, yva, weights, training=False)
        else:
            va_f1, va_loss = tr_f1, float("nan")
        history.append((epoch, float(np.mean(losses)), va_loss, tr_f1, va_f1))
        if verbose and (epoch == 1 or epoch % 10 == 0):
            print(f"epoch {epoch:4d}  loss={np.mean(losses):.4f}  "
                  f"F1 train={tr_f1:.3f}  F1 val={va_f1:.3f}")
        if va_f1 > best_f1 + 1e-4:
            best_f1, best_state, best_epoch, stale = va_f1, model.state(), epoch, 0
        else:
            stale += 1
            if stale >= patience:
                if verbose:
                    print(f"arrêt anticipé à l'epoch {epoch} (meilleure : {best_epoch})")
                break
    model.load_state(best_state)
    return model, mean, std, history, best_epoch, best_f1


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--index", type=Path,
                   default=PROJECT_ROOT / "data/processed/landmarks/index.csv")
    p.add_argument("--out", type=Path, default=PROJECT_ROOT / "models/behavior_mlp.npz")
    p.add_argument("--report-dir", type=Path, default=PROJECT_ROOT / "outputs/reports/model")
    p.add_argument("--hidden", type=int, nargs="+", default=[128, 64])
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--l2", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-mirror", action="store_true", help="désactive l'augmentation miroir")
    p.add_argument("--include-handwaving", action="store_true")
    p.add_argument("--fall-annotations", type=Path,
                   default=PROJECT_ROOT / "data/annotations/fall_intervals.csv")
    args = p.parse_args(argv)

    annotations = load_fall_annotations(args.fall_annotations)
    sets, names, used = build_window_sets(
        args.index, args.include_handwaving, annotations, HOP_S
    )
    print(f"{len(used)} vidéos, entrée du MLP = {INPUT_DIM} valeurs ({N_STEPS} pas × {INPUT_DIM // N_STEPS})\n")
    print(counts_table(sets, names), "\n")

    tr, va = sets["train"], sets["val"]
    if len(tr.y) == 0:
        print("Aucune fenêtre d'entraînement : vérifiez l'index et la qualité des landmarks.")
        return 1
    missing = [n for i, n in enumerate(names) if not (tr.y == i).any()]
    if missing:
        print(f"Erreur : aucune fenêtre d'entraînement pour {missing}.")
        return 1
    if len(va.y) == 0:
        print("Avertissement : pas de validation, l'arrêt anticipé se base sur le train.")
    absent_val = [n for i, n in enumerate(names) if len(va.y) and not (va.y == i).any()]
    if absent_val:
        print(f"Avertissement : classes absentes de la validation : {absent_val}")
    if annotations == {} and "CHUTE" in names:
        print("Note : aucune annotation de chute (fall_intervals.csv) — toutes les "
              "fenêtres des vidéos CHUTE sont étiquetées CHUTE, y compris celles "
              "où la personne est encore debout.")

    started = time.time()
    model, mean, std, history, best_epoch, best_f1 = train_model(
        tr.X, tr.y, va.X, va.y, names, tuple(args.hidden), args.epochs, args.batch,
        args.lr, args.l2, args.dropout, args.patience, args.seed, not args.no_mirror,
    )
    print(f"\nmeilleure epoch : {best_epoch} (F1 macro validation = {best_f1:.3f}), "
          f"{time.time() - started:.0f} s")

    meta = {
        "classes": list(names),
        "window_s": WINDOW_S,
        "n_steps": N_STEPS,
        "hop_s": HOP_S,
        "input_dim": INPUT_DIM,
        "best_epoch": best_epoch,
        "val_macro_f1": best_f1,
        "hyperparameters": {
            "hidden": args.hidden, "lr": args.lr, "l2": args.l2, "dropout": args.dropout,
            "batch": args.batch, "seed": args.seed, "mirror_augmentation": not args.no_mirror,
        },
        "n_videos": len(used),
        "windows": {s: int(len(sets[s].y)) for s in sets},
    }
    save_model(args.out, model, meta, extra={"norm_mean": mean, "norm_std": std})
    print(f"modèle : {args.out}")

    args.report_dir.mkdir(parents=True, exist_ok=True)
    with open(args.report_dir / "training_history.csv", "w", newline="", encoding="utf-8") as h:
        w = csv.writer(h)
        w.writerow(["epoch", "loss_train", "loss_val", "f1_macro_train", "f1_macro_val"])
        w.writerows(history)
    if len(va.y):
        cm = confusion_matrix(va.y, model.predict((va.X - mean) / std), len(names))
        plot_confusion(cm, names, args.report_dir / "confusion_val.png",
                       "Matrice de confusion — validation")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
