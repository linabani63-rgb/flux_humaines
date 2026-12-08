"""Perceptron multicouche (MLP) écrit « from scratch » avec NumPy uniquement.

Aucun framework d'apprentissage (Keras, PyTorch, scikit-learn) n'est utilisé
ici : propagation avant, rétropropagation, perte softmax + entropie croisée,
régularisation L2, dropout et optimiseur Adam sont codés à la main. Les
gradients sont vérifiés contre des différences finies dans
``test_mlp.py::test_gradient_check``.

Notations : ``X`` de forme (N, D), ``y`` entiers de 0 à K-1, ``W[l]`` de forme
(n_in, n_out).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)  # stabilité numérique
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


@dataclass
class MLPConfig:
    input_dim: int
    hidden: Tuple[int, ...] = (128, 64)
    n_classes: int = 4
    dropout: float = 0.2
    l2: float = 1e-4
    seed: int = 0

    def __post_init__(self) -> None:
        if self.input_dim < 1 or self.n_classes < 2:
            raise ValueError("input_dim >= 1 et n_classes >= 2 requis")
        if any(h < 1 for h in self.hidden):
            raise ValueError("chaque couche cachée doit avoir >= 1 neurone")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout doit être dans [0, 1[")
        if self.l2 < 0:
            raise ValueError("l2 doit être >= 0")


class MLP:
    def __init__(self, config: MLPConfig) -> None:
        self.config = config
        self.rng = np.random.default_rng(config.seed)
        sizes = [config.input_dim, *config.hidden, config.n_classes]
        self.W: List[np.ndarray] = []
        self.b: List[np.ndarray] = []
        for n_in, n_out in zip(sizes[:-1], sizes[1:]):
            # initialisation de He, adaptée à ReLU
            self.W.append(self.rng.normal(0.0, np.sqrt(2.0 / n_in), size=(n_in, n_out)))
            self.b.append(np.zeros(n_out))

    # ------------------------------------------------------------------
    def forward(
        self, X: np.ndarray, training: bool = False
    ) -> Tuple[np.ndarray, List[np.ndarray], List[Optional[np.ndarray]]]:
        """Retourne (logits, activations par couche, masques de dropout)."""

        acts = [X]
        masks: List[Optional[np.ndarray]] = []
        a = X
        last = len(self.W) - 1
        for l, (W, b) in enumerate(zip(self.W, self.b)):
            z = a @ W + b
            if l == last:
                acts.append(z)
                masks.append(None)
                return z, acts, masks
            a = np.maximum(z, 0.0)  # ReLU
            mask = None
            if training and self.config.dropout > 0:
                keep = 1.0 - self.config.dropout
                mask = (self.rng.random(a.shape) < keep) / keep  # dropout inversé
                a = a * mask
            acts.append(a)
            masks.append(mask)
        raise RuntimeError("réseau sans couche")  # pragma: no cover

    def loss_and_grads(
        self,
        X: np.ndarray,
        y: np.ndarray,
        class_weights: Optional[np.ndarray] = None,
        training: bool = True,
    ) -> Tuple[float, List[np.ndarray], List[np.ndarray]]:
        n = X.shape[0]
        logits, acts, masks = self.forward(X, training=training)
        probs = softmax(logits)
        sample_w = np.ones(n) if class_weights is None else class_weights[y]
        norm = sample_w.sum()
        nll = -np.log(np.clip(probs[np.arange(n), y], 1e-12, None))
        data_loss = float((sample_w * nll).sum() / norm)
        reg = 0.5 * self.config.l2 * sum(float((W ** 2).sum()) for W in self.W)
        loss = data_loss + reg

        dz = probs.copy()
        dz[np.arange(n), y] -= 1.0
        dz *= (sample_w / norm)[:, None]

        gW: List[np.ndarray] = [None] * len(self.W)  # type: ignore[list-item]
        gb: List[np.ndarray] = [None] * len(self.W)  # type: ignore[list-item]
        for l in range(len(self.W) - 1, -1, -1):
            gW[l] = acts[l].T @ dz + self.config.l2 * self.W[l]
            gb[l] = dz.sum(axis=0)
            if l > 0:
                da = dz @ self.W[l].T
                if masks[l - 1] is not None:
                    da = da * masks[l - 1]
                dz = da * (acts[l] > 0)  # dérivée de ReLU
        return loss, gW, gb

    # ------------------------------------------------------------------
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        logits, _, _ = self.forward(X, training=False)
        return softmax(logits)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)

    # ------------------------------------------------------------------
    def state(self) -> Dict[str, np.ndarray]:
        out: Dict[str, np.ndarray] = {}
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            out[f"W{i}"] = W.copy()
            out[f"b{i}"] = b.copy()
        return out

    def load_state(self, state: Dict[str, np.ndarray]) -> None:
        for i in range(len(self.W)):
            if state[f"W{i}"].shape != self.W[i].shape:
                raise ValueError(f"forme incompatible pour W{i}")
            self.W[i] = state[f"W{i}"].copy()
            self.b[i] = state[f"b{i}"].copy()


class Adam:
    def __init__(self, model: MLP, lr: float = 1e-3, beta1: float = 0.9,
                 beta2: float = 0.999, eps: float = 1e-8) -> None:
        self.model = model
        self.lr, self.b1, self.b2, self.eps = lr, beta1, beta2, eps
        self.t = 0
        self.mW = [np.zeros_like(W) for W in model.W]
        self.vW = [np.zeros_like(W) for W in model.W]
        self.mb = [np.zeros_like(b) for b in model.b]
        self.vb = [np.zeros_like(b) for b in model.b]

    def step(self, gW: Sequence[np.ndarray], gb: Sequence[np.ndarray]) -> None:
        self.t += 1
        c1 = 1.0 - self.b1 ** self.t
        c2 = 1.0 - self.b2 ** self.t
        for l in range(len(self.model.W)):
            for params, grads, m, v in (
                (self.model.W, gW, self.mW, self.vW),
                (self.model.b, gb, self.mb, self.vb),
            ):
                m[l] = self.b1 * m[l] + (1 - self.b1) * grads[l]
                v[l] = self.b2 * v[l] + (1 - self.b2) * grads[l] ** 2
                params[l] -= self.lr * (m[l] / c1) / (np.sqrt(v[l] / c2) + self.eps)


def class_weights_balanced(y: np.ndarray, n_classes: int) -> np.ndarray:
    """Poids inversement proportionnels à la fréquence (classes absentes : 0)."""

    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    weights = np.zeros(n_classes)
    present = counts > 0
    weights[present] = counts.sum() / (present.sum() * counts[present])
    return weights


def save_model(
    path: Path, model: MLP, meta: dict, extra: Optional[Dict[str, np.ndarray]] = None
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    arrays = model.state()
    for key, value in (extra or {}).items():
        if key[0] in "Wb" and key[1:].isdigit():
            raise ValueError(f"nom réservé : {key}")
        arrays[key] = np.asarray(value)
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)
    meta = dict(meta)
    meta["mlp_config"] = {
        "input_dim": model.config.input_dim,
        "hidden": list(model.config.hidden),
        "n_classes": model.config.n_classes,
        "dropout": model.config.dropout,
        "l2": model.config.l2,
        "seed": model.config.seed,
    }
    with open(path.with_suffix(".json"), "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2, ensure_ascii=False)


def load_model(path: Path) -> Tuple[MLP, dict]:
    path = Path(path)
    with open(path.with_suffix(".json"), "r", encoding="utf-8") as handle:
        meta = json.load(handle)
    cfg = meta["mlp_config"]
    model = MLP(
        MLPConfig(
            input_dim=cfg["input_dim"],
            hidden=tuple(cfg["hidden"]),
            n_classes=cfg["n_classes"],
            dropout=cfg["dropout"],
            l2=cfg["l2"],
            seed=cfg["seed"],
        )
    )
    with np.load(path, allow_pickle=False) as data:
        model.load_state(
            {k: data[k] for k in data.files if k[0] in "Wb" and k[1:].isdigit()}
        )
        for key in data.files:
            if not (key[0] in "Wb" and key[1:].isdigit()):
                meta[key] = data[key]
    return model, meta
