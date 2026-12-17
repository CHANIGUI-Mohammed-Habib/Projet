"""Métriques du challenge PhysioNet/CinC 2016 et passage fenêtre -> enregistrement."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def challenge_scores(y_true: Sequence[int], y_pred: Sequence[int]) -> dict[str, float]:
    """Sensibilité, spécificité et MAcc = (Se + Sp) / 2.

    `1` = anormal (classe positive), `0` = normal.
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    pos, neg = y_true == 1, y_true == 0
    se = float((y_pred[pos] == 1).mean()) if pos.any() else float("nan")
    sp = float((y_pred[neg] == 0).mean()) if neg.any() else float("nan")
    return {"se": se, "sp": sp, "macc": (se + sp) / 2}


def aggregate_by_record(window_probs: Sequence[float], record_ids: Sequence[str]) -> dict[str, float]:
    """Score d'un enregistrement = moyenne des probabilités de ses fenêtres."""
    sums: dict[str, float] = {}
    counts: dict[str, int] = {}
    for p, r in zip(window_probs, record_ids, strict=True):
        sums[r] = sums.get(r, 0.0) + float(p)
        counts[r] = counts.get(r, 0) + 1
    return {r: sums[r] / counts[r] for r in sums}


def best_threshold(y_true: Sequence[int], scores: Sequence[float]) -> float:
    """Seuil qui maximise MAcc (à choisir sur la validation, jamais sur le test).

    Les candidats sont les milieux entre scores consécutifs ; en cas d'égalité
    on garde le seuil médian du plateau optimal, plus robuste qu'une extrémité.
    """
    s = np.unique(np.asarray(scores, dtype=float))
    candidates = np.concatenate([[s[0] - 1e-9], (s[:-1] + s[1:]) / 2, [s[-1] + 1e-9]])
    maccs = np.array([challenge_scores(y_true, np.asarray(scores) >= t)["macc"] for t in candidates])
    best = np.flatnonzero(maccs == maccs.max())
    return float(candidates[best[len(best) // 2]])


def bootstrap_macc_ci(y_true: Sequence[int], y_pred: Sequence[int], n_boot: int = 2000, alpha: float = 0.05,
                      seed: int = 0) -> tuple[float, float]:
    """Intervalle de confiance bootstrap (percentiles) du MAcc, rééchantillonnage stratifié par classe.

    Stratifier garde le nombre d'anormaux constant : la Se reste définie dans chaque tirage.
    """
    rng = np.random.default_rng(seed)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    pos, neg = np.flatnonzero(y_true == 1), np.flatnonzero(y_true == 0)
    stats = np.empty(n_boot)
    for b in range(n_boot):
        se = (y_pred[rng.choice(pos, len(pos))] == 1).mean()
        sp = (y_pred[rng.choice(neg, len(neg))] == 0).mean()
        stats[b] = (se + sp) / 2
    return float(np.quantile(stats, alpha / 2)), float(np.quantile(stats, 1 - alpha / 2))
