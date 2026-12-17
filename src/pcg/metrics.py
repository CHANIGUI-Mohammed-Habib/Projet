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
