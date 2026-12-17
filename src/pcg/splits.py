"""Partition train / val / test sans fuite de sujet (ADR-0003)."""
from __future__ import annotations

import numpy as np
import pandas as pd

FRACTIONS = {"test": 0.15, "val": 0.15}


def split_records(index: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Ajoute une colonne `split` à `index` (colonnes requises : record_id, database, label, group).

    Les groupes (sujets) sont tirés au hasard à l'intérieur de chaque strate
    base x label ; une strate de n groupes en donne au moins un au test et à la
    validation dès que n >= 3. Un groupe est rangé dans la strate de son
    premier enregistrement.
    """
    rng = np.random.default_rng(seed)
    groups = index.groupby("group", sort=True).first()[["database", "label"]]
    assignment: dict[str, str] = {}
    for _, members in groups.groupby(["database", "label"], sort=True):
        ids = members.index.to_numpy().copy()
        rng.shuffle(ids)
        n = len(ids)
        n_test = max(1, round(FRACTIONS["test"] * n)) if n >= 3 else 0
        n_val = max(1, round(FRACTIONS["val"] * n)) if n >= 3 else 0
        for i, g in enumerate(ids):
            assignment[g] = "test" if i < n_test else "val" if i < n_test + n_val else "train"
    out = index.copy()
    out["split"] = out["group"].map(assignment)
    return out
