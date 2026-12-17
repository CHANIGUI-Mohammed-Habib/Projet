"""Baselines « approches classiques » : caractéristiques manuelles + régression logistique / forêt aléatoire.

Usage : python scripts/baseline_classical.py
Même protocole que les réseaux : seuil choisi sur la validation, MAcc rapporté sur le test.
Sortie : results/runs/classical_<modèle>.json
"""
from __future__ import annotations

import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pcg.metrics import best_threshold
from pcg.training import evaluate


def main() -> None:
    index = pd.read_csv("data/splits.csv")
    feats = pd.read_csv("data/processed/handcrafted.csv").set_index("record_id")
    cols = list(feats.columns)
    parts = {s: index[index["split"] == s].reset_index(drop=True) for s in ("train", "val", "test")}
    X = {s: feats.loc[p["record_id"], cols].to_numpy() for s, p in parts.items()}

    models = {
        "logreg": make_pipeline(SimpleImputer(), StandardScaler(),
                                LogisticRegression(alpha=10.0, class_weight="balanced", max_iter=2000)),
        "random_forest": make_pipeline(SimpleImputer(), RandomForestClassifier(
            n_estimators=300, min_samples_leaf=3, class_weight="balanced_subsample", n_jobs=2, random_state=0)),
    }
    out = Path("results/runs")
    out.mkdir(parents=True, exist_ok=True)
    for name, clf in models.items():
        t0 = time.time()
        clf.fit(X["train"], parts["train"]["label"])
        score = {s: pd.Series(clf.predict_proba(X[s])[:, 1], index=parts[s]["record_id"]) for s in ("val", "test")}
        thr = best_threshold(parts["val"]["label"].to_numpy(), score["val"].to_numpy())
        size = len(pickle.dumps(clf[-1]))
        res = {"name": f"classical_{name}", "model": name, "n_features": len(cols), "threshold": thr,
               "train_time_s": time.time() - t0, "model_bytes_pickle": size,
               "val": evaluate(score["val"], parts["val"], thr), "test": evaluate(score["test"], parts["test"], thr)}
        if name == "random_forest":
            imp = clf[-1].feature_importances_
            res["top_features"] = [cols[i] for i in np.argsort(imp)[::-1][:10]]
        (out / f"classical_{name}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        t = res["test"]
        print(f"{name}: test MAcc {t['macc']:.4f} (Se {t['se']:.3f}, Sp {t['sp']:.3f}), modèle {size / 1024:.0f} Ko")


if __name__ == "__main__":
    main()
