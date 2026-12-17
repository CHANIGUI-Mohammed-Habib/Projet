"""Lecture de la base PhysioNet/CinC 2016 et jeu de fenêtres PyTorch."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import wavfile

DATABASES = ["training-a", "training-b", "training-c", "training-d", "training-e", "training-f"]


def load_index(raw_dir: str | Path) -> pd.DataFrame:
    """Index des enregistrements : record_id, database, label (1=anormal), quality, group, path.

    Les labels viennent de `training-*/REFERENCE.csv` (3240 enregistrements) ; la
    qualité vient de `annotations/updated/*/REFERENCE_withSQI.csv`. Ce dernier
    fichier omet 87 enregistrements normaux de la base e (labels identiques
    partout ailleurs) : leur qualité est considérée bonne (1). Le groupe est l'identifiant de
    sujet de l'annexe en ligne quand il existe (base b), sinon l'enregistrement.
    """
    raw = Path(raw_dir)
    frames = []
    for db in DATABASES:
        ref = pd.read_csv(raw / db / "REFERENCE.csv", header=None, names=["record_id", "label"])
        sqi = pd.read_csv(raw / "annotations" / "updated" / db / "REFERENCE_withSQI.csv",
                          header=None, names=["record_id", "label_sqi", "quality"])
        ref = ref.merge(sqi[["record_id", "quality"]], on="record_id", how="left")
        ref["quality"] = ref["quality"].fillna(1).astype(int)
        ref["database"] = db[-1]
        ref["path"] = [str(raw / db / f"{r}.wav") for r in ref["record_id"]]
        frames.append(ref)
    index = pd.concat(frames, ignore_index=True)
    index["label"] = (index["label"] == 1).astype(int)

    appendix = pd.read_csv(raw / "annotations" / "Online Appendix_training set.csv", encoding="latin-1")
    subjects = appendix.set_index("Challenge record name")["Subject ID"].dropna().astype(str).str.strip()
    subjects = subjects[subjects != ""]
    index["group"] = [f"{db}-subj{subjects[r]}" if r in subjects.index else r
                      for r, db in zip(index["record_id"], index["database"])]
    return index[["record_id", "database", "label", "quality", "group", "path"]]


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    fs, x = wavfile.read(path)
    return x.astype(np.float32), int(fs)
