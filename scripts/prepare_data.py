"""Étape 1 : index + split + cache des log-mel et des caractéristiques manuelles.

Usage : python scripts/prepare_data.py --raw data/raw --out data/processed
Produit :
  data/splits.csv                 index des enregistrements avec la colonne `split` (versionné)
  data/processed/logmel.npz       log-mel de chaque enregistrement entier (float16)
  data/processed/handcrafted.csv  caractéristiques manuelles par enregistrement
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from pcg.data import load_index, read_wav
from pcg.features import LogMel
from pcg.handcrafted import record_features
from pcg.preprocessing import TARGET_FS, preprocess
from pcg.splits import split_records


def _process(args: tuple[str, str]) -> tuple[str, np.ndarray, dict[str, float]]:
    record_id, path = args
    x, fs = read_wav(path)
    y = preprocess(x, fs)
    lm = LogMel()
    return record_id, lm(y).astype(np.float16), record_features(y, TARGET_FS, lm)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    index = split_records(load_index(args.raw), seed=args.seed)
    index["duration_s"] = np.nan

    t0 = time.time()
    specs, feats = {}, []
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = list(zip(index["record_id"], index["path"]))
        for i, (rid, spec, f) in enumerate(pool.map(_process, jobs, chunksize=16)):
            specs[rid] = spec
            feats.append({"record_id": rid, **f})
            if (i + 1) % 500 == 0:
                print(f"{i + 1}/{len(jobs)} enregistrements ({time.time() - t0:.0f} s)", flush=True)

    lm = LogMel()
    index["duration_s"] = [(specs[r].shape[1] - 1) * lm.hop / TARGET_FS + lm.frame / TARGET_FS for r in index["record_id"]]
    np.savez_compressed(out / "logmel.npz", **specs)
    pd.DataFrame(feats).to_csv(out / "handcrafted.csv", index=False)
    index.drop(columns=["path"]).to_csv(Path(args.out).parent / "splits.csv", index=False)

    print(f"Terminé en {time.time() - t0:.0f} s")
    print(index.groupby(["split", "database"])["label"].agg(["size", "sum"]).unstack(0))


if __name__ == "__main__":
    main()
