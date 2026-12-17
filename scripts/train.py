"""Étape 2 : entraîner un modèle (enseignant ou DS-CNN, avec ou sans distillation) et l'évaluer.

Exemples :
  python scripts/train.py --model teacher --name teacher_s0
  python scripts/train.py --model dscnn --width 24 --blocks 4 --name dscnn_w24_s0
  python scripts/train.py --model dscnn --width 24 --blocks 4 --teacher results/checkpoints/teacher_s0.pt \
      --kd-alpha 0.5 --name dscnn_w24_kd_s0

Sorties : results/checkpoints/<name>.pt (poids + config) et results/runs/<name>.json (métriques val/test, empreinte).
Le seuil de décision est choisi sur la validation puis appliqué au test (ADR-0003).
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from pcg.compression import fold_batchnorm, footprint
from pcg.models import build_model, count_parameters, load_checkpoint
from pcg.training import TrainConfig, evaluate, load_logmel, record_scores, teacher_logit_cache, train_model


def model_kwargs(args) -> dict:
    if args.model == "dscnn":
        return {"width": args.width, "n_blocks": args.blocks}
    return {}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["dscnn", "teacher"], required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--width", type=int, default=24)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--teacher", help="checkpoint de l'enseignant pour la distillation")
    ap.add_argument("--kd-alpha", type=float, default=0.0)
    ap.add_argument("--kd-temperature", type=float, default=4.0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--splits", default="data/splits.csv")
    ap.add_argument("--logmel", default="data/processed/logmel.npz")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    out = Path(args.out)
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    (out / "runs").mkdir(parents=True, exist_ok=True)
    index = pd.read_csv(args.splits)
    specs = load_logmel(args.logmel)
    parts = {s: index[index["split"] == s].reset_index(drop=True) for s in ("train", "val", "test")}

    torch.manual_seed(args.seed)
    kwargs = model_kwargs(args)
    model = build_model(args.model, **kwargs)
    teacher = load_checkpoint(args.teacher) if args.teacher else None
    cfg = TrainConfig(epochs=args.epochs, lr=args.lr, seed=args.seed, num_threads=args.threads,
                      kd_alpha=args.kd_alpha, kd_temperature=args.kd_temperature)
    print(f"{args.name} : {count_parameters(model)} paramètres, config {asdict(cfg)}", flush=True)

    t0 = time.time()
    cache = None
    if teacher is not None and args.kd_alpha > 0:
        # Les logits de l'enseignant ne dépendent ni de la graine ni de l'élève : calculés une fois, réutilisés.
        cache_file = out / "cache" / f"{Path(args.teacher).stem}_logits.npz"
        if cache_file.exists():
            cache = load_logmel(cache_file)
        else:
            cache = teacher_logit_cache(teacher, specs, parts["train"], log=lambda s: print(s, flush=True))
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache_file, **cache)
    model, info = train_model(model, specs, parts["train"], parts["val"], cfg, teacher=teacher,
                              log=lambda s: print(s, flush=True), teacher_cache=cache)
    train_time = time.time() - t0

    thr = info["threshold"]
    res = {
        "name": args.name, "model": args.model, "model_kwargs": kwargs, "seed": args.seed,
        "kd_alpha": args.kd_alpha if teacher is not None else 0.0, "train_time_s": train_time,
        "best_epoch": info["epoch"], "threshold": thr,
        "val": evaluate(record_scores(model, specs, parts["val"]), parts["val"], thr),
        "test": evaluate(record_scores(model, specs, parts["test"]), parts["test"], thr),
        "footprint_fp32": footprint(fold_batchnorm(model), (1, 32, 184), weight_bits=32),
        "history": info["history"],
    }
    torch.save({"model": args.model, "model_kwargs": kwargs, "state_dict": model.state_dict(), "threshold": thr},
               out / "checkpoints" / f"{args.name}.pt")
    (out / "runs" / f"{args.name}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    t = res["test"]
    print(f"TEST {args.name}: MAcc {t['macc']:.4f} Se {t['se']:.4f} Sp {t['sp']:.4f} "
          f"(bonne qualité : {t['macc_good_quality']:.4f}) en {train_time:.0f}s", flush=True)


if __name__ == "__main__":
    main()
