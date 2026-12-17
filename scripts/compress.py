"""Étape 3 : compression d'un modèle entraîné et mesure de l'impact (MAcc, Flash, RAM, MACs, latence).

Usage :
  python scripts/compress.py --student results/checkpoints/dscnn_w24_b4_kd_s0.pt \
                             --teacher results/checkpoints/teacher_s0.pt

Variantes évaluées (seuil re-choisi sur la validation pour chacune, MAcc rapporté sur le test) :
  - enseignant fp32, enseignant factorisé (faible rang) + réapprentissage court ;
  - élève fp32 ; élève int8 PTQ (moteur entier = moteur C) ; élève ONNX int8 (ONNX Runtime) ;
  - élève élagué à 30..90 % + réapprentissage, en fp32 puis en int8 (élagage + quantification) ;
  - élève factorisé (pointwise de rang réduit).
Sortie : results/compression/<nom>.json et les modèles ONNX / en-tête C du meilleur compromis.
"""
from __future__ import annotations

import argparse
import copy
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from pcg.compression import (export_onnx, fold_batchnorm, footprint, low_rank_factorize, make_pruning_permanent,
                             onnx_predictor, prune_global, quantize_onnx_int8, sparsity)
from pcg.embedded import build_host_binary, export_embedded, find_gcc, run_host_command
from pcg.int8_engine import quantize_dscnn
from pcg.metrics import best_threshold
from pcg.models import load_checkpoint
from pcg.training import TrainConfig, WindowDataset, evaluate, load_logmel, record_scores, train_model

INPUT = (1, 32, 184)


def assess(name, predictor, specs, parts, fp: dict, extra: dict | None = None) -> dict:
    """MAcc val/test d'une variante, seuil choisi sur la validation."""
    val = record_scores(predictor, specs, parts["val"])
    thr = best_threshold(parts["val"]["label"].to_numpy(), val.to_numpy())
    res = {"variant": name, "threshold": thr, "val": evaluate(val, parts["val"], thr),
           "test": evaluate(record_scores(predictor, specs, parts["test"]), parts["test"], thr), **fp, **(extra or {})}
    t = res["test"]
    print(f"{name:<34} test MAcc {t['macc']:.4f} (Se {t['se']:.3f} Sp {t['sp']:.3f})  "
          f"flash {fp.get('flash_bytes', 0) / 1024:7.1f} Ko  MACs {fp.get('macs', 0) / 1e6:6.2f} M", flush=True)
    return res


def onnx_latency_ms(path, reps: int = 200) -> float:
    run = onnx_predictor(path, threads=1)
    x = np.random.default_rng(0).standard_normal((1, *INPUT)).astype(np.float32)
    for _ in range(10):
        run(x)
    t0 = time.perf_counter()
    for _ in range(reps):
        run(x)
    return 1000 * (time.perf_counter() - t0) / reps


def calibration_windows(specs, records, n=512, seed=0) -> np.ndarray:
    ds = WindowDataset(specs, records, train=False)
    idx = np.random.default_rng(seed).choice(len(ds), size=min(n, len(ds)), replace=False)
    return np.stack([ds[i][0].numpy() for i in idx])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--student", required=True)
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--name", default="main")
    ap.add_argument("--prune", default="0.3,0.5,0.7,0.8,0.9")
    ap.add_argument("--finetune-epochs", type=int, default=8)
    ap.add_argument("--teacher-finetune-epochs", type=int, default=3)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    out = Path("results/compression")
    art = Path("results/artifacts") / args.name
    out.mkdir(parents=True, exist_ok=True)
    art.mkdir(parents=True, exist_ok=True)
    index = pd.read_csv("data/splits.csv")
    specs = load_logmel("data/processed/logmel.npz")
    parts = {s: index[index["split"] == s].reset_index(drop=True) for s in ("train", "val", "test")}
    calib = calibration_windows(specs, parts["train"])
    # Reprise : chaque variante est sauvegardée dès qu'elle est évaluée (machine à mémoire contrainte).
    partial = out / f"{args.name}.partial.json"
    results = json.loads(partial.read_text(encoding="utf-8")) if partial.exists() else []
    done = {r["variant"] for r in results}

    def keep(r):
        results[:] = [x for x in results if x["variant"] != r["variant"]] + [r]
        partial.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"[ok] {r['variant']}", flush=True)

    # ---------- Enseignant : modèle « gros » de référence et factorisation à faible rang ----------
    teacher = load_checkpoint(args.teacher)
    fpt = footprint(fold_batchnorm(teacher), INPUT, 32)
    p = export_onnx(fold_batchnorm(teacher), art / "teacher_fp32.onnx")
    if "teacher_fp32" not in done:
        keep(assess("teacher_fp32", teacher, specs, parts, fpt, {"onnx_ms_1thread": onnx_latency_ms(p, 50)}))
    if "teacher_int8_onnx" not in done:
        p8 = quantize_onnx_int8(p, art / "teacher_int8.onnx", calib[:128])
        keep(assess("teacher_int8_onnx", onnx_predictor(p8, threads=args.threads), specs, parts,
                    footprint(fold_batchnorm(teacher), INPUT, 8), {"onnx_ms_1thread": onnx_latency_ms(p8, 50)}))
    for ratio in (0.5, 0.25, 0.1):
        if f"teacher_lowrank_{ratio}" in done:
            continue
        lr_model = low_rank_factorize(fold_batchnorm(teacher), ratio)
        lr_model, _ = train_model(lr_model, specs, parts["train"], parts["val"],
                                  TrainConfig(epochs=args.teacher_finetune_epochs, lr=3e-4, patience=99,
                                              num_threads=args.threads))
        keep(assess(f"teacher_lowrank_{ratio}", lr_model, specs, parts, footprint(lr_model, INPUT, 32)))

    # ---------- Élève : float, quantification, élagage, combinaisons ----------
    student = load_checkpoint(args.student)
    folded = fold_batchnorm(student)
    fps = footprint(folded, INPUT, 32)
    p = export_onnx(folded, art / "student_fp32.onnx")
    if "student_fp32" not in done:
        keep(assess("student_fp32", student, specs, parts, fps, {"onnx_ms_1thread": onnx_latency_ms(p)}))

    q = quantize_dscnn(student, calib)
    fp8 = {**footprint(folded, INPUT, 8), "flash_bytes": q.flash_bytes(), "peak_activation_bytes": q.peak_ram_bytes()}
    if "student_int8_ptq" not in done:
        keep(assess("student_int8_ptq", q.predict, specs, parts, fp8))
    thr = next(r["threshold"] for r in results if r["variant"] == "student_int8_ptq")
    with open(art / "student_int8.pkl", "wb") as f:  # utilisé par scripts/demo.py
        pickle.dump({"model": q, "threshold": thr}, f)
    if "student_int8_onnx" not in done:
        p8 = quantize_onnx_int8(p, art / "student_int8.onnx", calib)
        keep(assess("student_int8_onnx", onnx_predictor(p8, threads=args.threads), specs, parts, fp8,
                    {"onnx_ms_1thread": onnx_latency_ms(p8)}))

    for ratio in (0.5, 0.25):
        if f"student_lowrank_{ratio}" in done:
            continue
        lr_model = low_rank_factorize(folded, ratio)
        lr_model, _ = train_model(lr_model, specs, parts["train"], parts["val"],
                                  TrainConfig(epochs=args.finetune_epochs, lr=5e-4, patience=99, num_threads=args.threads))
        keep(assess(f"student_lowrank_{ratio}", lr_model, specs, parts, footprint(lr_model, INPUT, 32)))

    for amount in [float(a) for a in args.prune.split(",")]:
        if f"student_pruned_{amount}_int8" in done:
            continue
        pruned = prune_global(copy.deepcopy(student), amount)
        pruned, _ = train_model(pruned, specs, parts["train"], parts["val"],
                                TrainConfig(epochs=args.finetune_epochs, lr=5e-4, patience=99, num_threads=args.threads))
        make_pruning_permanent(pruned)
        fpp = footprint(fold_batchnorm(pruned), INPUT, 32)
        r32 = assess(f"student_pruned_{amount}", pruned, specs, parts, fpp, {"sparsity": sparsity(pruned)})
        qp = quantize_dscnn(pruned, calib)
        fpp8 = footprint(fold_batchnorm(pruned), INPUT, 8)
        fpp8 = {**fpp8, "flash_bytes": qp.flash_bytes(), "peak_activation_bytes": qp.peak_ram_bytes()}
        r8 = assess(f"student_pruned_{amount}_int8", qp.predict, specs, parts, fpp8, {"sparsity": sparsity(pruned)})
        keep(r32)
        keep(r8)

    # ---------- Artefacts embarqués du modèle retenu (élève int8 PTQ) ----------
    export_embedded(q, art / "c")
    if find_gcc():
        exe = build_host_binary(art / "c", opt="-O2")
        bench, info = run_host_command(exe, "bench", "300"), run_host_command(exe, "info")
        (art / "c" / "host_bench.txt").write_text(bench + info, encoding="utf-8")
        print(bench + info)

    (out / f"{args.name}.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Écrit : {out / (args.name + '.json')}")


if __name__ == "__main__":
    main()
