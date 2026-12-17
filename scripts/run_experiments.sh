#!/usr/bin/env bash
# Campagne complète d'entraînement (CPU). Chaque run écrit results/runs/<nom>.json.
# Usage : bash scripts/run_experiments.sh [étape]   (étapes : base, kd, ablation ; défaut : tout)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/Scripts/python}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p results/logs
run() { local name=$1; shift
  if [[ -f results/runs/$name.json ]]; then echo "déjà fait : $name"; return; fi
  echo "=== $name ($(date +%H:%M)) ==="; "$PY" scripts/train.py --name "$name" "$@" > "results/logs/$name.log" 2>&1
  tail -1 "results/logs/$name.log"; }
STAGE=${1:-all}

if [[ $STAGE == all || $STAGE == base ]]; then
  run teacher_s0 --model teacher --epochs 30
  for s in 0 1 2; do run dscnn_w24_b4_s$s --model dscnn --width 24 --blocks 4 --seed $s; done
fi
if [[ $STAGE == all || $STAGE == kd ]]; then
  for s in 0 1 2; do run dscnn_w24_b4_kd_s$s --model dscnn --width 24 --blocks 4 --seed $s \
      --teacher results/checkpoints/teacher_s0.pt --kd-alpha 0.5; done
fi
if [[ $STAGE == all || $STAGE == ablation ]]; then
  # Axe 1 : taille du modèle (largeur x profondeur)
  for w in 8 16 32 48; do run dscnn_w${w}_b4_s0 --model dscnn --width $w --blocks 4; done
  for b in 2 6; do run dscnn_w24_b${b}_s0 --model dscnn --width 24 --blocks $b; done
  run dscnn_w8_b4_kd_s0 --model dscnn --width 8 --blocks 4 --teacher results/checkpoints/teacher_s0.pt --kd-alpha 0.5
fi
