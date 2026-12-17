# Détection d'anomalies cardiaques sur PCG, modèle léger et déploiement embarqué

Projet de semestre, Master 2 Ingénierie en Intelligence Artificielle. Auteur : Mohammed-Habib CHANIGUI.

Le projet classe des phonocardiogrammes (PCG) en **normal** ou **anormal** sur la base PhysioNet/CinC Challenge 2016. Il s'appuie sur deux choix :

1. **Un modèle léger dès la conception** : un DS-CNN (convolutions séparables en profondeur) de quelques milliers de paramètres, sur un front-end log-mel à 1 kHz sans segmentation S1/S2.
2. **Compression et déploiement** : distillation, élagage, factorisation à faible rang et quantification int8. Le déploiement passe par un moteur C99 sans allocation dynamique, vérifié **bit-à-bit** contre une implémentation de référence Python.

Les résultats chiffrés et leur discussion sont dans [paper/](paper/) et dans [results/RESULTS.md](results/RESULTS.md).

## Structure

```
src/pcg/                 paquet Python (logique testée)
  preprocessing.py       rééchantillonnage 1 kHz, passe-bande causal 25-400 Hz, fenêtrage
  features.py            log-mel NumPy pur, identique au front-end C
  data.py                lecture de la base et des annotations
  splits.py              split train/val/test par sujet, stratifié base x label
  metrics.py             Se, Sp, MAcc, agrégation fenêtres -> enregistrement, choix du seuil
  models.py              DS-CNN (élève) et CNN classique (enseignant)
  training.py            entraînement, distillation, évaluation
  compression.py         fusion BN, élagage, faible rang, export / quantification ONNX, empreinte
  int8_engine.py         quantification entière et référence bit-exacte du moteur C
  embedded.py            génération de model_data.h, compilation et pilotage du banc hôte
  handcrafted.py         caractéristiques manuelles (baseline classique)
scripts/                 points d'entrée reproductibles (voir ci-dessous)
embedded/                moteur C99 (pcg_infer.c/.h) et banc de test hôte (host_test.c)
tests/                   tests pytest (métriques, prétraitement, split, compression, C <-> Python)
docs/adr/                décisions d'architecture ; GLOSSARY.md : vocabulaire du domaine
paper/                   papier scientifique (LaTeX) ; presentation/ : support oral
results/                 métriques JSON, tableaux, figures (les checkpoints ne sont pas versionnés)
```

## Installation

Python 3.11 ou plus. PyTorch en version CPU suffit.

```bash
python -m venv .venv
.venv/Scripts/activate            # Linux/macOS : source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

Pour le moteur C : `gcc` (MSYS2 UCRT64 sous Windows, détecté automatiquement dans `~/msys64`, sinon cherché dans le PATH).

## Données

Télécharger la base dans `data/raw/` (environ 190 Mo) :

```bash
cd data/raw
curl -LO https://physionet.org/files/challenge-2016/1.0.0/training.zip
curl -LO https://physionet.org/files/challenge-2016/1.0.0/annotations.zip
unzip training.zip && unzip annotations.zip
```

## Reproduire les résultats

```bash
export OPENBLAS_NUM_THREADS=1
python scripts/prepare_data.py               # index, split (data/splits.csv), cache log-mel et caractéristiques (~1 min)
python scripts/baseline_classical.py         # baselines régression logistique / forêt aléatoire
bash scripts/run_experiments.sh              # enseignant, DS-CNN (3 graines), distillation, ablations (plusieurs heures sur CPU)
python scripts/compress.py --student results/checkpoints/dscnn_w24_b4_kd_s0.pt \
                           --teacher results/checkpoints/teacher_s0.pt
python scripts/summarize.py                  # tableaux results/RESULTS.md + figures results/figures/
python scripts/demo.py data/raw/training-a/a0001.wav   # démonstration : un fichier -> décision
```

Graines fixées (split : 42 ; entraînement : 0, 1, 2). Le seuil de décision est toujours choisi sur la validation, puis appliqué au test.

## Tests

```bash
pytest
```

Les tests couvrent les interfaces publiques choisies avant le développement :

- **Métriques** : MAcc sur des exemples calculés à la main, agrégation par enregistrement, choix du seuil.
- **Prétraitement** : fréquence de sortie, réjection hors bande, invariance au gain, fenêtrage, log-mel.
- **Split** : aucun sujet partagé entre les ensembles, strates conservées, proportions, reproductibilité.
- **Compression et export** : fusion BN exacte, empreinte comptée à la main, élagage, faible rang, ONNX, int8. Le moteur C reproduit le réseau Python **bit à bit**.

## Déploiement embarqué

`embedded/pcg_infer.c` implémente toute la chaîne sur la cible : filtre biquad, trames et FFT 128 points, banc Mel, log, normalisation, quantification, DS-CNN entier (requantification virgule fixe façon CMSIS-NN), puis sigmoïde. Toute la mémoire de travail tient dans une arène statique de `PCG_ARENA_BYTES` octets. Les poids et les tables sont des `const` et restent en Flash.

```c
#include "pcg_infer.h"
static int8_t arena[PCG_ARENA_BYTES];
float p = pcg_window_prob(window_3s_filtered, arena);   /* probabilité « anormal » */
```

`scripts/compress.py` génère `results/artifacts/<nom>/c/model_data.h`. Pour l'intégrer à un projet Cortex-M ou ESP32, il suffit de copier `pcg_infer.c`, `pcg_infer.h` et `model_data.h`.
