# ADR-0004 — PyTorch pour l'entraînement, ONNX Runtime + moteur C int8 pour le déploiement

**Statut :** accepté

## Contexte
Pas de carte physique disponible. Il faut des mesures crédibles de latence et de mémoire, et une preuve que le modèle tourne sans framework sur microcontrôleur.

## Décision
- Entraînement, élagage (`torch.nn.utils.prune`), distillation et factorisation en PyTorch.
- Quantification int8 statique (poids par canal, activations par tenseur, calibration sur le train) via ONNX Runtime. Latence mesurée sur 1 thread CPU (proxy Raspberry Pi).
- Moteur d'inférence C99 minimal, sans allocation dynamique, dédié au DS-CNN (conv, depthwise, pointwise, ReLU, pooling, dense) en int8 avec requantification entière. Généré à partir des poids exportés en en-tête `.h`. Compilé et vérifié bit-à-bit contre une implémentation de référence Python.

## Conséquences
La taille Flash et la RAM pic sont calculées exactement à partir du moteur C (tableaux statiques). La latence MCU est estimée à partir des MACs (cycles/MAC de CMSIS-NN), pas mesurée sur carte. Le papier présente cela comme une limite.
