# Résultats

Généré par `scripts/summarize.py`. Test = 486 enregistrements tenus à l'écart ; seuil choisi sur la validation. `*` = taille du modèle sérialisé (pickle).

## Modèles

| Modèle                              | Params   | Flash fp32   | MACs   |   MAcc test |    Se |    Sp |   MAcc (qualité) |
|:------------------------------------|:---------|:-------------|:-------|------------:|------:|------:|-----------------:|
| Caract. manuelles + rég. logistique | --       | 1 Ko*        | --     |       0.843 | 0.909 | 0.778 |            0.85  |
| Caract. manuelles + forêt aléatoire | --       | 7965 Ko*     | --     |       0.851 | 0.949 | 0.752 |            0.872 |

