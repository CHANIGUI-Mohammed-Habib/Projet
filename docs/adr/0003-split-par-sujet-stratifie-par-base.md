# ADR-0003 — Split par sujet, stratifié par base × label, test figé

**Statut :** accepté

## Contexte
Le jeu de test caché du challenge n'est pas public. Les 6 bases sont très différentes (capteurs, populations, taux d'anormaux de 20 % à 77 %). La base `b` contient plusieurs enregistrements par sujet : un split par enregistrement ferait fuiter des sujets entre train et test.

## Décision
- Groupe = identifiant de sujet (base `b`, tiré de l'annexe en ligne), sinon l'enregistrement lui-même.
- Split 70 / 15 / 15 en groupes, stratifié par la strate `base × label`, graine fixe (`seed=42`), sauvegardé dans `data/splits.csv`.
- Le seuil de décision est choisi sur la validation (maximisation de MAcc) puis appliqué tel quel au test.
- Les enregistrements de qualité *unsure* restent dans tous les splits (comme dans le challenge). On rapporte aussi le MAcc sur le test restreint aux enregistrements de bonne qualité.

## Conséquences
Nos chiffres ne sont pas directement ceux du test caché du challenge. Le papier le dit explicitement et compare aussi à des travaux qui utilisent un protocole similaire (split aléatoire du jeu public).
