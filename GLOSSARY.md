# Glossaire du domaine

Vocabulaire employé dans le code, les tests, le papier et la présentation.

| Terme | Définition | Dans le code |
|---|---|---|
| **Enregistrement** (*record*) | Un fichier PCG `.wav` de la base PhysioNet 2016 (5 à 120 s, 2000 Hz), identifié par son nom (`a0001`). Unité de décision finale. | `Record`, `record_id` |
| **Base source** (*database*) | Un des 6 sous-ensembles `training-a` … `training-f`, chacun issu d'un groupe de recherche, d'un capteur et d'une population différents. | `database` |
| **Sujet** (*subject*) | Personne enregistrée. Seule la base `b` fournit un identifiant de sujet ; ailleurs, un enregistrement = un sujet. | `group` |
| **Label** | `1` = anormal, `0` = normal (la base code `-1` pour normal ; on le convertit). | `label` |
| **Qualité** (SQI) | `1` = exploitable, `0` = *unsure* (qualité insuffisante), d'après `REFERENCE_withSQI.csv`. | `quality` |
| **Prétraitement** | Rééchantillonnage à 1000 Hz, filtre passe-bande 25–400 Hz, normalisation d'amplitude. | `preprocess()` |
| **Fenêtre** (*window*) | Tranche de signal de durée fixe (3 s) découpée avec un pas (*hop*). Unité d'entrée du réseau. Remplace la segmentation S1/S2 par HSMM (voir ADR-0001). | `make_windows()` |
| **Trame** (*frame*) | Petite tranche (64 ms, pas 16 ms) sur laquelle on calcule une FFT pour le spectrogramme. | `frame_*` |
| **Log-mel** | Spectrogramme de puissance projeté sur `n_mels` bandes Mel, puis log. Entrée du réseau. | `LogMel` |
| **Score fenêtre** | Probabilité « anormal » prédite pour une fenêtre. | `window_probs` |
| **Score enregistrement** | Moyenne des scores fenêtres d'un enregistrement ; comparée à un seuil pour la décision. | `aggregate_by_record()` |
| **Se / Sp / MAcc** | Sensibilité (rappel des anormaux), spécificité (rappel des normaux), *Modified Accuracy* = (Se+Sp)/2, métrique officielle du challenge. | `challenge_scores()` |
| **Split** | Partition train / val / test au niveau sujet, stratifiée par base × label. | `split_records()` |
| **Enseignant** (*teacher*) | CNN classique plus gros, servant uniquement de source de distillation. | `TeacherCNN` |
| **Élève / modèle léger** (*student*) | DS-CNN à convolutions séparables en profondeur, conçu léger dès le départ. | `DSCNN` |
| **Empreinte** (*footprint*) | Paramètres, taille Flash (poids stockés), RAM pic (activations), MACs par fenêtre. | `footprint()` |
| **Cible embarquée** | Microcontrôleur type Cortex-M4/M7 ou ESP32 (Flash ≤ 1 Mo, RAM ≤ 256 Ko), ou Raspberry Pi en cible « faibles ressources ». | `embedded/` |
