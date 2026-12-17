# ADR-0001 — Fenêtrage fixe plutôt que segmentation S1/S2 par HSMM

**Statut :** accepté

## Contexte
La plupart des méthodes du challenge 2016 (dont le vainqueur, Potes et al.) segmentent d'abord chaque cycle cardiaque avec l'algorithme HSMM de Springer et al. (2016). Ce segmenteur est coûteux : extraction de 4 enveloppes, modèle semi-markovien, décodage de Viterbi étendu sur tout l'enregistrement. Sur microcontrôleur, il pèserait plus lourd que le classifieur lui-même. Le sujet demande aussi d'« optimiser le pipeline de prétraitement pour limiter le coût amont ».

## Décision
On découpe le signal prétraité en fenêtres fixes de 3 s (≥ 2 cycles cardiaques à 40 bpm) avec un pas de 1,5 s. Le réseau apprend lui-même où sont S1/S2. La décision sur l'enregistrement est la moyenne des probabilités des fenêtres.

## Conséquences
- Coût amont réduit à un filtre IIR + une FFT de 128 points par trame.
- Fonctionne en flux (on décide après chaque fenêtre).
- On perd l'alignement sur le cycle. On l'accepte et on mesure ce que ça coûte en MAcc face aux scores publiés.
