# ADR-0002 — Front-end log-mel à 1 kHz, implémenté sans librosa

**Statut :** accepté

## Contexte
Les bruits cardiaques et les souffles sont essentiellement sous 400–500 Hz. Les signaux sont fournis à 2000 Hz. Le front-end doit être reproduit à l'identique sur la cible embarquée (en C).

## Décision
- Rééchantillonnage à 1000 Hz, passe-bande Butterworth 25–400 Hz (ordre 4), **causal** (`sosfilt`) : un filtrage avant/arrière (`sosfiltfilt`) est impossible en flux et ferait diverger le pipeline d'entraînement de celui de la cible.
- Trames de 64 ms (64 échantillons, fenêtre de Hann, FFT 128 points), pas de 16 ms, 32 bandes Mel entre 25 et 450 Hz, puis `log(x + 1e-6)`.
- Normalisation par fenêtre (moyenne/écart-type du log-mel de la fenêtre) : rend le modèle insensible au gain du capteur, sans statistique globale à stocker.
- Banc de filtres Mel et fenêtre de Hann construits en NumPy dans `pcg.features` : pas de dépendance à librosa. Les mêmes tableaux sont exportés vers le C.

## Conséquences
Entrée réseau de 32 × 184 par fenêtre de 3 s. Coût front-end ≈ 184 FFT de 128 points par fenêtre. Négligeable devant le réseau.
