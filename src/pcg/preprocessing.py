"""Prétraitement du signal PCG et découpage en fenêtres fixes (voir ADR-0001 et ADR-0002)."""
from __future__ import annotations

import numpy as np
from scipy import signal as sps

TARGET_FS = 1000  # Hz : les bruits et souffles cardiaques sont sous ~450 Hz
BAND_HZ = (25.0, 400.0)
FILTER_ORDER = 4


def bandpass_sos() -> np.ndarray:
    """Coefficients (sections biquadratiques) du passe-bande, partagés avec le moteur C."""
    return sps.butter(FILTER_ORDER, BAND_HZ, btype="bandpass", fs=TARGET_FS, output="sos")


def preprocess(x: np.ndarray, fs: int) -> np.ndarray:
    """Rééchantillonne à 1000 Hz, filtre 25-400 Hz (Butterworth causal) et standardise.

    Le filtre est causal (`sosfilt`, un seul passage) et non à phase nulle
    (`sosfiltfilt`) : c'est le seul réalisable en flux sur la cible, et le moteur C
    applique exactement les mêmes sections biquadratiques. La standardisation
    (moyenne nulle, écart-type 1) rend la sortie indépendante du gain du stéthoscope.
    """
    x = np.asarray(x, dtype=np.float64)
    if fs != TARGET_FS:
        g = np.gcd(int(fs), TARGET_FS)
        x = sps.resample_poly(x, TARGET_FS // g, int(fs) // g)
    sos = bandpass_sos()
    x = sps.sosfilt(sos, x)
    std = x.std()
    return ((x - x.mean()) / (std if std > 0 else 1.0)).astype(np.float32)


def make_windows(x: np.ndarray, win: int, hop: int) -> np.ndarray:
    """Découpe `x` en fenêtres de `win` échantillons espacées de `hop`.

    La fin incomplète est abandonnée. Un signal plus court qu'une fenêtre est
    répété (bouclé) pour remplir une fenêtre unique : un PCG est quasi périodique,
    donc le bouclage préserve mieux le contenu qu'un remplissage par des zéros.
    """
    x = np.asarray(x)
    if len(x) < win:
        reps = int(np.ceil(win / len(x)))
        return np.tile(x, reps)[:win][None, :]
    starts = range(0, len(x) - win + 1, hop)
    return np.stack([x[s : s + win] for s in starts])
