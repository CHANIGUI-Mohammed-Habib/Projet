"""Caractéristiques manuelles par enregistrement, pour la baseline classique (forêt aléatoire / régression logistique).

Familles reprises des approches classiques du challenge : domaine temporel,
domaine fréquentiel (PSD de Welch) et statistiques cepstrales/log-mel.
"""
from __future__ import annotations

import numpy as np
from scipy import signal as sps
from scipy import stats

from .features import LogMel

BANDS_HZ = [(25, 50), (50, 100), (100, 150), (150, 200), (200, 300), (300, 400)]


def _envelope_periodicity(x: np.ndarray, fs: int) -> tuple[float, float]:
    """Fréquence cardiaque estimée (bpm) et force du pic d'autocorrélation de l'enveloppe."""
    env = np.abs(sps.hilbert(x))
    env = sps.resample_poly(env, 1, 20)  # 50 Hz suffit pour l'enveloppe
    env = env - env.mean()
    ac = np.correlate(env, env, mode="full")[len(env) - 1 :]
    ac = ac / (ac[0] + 1e-12)
    fs_env = fs / 20
    lo, hi = int(0.4 * fs_env), int(2.0 * fs_env)  # 30 à 150 bpm
    if hi >= len(ac):
        return float("nan"), float("nan")
    lag = lo + int(np.argmax(ac[lo:hi]))
    return 60.0 * fs_env / lag, float(ac[lag])


def record_features(x: np.ndarray, fs: int = 1000, logmel: LogMel | None = None) -> dict[str, float]:
    """~90 caractéristiques d'un signal déjà prétraité (1 kHz, standardisé)."""
    lm = logmel or LogMel()
    f: dict[str, float] = {}
    # Temporel
    f["rms"] = float(np.sqrt(np.mean(x**2)))
    f["zcr"] = float(np.mean(np.abs(np.diff(np.sign(x))) > 0))
    f["skew"] = float(stats.skew(x))
    f["kurtosis"] = float(stats.kurtosis(x))
    f["peak_to_rms"] = float(np.max(np.abs(x)) / (f["rms"] + 1e-12))
    f["heart_rate_bpm"], f["periodicity"] = _envelope_periodicity(x, fs)
    # Fréquentiel
    freqs, psd = sps.welch(x, fs=fs, nperseg=256)
    total = psd.sum() + 1e-12
    p = psd / total
    f["spectral_centroid"] = float((freqs * p).sum())
    f["spectral_entropy"] = float(-(p * np.log(p + 1e-12)).sum())
    f["dominant_freq"] = float(freqs[np.argmax(psd)])
    f["median_freq"] = float(freqs[np.searchsorted(np.cumsum(p), 0.5)])
    for lo, hi in BANDS_HZ:
        f[f"band_{lo}_{hi}"] = float(psd[(freqs >= lo) & (freqs < hi)].sum() / total)
    # Log-mel : moyenne et écart-type par bande (proche des statistiques MFCC)
    spec = lm(x)
    for i, (m, s) in enumerate(zip(spec.mean(axis=1), spec.std(axis=1))):
        f[f"mel{i:02d}_mean"] = float(m)
        f[f"mel{i:02d}_std"] = float(s)
    return f
