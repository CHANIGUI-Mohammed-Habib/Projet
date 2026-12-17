"""Spectrogramme log-mel en NumPy pur, reproductible tel quel en C (ADR-0002).

Pas de centrage ni de remplissage des trames : la trame `k` commence à
l'échantillon `k * hop`. On peut donc calculer le log-mel d'un enregistrement
entier une seule fois, puis y découper des fenêtres de 184 trames qui sont
identiques au log-mel des fenêtres de signal correspondantes.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

LOG_EPS = 1e-6


def hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f, dtype=np.float64) / 700.0)


def mel_to_hz(m):
    return 700.0 * (10.0 ** (np.asarray(m, dtype=np.float64) / 2595.0) - 1.0)


@dataclass
class LogMel:
    fs: int = 1000
    frame: int = 64  # 64 ms
    hop: int = 16  # 16 ms
    n_fft: int = 128
    n_mels: int = 32
    fmin: float = 25.0
    fmax: float = 450.0
    window: np.ndarray = field(init=False, repr=False)
    filterbank: np.ndarray = field(init=False, repr=False)  # (n_mels, n_fft // 2 + 1)
    band_edges_hz: np.ndarray = field(init=False, repr=False)  # (n_mels + 2,)

    def __post_init__(self) -> None:
        # Hann périodique : c'est la convention de la plupart des bibliothèques DSP embarquées.
        n = np.arange(self.frame)
        self.window = (0.5 - 0.5 * np.cos(2 * np.pi * n / self.frame)).astype(np.float32)
        self.band_edges_hz = mel_to_hz(np.linspace(hz_to_mel(self.fmin), hz_to_mel(self.fmax), self.n_mels + 2))
        bins_hz = np.fft.rfftfreq(self.n_fft, d=1.0 / self.fs)
        fb = np.zeros((self.n_mels, len(bins_hz)))
        for i in range(self.n_mels):
            lo, mid, hi = self.band_edges_hz[i : i + 3]
            rising = (bins_hz - lo) / (mid - lo)
            falling = (hi - bins_hz) / (hi - mid)
            fb[i] = np.maximum(0.0, np.minimum(rising, falling))
        if (fb.sum(axis=1) == 0).any():
            raise ValueError("Une bande Mel ne contient aucun bin FFT : augmenter n_fft ou réduire n_mels.")
        self.filterbank = fb.astype(np.float32)

    def n_frames(self, n_samples: int) -> int:
        return 1 + (n_samples - self.frame) // self.hop

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Log-mel de forme (n_mels, n_frames)."""
        x = np.asarray(x, dtype=np.float32)
        idx = np.arange(self.frame)[None, :] + self.hop * np.arange(self.n_frames(len(x)))[:, None]
        frames = x[idx] * self.window
        power = np.abs(np.fft.rfft(frames, n=self.n_fft, axis=1)) ** 2
        return np.log(power.astype(np.float32) @ self.filterbank.T + LOG_EPS).T.astype(np.float32)

    @staticmethod
    def normalise(spec: np.ndarray) -> np.ndarray:
        """Standardisation par fenêtre : retire le gain (constante additive en log)."""
        return ((spec - spec.mean()) / (spec.std() + 1e-5)).astype(np.float32)
