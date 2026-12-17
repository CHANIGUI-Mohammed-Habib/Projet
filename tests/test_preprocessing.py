"""Prétraitement : 2000 Hz -> 1000 Hz, passe-bande 25-400 Hz, normalisation ; découpage en fenêtres."""
import numpy as np
import pytest

from pcg.preprocessing import TARGET_FS, make_windows, preprocess


def _sine(freq, fs, seconds, amp=1.0):
    t = np.arange(int(fs * seconds)) / fs
    return amp * np.sin(2 * np.pi * freq * t)


def _rms(x):
    return float(np.sqrt(np.mean(x**2)))


def test_resamples_to_target_rate():
    x = preprocess(_sine(100, 2000, 5.0), fs=2000)
    assert TARGET_FS == 1000
    assert len(x) == 5000


def test_keeps_heart_sound_band_and_rejects_baseline_drift_and_high_freq():
    fs = 2000
    heart = _sine(100, fs, 5.0)
    drift = _sine(3, fs, 5.0, amp=5.0)      # mouvement / respiration
    hiss = _sine(800, fs, 5.0)              # bruit au-delà de la bande utile
    y = preprocess(heart + drift + hiss, fs=fs)
    ref = preprocess(heart, fs=fs)
    core = slice(500, -500)  # on ignore les effets de bord du filtre
    assert np.corrcoef(y[core], ref[core])[0, 1] > 0.99


def test_output_is_gain_invariant_and_standardised():
    x = _sine(100, 2000, 5.0) + 0.1 * np.random.default_rng(0).standard_normal(10000)
    a, b = preprocess(x, fs=2000), preprocess(1000 * x, fs=2000)
    np.testing.assert_allclose(a, b, atol=1e-6)
    assert np.std(a) == pytest.approx(1.0, abs=1e-6)


def test_windows_cover_signal_with_fixed_hop_and_drop_incomplete_tail():
    x = np.arange(7000, dtype=float)
    w = make_windows(x, win=3000, hop=1500)
    assert w.shape == (3, 3000)
    assert [row[0] for row in w] == [0, 1500, 3000]


def test_signal_shorter_than_a_window_is_wrapped_into_one_window():
    x = np.arange(2000, dtype=float)
    w = make_windows(x, win=3000, hop=1500)
    assert w.shape == (1, 3000)
    np.testing.assert_array_equal(w[0, :2000], x)
    np.testing.assert_array_equal(w[0, 2000:], x[:1000])
