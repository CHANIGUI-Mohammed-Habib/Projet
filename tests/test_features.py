"""Front-end log-mel portable (ADR-0002)."""
import numpy as np
import pytest

from pcg.features import LogMel


def test_three_second_window_gives_32_mel_by_184_frames():
    lm = LogMel()
    assert lm(np.zeros(3000, dtype=np.float32)).shape == (32, 184)


def test_pure_tone_energy_lands_in_the_matching_mel_band():
    lm = LogMel()
    t = np.arange(3000) / 1000
    spec = lm(np.sin(2 * np.pi * 100 * t).astype(np.float32))
    peak_band = int(spec.mean(axis=1).argmax())
    assert lm.band_edges_hz[peak_band] <= 100 <= lm.band_edges_hz[peak_band + 2]


def test_normalised_window_has_zero_mean_unit_std():
    lm = LogMel()
    x = np.random.default_rng(1).standard_normal(3000).astype(np.float32)
    z = lm.normalise(lm(x))
    assert z.mean() == pytest.approx(0, abs=1e-5)
    assert z.std() == pytest.approx(1, abs=1e-4)


def test_cropping_record_spectrogram_equals_spectrogram_of_cropped_signal():
    # Permet de calculer le log-mel une fois par enregistrement puis de tirer des fenêtres.
    lm = LogMel()
    x = np.random.default_rng(2).standard_normal(10000).astype(np.float32)
    full = lm(x)
    start_frame = 25
    crop = lm(x[start_frame * lm.hop : start_frame * lm.hop + 3000])
    np.testing.assert_allclose(full[:, start_frame : start_frame + 184], crop, rtol=1e-5, atol=1e-5)
