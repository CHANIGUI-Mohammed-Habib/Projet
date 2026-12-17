"""Le moteur C (embedded/) doit reproduire la chaîne Python : réseau int8 bit-à-bit, front-end à la précision float près.

Compilé avec gcc (MSYS2 UCRT64 ou PATH) ; le test est sauté si aucun compilateur n'est disponible.
"""
import numpy as np
import pytest
import torch
from scipy import signal as sps

from pcg.embedded import build_host_binary, export_embedded, find_gcc, run_host
from pcg.features import LogMel
from pcg.int8_engine import quantize_dscnn
from pcg.models import DSCNN
from pcg.preprocessing import bandpass_sos

pytestmark = pytest.mark.skipif(find_gcc() is None, reason="gcc introuvable")


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    torch.manual_seed(0)
    model = DSCNN(width=8, n_blocks=3)
    model.train()
    with torch.no_grad():
        for _ in range(3):
            model(torch.randn(16, 1, 32, 184))
    model.eval()
    q = quantize_dscnn(model, torch.randn(32, 1, 32, 184).numpy())
    out = tmp_path_factory.mktemp("emb")
    export_embedded(q, out)
    return q, model, build_host_binary(out)


def test_network_is_bit_exact_with_python_reference(built):
    q, _, exe = built
    xq = np.random.default_rng(0).integers(-128, 128, size=(5, 1, 32, 184)).astype(np.int8)
    c_logits = run_host(exe, "net", xq, n_out=5)
    np.testing.assert_array_equal(c_logits, q.logits_q(xq))


def test_bandpass_matches_scipy_sosfilt(built):
    _, _, exe = built
    x = np.random.default_rng(1).standard_normal(4000).astype(np.float32)
    c = run_host(exe, "filter", x, n_out=4000)
    np.testing.assert_allclose(c, sps.sosfilt(bandpass_sos(), x), atol=1e-4)


def test_logmel_matches_numpy_front_end(built):
    _, _, exe = built
    x = np.random.default_rng(2).standard_normal((2, 3000)).astype(np.float32)
    c = run_host(exe, "logmel", x, n_out=2 * 32 * 184).reshape(2, 32, 184)
    lm = LogMel()
    np.testing.assert_allclose(c, np.stack([lm(w) for w in x]), atol=2e-3)


def test_full_chain_probability_matches_python(built):
    q, _, exe = built
    x = np.random.default_rng(3).standard_normal((4, 3000)).astype(np.float32)
    c = run_host(exe, "prob", x, n_out=4)
    lm = LogMel()
    ref = q.predict(np.stack([lm.normalise(lm(w)) for w in x])[:, None])
    np.testing.assert_allclose(c, ref, atol=0.02)
