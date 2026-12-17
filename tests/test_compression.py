"""Compression et export : chaque transformation doit préserver le comportement attendu."""
import numpy as np
import pytest
import torch

from pcg.compression import fold_batchnorm
from pcg.models import DSCNN


def _trained_like(model, seed=0):
    """Donne des statistiques BatchNorm non triviales, comme après un entraînement."""
    torch.manual_seed(seed)
    model.train()
    with torch.no_grad():
        for _ in range(5):
            model(torch.randn(16, 1, 32, 184) * 2 + 0.5)
    return model.eval()


@pytest.fixture
def x():
    torch.manual_seed(123)
    return torch.randn(4, 1, 32, 184)


def test_folding_batchnorm_preserves_outputs(x):
    model = _trained_like(DSCNN(width=8, n_blocks=2))
    folded = fold_batchnorm(model)
    assert not any(isinstance(m, torch.nn.BatchNorm2d) for m in folded.modules())
    torch.testing.assert_close(folded(x), model(x), atol=1e-4, rtol=1e-4)


from pcg.compression import footprint


def test_footprint_of_tiny_dscnn_matches_hand_count():
    # Comptes faits à la main pour DSCNN(width=4, n_blocks=1), BN fusionnées, entrée 32x184 :
    #   stem 3x3 1->4 : 36 poids + 4 biais, sortie 4x16x92
    #   depthwise 3x3 : 36 poids + 4 biais, sortie 4x8x46
    #   pointwise 4->4: 16 poids + 4 biais, sortie 4x8x46
    #   dense 4->1    : 4 poids + 1 biais
    model = fold_batchnorm(DSCNN(width=4, n_blocks=1).eval())
    fp = footprint(model, input_shape=(1, 32, 184), weight_bits=8)
    assert fp["params"] == 105
    assert fp["flash_bytes"] == 92 * 1 + 13 * 4  # poids int8, biais int32
    assert fp["macs"] == 16 * 92 * 4 * 9 + 8 * 46 * 4 * 9 + 8 * 46 * 4 * 4 + 4
    assert fp["peak_activation_bytes"] == 32 * 184 + 4 * 16 * 92  # entrée + sortie du stem, en int8
    assert footprint(model, (1, 32, 184), weight_bits=32)["flash_bytes"] == 105 * 4


from pcg.compression import prune_global, sparsity


@pytest.mark.parametrize("amount", [0.3, 0.7])
def test_global_pruning_zeroes_the_requested_share_of_weights(amount):
    model = DSCNN(width=16, n_blocks=3)
    prune_global(model, amount)
    assert sparsity(model) == pytest.approx(amount, abs=0.005)


def test_pruning_removes_smallest_magnitudes_first():
    model = DSCNN(width=16, n_blocks=3)
    before = torch.cat([m.weight.detach().abs().flatten() for m in model.modules()
                        if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear))])
    prune_global(model, 0.5)
    after = torch.cat([m.weight.detach().flatten() for m in model.modules()
                       if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear))])
    kept, removed = before[after != 0], before[after == 0]
    assert removed.max() <= kept.min()


from pcg.compression import low_rank_factorize
from pcg.models import count_parameters


def test_low_rank_is_exact_on_genuinely_low_rank_layers_and_saves_parameters():
    torch.manual_seed(0)
    conv = torch.nn.Conv2d(32, 64, 3, padding=1)
    lin = torch.nn.Linear(64, 64)
    with torch.no_grad():  # poids de rang 2 par construction
        conv.weight.copy_((torch.randn(64, 2) @ torch.randn(2, 32 * 9)).reshape(64, 32, 3, 3))
        lin.weight.copy_(torch.randn(64, 2) @ torch.randn(2, 64))
    model = torch.nn.Sequential(conv, torch.nn.ReLU(), torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), lin).eval()
    x = torch.randn(2, 32, 8, 8)
    small = low_rank_factorize(model, rank_ratio=0.25)
    torch.testing.assert_close(small(x), model(x), atol=1e-3, rtol=1e-3)
    assert count_parameters(small) < count_parameters(model) / 2


def test_low_rank_leaves_depthwise_convolutions_untouched():
    model = DSCNN(width=16, n_blocks=2).eval()
    small = low_rank_factorize(model, rank_ratio=0.5)
    dws = [m for m in small.modules() if isinstance(m, torch.nn.Conv2d) and m.groups > 1]
    assert len(dws) == 2 and all(m.weight.shape == (16, 1, 3, 3) for m in dws)


from pcg.compression import export_onnx, onnx_predictor, quantize_onnx_int8


def test_onnx_export_reproduces_pytorch_and_int8_stays_close(tmp_path, x):
    model = fold_batchnorm(_trained_like(DSCNN(width=16, n_blocks=3)))
    fp32 = export_onnx(model, tmp_path / "m.onnx")
    torch.testing.assert_close(torch.from_numpy(onnx_predictor(fp32)(x.numpy())),
                               torch.sigmoid(model(x)), atol=1e-4, rtol=1e-4)

    calib = torch.randn(64, 1, 32, 184).numpy()
    int8 = quantize_onnx_int8(fp32, tmp_path / "m_int8.onnx", calib)
    p32, p8 = onnx_predictor(fp32)(calib[:32]), onnx_predictor(int8)(calib[:32])
    assert np.abs(p32 - p8).mean() < 0.03
    # Sur un modèle de quelques Ko, la taille du fichier ONNX est dominée par les métadonnées :
    # on vérifie donc directement que tous les poids de convolution sont stockés en int8.
    import onnx
    g = onnx.load(str(int8)).graph
    conv_weights = {n.input[3] for n in g.node if n.op_type == "QLinearConv"}
    dtypes = {i.name: i.data_type for i in g.initializer}
    assert conv_weights and all(dtypes[w] == onnx.TensorProto.INT8 for w in conv_weights)


from pcg.int8_engine import quantize_dscnn


def test_integer_only_engine_tracks_the_float_model(x):
    model = _trained_like(DSCNN(width=16, n_blocks=3))
    torch.manual_seed(7)
    calib = torch.randn(64, 1, 32, 184).numpy()
    q = quantize_dscnn(model, calib)
    data = torch.randn(32, 1, 32, 184)
    p_float = torch.sigmoid(model(data)).detach().numpy()
    p_int8 = q.predict(data.numpy())
    assert np.abs(p_float - p_int8).mean() < 0.03
    # Poids int8 + biais int32 + multiplicateurs de requantification par canal :
    # au moins 2x plus petit que les poids float32 (BN fusionnées).
    fp32_bytes = footprint(fold_batchnorm(model), (1, 32, 184), weight_bits=32)["flash_bytes"]
    assert q.flash_bytes() < 0.5 * fp32_bytes


def test_integer_engine_handles_a_channel_emptied_by_pruning(x):
    # Un élagage fort peut annuler tous les poids d'un canal : la quantification doit rester valide
    # et le canal mort ne produire que son biais, comme le modèle flottant.
    model = _trained_like(DSCNN(width=16, n_blocks=3))
    with torch.no_grad():
        model.blocks[1][1][0].weight[3].zero_()  # pointwise du 2e bloc, canal 3
    torch.manual_seed(7)
    calib = torch.randn(64, 1, 32, 184).numpy()
    q = quantize_dscnn(model, calib)
    data = torch.randn(32, 1, 32, 184)
    p_float = torch.sigmoid(model(data)).detach().numpy()
    assert np.abs(p_float - q.predict(data.numpy())).mean() < 0.03
