"""Techniques de compression : fusion BN, élagage, factorisation à faible rang, export/quantification ONNX, empreinte."""
from __future__ import annotations

import copy

import numpy as np

import torch
from torch import nn


def fold_batchnorm(model: nn.Module) -> nn.Module:
    """Copie du modèle où chaque BatchNorm2d est absorbée dans la Conv2d qui la précède.

    w' = w * gamma / sqrt(var + eps) ; b' = beta + (b - mean) * gamma / sqrt(var + eps).
    Supposé : chaque BN suit directement une Conv2d dans un nn.Sequential (cas de nos modèles).
    """
    model = copy.deepcopy(model).eval()
    for seq in [m for m in model.modules() if isinstance(m, nn.Sequential)]:
        names = list(seq._modules)
        for a, b in zip(names, names[1:]):
            conv, bn = seq._modules[a], seq._modules[b]
            if isinstance(conv, nn.Conv2d) and isinstance(bn, nn.BatchNorm2d):
                scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
                bias = conv.bias if conv.bias is not None else torch.zeros_like(bn.running_mean)
                fused = nn.Conv2d(conv.in_channels, conv.out_channels, conv.kernel_size, conv.stride,
                                  conv.padding, conv.dilation, conv.groups, bias=True)
                with torch.no_grad():
                    fused.weight.copy_(conv.weight * scale.reshape(-1, 1, 1, 1))
                    fused.bias.copy_(bn.bias + (bias - bn.running_mean) * scale)
                seq._modules[a], seq._modules[b] = fused, nn.Identity()
    return model


def _weight_tensors(model: nn.Module):
    """(poids, biais) de chaque Conv2d/Linear, en tenant compte des masques d'élagage éventuels."""
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            yield m.weight.detach(), (m.bias.detach() if m.bias is not None else None)


@torch.no_grad()
def footprint(model: nn.Module, input_shape: tuple[int, ...], weight_bits: int = 32, act_bits: int | None = None) -> dict:
    """Empreinte d'un modèle séquentiel (BN déjà fusionnées) pour une entrée de forme `input_shape`.

    - flash_bytes : poids sur `weight_bits` bits + biais sur 32 bits (convention CMSIS-NN / TFLM en int8) ;
    - sparse_flash_bytes : poids non nuls + masque binaire 1 bit/poids (stockage creux par bitmap) ;
    - macs : multiplications-accumulations par fenêtre ;
    - peak_activation_bytes : max sur les couches de (entrée + sortie), soit la RAM d'une exécution
      en « ping-pong » à deux tampons ; activations sur `act_bits` bits (= weight_bits par défaut).
    """
    act_bits = act_bits or weight_bits
    weights = biases = nonzero = 0
    for w, b in _weight_tensors(model):
        weights += w.numel()
        nonzero += int((w != 0).sum())
        biases += b.numel() if b is not None else 0
    macs, peak = 0, 0

    def hook(m, inp, out):
        nonlocal macs, peak
        x, y = inp[0], out
        if isinstance(m, nn.Conv2d):
            kh, kw = m.kernel_size
            macs += (y.numel() // y.shape[0]) * (m.in_channels // m.groups) * kh * kw
        else:
            macs += m.in_features * m.out_features
        peak = max(peak, (x.numel() + y.numel()) // x.shape[0])

    handles = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    model.eval()(torch.zeros(1, *input_shape))
    for h in handles:
        h.remove()
    wb = weight_bits / 8
    return {
        "params": weights + biases,
        "nonzero_params": nonzero + biases,
        "flash_bytes": int(weights * wb + biases * 4) if weight_bits < 32 else (weights + biases) * 4,
        "sparse_flash_bytes": int(nonzero * wb + weights / 8 + biases * 4),
        "macs": macs,
        "peak_activation_bytes": int(peak * act_bits / 8),
    }


def _prunable(model: nn.Module) -> list[tuple[nn.Module, str]]:
    return [(m, "weight") for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]


def prune_global(model: nn.Module, amount: float) -> nn.Module:
    """Élagage non structuré global par magnitude (L1) sur tous les poids Conv/Linear, en place.

    Les masques restent attachés (`torch.nn.utils.prune`) pour que le réapprentissage
    garde les poids élagués à zéro ; appeler `make_pruning_permanent` avant l'export.
    """
    from torch.nn.utils import prune

    prune.global_unstructured(_prunable(model), pruning_method=prune.L1Unstructured, amount=amount)
    return model


def make_pruning_permanent(model: nn.Module) -> nn.Module:
    from torch.nn.utils import prune

    for m, name in _prunable(model):
        if prune.is_pruned(m) and hasattr(m, f"{name}_mask"):
            prune.remove(m, name)
    return model


def sparsity(model: nn.Module) -> float:
    """Part des poids Conv/Linear exactement nuls."""
    total = zeros = 0
    for m, _ in _prunable(model):
        total += m.weight.numel()
        zeros += int((m.weight == 0).sum())
    return zeros / total


def _factorize(layer: nn.Module, rank_ratio: float) -> nn.Module | None:
    """Remplace W (out x in*k*k) par U_r S_r V_r^T : couche « rang r » suivie d'une couche 1x1.

    Renvoie None si la couche n'est pas éligible (depthwise/groupée) ou si la
    factorisation n'économise pas de paramètres.
    """
    if isinstance(layer, nn.Conv2d):
        if layer.groups != 1:
            return None
        out_c, in_c, kh, kw = layer.weight.shape
        w = layer.weight.detach().reshape(out_c, -1)
    elif isinstance(layer, nn.Linear):
        out_c, in_c = layer.weight.shape
        w = layer.weight.detach()
    else:
        return None
    r = max(1, int(round(rank_ratio * min(w.shape))))
    if r * (w.shape[0] + w.shape[1]) >= w.numel():
        return None
    u, s, vh = torch.linalg.svd(w, full_matrices=False)
    root = torch.sqrt(s[:r])
    first_w, second_w = root[:, None] * vh[:r], u[:, :r] * root[None, :]
    bias = layer.bias.detach() if layer.bias is not None else None
    if isinstance(layer, nn.Conv2d):
        first = nn.Conv2d(in_c, r, (kh, kw), layer.stride, layer.padding, layer.dilation, bias=False)
        second = nn.Conv2d(r, out_c, 1, bias=bias is not None)
        first.weight.data.copy_(first_w.reshape(r, in_c, kh, kw))
        second.weight.data.copy_(second_w.reshape(out_c, r, 1, 1))
    else:
        first, second = nn.Linear(in_c, r, bias=False), nn.Linear(r, out_c, bias=bias is not None)
        first.weight.data.copy_(first_w)
        second.weight.data.copy_(second_w)
    if bias is not None:
        second.bias.data.copy_(bias)
    return nn.Sequential(first, second)


def low_rank_factorize(model: nn.Module, rank_ratio: float) -> nn.Module:
    """Copie du modèle où chaque Conv2d pleine / Linear est factorisée par SVD tronquée au rang `rank_ratio * min(dim)`."""
    model = copy.deepcopy(model)

    def visit(parent: nn.Module) -> None:
        for name, child in parent.named_children():
            new = _factorize(child, rank_ratio)
            if new is not None:
                setattr(parent, name, new)
            else:
                visit(child)

    visit(model)
    return model


class _WithSigmoid(nn.Module):
    """Le graphe exporté renvoie directement la probabilité « anormal »."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x):
        return torch.sigmoid(self.model(x))


def export_onnx(model: nn.Module, path, input_shape: tuple[int, ...] = (1, 32, 184)):
    """Export ONNX (opset 17) à taille de lot dynamique ; renvoie le chemin."""
    from pathlib import Path

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    wrapped = _WithSigmoid(make_pruning_permanent(copy.deepcopy(model)).eval())
    torch.onnx.export(wrapped, torch.zeros(1, *input_shape), str(path), input_names=["logmel"],
                      output_names=["prob"], dynamic_axes={"logmel": {0: "batch"}, "prob": {0: "batch"}},
                      opset_version=17, dynamo=False)
    return path


def onnx_predictor(path, threads: int = 1):
    """Fonction numpy (batch, 1, 32, 184) -> probabilités, via ONNX Runtime sur `threads` cœurs."""
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.enable_cpu_mem_arena = False  # libère les tampons entre appels : RAM bornée par le lot courant
    sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    return lambda x: np.concatenate(
        [sess.run(None, {"logmel": x[i : i + 32].astype("float32")})[0] for i in range(0, len(x), 32)])


def quantize_onnx_int8(fp32_path, int8_path, calibration):
    """Quantification statique int8 : poids int8 par canal, activations uint8 par tenseur (calibration MinMax)."""
    from pathlib import Path

    import numpy as np
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static

    class Reader(CalibrationDataReader):
        def __init__(self, data):
            self.it = iter([{"logmel": data[i : i + 1].astype(np.float32)} for i in range(len(data))])

        def get_next(self):
            return next(self.it, None)

    int8_path = Path(int8_path)
    quantize_static(str(fp32_path), str(int8_path), Reader(np.asarray(calibration)), quant_format=QuantFormat.QOperator,
                    per_channel=True, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8)
    return int8_path
