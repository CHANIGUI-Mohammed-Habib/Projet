"""Quantification int8 « entiers seulement » du DS-CNN et implémentation de référence en NumPy.

Ce module est la référence bit-à-bit du moteur C de `embedded/` :
  - entrée : q = clamp(floor(x / s_in + 0.5) + zp_in, -128, 127), calculé en float32 ;
  - poids : int8 symétriques par canal de sortie ; biais : int32 à l'échelle s_in * s_w ;
  - requantification : y = ((acc * m0 + 2^(r-1)) >> r) + zp_out, m0 entier 31 bits et r décalage,
    comme dans gemmlowp / CMSIS-NN ; ReLU = borne basse à zp_out ;
  - moyenne globale : entière, arrondie au plus proche ;
  - couche dense : accumulateur int32 converti en logit float, puis sigmoïde.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from numpy.lib.stride_tricks import sliding_window_view
from torch import nn

from .compression import fold_batchnorm, make_pruning_permanent


def quantize_multiplier(m: float) -> tuple[int, int]:
    """m réel > 0 -> (m0, r) tel que m ≈ m0 / 2^r avec m0 dans [2^30, 2^31)."""
    if m <= 0:
        return 0, 31
    mant, exp = np.frexp(m)  # m = mant * 2^exp, mant dans [0.5, 1)
    m0 = int(round(mant * (1 << 31)))
    if m0 == 1 << 31:
        m0 //= 2
        exp += 1
    r = 31 - int(exp)
    if not 1 <= r <= 62:
        raise ValueError(f"Multiplicateur de requantification hors plage : {m}")
    return m0, r


def requantize(acc: np.ndarray, m0: np.ndarray, r: np.ndarray, zp_out: int, relu: bool) -> np.ndarray:
    """acc int64 (C, H, W) -> int8, avec m0 et r par canal C."""
    m0 = m0.astype(np.int64).reshape(-1, 1, 1)
    r = r.astype(np.int64).reshape(-1, 1, 1)
    y = ((acc * m0 + (np.int64(1) << (r - 1))) >> r) + zp_out
    return np.clip(y, zp_out if relu else -128, 127).astype(np.int8)


@dataclass
class QConv:
    weight: np.ndarray  # int8 (out, in/groups, kh, kw)
    bias: np.ndarray  # int32 (out,)
    m0: np.ndarray  # int32 (out,)
    shift: np.ndarray  # int8 (out,)
    stride: tuple[int, int]
    padding: int
    groups: int
    in_zp: int
    out_zp: int
    out_scale: float

    def __call__(self, xq: np.ndarray) -> np.ndarray:
        """xq int8 (N, C, H, W) -> int8 (N, O, Ho, Wo)."""
        x = xq.astype(np.int64) - self.in_zp  # centré : le zéro réel vaut 0, donc remplissage par 0
        p = self.padding
        if p:
            x = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)))
        kh, kw = self.weight.shape[2:]
        sh, sw = self.stride
        win = sliding_window_view(x, (kh, kw), axis=(2, 3))[:, :, ::sh, ::sw]  # (N, C, Ho, Wo, kh, kw)
        w = self.weight.astype(np.int64)
        if self.groups == 1:
            acc = np.einsum("nchwij,ocij->nohw", win, w, optimize=True)
        else:  # depthwise : un filtre par canal
            acc = np.einsum("nchwij,cij->nchw", win, w[:, 0])
        acc += self.bias.astype(np.int64).reshape(1, -1, 1, 1)
        return np.stack([requantize(a, self.m0, self.shift, self.out_zp, relu=True) for a in acc])


@dataclass
class QuantizedDSCNN:
    in_scale: float
    in_zp: int
    convs: list[QConv]
    fc_weight: np.ndarray  # int8 (n_features,)
    fc_bias: int  # int32
    fc_scale: float  # logit = acc * fc_scale
    input_shape: tuple[int, int] = (32, 184)
    meta: dict = field(default_factory=dict)

    def quantize_input(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        q = np.floor(x / np.float32(self.in_scale) + np.float32(0.5)) + self.in_zp
        return np.clip(q, -128, 127).astype(np.int8)

    def logits(self, x: np.ndarray) -> np.ndarray:
        """x float (N, 1, 32, 184) -> logits float (N,)."""
        return self.logits_q(self.quantize_input(x))

    def logits_q(self, q: np.ndarray) -> np.ndarray:
        """Entrée déjà quantifiée int8 (N, 1, 32, 184) -> logits ; calcul identique au C."""
        for conv in self.convs:
            q = conv(q)
        last = self.convs[-1]
        hw = q.shape[2] * q.shape[3]
        s = (q.astype(np.int64) - last.out_zp).sum(axis=(2, 3))  # >= 0 grâce au ReLU
        pooled = (s + hw // 2) // hw
        acc = pooled @ self.fc_weight.astype(np.int64) + self.fc_bias
        return (acc * self.fc_scale).astype(np.float32)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return (1.0 / (1.0 + np.exp(-self.logits(x)))).astype(np.float32)

    def flash_bytes(self) -> int:
        """Poids int8 + biais int32 + (m0 int32, décalage int8) par canal + couche dense."""
        total = 0
        for c in self.convs:
            total += c.weight.size + 4 * c.bias.size + 5 * len(c.m0)
        return total + self.fc_weight.size + 4 + 4 * 3  # + biais dense, échelles entrée/sortie

    def peak_ram_bytes(self) -> int:
        """Deux tampons int8 (ping-pong) dimensionnés sur la plus grosse paire entrée/sortie."""
        h, w = self.input_shape
        c, best = 1, 0
        for conv in self.convs:
            kh, kw = conv.weight.shape[2:]
            ho = (h + 2 * conv.padding - kh) // conv.stride[0] + 1
            wo = (w + 2 * conv.padding - kw) // conv.stride[1] + 1
            o = conv.weight.shape[0]
            best = max(best, c * h * w + o * ho * wo)
            c, h, w = o, ho, wo
        return best


def _conv_layers(model: nn.Module) -> list[nn.Conv2d]:
    return [m for m in model.modules() if isinstance(m, nn.Conv2d)]


@torch.no_grad()
def quantize_dscnn(model: nn.Module, calibration: np.ndarray) -> QuantizedDSCNN:
    """Quantification post-entraînement (min/max sur `calibration`, forme (N, 1, 32, 184))."""
    folded = fold_batchnorm(make_pruning_permanent(model)).eval()
    convs = _conv_layers(folded)
    x = torch.from_numpy(np.asarray(calibration, dtype=np.float32))

    # Plage des activations après chaque Conv+ReLU (le ReLU suit chaque conv dans nos blocs).
    maxima: list[float] = [0.0] * len(convs)
    handles = []
    for i, conv in enumerate(convs):
        def hook(m, inp, out, i=i):
            maxima[i] = max(maxima[i], float(torch.relu(out).max()))
        handles.append(conv.register_forward_hook(hook))
    for i in range(0, len(x), 64):  # par morceaux : RAM bornée quelle que soit la taille de calibration
        folded(x[i : i + 64])
    for h in handles:
        h.remove()

    lo, hi = min(float(x.min()), 0.0), max(float(x.max()), 0.0)
    in_scale = (hi - lo) / 255.0
    in_zp = int(np.clip(round(-128 - lo / in_scale), -128, 127))

    qconvs, s_in, zp_in = [], in_scale, in_zp
    for conv, amax in zip(convs, maxima):
        w = conv.weight.numpy().astype(np.float64)
        s_out = max(amax, 1e-8) / 255.0
        s_w = np.abs(w).reshape(len(w), -1).max(axis=1) / 127.0
        # Canal vidé par l'élagage (ou quasi nul) : ses poids quantifiés valent 0 quelle que soit l'échelle,
        # on la borne donc pour garder le multiplicateur s_in*s_w/s_out dans la plage virgule fixe.
        s_w = np.maximum(s_w, s_out / s_in * 2.0**-20)
        wq = np.clip(np.round(w / s_w.reshape(-1, 1, 1, 1)), -127, 127).astype(np.int8)
        bq = np.clip(np.round(conv.bias.numpy() / (s_in * s_w)), -(2**30), 2**30).astype(np.int32)
        mult = [quantize_multiplier(s_in * sw / s_out) for sw in s_w]
        qconvs.append(QConv(weight=wq, bias=bq, m0=np.array([m for m, _ in mult], dtype=np.int32),
                            shift=np.array([r for _, r in mult], dtype=np.int8), stride=tuple(conv.stride),
                            padding=int(conv.padding[0]), groups=conv.groups, in_zp=zp_in, out_zp=-128,
                            out_scale=s_out))
        s_in, zp_in = s_out, -128

    fc = folded.fc
    wf = fc.weight.numpy()[0].astype(np.float64)
    s_wf = max(np.abs(wf).max(), 1e-12) / 127.0
    return QuantizedDSCNN(
        in_scale=float(in_scale), in_zp=in_zp, convs=qconvs,
        fc_weight=np.clip(np.round(wf / s_wf), -127, 127).astype(np.int8),
        fc_bias=int(round(float(fc.bias[0]) / (s_in * s_wf))), fc_scale=float(s_in * s_wf),
    )


def write_c_header(q: QuantizedDSCNN, path: str | Path, extra: dict[str, np.ndarray] | None = None,
                   defines: dict[str, int] | None = None) -> Path:
    """Génère `model_data.h` : tableaux constants (en Flash) décrivant le réseau quantifié.

    `extra` permet d'ajouter des tableaux float (fenêtre de Hann, banc Mel, filtre...) pour le front-end C.
    """
    path = Path(path)
    lines = ["/* Fichier généré par pcg.int8_engine.write_c_header : ne pas éditer. */",
             "#ifndef PCG_MODEL_DATA_H", "#define PCG_MODEL_DATA_H", "#include <stdint.h>", "",
             f"#define PCG_N_CONV {len(q.convs)}", f"#define PCG_IN_H {q.input_shape[0]}",
             f"#define PCG_IN_W {q.input_shape[1]}", f"#define PCG_PEAK_RAM {q.peak_ram_bytes()}",
             *[f"#define {k} {v}" for k, v in (defines or {}).items()],
             f"static const float PCG_IN_SCALE = {q.in_scale!r}f;", f"static const int32_t PCG_IN_ZP = {q.in_zp};", ""]

    def arr(ctype: str, name: str, values) -> str:
        vals = ", ".join(str(int(v)) if "int" in ctype else f"{float(v)!r}f" for v in np.ravel(values))
        return f"static const {ctype} {name}[{np.size(values)}] = {{{vals}}};"

    for i, c in enumerate(q.convs):
        lines += [arr("int8_t", f"conv{i}_w", c.weight), arr("int32_t", f"conv{i}_b", c.bias),
                  arr("int32_t", f"conv{i}_m0", c.m0), arr("int8_t", f"conv{i}_shift", c.shift)]
    lines.append("")
    lines.append("static const pcg_conv_t PCG_CONVS[PCG_N_CONV] = {")
    for i, c in enumerate(q.convs):
        o, ig, kh, kw = c.weight.shape
        lines.append(f"  {{conv{i}_w, conv{i}_b, conv{i}_m0, conv{i}_shift, {ig * c.groups}, {o}, {kh}, {kw}, "
                     f"{c.stride[0]}, {c.stride[1]}, {c.padding}, {c.groups}, {c.in_zp}, {c.out_zp}}},")
    lines += ["};", "", arr("int8_t", "PCG_FC_W", q.fc_weight), f"static const int32_t PCG_FC_B = {q.fc_bias};",
              f"static const float PCG_FC_SCALE = {q.fc_scale!r}f;", f"#define PCG_FC_N {q.fc_weight.size}", ""]
    for name, values in (extra or {}).items():
        lines.append(arr("float", name, np.asarray(values, dtype=np.float32)))
    lines += ["", "#endif", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
