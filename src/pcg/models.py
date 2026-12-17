"""Architectures : un DS-CNN léger (élève) et un CNN classique (enseignant).

Entrée commune : log-mel normalisé de forme (batch, 1, n_mels, n_frames).
Sortie commune : un logit par fenêtre (probabilité « anormal » = sigmoïde du logit).

Le DS-CNN est conçu pour le moteur C de `embedded/` : il n'utilise que
Conv2d, Conv2d depthwise, Conv2d pointwise, BatchNorm (fusionnée à l'export),
ReLU, moyenne globale et une couche dense. Pas de résiduel ni d'attention,
ce qui garde la RAM pic égale à deux tampons d'activation.
"""
from __future__ import annotations

import torch
from torch import nn


def _conv_bn_relu(c_in: int, c_out: int, kernel: int, stride: tuple[int, int], groups: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel, stride=stride, padding=kernel // 2, groups=groups, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


class DSBlock(nn.Sequential):
    """Convolution séparable en profondeur : depthwise 3x3 puis pointwise 1x1 (MobileNet v1)."""

    def __init__(self, c_in: int, c_out: int, stride: tuple[int, int]):
        super().__init__(
            _conv_bn_relu(c_in, c_in, 3, stride, groups=c_in),  # depthwise
            _conv_bn_relu(c_in, c_out, 1, (1, 1)),  # pointwise
        )


class DSCNN(nn.Module):
    """DS-CNN pour fenêtres PCG, inspiré de « Hello Edge » (Zhang et al., 2017).

    `width` fixe le nombre de canaux, `n_blocks` le nombre de blocs séparables.
    Le premier bloc sous-échantillonne en temps et en fréquence ; les suivants
    alternent pour garder un champ réceptif temporel de plus d'un cycle cardiaque.
    """

    def __init__(self, width: int = 24, n_blocks: int = 4, dropout: float = 0.2):
        super().__init__()
        self.width = width
        self.n_blocks = n_blocks
        self.stem = _conv_bn_relu(1, width, 3, (2, 2))
        strides = [(2, 2), (1, 2), (2, 2), (1, 2), (1, 1), (1, 1)]
        self.blocks = nn.Sequential(*[DSBlock(width, width, strides[i % len(strides)]) for i in range(n_blocks)])
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(width, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.blocks(self.stem(x))
        x = self.pool(x).flatten(1)
        return self.fc(self.dropout(x)).squeeze(1)


class TeacherCNN(nn.Module):
    """CNN 2D classique (convolutions pleines, type VGG) servant d'enseignant pour la distillation."""

    def __init__(self, channels: tuple[int, ...] = (16, 32, 64, 128), dropout: float = 0.3):
        super().__init__()
        layers: list[nn.Module] = []
        c_in = 1
        for c in channels:
            layers += [_conv_bn_relu(c_in, c, 3, (1, 1)), _conv_bn_relu(c, c, 3, (1, 1)), nn.MaxPool2d(2)]
            c_in = c
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(c_in, 64), nn.ReLU(inplace=True), nn.Dropout(dropout), nn.Linear(64, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.pool(self.features(x)).flatten(1)).squeeze(1)


def build_model(name: str, **kwargs) -> nn.Module:
    """Fabrique par nom, utilisée par les scripts et les fichiers de configuration."""
    registry = {"dscnn": DSCNN, "teacher": TeacherCNN}
    if name not in registry:
        raise ValueError(f"Modèle inconnu : {name!r} (attendu : {sorted(registry)})")
    return registry[name](**kwargs)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def load_checkpoint(path) -> nn.Module:
    """Recharge un modèle sauvegardé par scripts/train.py (nom, hyperparamètres et poids)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(ckpt["model"], **ckpt["model_kwargs"])
    model.load_state_dict(ckpt["state_dict"])
    return model.eval()
