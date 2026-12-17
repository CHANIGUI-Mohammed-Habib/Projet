"""Entraînement, distillation et évaluation au niveau enregistrement."""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from .features import LogMel
from .metrics import aggregate_by_record, best_threshold, challenge_scores

WINDOW_FRAMES = 184  # 3 s de signal (ADR-0002)
HOP_FRAMES = 94  # ~1,5 s
KD_GRID = 8  # pas (en trames, 128 ms) du cache des logits de l'enseignant


def load_logmel(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


class WindowDataset(Dataset):
    """Fenêtres de 184 trames tirées des log-mel d'enregistrements entiers.

    En entraînement, chaque fenêtre est décalée au hasard d'au plus un pas
    (augmentation par translation temporelle) et reçoit un masque de bandes
    fréquentielles optionnel (SpecAugment simplifié).
    """

    def __init__(self, specs: dict[str, np.ndarray], records: pd.DataFrame, train: bool = False,
                 freq_mask: int = 0, seed: int = 0, teacher_logits: dict[str, np.ndarray] | None = None):
        self.specs, self.train, self.freq_mask = specs, train, freq_mask
        # Logits de l'enseignant pré-calculés tous les KD_GRID trames (voir teacher_logit_cache).
        self.teacher_logits = teacher_logits
        self.rng = np.random.default_rng(seed)
        self.items: list[tuple[str, int, int]] = []  # (record_id, start_frame, label)
        for rid, label in zip(records["record_id"], records["label"]):
            n = specs[rid].shape[1]
            starts = range(0, max(n - WINDOW_FRAMES, 0) + 1, HOP_FRAMES)
            self.items += [(rid, s, int(label)) for s in starts]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        rid, start, label = self.items[i]
        spec = self.specs[rid].astype(np.float32)
        n = spec.shape[1]
        if n < WINDOW_FRAMES:  # enregistrement trop court : bouclage (cf. make_windows)
            spec = np.tile(spec, (1, int(np.ceil(WINDOW_FRAMES / n))))
            n = spec.shape[1]
        if self.train:
            start = int(np.clip(start + self.rng.integers(-HOP_FRAMES // 2, HOP_FRAMES // 2 + 1), 0, n - WINDOW_FRAMES))
            if self.teacher_logits is not None:
                start -= start % KD_GRID  # aligné sur la grille du cache de l'enseignant
        w = LogMel.normalise(spec[:, start : start + WINDOW_FRAMES])
        if self.train and self.freq_mask:
            width = self.rng.integers(0, self.freq_mask + 1)
            f0 = self.rng.integers(0, w.shape[0] - width + 1)
            w[f0 : f0 + width] = 0.0
        t = float(self.teacher_logits[rid][min(start // KD_GRID, len(self.teacher_logits[rid]) - 1)]) if self.teacher_logits is not None else float("nan")
        return torch.from_numpy(w)[None], torch.tensor(label, dtype=torch.float32), i, torch.tensor(t)


@dataclass
class TrainConfig:
    epochs: int = 40
    batch_size: int = 64
    lr: float = 3e-3
    weight_decay: float = 1e-3
    patience: int = 10
    freq_mask: int = 4
    kd_alpha: float = 0.0  # 0 = pas de distillation
    kd_temperature: float = 4.0
    seed: int = 0
    num_threads: int = 4


@torch.no_grad()
def predict_windows(model: nn.Module, ds: WindowDataset, batch_size: int = 256) -> np.ndarray:
    model.eval()
    out = np.empty(len(ds), dtype=np.float32)
    for x, _, idx, _ in DataLoader(ds, batch_size=batch_size):
        out[idx.numpy()] = torch.sigmoid(model(x)).numpy()
    return out


def record_scores(model_or_fn, specs, records: pd.DataFrame) -> pd.Series:
    """Score par enregistrement. `model_or_fn` est un nn.Module ou une fonction (batch numpy) -> probabilités."""
    ds = WindowDataset(specs, records, train=False)
    if isinstance(model_or_fn, nn.Module):
        probs = predict_windows(model_or_fn, ds)
    else:
        xs = np.stack([ds[i][0].numpy() for i in range(len(ds))])
        probs = np.concatenate([model_or_fn(xs[i : i + 256]) for i in range(0, len(xs), 256)])
    rec = aggregate_by_record(probs, [it[0] for it in ds.items])
    return pd.Series(rec).reindex(records["record_id"])


def evaluate(scores: pd.Series, records: pd.DataFrame, threshold: float) -> dict[str, float]:
    y = records.set_index("record_id").loc[scores.index, "label"].to_numpy()
    q = records.set_index("record_id").loc[scores.index, "quality"].to_numpy()
    pred = (scores.to_numpy() >= threshold).astype(int)
    res = challenge_scores(y, pred)
    good = challenge_scores(y[q == 1], pred[q == 1])
    res.update({"macc_good_quality": good["macc"], "threshold": float(threshold), "n_records": int(len(y))})
    return res


def _kd_loss(student_logits, teacher_logits, y, alpha, T, pos_weight):
    hard = F.binary_cross_entropy_with_logits(student_logits, y, pos_weight=pos_weight)
    if alpha == 0.0 or teacher_logits is None:
        return hard
    soft_target = torch.sigmoid(teacher_logits / T)
    soft = F.binary_cross_entropy_with_logits(student_logits / T, soft_target) * T * T
    return (1 - alpha) * hard + alpha * soft


@torch.no_grad()
def teacher_logit_cache(teacher: nn.Module, specs, records: pd.DataFrame, batch_size: int = 256,
                        log=print) -> dict[str, np.ndarray]:
    """Logits de l'enseignant pour toutes les fenêtres débutant à un multiple de KD_GRID trames.

    Calculés une seule fois au lieu d'à chaque lot : la distillation coûte alors
    le même temps qu'un entraînement normal de l'élève.
    """
    t0 = time.time()
    teacher.eval()
    items: list[tuple[str, int]] = []
    for rid in records["record_id"]:
        n = specs[rid].shape[1]
        items += [(rid, s) for s in range(0, max(n - WINDOW_FRAMES, 0) + 1, KD_GRID)]
    out = {rid: np.zeros(max(specs[rid].shape[1] - WINDOW_FRAMES, 0) // KD_GRID + 1, dtype=np.float32)
           for rid in records["record_id"]}
    for b in range(0, len(items), batch_size):
        chunk = items[b : b + batch_size]
        xs = []
        for rid, s in chunk:
            spec = specs[rid].astype(np.float32)
            if spec.shape[1] < WINDOW_FRAMES:
                spec = np.tile(spec, (1, int(np.ceil(WINDOW_FRAMES / spec.shape[1]))))
            xs.append(LogMel.normalise(spec[:, s : s + WINDOW_FRAMES]))
        logits = teacher(torch.from_numpy(np.stack(xs))[:, None]).numpy()
        for (rid, s), z in zip(chunk, logits):
            out[rid][s // KD_GRID] = z
    log(f"cache enseignant : {len(items)} fenêtres en {time.time() - t0:.0f} s")
    return out


def train_model(model: nn.Module, specs, train_rec: pd.DataFrame, val_rec: pd.DataFrame, cfg: TrainConfig,
                teacher: nn.Module | None = None, log=print,
                teacher_cache: dict[str, np.ndarray] | None = None) -> tuple[nn.Module, dict]:
    """Entraîne avec arrêt précoce sur le MAcc de validation (niveau enregistrement, seuil optimal)."""
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(cfg.num_threads)
    cache = teacher_cache
    if cache is None and teacher is not None and cfg.kd_alpha > 0:
        cache = teacher_logit_cache(teacher, specs, train_rec, log=log)
    ds = WindowDataset(specs, train_rec, train=True, freq_mask=cfg.freq_mask, seed=cfg.seed, teacher_logits=cache)
    gen = torch.Generator().manual_seed(cfg.seed)
    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True, generator=gen, drop_last=True)
    labels = np.array([it[2] for it in ds.items])
    pos_weight = torch.tensor((labels == 0).sum() / max((labels == 1).sum(), 1), dtype=torch.float32)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=cfg.epochs * len(loader))
    if teacher is not None:
        teacher.eval()

    best = {"val_macc": -1.0}
    best_state, history, stale = None, [], 0
    for epoch in range(cfg.epochs):
        model.train()
        t0, total = time.time(), 0.0
        for x, y, _, t in loader:
            t_logits = t if cache is not None else None
            loss = _kd_loss(model(x), t_logits, y, cfg.kd_alpha, cfg.kd_temperature, pos_weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(y)
        scores = record_scores(model, specs, val_rec)
        thr = best_threshold(val_rec["label"].to_numpy(), scores.to_numpy())
        val = evaluate(scores, val_rec, thr)
        history.append({"epoch": epoch, "loss": total / (len(loader) * cfg.batch_size), **{f"val_{k}": v for k, v in val.items()}})
        log(f"epoch {epoch:02d} loss {history[-1]['loss']:.4f} val MAcc {val['macc']:.4f} "
            f"(Se {val['se']:.3f} Sp {val['sp']:.3f}) {time.time() - t0:.0f}s")
        if val["macc"] > best["val_macc"]:
            best = {"val_macc": val["macc"], "threshold": thr, "epoch": epoch}
            best_state, stale = copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= cfg.patience:
                log(f"arrêt précoce à l'époque {epoch}")
                break
    model.load_state_dict(best_state)
    return model, {**best, "history": history}
