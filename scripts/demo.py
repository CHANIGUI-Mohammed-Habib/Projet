"""Démonstration : un fichier .wav -> probabilité par fenêtre et décision, avec le modèle int8 déployé.

Usage : python scripts/demo.py chemin/vers/enregistrement.wav [--model results/artifacts/main/student_int8.pkl] [--plot]

Le calcul suit exactement la chaîne embarquée : prétraitement, fenêtres de 3 s (pas 1,5 s),
log-mel, moteur int8 entier, moyenne des probabilités, comparaison au seuil choisi sur la validation.
"""
from __future__ import annotations

import argparse
import pickle
import time

import numpy as np

from pcg.data import read_wav
from pcg.features import LogMel
from pcg.preprocessing import make_windows, preprocess


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("wav")
    ap.add_argument("--model", default="results/artifacts/main/student_int8.pkl")
    ap.add_argument("--plot", action="store_true", help="affiche signal, log-mel et probabilités par fenêtre")
    args = ap.parse_args()

    with open(args.model, "rb") as f:
        bundle = pickle.load(f)
    q, thr = bundle["model"], bundle["threshold"]
    lm = LogMel()

    t0 = time.perf_counter()
    x, fs = read_wav(args.wav)
    y = preprocess(x, fs)
    windows = make_windows(y, win=3000, hop=1500)
    feats = np.stack([lm.normalise(lm(w)) for w in windows])[:, None]
    probs = q.predict(feats)
    score = float(probs.mean())
    elapsed = 1000 * (time.perf_counter() - t0)

    print(f"Enregistrement : {args.wav} ({len(x) / fs:.1f} s à {fs} Hz, {len(windows)} fenêtres)")
    for i, p in enumerate(probs):
        print(f"  fenêtre {i:2d} [{1.5 * i:5.1f} s - {1.5 * i + 3:5.1f} s]  P(anormal) = {p:.3f}  {'#' * int(round(20 * p))}")
    verdict = "ANORMAL : orienter vers un cardiologue" if score >= thr else "NORMAL"
    print(f"Score {score:.3f} (seuil {thr:.3f}) -> {verdict}   [{elapsed:.0f} ms sur ce PC]")

    if args.plot:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(3, 1, figsize=(10, 7), sharex=False)
        t = np.arange(len(y)) / 1000
        ax[0].plot(t, y, lw=0.4)
        ax[0].set(title="PCG prétraité (1 kHz, 25-400 Hz)", xlabel="temps (s)")
        ax[1].imshow(lm(y), aspect="auto", origin="lower", extent=[0, t[-1], 0, 32])
        ax[1].set(title="log-mel (32 bandes)", xlabel="temps (s)", ylabel="bande Mel")
        ax[2].bar(1.5 * np.arange(len(probs)) + 1.5, probs, width=1.2)
        ax[2].axhline(thr, color="k", ls="--", lw=1, label=f"seuil {thr:.2f}")
        ax[2].set(ylim=(0, 1), title="P(anormal) par fenêtre", xlabel="centre de la fenêtre (s)")
        ax[2].legend()
        fig.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()
