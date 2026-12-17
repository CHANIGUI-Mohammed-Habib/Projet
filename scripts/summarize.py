"""Étape 4 : agrège les résultats en tableaux (Markdown + LaTeX) et en figures.

Usage : python scripts/summarize.py [--compression main]
Entrées  : results/runs/*.json, results/compression/<nom>.json, results/artifacts/<nom>/
Sorties  : results/RESULTS.md, paper/tables/*.tex, results/figures/*.pdf|png
"""
from __future__ import annotations

import argparse
import json
import pickle
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pcg.metrics import bootstrap_macc_ci, challenge_scores  # noqa: E402
from pcg.models import load_checkpoint  # noqa: E402
from pcg.training import load_logmel, record_scores  # noqa: E402

# Palette validée (skill dataviz, 3 premiers créneaux catégoriels, fond clair) et encres de texte.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
RUNS, FIG, TAB = Path("results/runs"), Path("results/figures"), Path("paper/tables")

plt.rcParams.update({
    "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
})


def pretty_run(name: str) -> str:
    """dscnn_w24_b4_kd_s1 -> « DS-CNN + KD, graine 1 » ; teacher_s0 -> « Enseignant, graine 0 »."""
    import re as _re
    m = _re.match(r"(teacher|dscnn_w\d+_b\d+)(_kd)?_s(\d+)$", name)
    if not m:
        return name
    base = "Enseignant" if m[1] == "teacher" else "DS-CNN"
    return f"{base}{' + KD' if m[2] else ''}, graine {m[3]}"


def load_runs() -> dict[str, dict]:
    return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(RUNS.glob("*.json"))}


def fmt(x, d=3):
    return "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def pm(values, d=3):
    v = np.asarray(values, dtype=float)
    return fmt(v.mean(), d) if len(v) == 1 else f"{v.mean():.{d}f} ± {v.std(ddof=1):.{d}f}"


def seeds(runs, prefix):
    return [r for k, r in runs.items() if k.startswith(prefix) and k[len(prefix):].lstrip("_s").isdigit()]


def to_latex(df: pd.DataFrame, path: Path, caption: str, label: str, colfmt: str | None = None, wide=False) -> None:
    body = df.to_latex(index=False, escape=False, column_format=colfmt or "l" + "r" * (len(df.columns) - 1))
    body = body.replace("±", r"$\pm$").replace("%", r"\%")
    body = re.sub(r"(\d)\.(\d)", r"\1{,}\2", body)  # virgule décimale française
    env = "table*" if wide else "table"
    tex = (f"\\begin{{{env}}}[t]\n\\centering\n\\caption{{{caption}}}\n\\label{{{label}}}\n\\footnotesize\n"
           f"\\setlength{{\\tabcolsep}}{{3pt}}\n{body}\\end{{{env}}}\n")
    path.write_text(tex, encoding="utf-8")


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------------------

def table_models(runs) -> pd.DataFrame:
    rows = []
    for key, label in [("classical_logreg", "Caract. manuelles + rég. logistique"),
                       ("classical_random_forest", "Caract. manuelles + forêt aléatoire")]:
        if key in runs:
            r = runs[key]
            rows.append({"Modèle": label, "Params": "--", "Flash fp32": f"{r['model_bytes_pickle'] / 1024:.0f} Ko*",
                         "MACs": "--", "MAcc test": fmt(r["test"]["macc"]), "Se": fmt(r["test"]["se"]),
                         "Sp": fmt(r["test"]["sp"]), "MAcc (qualité)": fmt(r["test"]["macc_good_quality"])})
    groups = [("teacher", "Enseignant CNN (fp32)"), ("dscnn_w24_b4", "DS-CNN $C{=}24,B{=}4$ (fp32)"),
              ("dscnn_w24_b4_kd", "DS-CNN + distillation (fp32)")]
    for prefix, label in groups:
        rs = seeds(runs, prefix)
        if not rs:
            continue
        fp = rs[0]["footprint_fp32"]
        rows.append({"Modèle": label + (f" [{len(rs)} graines]" if len(rs) > 1 else ""),
                     "Params": f"{fp['params']:,}".replace(",", " "), "Flash fp32": f"{fp['flash_bytes'] / 1024:.1f} Ko",
                     "MACs": f"{fp['macs'] / 1e6:.2f} M", "MAcc test": pm([r["test"]["macc"] for r in rs]),
                     "Se": pm([r["test"]["se"] for r in rs]), "Sp": pm([r["test"]["sp"] for r in rs]),
                     "MAcc (qualité)": pm([r["test"]["macc_good_quality"] for r in rs])})
    return pd.DataFrame(rows)


def table_ablation(runs) -> pd.DataFrame:
    rows = []
    for k, r in runs.items():
        if k.startswith("dscnn_w") and k.endswith("_s0"):
            kw = r["model_kwargs"]
            rows.append({"$C$": kw["width"], "$B$": kw["n_blocks"], "KD": "oui" if r["kd_alpha"] > 0 else "non",
                         "Params": r["footprint_fp32"]["params"], "MACs (M)": f"{r['footprint_fp32']['macs'] / 1e6:.2f}",
                         "MAcc val": fmt(r["val"]["macc"]), "MAcc test": fmt(r["test"]["macc"])})
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["KD", "$B$", "$C$"]).reset_index(drop=True)


NAMES = {
    "teacher_fp32": "Enseignant fp32", "teacher_int8_onnx": "Enseignant int8 (ONNX RT)",
    "student_fp32": "Élève fp32", "student_int8_ptq": "Élève int8 entier (moteur C)",
    "student_int8_onnx": "Élève int8 (ONNX RT)",
}


def variant_name(v: str) -> str:
    if v in NAMES:
        return NAMES[v]
    if v.startswith("teacher_lowrank_"):
        return f"Enseignant faible rang $\\rho$={v.split('_')[-1]}"
    if v.startswith("student_lowrank_"):
        return f"Élève faible rang $\\rho$={v.split('_')[-1]}"
    if v.startswith("student_pruned_"):
        parts = v.split("_")
        s = f"Élève élagué {int(float(parts[2]) * 100)} %"
        return s + (" + int8" if v.endswith("int8") else "")
    return v


def table_compression(comp) -> pd.DataFrame:
    ref = next(c for c in comp if c["variant"] == "student_fp32")["test"]["macc"]
    rows = []
    for c in comp:
        sparse = "sparsity" in c and c["sparsity"] > 0
        flash = c["sparse_flash_bytes"] if sparse else c["flash_bytes"]
        rows.append({"Variante": variant_name(c["variant"]), "Params non nuls": c["nonzero_params"],
                     "Flash": f"{flash / 1024:.2f} Ko" if flash < 100 * 1024 else f"{flash / 1024:.0f} Ko",
                     "RAM act.": f"{c['peak_activation_bytes'] / 1024:.1f} Ko", "MACs (M)": f"{c['macs'] / 1e6:.2f}",
                     "MAcc test": fmt(c["test"]["macc"]),
                     "$\\Delta$ vs élève": f"{c['test']['macc'] - ref:+.3f}" if c["variant"].startswith("student") else "",
                     "Se": fmt(c["test"]["se"]), "Sp": fmt(c["test"]["sp"])})
    return pd.DataFrame(rows)


def per_database(bundle_path: Path) -> pd.DataFrame:
    with open(bundle_path, "rb") as f:
        b = pickle.load(f)
    index = pd.read_csv("data/splits.csv")
    test = index[index["split"] == "test"].reset_index(drop=True)
    specs = load_logmel("data/processed/logmel.npz")
    scores = record_scores(b["model"].predict, specs, test)
    test = test.assign(pred=(scores.to_numpy() >= b["threshold"]).astype(int))
    rows = []
    for db, g in test.groupby("database"):
        s = challenge_scores(g["label"], g["pred"])
        rows.append({"Base": db, "N": len(g), "Anormaux": int(g["label"].sum()), "Se": fmt(s["se"]), "Sp": fmt(s["sp"]),
                     "MAcc": fmt(s["macc"])})
    s = challenge_scores(test["label"], test["pred"])
    rows.append({"Base": "toutes", "N": len(test), "Anormaux": int(test["label"].sum()), "Se": fmt(s["se"]),
                 "Sp": fmt(s["sp"]), "MAcc": fmt(s["macc"])})
    return pd.DataFrame(rows)


def table_uncertainty(runs, bundle_path: Path | None) -> pd.DataFrame:
    """AUC (sans seuil) et IC 95 % bootstrap du MAcc test, recalculés à partir des checkpoints."""
    from sklearn.metrics import roc_auc_score

    index = pd.read_csv("data/splits.csv")
    test = index[index["split"] == "test"].reset_index(drop=True)
    specs = load_logmel("data/processed/logmel.npz")
    y = test["label"].to_numpy()
    rows = []
    entries = [(k, r) for k, r in runs.items() if k.startswith(("teacher", "dscnn_w24_b4_s", "dscnn_w24_b4_kd_s"))]
    for name, r in sorted(entries):
        ckpt = Path("results/checkpoints") / f"{name}.pt"
        if not ckpt.exists():
            continue
        sc = record_scores(load_checkpoint(ckpt), specs, test).to_numpy()
        rows.append((name, sc, r["threshold"]))
    if bundle_path is not None and bundle_path.exists():
        with open(bundle_path, "rb") as f:
            b = pickle.load(f)
        rows.append(("int8 déployé (moteur C)", record_scores(b["model"].predict, specs, test).to_numpy(), b["threshold"]))
    out = []
    for name, sc, thr in rows:
        pred = (sc >= thr).astype(int)
        lo, hi = bootstrap_macc_ci(y, pred, n_boot=2000, seed=0)
        out.append({"Modèle": pretty_run(name), "AUC test": fmt(roc_auc_score(y, sc)),
                    "MAcc test": fmt(challenge_scores(y, pred)["macc"]), "IC 95 %": f"[{lo:.3f} ; {hi:.3f}]"})
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------------------------------------------

def fig_pareto(comp, runs):
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    groups = {"Enseignant (CNN)": ([], BLUE, "s"), "Élève DS-CNN": ([], ORANGE, "o"), "Caract. manuelles": ([], AQUA, "D")}
    for c in comp:
        sparse = c.get("sparsity", 0) > 0
        flash = (c["sparse_flash_bytes"] if sparse else c["flash_bytes"]) / 1024
        g = "Enseignant (CNN)" if c["variant"].startswith("teacher") else "Élève DS-CNN"
        groups[g][0].append((flash, c["test"]["macc"], c["variant"]))
    for k in ("classical_logreg", "classical_random_forest"):
        if k in runs:
            groups["Caract. manuelles"][0].append((runs[k]["model_bytes_pickle"] / 1024, runs[k]["test"]["macc"], k))
    y_min = 0.80  # les variantes effondrées (élagage 90 %) sont signalées en bas du cadre
    for name, (pts, color, marker) in groups.items():
        inside = [p for p in pts if p[1] >= y_min]
        if inside:
            x, y, _ = zip(*inside)
            ax.scatter(x, y, s=22, color=color, marker=marker, label=name, edgecolor="white", linewidth=0.8, zorder=3)
        for x, y, v in pts:
            if y < y_min:
                ax.scatter([x], [y_min + 0.003], s=22, color=color, marker="v", edgecolor="white", linewidth=0.8, zorder=3)
    labels = {"teacher_fp32": ("Enseignant fp32", (0, 6), "center"),
              "student_int8_ptq": ("Élève int8 (moteur C)", (0, -13), "center"),
              "classical_random_forest": ("Forêt aléatoire", (-6, -11), "right")}
    for pts, _, _ in groups.values():
        for x, y, v in pts:
            if v in labels:
                txt, off, ha = labels[v]
                ax.annotate(txt, (x, y), textcoords="offset points", xytext=off, ha=ha, fontsize=6.5, color=INK)
    ax.axhline(0.8602, color=INK2, lw=0.8, ls="--", zorder=1)
    ax.text(22, 0.8612, "Potes et al. 2016 (test caché)", fontsize=6, color=INK2, va="bottom", ha="left")
    collapsed = sorted((c["test"]["macc"] for c in comp if c["test"]["macc"] < y_min), reverse=True)
    if collapsed:
        txt = " / ".join(f"{v:.2f}".replace(".", ",") for v in collapsed)
        ax.text(1.05, y_min + 0.008, f"élagage 90 % : MAcc {txt}", fontsize=6, color=INK2)
    ax.set_xscale("log")
    ax.set_ylim(y_min - 0.002, 0.895)
    ax.set(xlabel="Taille du modèle en mémoire (Ko, échelle log)", ylabel="MAcc test")
    ax.legend(fontsize=6.5, loc="lower right")
    save(fig, "pareto_flash_macc")


def fig_pruning(comp):
    pts32 = sorted((c["sparsity"], c["test"]["macc"]) for c in comp if c["variant"].startswith("student_pruned") and not c["variant"].endswith("int8"))
    pts8 = sorted((c["sparsity"], c["test"]["macc"]) for c in comp if c["variant"].startswith("student_pruned") and c["variant"].endswith("int8"))
    base = next(c for c in comp if c["variant"] == "student_fp32")["test"]["macc"]
    base8 = next(c for c in comp if c["variant"] == "student_int8_ptq")["test"]["macc"]
    if not pts32:
        return
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    for pts, b, color, label in ((pts32, base, BLUE, "fp32"), (pts8, base8, ORANGE, "int8")):
        x, y = zip(*([(0.0, b)] + pts))
        ax.plot(np.array(x) * 100, y, color=color, lw=2, marker="o", ms=4, mec="white", mew=0.8)
        ax.annotate(label, (x[-1] * 100, y[-1]), textcoords="offset points", xytext=(5, 0), color=INK, fontsize=7, va="center")
    ax.set(xlabel="Poids élagués (%)", ylabel="MAcc test", xlim=(-3, 100))
    save(fig, "pruning_curve")


def fig_width(abl, runs):
    d = abl[(abl["KD"] == "non") & (abl["$B$"] == 4)].sort_values("Params")
    if d.empty:
        return
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    ax.plot(d["Params"], d["MAcc test"].astype(float), color=BLUE, lw=2, marker="o", ms=4, mec="white", mew=0.8,
            label="graine 0")
    ref = [r["test"]["macc"] for r in seeds(runs, "dscnn_w24_b4")]
    p24 = d.loc[d["$C$"] == 24, "Params"]
    if len(ref) > 1 and len(p24):
        ax.errorbar([p24.iloc[0]], [np.mean(ref)], yerr=[np.std(ref, ddof=1)], color=ORANGE, marker="D", ms=4,
                    capsize=3, lw=1.2, label=f"C=24, {len(ref)} graines (moy. ± é.-t.)", zorder=4)
    for _, r in d.iterrows():
        ax.annotate(f"C={r['$C$']}", (r["Params"], float(r["MAcc test"])), textcoords="offset points", xytext=(0, -11),
                    ha="center", fontsize=6.5, color=INK)
    ax.set_xscale("log")
    ax.set_ylim(0.82, 0.91)
    ax.set(xlabel="Paramètres (échelle log)", ylabel="MAcc test")
    ax.legend(fontsize=6.5, loc="upper left")
    save(fig, "width_sweep")


def fig_examples():
    from pcg.data import read_wav
    from pcg.features import LogMel
    from pcg.preprocessing import preprocess

    index = pd.read_csv("data/splits.csv")
    ex = {"Normal": index[(index.label == 0) & (index.database == "a") & (index.quality == 1)].iloc[0],
          "Anormal": index[(index.label == 1) & (index.database == "a") & (index.quality == 1)].iloc[3]}
    lm = LogMel()
    fig, axes = plt.subplots(2, 2, figsize=(7, 3.0), gridspec_kw={"height_ratios": [1, 1.2]})
    for j, (name, row) in enumerate(ex.items()):
        x, fs = read_wav(Path("data/raw") / f"training-{row.database}" / f"{row.record_id}.wav")
        y = preprocess(x, fs)[2000:5000]
        axes[0, j].plot(np.arange(3000) / 1000, y, color=BLUE, lw=0.5)
        axes[0, j].set(title=f"{name} ({row.record_id})", xlim=(0, 3), yticks=[])
        axes[0, j].grid(False)
        axes[1, j].imshow(lm.normalise(lm(y)), aspect="auto", origin="lower", extent=[0, 3, 0, 32], cmap="Blues")
        axes[1, j].set(xlabel="temps (s)", ylabel="bande Mel" if j == 0 else "")
        axes[1, j].grid(False)
    fig.tight_layout()
    save(fig, "examples_pcg_logmel")


def fig_training(runs):
    rs = seeds(runs, "dscnn_w24_b4")
    kd = seeds(runs, "dscnn_w24_b4_kd")
    if not rs:
        return
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    for group, color, label in ((rs, BLUE, "DS-CNN"), (kd, ORANGE, "DS-CNN + KD")):
        for i, r in enumerate(group):
            h = pd.DataFrame(r["history"])
            ax.plot(h["epoch"], h["val_macc"], color=color, lw=1.2, alpha=0.9, label=label if i == 0 else None)
    t = seeds(runs, "teacher")
    if t:
        h = pd.DataFrame(t[0]["history"])
        ax.plot(h["epoch"], h["val_macc"], color=AQUA, lw=1.2, label="Enseignant")
    ax.set(xlabel="Époque", ylabel="MAcc validation")
    ax.legend(fontsize=6.5, loc="lower right")
    save(fig, "training_curves")


# ---------------------------------------------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--compression", default="main")
    args = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    runs = load_runs()
    md = ["# Résultats\n", "Généré par `scripts/summarize.py`. Test = 486 enregistrements tenus à l'écart ; "
          "seuil choisi sur la validation. `*` = taille du modèle sérialisé (pickle).\n"]

    models = table_models(runs)
    md += ["## Modèles\n", models.to_markdown(index=False), "\n"]
    to_latex(models, TAB / "models.tex", "Performances sur le test (moyenne $\\pm$ écart-type sur les graines) "
             "et coût. MAcc (qualité) : test restreint aux enregistrements de bonne qualité.", "tab:models", wide=True)

    abl = table_ablation(runs)
    if not abl.empty:
        md += ["## Ablation largeur / profondeur (graine 0)\n", abl.to_markdown(index=False), "\n"]
        to_latex(abl, TAB / "ablation.tex", "Effet de la largeur $C$ et de la profondeur $B$ du DS-CNN (graine 0).",
                 "tab:ablation")
        fig_width(abl, runs)

    comp_path = Path("results/compression") / f"{args.compression}.json"
    if comp_path.exists():
        comp = json.loads(comp_path.read_text(encoding="utf-8"))
        tc = table_compression(comp)
        md += ["## Compression\n", tc.to_markdown(index=False), "\n"]
        to_latex(tc, TAB / "compression.tex", "Compression : empreinte et MAcc test. Flash creuse (bitmap) pour les "
                 "modèles élagués ; RAM act. = plus grande paire de tenseurs entrée/sortie.", "tab:compression", wide=True)
        lat = [{"Variante": variant_name(c["variant"]), "ONNX RT 1 cœur (ms/fenêtre)": fmt(c["onnx_ms_1thread"], 3)}
               for c in comp if "onnx_ms_1thread" in c]
        if lat:
            md += ["## Latence ONNX Runtime (1 thread)\n", pd.DataFrame(lat).to_markdown(index=False), "\n"]
            (Path("results") / "latency_onnx.json").write_text(json.dumps(lat, indent=2), encoding="utf-8")
        fig_pareto(comp, runs)
        fig_pruning(comp)
        bench = Path("results/artifacts") / args.compression / "c" / "host_bench.txt"
        if bench.exists():
            md += ["## Moteur C (hôte)\n", "```", bench.read_text(encoding="utf-8").strip(), "```\n"]
        bundle = Path("results/artifacts") / args.compression / "student_int8.pkl"
        if bundle.exists():
            pdb = per_database(bundle)
            md += ["## Modèle int8 déployé : résultats par base (test)\n", pdb.to_markdown(index=False), "\n"]
            to_latex(pdb, TAB / "per_database.tex", "Modèle int8 déployé : performances par base sur le test.",
                     "tab:perdb")

    unc = table_uncertainty(runs, Path("results/artifacts") / args.compression / "student_int8.pkl")
    if not unc.empty:
        md += ["## Incertitude : AUC et IC 95 % bootstrap du MAcc (test)\n", unc.to_markdown(index=False), "\n"]
        tex = unc.assign(Modèle=unc["Modèle"].str.replace("_", r"\_", regex=False))
        to_latex(tex, TAB / "uncertainty.tex", "AUC et intervalle de confiance à 95 \\% (bootstrap stratifié, 2000 tirages) "
                 "du MAcc test.", "tab:uncertainty")

    fig_examples()
    fig_training(runs)
    Path("results/RESULTS.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
