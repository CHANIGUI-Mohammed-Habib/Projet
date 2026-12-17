"""Export vers la cible C et pilotage du banc de test hôte (`embedded/host_test.c`)."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

from .features import LogMel
from .int8_engine import QuantizedDSCNN, write_c_header
from .preprocessing import bandpass_sos

EMBEDDED_DIR = Path(__file__).resolve().parents[2] / "embedded"
MSYS_GCC = Path.home() / "msys64" / "ucrt64" / "bin" / "gcc.exe"


def export_embedded(q: QuantizedDSCNN, out_dir: str | Path) -> Path:
    """Écrit `model_data.h` (réseau + tables du front-end) dans `out_dir`."""
    lm = LogMel()
    sos = bandpass_sos()
    k = np.arange(lm.n_fft // 2)
    return write_c_header(
        q, Path(out_dir) / "model_data.h",
        extra={"PCG_SOS": sos.ravel(), "PCG_HANN": lm.window, "PCG_MEL_FB": lm.filterbank,
               "PCG_TWIDDLE_COS": np.cos(2 * np.pi * k / lm.n_fft), "PCG_TWIDDLE_SIN": np.sin(2 * np.pi * k / lm.n_fft)},
        defines={"PCG_N_SOS": len(sos)},
    )


def find_gcc() -> str | None:
    if MSYS_GCC.exists():
        return str(MSYS_GCC)
    return shutil.which("gcc")


def _env() -> dict[str, str]:
    env = dict(os.environ)
    if MSYS_GCC.exists():  # les DLL d'exécution de gcc doivent être sur le PATH
        env["PATH"] = str(MSYS_GCC.parent) + os.pathsep + env.get("PATH", "")
    return env


def build_host_binary(model_dir: str | Path, opt: str = "-O2") -> Path:
    """Compile le moteur + banc de test hôte avec le `model_data.h` de `model_dir`."""
    model_dir = Path(model_dir)
    exe = model_dir / "host_test.exe"
    cmd = [find_gcc(), "-std=c99", opt, "-Wall", "-Wextra", "-Werror", f"-I{model_dir}", f"-I{EMBEDDED_DIR}",
           str(EMBEDDED_DIR / "pcg_infer.c"), str(EMBEDDED_DIR / "host_test.c"), "-o", str(exe), "-lm"]
    res = subprocess.run(cmd, env=_env(), capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Échec de compilation :\n{res.stderr}")
    return exe


def run_host(exe: str | Path, mode: str, data: np.ndarray, n_out: int) -> np.ndarray:
    """Exécute `host_test <mode> in out` sur `data` (int8 pour `net`, float32 sinon) et renvoie les float32 produits."""
    exe = Path(exe)
    src, dst = exe.parent / f"{mode}_in.bin", exe.parent / f"{mode}_out.bin"
    np.ascontiguousarray(data, dtype=np.int8 if mode == "net" else np.float32).tofile(src)
    subprocess.run([str(exe), mode, str(src), str(dst)], check=True, env=_env(), capture_output=True, text=True)
    out = np.fromfile(dst, dtype=np.float32)
    if out.size != n_out:
        raise RuntimeError(f"{mode} : {out.size} valeurs reçues, {n_out} attendues")
    return out


def run_host_command(exe: str | Path, *args: str) -> str:
    """Lance `host_test` (modes `bench`, `info`) et renvoie sa sortie texte."""
    return subprocess.run([str(exe), *args], check=True, env=_env(), capture_output=True, text=True).stdout
