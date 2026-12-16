"""Futasi kornyezet a csomagolt (PyInstaller) es a forraskodbol futtatott alkalmazashoz - NINCS beegetett fejlesztoi utvonal.

  DATA_ROOT  : az iras-olvashato felhasznaloi mappa (alap: <Dokumentumok>/AortaLongitudinal; felulirhato: AORTA_APP_HOME kornyezeti valtozo)
  RESULTS    : DATA_ROOT/results   (Stage 2 run-ok, a GUI-bol generalt predikciok, manual_gt)
  MODELS_DIR : a mellekelt modell-run mappa (config.json + best_model.pt); felulirhato: AORTA_MODEL_RUN
  cli_cmd()  : a torch-os alfolyamat parancsa (csomagolt valtozatban az exe sajat magat hivja '--cli <modul>' modban)
"""
from __future__ import annotations
import os
import sys
from pathlib import Path

FROZEN = bool(getattr(sys, "frozen", False))
EXE_DIR = Path(sys.executable).resolve().parent if FROZEN else Path(__file__).resolve().parent
SRC_DIR = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))


def _data_root() -> Path:
    env = os.environ.get("AORTA_APP_HOME")
    root = Path(env) if env else Path.home() / "Documents" / "AortaLongitudinal"
    try:
        root.mkdir(parents=True, exist_ok=True)
    except OSError:
        root = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "AortaLongitudinal"
        root.mkdir(parents=True, exist_ok=True)
    return root


DATA_ROOT = _data_root()
RESULTS = DATA_ROOT / "results"
STRAIGHTENING = DATA_ROOT / "straightening"
for _d in (RESULTS, STRAIGHTENING):
    _d.mkdir(parents=True, exist_ok=True)


def _models_dir() -> str:
    env = os.environ.get("AORTA_MODEL_RUN")
    if env:
        return env
    for base in (EXE_DIR / "models", EXE_DIR.parent / "models", EXE_DIR / "_internal" / "models"):
        cand = base / "run_20260811_232257"
        if (cand / "best_model.pt").exists():
            return str(cand)
    return str(EXE_DIR / "models" / "run_20260811_232257")


MODELS_DIR = _models_dir()


def inference_available() -> bool:
    """Csomagolt valtozatban a torch benne van az exe-ben; forraskodbol a jelenlegi interpreter importalni tudja-e a torch-ot."""
    if FROZEN:
        return True
    try:
        import importlib.util
        return importlib.util.find_spec("torch") is not None
    except Exception:
        return False


def cli_cmd(module: str, args: list[str]) -> list[str]:
    if FROZEN:
        return [sys.executable, "--cli", module, *args]
    return [sys.executable, str(Path(__file__).resolve().parent / "longitudinal" / f"{module}.py"), *args]
