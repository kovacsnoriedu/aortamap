"""Közös segédfüggvények: logging, geometria-ellenőrzés, run-könyvtárak.

Ezek a függvények nem az eredeti notebookokból származnak — a stabilitási
követelmények (spec 12. pont) és a reprodukálhatóság (spec 11. pont) miatt
készültek.
"""

from __future__ import annotations

import json
import logging
import platform
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

try:
    import SimpleITK as sitk
except ImportError as exc:  # pragma: no cover
    raise ImportError("A SimpleITK szükséges. Telepítsd: pip install SimpleITK") from exc


# ----------------------------------------------------------------------------
# Logging
# ----------------------------------------------------------------------------
def setup_logging(log_file: Path | None = None, level: int = logging.INFO) -> logging.Logger:
    """Konzol + opcionális fájl logger. Idempotens (nem duplikálja a handlereket)."""
    logger = logging.getLogger("pcct")
    logger.setLevel(level)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%H:%M:%S")

    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    logger.propagate = False
    return logger


# ----------------------------------------------------------------------------
# Geometria
# ----------------------------------------------------------------------------
@dataclass
class Geometry:
    """Egy kép térbeli metaadatai; ez a maszkok kizárólagos referenciája."""

    size: tuple[int, ...]
    spacing: tuple[float, ...]
    origin: tuple[float, ...]
    direction: tuple[float, ...]

    @classmethod
    def from_image(cls, image: "sitk.Image") -> "Geometry":
        return cls(
            size=tuple(image.GetSize()),
            spacing=tuple(image.GetSpacing()),
            origin=tuple(image.GetOrigin()),
            direction=tuple(image.GetDirection()),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "size": list(self.size),
            "spacing": list(self.spacing),
            "origin": list(self.origin),
            "direction": list(self.direction),
        }


def geometries_match(
    a: "sitk.Image | Geometry",
    b: "sitk.Image | Geometry",
    tol: float = 1e-4,
) -> tuple[bool, list[str]]:
    """Két kép/geometria egyezésének ellenőrzése. (ok, hibaüzenetek) párt ad vissza."""
    ga = a if isinstance(a, Geometry) else Geometry.from_image(a)
    gb = b if isinstance(b, Geometry) else Geometry.from_image(b)

    problems: list[str] = []
    if ga.size != gb.size:
        problems.append(f"size eltér: {ga.size} vs {gb.size}")
    if not np.allclose(ga.spacing, gb.spacing, atol=tol):
        problems.append(f"spacing eltér: {ga.spacing} vs {gb.spacing}")
    if not np.allclose(ga.origin, gb.origin, atol=tol):
        problems.append(f"origin eltér: {ga.origin} vs {gb.origin}")
    if not np.allclose(ga.direction, gb.direction, atol=tol):
        problems.append(f"direction eltér: {ga.direction} vs {gb.direction}")
    return (len(problems) == 0, problems)


def assert_geometry_matches(reference: "sitk.Image", other: "sitk.Image", name: str = "kép") -> None:
    """RuntimeError-t dob, ha a geometria nem egyezik a referenciával."""
    ok, problems = geometries_match(reference, other)
    if not ok:
        raise RuntimeError(f"Geometria-eltérés ({name}):\n  " + "\n  ".join(problems))


def copy_geometry(reference: "sitk.Image", target: "sitk.Image") -> "sitk.Image":
    """A referencia térbeli metaadatait másolja a célképre (in-place is)."""
    if reference.GetSize() != target.GetSize():
        raise RuntimeError(f"copy_geometry: méret eltér {reference.GetSize()} vs {target.GetSize()}")
    target.CopyInformation(reference)
    return target


def radius_mm_to_px(radius_mm: float, spacing_xy: tuple[float, float]) -> int:
    """Fizikai sugár (mm) → pixel sugár az in-plane spacing alapján (min. 1)."""
    mean_sp = (float(spacing_xy[0]) + float(spacing_xy[1])) / 2.0
    if mean_sp <= 0:
        return max(1, int(round(radius_mm)))
    return max(1, int(round(radius_mm / mean_sp)))


def has_nan_or_inf(image: "sitk.Image") -> bool:
    arr = sitk.GetArrayFromImage(image)
    if not np.issubdtype(arr.dtype, np.floating):
        return False
    return bool(np.isnan(arr).any() or np.isinf(arr).any())


# ----------------------------------------------------------------------------
# Run-könyvtár és környezet-rögzítés (spec 11.)
# ----------------------------------------------------------------------------
def make_run_dir(base_output_dir: Path, patient_id: str, timestamp: str | None = None) -> Path:
    """outputs/<patient_id>/<YYYY-MM-DD_HHMMSS>/ könyvtárat hoz létre."""
    ts = timestamp or datetime.now().strftime("%Y-%m-%d_%H%M%S")
    run_dir = Path(base_output_dir) / patient_id / ts
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def collect_environment() -> dict[str, Any]:
    """Python- és csomagverziók rögzítése a reprodukálhatósághoz."""
    versions: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "SimpleITK": sitk.Version_VersionString(),
    }
    for mod in ("numpy", "scipy", "skimage", "pydicom", "nrrd", "totalsegmentator"):
        try:
            m = __import__(mod)
            versions[mod] = getattr(m, "__version__", "ismeretlen")
        except Exception:
            versions[mod] = None
    return versions


def write_json(path: Path, data: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)
