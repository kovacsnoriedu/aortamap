"""Utófeldolgozás: kombinált labelmap + 3D konzisztencia-ellenőrzés.

A kombinált labelmap az eredeti CT geometriáját örökli. A 3D konzisztencia-
ellenőrzés (spec 4.) a gyanús szeleteket JELÖLI, nem törli — az anatómiailag
valós elágazások/aortaív megőrzése érdekében.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from skimage.measure import label

logger = logging.getLogger("pcct")


def build_labelmap(
    lumen: np.ndarray, wall: np.ndarray, plaque: np.ndarray | None = None, labels: dict[str, int] | None = None
) -> np.ndarray:
    """Kombinált egész labelmap: 0 háttér, 1 lumen, 2 fal, (3 plakk).

    Prioritás: fal → lumen → plakk (a lumen felülírja a falat az átfedésnél,
    a plakk mindent). A fal alapból már nem tartalmazza a lument.
    """
    labels = labels or {"background": 0, "lumen": 1, "wall": 2, "plaque": 3}
    out = np.zeros_like(lumen, dtype=np.uint8)
    out[wall > 0] = labels["wall"]
    out[lumen > 0] = labels["lumen"]
    if plaque is not None:
        out[plaque > 0] = labels["plaque"]
    return out


@dataclass
class SliceMetrics:
    z: int
    area_px: int
    n_components: int
    centroid: tuple[float, float] | None


@dataclass
class ConsistencyReport:
    per_slice: list[dict[str, Any]] = field(default_factory=list)
    suspicious_slices: list[int] = field(default_factory=list)
    reasons: dict[int, list[str]] = field(default_factory=dict)


def _slice_metrics(mask2d: np.ndarray) -> SliceMetrics:
    area = int(mask2d.sum())
    if area == 0:
        return SliceMetrics(-1, 0, 0, None)
    labeled = label(mask2d)
    ys, xs = np.where(mask2d)
    return SliceMetrics(-1, area, int(labeled.max()), (float(ys.mean()), float(xs.mean())))


def check_consistency_3d(
    mask_np: np.ndarray, spacing_xy: tuple[float, float], cfg: dict[str, Any]
) -> ConsistencyReport:
    """Szeletek közti 3D konzisztencia — csak JELÖL (spec 4.)."""
    max_jump = float(cfg.get("max_area_jump_ratio", 2.5))
    max_shift_mm = float(cfg.get("max_centroid_shift_mm", 8.0))
    mean_sp = (spacing_xy[0] + spacing_xy[1]) / 2.0

    report = ConsistencyReport()
    metrics: list[SliceMetrics] = []
    for z in range(mask_np.shape[0]):
        m = _slice_metrics(mask_np[z] > 0)
        m.z = z
        metrics.append(m)
        report.per_slice.append(
            {
                "z": z,
                "area_px": m.area_px,
                "n_components": m.n_components,
                "centroid_y": m.centroid[0] if m.centroid else None,
                "centroid_x": m.centroid[1] if m.centroid else None,
            }
        )

    def flag(z: int, reason: str) -> None:
        report.reasons.setdefault(z, []).append(reason)

    nonempty = [m for m in metrics if m.area_px > 0]
    if nonempty:
        first_z, last_z = nonempty[0].z, nonempty[-1].z
        typical = np.median([m.n_components for m in nonempty])
        for prev, cur in zip(metrics[:-1], metrics[1:]):
            # hirtelen terület-ugrás (mindkét szeleten van maszk)
            if prev.area_px > 0 and cur.area_px > 0:
                ratio = max(cur.area_px, prev.area_px) / max(1, min(cur.area_px, prev.area_px))
                if ratio > max_jump:
                    flag(cur.z, f"terület-ugrás ×{ratio:.1f}")
                if prev.centroid and cur.centroid:
                    dy = (cur.centroid[0] - prev.centroid[0]) * mean_sp
                    dx = (cur.centroid[1] - prev.centroid[1]) * mean_sp
                    shift = float(np.hypot(dy, dx))
                    if shift > max_shift_mm:
                        flag(cur.z, f"centroid elmozdulás {shift:.1f}mm")
            # eltűnik–újramegjelenik a belső tartományon belül
            if first_z < cur.z < last_z and cur.area_px == 0 and prev.area_px > 0:
                flag(cur.z, "maszk eltűnik a tartományon belül")
        for m in nonempty:
            if m.n_components > max(2, typical + 2):
                flag(m.z, f"szokatlan komponensszám ({m.n_components})")

    report.suspicious_slices = sorted(report.reasons.keys())
    if report.suspicious_slices:
        logger.info("3D konzisztencia: %d gyanús szelet jelölve (nem törölve).", len(report.suspicious_slices))
    return report


def _areas(mask: np.ndarray) -> np.ndarray:
    return (mask > 0).reshape(mask.shape[0], -1).sum(axis=1).astype(float)


def _local_median(arr: np.ndarray, z: int, half: int, present: np.ndarray) -> float:
    lo, hi = max(0, z - half), min(len(arr), z + half + 1)
    window = [arr[i] for i in range(lo, hi) if i != z and present[i]]
    return float(np.median(window)) if window else 0.0


def slice_quality_flags(
    lumen: np.ndarray, wall: np.ndarray, plaque: np.ndarray | None, spacing_xy: tuple[float, float], cfg: dict[str, Any]
) -> dict[str, Any]:
    """Szeletszintű minőségi jelölések (spec: bővített QC).

    Jelöli: lumen-összeesés/hiányosság, fal-alulszegmentálás, sok plakk/meszesedés,
    váratlanul túl kicsi külső kontúr — a szomszédos szeletekhez viszonyítva.
    """
    half = int(cfg.get("neighbor_window", 3))
    collapse_r = float(cfg.get("lumen_collapse_ratio", 0.5))
    underseg_r = float(cfg.get("wall_underseg_ratio", 0.5))
    outer_r = float(cfg.get("outer_small_ratio", 0.6))
    plaque_frac = float(cfg.get("heavy_plaque_frac", 0.15))
    px_area = float(spacing_xy[0]) * float(spacing_xy[1])

    lumen_a = _areas(lumen)
    wall_a = _areas(wall)
    plaque_a = _areas(plaque) if plaque is not None else np.zeros_like(lumen_a)
    inner = (lumen > 0) | (plaque > 0 if plaque is not None else False)
    outer = inner | (wall > 0)
    outer_a = _areas(outer)
    present = lumen_a > 0

    reasons: dict[int, list[str]] = {}
    per_slice: list[dict[str, Any]] = []

    def add(z, r):
        reasons.setdefault(int(z), []).append(r)

    for z in range(len(lumen_a)):
        if not present[z]:
            continue
        lmed = _local_median(lumen_a, z, half, present)
        wmed = _local_median(wall_a, z, half, present)
        omed = _local_median(outer_a, z, half, present)

        if lmed > 0 and lumen_a[z] < collapse_r * lmed:
            add(z, f"lumen-összeesés ({int(lumen_a[z])} vs med {int(lmed)})")
        if wmed > 0 and wall_a[z] < underseg_r * wmed:
            add(z, f"fal alulszegmentált ({int(wall_a[z])} vs med {int(wmed)})")
        if lumen_a[z] > 0 and plaque_a[z] > plaque_frac * lumen_a[z]:
            add(z, f"sok plakk/meszesedés ({round(plaque_a[z] * px_area, 1)} mm²)")
        if omed > 0 and outer_a[z] < outer_r * omed:
            add(z, f"külső kontúr túl kicsi ({int(outer_a[z])} vs med {int(omed)})")

        per_slice.append(
            {
                "z": z,
                "lumen_area_mm2": round(lumen_a[z] * px_area, 2),
                "wall_area_mm2": round(wall_a[z] * px_area, 2),
                "plaque_area_mm2": round(plaque_a[z] * px_area, 2),
                "outer_area_mm2": round(outer_a[z] * px_area, 2),
                "flags": ";".join(reasons.get(z, [])),
            }
        )

    return {"reasons": reasons, "flagged": sorted(reasons.keys()), "per_slice": per_slice}
