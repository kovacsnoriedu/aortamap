"""Érfalszegmentálás teljes 3D térfogaton, szeletenként.

EREDET: `Érfalfelimserés_végső_2026_..._kezels_utan.ipynb`, CURRENT cellák:
  - 17. cella: geometriai gyűrű + HU-küszöb, "belső híd", belső maszk kivonása (FŐ logika)
  - 19. cella: két HU-tartományos variáns (opcionális)
  - 21. cella: plakk-tudatos belső maszk (lumen∪plakk)

Bővítés (patológiás / adaptív külső keresés):
  A normál falú szakaszokon a vékony gyűrű baseline megmarad; a kórosan
  megvastagodott régiókban a lumenhatárhoz KAPCSOLÓDÓ, HU-konzisztens szövetet
  kiterjesztjük egy maximális vastagságig — nem feltételezünk fix, vékony falat.

Alapelvek (spec 5.):
  - a NYERS HU-térfogaton fut (NEM CLAHE);
  - a fal korlátozott (max keresési zóna) → nem nőhet korlátlanul;
  - a fal NEM tartalmazza a belső maszkot (lumen∪plakk);
  - a sikertelen/gyanús szeleteket naplózza, per-szelet fallback.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import scipy.ndimage as nd
from scipy.ndimage import binary_fill_holes
from skimage.morphology import closing as morph_closing
from skimage.morphology import dilation as morph_dilation
from skimage.morphology import opening as morph_opening
from skimage.morphology import disk

try:
    from tqdm import tqdm
except Exception:  # pragma: no cover

    def tqdm(x, **k):
        return x


from .utils import radius_mm_to_px

logger = logging.getLogger("pcct")


def _keep_touching(candidate: np.ndarray, reference_border: np.ndarray) -> np.ndarray:
    """A referencia-peremet érintő komponensek (vektorizált, gyors)."""
    labeled, n = nd.label(candidate)
    if n == 0:
        return np.zeros_like(candidate, dtype=bool)
    touching = np.unique(labeled[reference_border & (labeled > 0)])
    touching = touching[touching > 0]
    if touching.size == 0:
        return np.zeros_like(candidate, dtype=bool)
    return np.isin(labeled, touching)


def segment_wall_slice(
    image_slice: np.ndarray, inner_slice: np.ndarray, cfg: dict[str, Any], spacing_xy: tuple[float, float]
) -> tuple[np.ndarray, str | None]:
    """Egy szelet érfala. `inner_slice` = lumen (∪ plakk) belső maszk.

    Visszaad: (uint8 fal-maszk, opcionális figyelmeztetés/None).
    """
    inner = binary_fill_holes(inner_slice.astype(bool))
    if not np.any(inner):
        return np.zeros_like(inner_slice, dtype=np.uint8), "üres belső maszk a szeleten"

    sigma = float(cfg.get("gaussian_sigma_px", 0.9))
    blur = nd.gaussian_filter(image_slice.astype(np.float32), sigma) if sigma > 0 else image_slice.astype(np.float32)

    open_r = int(cfg.get("opening_radius_px", 1))
    close_r = int(cfg.get("closing_radius_px", 3))
    bridge_r = int(cfg.get("inner_bridge_radius_px", 2))

    # --- baseline (vékony gyűrű, normál falra) ---
    if cfg.get("two_range", {}).get("enabled", False):
        tr = cfg["two_range"]
        t1 = radius_mm_to_px(float(tr["thickness1_mm"]), spacing_xy)
        t2 = radius_mm_to_px(float(tr["thickness2_mm"]), spacing_xy)
        zone1 = morph_dilation(inner, disk(t1)) ^ inner
        zone2 = morph_dilation(inner, disk(t2)) ^ inner
        wall_low = zone1 & (blur >= float(tr["low1_hu"])) & (blur <= float(tr["high1_hu"]))
        wall_high = zone2 & (blur > float(tr["low2_hu"])) & (blur <= float(tr["high2_hu"]))
        wall_raw = wall_low | wall_high
        lo = float(tr["low1_hu"])
        hi = float(tr["high2_hu"])
    else:
        thickness = radius_mm_to_px(float(cfg.get("wall_thickness_mm", 3.0)), spacing_xy)
        baseline_zone = morph_dilation(inner, disk(thickness)) ^ inner
        lo = float(cfg.get("lower_hu", -80))
        hi = float(cfg.get("upper_hu", 285))
        wall_raw = baseline_zone & (blur > lo) & (blur < hi)

    # --- adaptív / patológiás külső keresés ---
    # A kiterjesztés SZŰKEBB, zsírt kizáró HU-sávot használ: a normál aortát
    # (zsírban) így nem vastagítja, csak a valódi lágyszöveti megvastagodáson terjed.
    if cfg.get("adaptive_outer", True):
        max_px = radius_mm_to_px(float(cfg.get("max_wall_thickness_mm", 8.0)), spacing_xy)
        ext_lo = float(cfg.get("extend_lower_hu", 0.0))
        ext_hi = float(cfg.get("extend_upper_hu", 200.0))
        search_zone = morph_dilation(inner, disk(max_px)) ^ inner
        tissue = search_zone & (blur > ext_lo) & (blur < ext_hi)
        tissue = morph_opening(tissue, disk(1))
        # csak a baseline-fal peremét érintő komponensek → folytonos falkiterjesztés
        seed_border = morph_dilation(inner, disk(1)) ^ inner
        tissue_conn = _keep_touching(tissue, seed_border | (wall_raw > 0))
        wall_raw = wall_raw | tissue_conn

    if not np.any(wall_raw):
        return np.zeros_like(inner_slice, dtype=np.uint8), "nincs HU-tartományba eső fal-pixel"

    wall = morph_opening(wall_raw, disk(open_r)) if open_r > 0 else wall_raw
    wall = morph_closing(wall, disk(close_r)) if close_r > 0 else wall
    wall = binary_fill_holes(wall)

    if bridge_r > 0:  # belső híd: lumen–fal hézag kitöltése
        bridge = morph_dilation(inner, disk(bridge_r)) ^ inner
        wall = wall | bridge

    if cfg.get("subtract_lumen", True):  # a fal ne fedje a belső maszkot
        wall = wall & ~inner

    return wall.astype(np.uint8), None


@dataclass
class WallSegResult:
    mask: np.ndarray
    n_slices_with_lumen: int
    n_slices_wall_found: int
    suspicious_slices: list[int]
    warnings: list[str]
    per_slice_area_px: dict[int, int] = field(default_factory=dict)


def segment_wall_3d(
    ct_np: np.ndarray,
    inner_np: np.ndarray,
    spacing_xy: tuple[float, float],
    cfg: dict[str, Any],
    z_range: tuple[int | None, int | None] = (None, None),
) -> WallSegResult:
    """Teljes 3D érfalszegmentálás szeletenként. `inner_np` = lumen (∪ plakk)."""
    if ct_np.shape != inner_np.shape:
        raise ValueError(f"CT és belső maszk shape eltér: {ct_np.shape} vs {inner_np.shape}")

    method = cfg.get("method", "geometric_annulus")
    if method != "geometric_annulus":
        logger.warning("A '%s' érfal-módszer nincs implementálva; geometric_annulus fut.", method)
    logger.info(
        "Érfal: gyűrű+HU [%s,%s], baseline=%.1fmm, adaptív=%s (max %.1fmm)",
        cfg.get("lower_hu"),
        cfg.get("upper_hu"),
        float(cfg.get("wall_thickness_mm", 3.0)),
        cfg.get("adaptive_outer", True),
        float(cfg.get("max_wall_thickness_mm", 10.0)),
    )

    out = np.zeros_like(inner_np, dtype=np.uint8)
    num_slices = inner_np.shape[0]
    z0 = 0 if z_range[0] is None else max(0, z_range[0])
    z1 = num_slices if z_range[1] is None else min(num_slices, z_range[1])

    suspicious: list[int] = []
    warnings: list[str] = []
    areas: dict[int, int] = {}
    n_lumen = n_found = 0

    for z in tqdm(range(z0, z1), desc="Érfal szegmentálás", unit="szelet"):
        if not np.any(inner_np[z] > 0):
            continue
        n_lumen += 1
        wall, warn = segment_wall_slice(ct_np[z], inner_np[z] > 0, cfg, spacing_xy)
        out[z] = wall
        a = int((wall > 0).sum())
        if a > 0:
            n_found += 1
            areas[z] = a
        else:
            suspicious.append(z)
            if warn:
                warnings.append(f"z={z}: {warn}")

    if suspicious:
        logger.warning("%d szeleten nem sikerült érfalat találni (naplózva).", len(suspicious))
    return WallSegResult(
        mask=out,
        n_slices_with_lumen=n_lumen,
        n_slices_wall_found=n_found,
        suspicious_slices=suspicious,
        warnings=warnings,
        per_slice_area_px=areas,
    )
