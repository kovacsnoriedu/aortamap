"""Plakk- / meszesedés-detektálás külön címkeként (label 3).

EREDET (CURRENT, opcionális): `Érfalfelimserés_..._kezels_utan.ipynb` 14/15. cella
(`remove_small_components`, `keep_only_touching_lumen`), 3D-re általánosítva.

A meszes plakk HU-ja magasabb a kontrasztos lumen felső küszöbénél, ezért a lumen
region growing kihagyja → lyukat üt a lumenben és a falban. Itt külön detektáljuk:
  - a lumen belső lyukai (a kontraszton belüli fényes foltok),
  - a lumen pereme körüli vékony gyűrűben lévő fényes foltok,
amelyeket HU-küszöb + a lumenhatárt érintő komponensszűrés választ ki.

A plakk a lumentől külön címke marad, és a fal-lépéshez a lument+plakkot együtt
adjuk "belső maszkként" (így a fal nem lyukas a plakknál).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import scipy.ndimage as nd
from scipy.ndimage import binary_fill_holes
from skimage.measure import label, regionprops
from skimage.morphology import binary_closing, binary_dilation, binary_opening, disk

try:
    from tqdm import tqdm
except Exception:  # pragma: no cover

    def tqdm(x, **k):
        return x


logger = logging.getLogger("pcct")


def _remove_small(mask: np.ndarray, min_size: int) -> np.ndarray:
    if min_size <= 0:
        return mask.astype(bool)
    labeled = label(mask)
    if labeled.max() == 0:
        return np.zeros_like(mask, dtype=bool)
    out = np.zeros_like(mask, dtype=bool)
    for r in regionprops(labeled):
        if r.area >= min_size:
            out[labeled == r.label] = True
    return out


def _keep_touching(candidate: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Csak a referencia (lumen) 1px dilatált szélét érintő komponensek."""
    border = binary_dilation(reference, disk(1)) & ~reference
    labeled = label(candidate)
    if labeled.max() == 0:
        return np.zeros_like(candidate, dtype=bool)
    out = np.zeros_like(candidate, dtype=bool)
    for r in regionprops(labeled):
        comp = labeled == r.label
        if np.any(comp & border):
            out |= comp
    return out


def detect_plaque_slice(image_slice: np.ndarray, lumen_slice: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    lumen_clean = lumen_slice.astype(bool)
    if not np.any(lumen_clean):
        return np.zeros_like(lumen_slice, dtype=np.uint8)

    lumen_filled = binary_fill_holes(lumen_clean)
    inner_holes = lumen_filled & ~lumen_clean
    ring_px = int(cfg.get("outer_ring_thickness_px", 6))
    outer_ring = binary_dilation(lumen_filled, disk(ring_px)) & ~lumen_filled

    sigma = float(cfg.get("gaussian_sigma_px", 0.6))
    blur = nd.gaussian_filter(image_slice.astype(np.float32), sigma) if sigma > 0 else image_slice.astype(np.float32)
    lo = float(cfg.get("lower_hu", 350))
    hi = float(cfg.get("upper_hu", 3000))
    min_size = int(cfg.get("min_plaque_size_px", 2))

    inner_c = inner_holes & (blur >= lo) & (blur <= hi)
    outer_c = outer_ring & (blur >= lo) & (blur <= hi)

    inner_c = binary_closing(binary_opening(inner_c, disk(1)), disk(1))
    outer_c = binary_closing(binary_opening(outer_c, disk(1)), disk(1))
    inner_c = _remove_small(inner_c, min_size)
    outer_c = _remove_small(outer_c, min_size)
    outer_c = _keep_touching(outer_c, lumen_filled)

    plaque = (inner_c | outer_c) & ~lumen_clean
    return plaque.astype(np.uint8)


@dataclass
class PlaqueResult:
    mask: np.ndarray
    n_slices_with_plaque: int
    per_slice_area_px: dict[int, int] = field(default_factory=dict)


def detect_plaque_3d(
    ct_np: np.ndarray, lumen_np: np.ndarray, cfg: dict[str, Any], z_range: tuple[int | None, int | None] = (None, None)
) -> PlaqueResult:
    if ct_np.shape != lumen_np.shape:
        raise ValueError(f"CT és lumen shape eltér: {ct_np.shape} vs {lumen_np.shape}")
    logger.info(
        "Plakkdetektálás: HU>=%s, gyűrű=%dpx", cfg.get("lower_hu", 350), int(cfg.get("outer_ring_thickness_px", 6))
    )
    out = np.zeros_like(lumen_np, dtype=np.uint8)
    num_slices = lumen_np.shape[0]
    z0 = 0 if z_range[0] is None else max(0, z_range[0])
    z1 = num_slices if z_range[1] is None else min(num_slices, z_range[1])
    areas: dict[int, int] = {}
    n = 0
    for z in tqdm(range(z0, z1), desc="Plakk detektálás", unit="szelet"):
        if not np.any(lumen_np[z]):
            continue
        p = detect_plaque_slice(ct_np[z], lumen_np[z] > 0, cfg)
        out[z] = p
        a = int(p.sum())
        if a > 0:
            areas[z] = a
            n += 1
    logger.info("Plakk: %d szeleten talált (összes voxel: %d).", n, int(out.sum()))
    return PlaqueResult(mask=out, n_slices_with_plaque=n, per_slice_area_px=areas)
