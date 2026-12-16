"""Lumenmaszk finomítása a teljes térfogaton (a dolgozat 4.2 alfejezete).

1. lépés (ez a modul): szeletenkénti morfológiai zárás, zajszűrés és az engedélyzónára korlátozott
   adaptív régiónövesztés.
2-3. lépés (``variants_c.py``): relatív intenzitásalapú szűrés és térbeli utótisztítás.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import SimpleITK as sitk
from scipy.ndimage import binary_fill_holes
from skimage.measure import label
from skimage.morphology import closing as morph_closing
from skimage.morphology import dilation as morph_dilation
from skimage.morphology import disk

try:
    from tqdm import tqdm
except Exception:  # pragma: no cover

    def tqdm(x, **k):
        return x


from .utils import radius_mm_to_px
from .variants_c import refine_lumen

logger = logging.getLogger("pcct")


# ---------------------------------------------------------------------------
# Komponens-stratégiák
# ---------------------------------------------------------------------------
def retain_valid_components(mask2d: np.ndarray, min_size: int = 20) -> np.ndarray:
    """Megtart minden komponenst, ami nagyobb a minimális méretnél (all_valid)."""
    labeled = label(mask2d)
    if labeled.max() == 0:
        return np.zeros_like(mask2d, dtype=bool)
    sizes = np.bincount(labeled.ravel())
    valid = np.where(sizes > min_size)[0]
    valid = valid[valid != 0]
    if len(valid) == 0:
        return np.zeros_like(mask2d, dtype=bool)
    return np.isin(labeled, valid)


def keep_largest_component(mask2d: np.ndarray) -> np.ndarray:
    labeled = label(mask2d)
    if labeled.max() == 0:
        return np.zeros_like(mask2d, dtype=bool)
    sizes = np.bincount(labeled.ravel())
    largest = int(np.argmax(sizes[1:]) + 1)
    return labeled == largest


def keep_posterior_descending(mask2d: np.ndarray, min_size: int = 20) -> np.ndarray:
    """A legposteriorabb (legnagyobb átlag-Y) érvényes komponens (leszálló aorta)."""
    labeled = label(mask2d)
    if labeled.max() == 0:
        return np.zeros_like(mask2d, dtype=bool)
    sizes = np.bincount(labeled.ravel())
    valid = np.where(sizes > min_size)[0]
    valid = valid[valid != 0]
    if len(valid) == 0:
        return np.zeros_like(mask2d, dtype=bool)
    if len(valid) == 1:
        return labeled == valid[0]
    mean_ys = []
    for lab in valid:
        ys, _ = np.where(labeled == lab)
        mean_ys.append(ys.mean())
    chosen = valid[int(np.argmax(mean_ys))]
    return labeled == chosen


def _apply_strategy(mask2d: np.ndarray, strategy: str, min_size: int) -> np.ndarray:
    if strategy == "largest":
        return keep_largest_component(mask2d)
    if strategy == "posterior_descending_aorta":
        return keep_posterior_descending(mask2d, min_size)
    return retain_valid_components(mask2d, min_size)  # all_valid (alapértelmezett)


# ---------------------------------------------------------------------------
# 1. lépés: adaptív küszöbök és korlátozott régiónövesztés
# ---------------------------------------------------------------------------
def compute_thresholds(
    image_slice: np.ndarray, mask_slice: np.ndarray, cfg: dict[str, Any]
) -> tuple[float | None, float | None]:
    pixels = image_slice[mask_slice]
    if pixels.size == 0:
        return None, None
    if cfg.get("threshold_mode", "adaptive") == "fixed":
        lower = float(cfg["fixed_lower_hu"])
        upper = float(cfg["fixed_upper_hu"])
    else:
        mean_val = float(np.mean(pixels))
        std_val = float(np.std(pixels))
        lower = mean_val - float(cfg["intensity_std_multiplier_low"]) * std_val
        upper = mean_val + float(cfg["intensity_std_multiplier_high"]) * std_val
        lower = max(lower, float(cfg["min_lower_threshold_hu"]))
        upper = min(upper, float(cfg["max_upper_threshold_hu"]))
    if lower >= upper:
        return None, None
    return float(lower), float(upper)


def region_grow_slice(image_slice: np.ndarray, seed_mask: np.ndarray, lower: float, upper: float) -> np.ndarray:
    ys, xs = np.where(seed_mask)
    if len(xs) == 0:
        return seed_mask.astype(np.uint8)
    seeds = [(int(x), int(y)) for y, x in zip(ys, xs)]
    image_sitk = sitk.GetImageFromArray(image_slice.astype(np.float32))
    region = sitk.ConnectedThreshold(image_sitk, seedList=seeds, lower=float(lower), upper=float(upper))
    return sitk.GetArrayFromImage(region).astype(np.uint8)


# ---------------------------------------------------------------------------
# Fő 3D finomítás
# ---------------------------------------------------------------------------
@dataclass
class LumenRefineResult:
    mask: np.ndarray  # uint8 3D
    n_slices_processed: int
    n_slices_with_mask: int
    warnings: list[str]
    fallback_slices: list[int] = field(default_factory=list)  # sikertelen region grow → fallback
    per_slice_area_px: dict[int, int] = field(default_factory=dict)


def refine_lumen_3d(
    ct_np: np.ndarray,
    raw_mask_np: np.ndarray,
    spacing_xy: tuple[float, float],
    cfg: dict[str, Any],
    aorta_label_value: int = 1,
    z_range: tuple[int | None, int | None] = (None, None),
) -> LumenRefineResult:
    """Teljes 3D lumenfinomítás szeletenként."""
    if ct_np.shape != raw_mask_np.shape:
        raise ValueError(f"CT és maszk shape eltér: {ct_np.shape} vs {raw_mask_np.shape}")

    strategy = cfg.get("component_strategy", "all_valid")
    min_size = int(cfg.get("min_component_size_px", 20))
    closing_r = radius_mm_to_px(float(cfg.get("closing_radius_mm", 0.7)), spacing_xy)
    grow_r = radius_mm_to_px(float(cfg.get("allowed_growth_radius_mm", 1.5)), spacing_xy)
    constrain = bool(cfg.get("constrain_growth", True))
    do_fill = bool(cfg.get("fill_holes", True))

    logger.info(
        "Lumenfinomítás: stratégia=%s, closing=%dpx, engedélyzóna=%dpx, threshold=%s",
        strategy,
        closing_r,
        grow_r,
        cfg.get("threshold_mode", "adaptive"),
    )

    out = np.zeros_like(raw_mask_np, dtype=np.uint8)
    num_slices = raw_mask_np.shape[0]
    z0 = 0 if z_range[0] is None else max(0, z_range[0])
    z1 = num_slices if z_range[1] is None else min(num_slices, z_range[1])

    closing_fp = disk(closing_r)
    grow_fp = disk(grow_r)
    fallback_ratio = float(cfg.get("fallback_min_ratio", 0.5))
    warnings: list[str] = []
    fallback_slices: list[int] = []
    areas: dict[int, int] = {}
    n_with_mask = 0

    for z in tqdm(range(z0, z1), desc="Lumen finomítás", unit="szelet"):
        raw_slice = raw_mask_np[z] == aorta_label_value
        if not np.any(raw_slice):
            continue
        n_with_mask += 1
        ct_slice = ct_np[z]

        closed = morph_closing(raw_slice, closing_fp)
        morpho = _apply_strategy(closed, strategy, min_size)
        if not np.any(morpho):
            continue
        morpho_filled = binary_fill_holes(morpho)
        morpho_area = int(morpho_filled.sum())

        zone = morph_dilation(morpho, grow_fp) if constrain else None

        lower, upper = compute_thresholds(ct_slice, morpho, cfg)
        if lower is None:
            out[z] = morpho_filled.astype(np.uint8)
            areas[z] = morpho_area
            fallback_slices.append(z)
            continue

        try:
            grown = region_grow_slice(ct_slice, morpho, lower, upper).astype(bool)
        except Exception as exc:  # pragma: no cover
            warnings.append(f"z={z}: region grow hiba ({exc}); morfológiai maszk használva")
            out[z] = morpho_filled.astype(np.uint8)
            areas[z] = morpho_area
            fallback_slices.append(z)
            continue

        if constrain and zone is not None:
            grown = np.logical_and(grown, zone)
        if do_fill:
            grown = binary_fill_holes(grown)
        final = retain_valid_components(grown, min_size)
        final_area = int(final.sum())

        # AUTO-FIX: ha a region grow sokkal kisebbet adott a morfológiai maszknál,
        # a szegmentáció valószínűleg sikertelen → visszaesés a kitöltött morfológiai maszkra.
        if morpho_area > 0 and final_area < fallback_ratio * morpho_area:
            union = np.logical_or(final, morpho_filled)
            out[z] = union.astype(np.uint8)
            areas[z] = int(union.sum())
            fallback_slices.append(z)
        else:
            out[z] = final.astype(np.uint8)
            areas[z] = final_area

    if n_with_mask == 0:
        warnings.append("A nyers maszk minden szeleten üres volt — a lumen üres.")

    # 2-3. lépés: relatív intenzitásalapú szűrés és térbeli utótisztítás.
    if bool(cfg.get("relative_intensity_filter", True)):
        out = refine_lumen(out, ct_np).astype(np.uint8)
        areas = {z: int(out[z].sum()) for z in range(z0, z1) if out[z].any()}

    if fallback_slices:
        logger.info("Lumen: %d szeleten fallback történt (megjelölve).", len(fallback_slices))
    return LumenRefineResult(
        mask=out,
        fallback_slices=fallback_slices,
        per_slice_area_px=areas,
        n_slices_processed=z1 - z0,
        n_slices_with_mask=n_with_mask,
        warnings=warnings,
    )
