"""Maszkok anatómiai szétválasztásának javítása a KIEGYENESÍTETT (straightened) térben.

Az unfolding geometriai transzformációt NEM módosítja; a straightened_ct + a
straightened lumen/outer/plaque maszkokból dolgozik, a merőleges keresztmetszetek
poláris/radiális reprezentációjával.

Feldolgozási sorrend (a specifikáció szerint):
  1. lumen        — centerline-hoz kötött, egybefüggő; per-metszet központi komponens + 3D folytonosság
  2. outer_vessel — sima, zárt, 3D-folytonos poláris kontúr (gradiens + zsírküszöb + simasági/priori korlát)
  3. plaque       — adaptív (lumenkontraszthoz kötött) küszöb, outer-en belül, lumenhez kapcsolódva
  4. wall_rim     — vékony perifériás falperem (belső segédmaszk)
  5. thrombus     — intenzitás + homogenitás + lumenkapcsolat + 3D folytonosság; bizonytalan régió jelölése

Hierarchia: lumen⊂outer, plaque⊂outer, thrombus⊂outer.
A végső lumen/thrombus/plaque címkék NEM fedik egymást.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import scipy.ndimage as nd
from skimage.draw import polygon as sk_polygon
from skimage.morphology import binary_opening, disk

logger = logging.getLogger("pcct")


# ---------------------------------------------------------------------------
# Segédek
# ---------------------------------------------------------------------------
def keep_central_3d(mask: np.ndarray) -> np.ndarray:
    """A központi tengelyoszlopot (cy,cx minden L-en) tartalmazó 3D komponens(ek)."""
    m = mask > 0
    lab, n = nd.label(m, structure=np.ones((3, 3, 3)))
    if n == 0:
        return np.zeros_like(mask, dtype=np.uint8)
    cy, cx = m.shape[1] // 2, m.shape[2] // 2
    keep = set(np.unique(lab[:, cy, cx]))
    keep.discard(0)
    if not keep:  # a tengely sehol sincs a maszkban → legnagyobb komponens
        sizes = np.bincount(lab.ravel())
        sizes[0] = 0
        keep = {int(np.argmax(sizes))}
    return np.isin(lab, list(keep)).astype(np.uint8)


def _central_component_2d(m: np.ndarray, cy: int, cx: int) -> np.ndarray:
    lab, n = nd.label(m)
    if n == 0:
        return np.zeros_like(m, dtype=bool)
    cid = int(lab[cy, cx])
    if cid == 0:
        ys, xs = np.where(m)
        if len(ys) == 0:
            return np.zeros_like(m, dtype=bool)
        d = (ys - cy) ** 2 + (xs - cx) ** 2
        cid = int(lab[ys[np.argmin(d)], xs[np.argmin(d)]])
    return lab == cid


def _lumen_intensity(ct: np.ndarray, lumen: np.ndarray) -> tuple[float, float, float]:
    vals = ct[lumen > 0]
    if vals.size == 0:
        return 300.0, 250.0, 400.0
    return float(np.mean(vals)), float(np.percentile(vals, 50)), float(np.percentile(vals, 90))


# ---------------------------------------------------------------------------
# 1. Lumen
# ---------------------------------------------------------------------------
def refine_lumen(straight_lumen: np.ndarray, straight_plaque: np.ndarray | None, cfg: dict[str, Any]) -> np.ndarray:
    """Per-metszet központi lumenkomponens + 3D centerline-kötött folytonosság."""
    open_r = int(cfg.get("lumen_open_px", 1))
    H, W = straight_lumen.shape[1:]
    cy, cx = H // 2, W // 2
    out = np.zeros_like(straight_lumen, dtype=np.uint8)
    for l in range(straight_lumen.shape[0]):
        m = straight_lumen[l] > 0
        if not m.any():
            continue
        if open_r > 0:
            m = binary_opening(m, disk(open_r))  # apró leválások/tüskék le
        cc = _central_component_2d(m, cy, cx)
        out[l] = cc.astype(np.uint8)
    out = keep_central_3d(out)  # 3D-ben csak a centerline-hoz kötött rész
    if straight_plaque is not None:  # a meszes plakk maradjon kihagyva a lumenből
        out = (out & (straight_plaque == 0)).astype(np.uint8)
    return out


# ---------------------------------------------------------------------------
# 2. Outer vessel — poláris/radiális kontúr
# ---------------------------------------------------------------------------
def _polar_profile(img: np.ndarray, cy, cx, angles, radii, order=1):
    """(Nθ, Nr) intenzitásprofil a középpontból kifelé."""
    A, R = np.meshgrid(angles, radii, indexing="ij")
    ys = cy + R * np.sin(A)
    xs = cx + R * np.cos(A)
    prof = nd.map_coordinates(img, [ys.ravel(), xs.ravel()], order=order, mode="constant", cval=img.min())
    return prof.reshape(len(angles), len(radii))


def _ray_boundary(vessel_ray: np.ndarray, start_r: int, run: int, cap: int) -> int:
    """A legkülső sugár, ahol a tartós 'zsír' (nem-ér) szakasz kezdődik."""
    n = len(vessel_ray)
    r = max(start_r, 1)
    while r < min(cap, n - run):
        if not vessel_ray[r : r + run].any():  # tartós nem-ér run → határ
            return r
        r += 1
    return min(cap, n - 1)


def outer_boundary_radii(
    ct: np.ndarray, outer_init: np.ndarray, lumen: np.ndarray, res_mm: float, cfg: dict[str, Any]
) -> np.ndarray:
    """r(θ, L) sima, priori-korlátozott külső határ (px)."""
    L, H, W = ct.shape
    cy, cx = H // 2, W // 2
    ntheta = int(cfg.get("n_angles", 180))
    Rmax = int((min(H, W) // 2) - 1)
    angles = np.linspace(0, 2 * np.pi, ntheta, endpoint=False)
    radii = np.arange(0, Rmax, 1.0)
    fat_hu = float(cfg.get("outer_fat_threshold_hu", -30.0))
    run = int(cfg.get("outer_fat_run", 3))
    max_expand = float(cfg.get("outer_max_expand_mm", 3.0)) / res_mm

    R = np.zeros((L, ntheta), np.float32)
    for l in range(L):
        prof = _polar_profile(ct[l], cy, cx, angles, radii, order=1)
        vessel = prof >= fat_hu
        prof_o = _polar_profile(outer_init[l].astype(np.float32), cy, cx, angles, radii, order=0)
        prof_lu = _polar_profile(lumen[l].astype(np.float32), cy, cx, angles, radii, order=0)
        for a in range(ntheta):
            prior = int(np.max(np.where(prof_o[a] > 0)[0])) if prof_o[a].any() else 0
            lum_r = int(np.max(np.where(prof_lu[a] > 0)[0])) if prof_lu[a].any() else 0
            cap = int(min(Rmax - 1, max(prior + max_expand, lum_r + max_expand)))
            b = _ray_boundary(vessel[a], start_r=max(lum_r, 2), run=run, cap=cap)
            R[l, a] = max(b, lum_r)  # a határ tartalmazza a lument
    # simítás: körkörös (θ) + hosszanti (L)
    s_theta = float(cfg.get("outer_smooth_theta", 3.0))
    s_l = float(cfg.get("outer_smooth_l", 2.0))
    R = nd.gaussian_filter1d(R, s_theta, axis=1, mode="wrap")
    R = nd.gaussian_filter1d(R, s_l, axis=0, mode="nearest")
    return R


def rasterize_outer(R: np.ndarray, H: int, W: int) -> np.ndarray:
    """r(θ,L) → kitöltött, zárt outer maszk (L,H,W)."""
    L, ntheta = R.shape
    cy, cx = H // 2, W // 2
    angles = np.linspace(0, 2 * np.pi, ntheta, endpoint=False)
    out = np.zeros((L, H, W), np.uint8)
    for l in range(L):
        ys = cy + R[l] * np.sin(angles)
        xs = cx + R[l] * np.cos(angles)
        rr, cc = sk_polygon(ys, xs, shape=(H, W))
        out[l, rr, cc] = 1
    return out


def refine_outer(
    ct: np.ndarray, outer_init: np.ndarray, lumen: np.ndarray, res_mm: float, cfg: dict[str, Any]
) -> np.ndarray:
    R = outer_boundary_radii(ct, outer_init, lumen, res_mm, cfg)
    outer = rasterize_outer(R, ct.shape[1], ct.shape[2])
    outer = (outer | (lumen > 0)).astype(np.uint8)  # tartalmazza a lument
    outer = keep_central_3d(outer)  # nincs központtal nem összefüggő komponens
    for l in range(outer.shape[0]):  # lyukmentes, zárt
        if outer[l].any():
            outer[l] = nd.binary_fill_holes(outer[l]).astype(np.uint8)
    return outer


# ---------------------------------------------------------------------------
# 3. Meszes plakk (adaptív küszöb)
# ---------------------------------------------------------------------------
def detect_plaque(
    ct: np.ndarray, outer: np.ndarray, lumen: np.ndarray, cfg: dict[str, Any]
) -> tuple[np.ndarray, float]:
    lu_mean, _, lu_p90 = _lumen_intensity(ct, lumen)
    offset = float(cfg.get("plaque_offset_hu", 100.0))
    floor = float(cfg.get("plaque_abs_floor_hu", 320.0))
    thr = max(floor, lu_p90 + offset)  # lumenkontraszthoz adaptív
    min_sz = int(cfg.get("plaque_min_size_px", 2))

    cand = (ct >= thr) & (outer > 0) & (lumen == 0)
    # a lumen pereméhez / falhoz kapcsolódás
    border = nd.binary_dilation(lumen > 0, iterations=int(cfg.get("plaque_border_px", 3)))
    out = np.zeros_like(cand, dtype=np.uint8)
    for l in range(cand.shape[0]):
        m = cand[l]
        if not m.any():
            continue
        lab, n = nd.label(m)
        for i in range(1, n + 1):
            comp = lab == i
            if comp.sum() < min_sz:
                continue
            if (comp & border[l]).any() or comp.sum() >= 4 * min_sz:
                out[l][comp] = 1
    out = (out & (outer > 0)).astype(np.uint8)  # ne nyúljon outeren túl
    return out, thr


# ---------------------------------------------------------------------------
# 4. Perifériás falperem (belső segédmaszk)
# ---------------------------------------------------------------------------
def wall_rim_candidate(
    ct: np.ndarray, outer: np.ndarray, lumen: np.ndarray, plaque: np.ndarray, res_mm: float, cfg: dict[str, Any]
) -> np.ndarray:
    rim_px = max(1, int(round(float(cfg.get("wall_rim_thickness_mm", 1.5)) / res_mm)))
    lo = float(cfg.get("wall_rim_lower_hu", 0.0))
    hi = float(cfg.get("wall_rim_upper_hu", 250.0))
    rim = np.zeros_like(outer, dtype=np.uint8)
    for l in range(outer.shape[0]):
        o = outer[l] > 0
        if not o.any():
            continue
        inner = nd.binary_erosion(o, iterations=rim_px)
        ring = o & ~inner  # outer belső pereme
        band = ring & (ct[l] >= lo) & (ct[l] <= hi) & (lumen[l] == 0) & (plaque[l] == 0)
        rim[l] = band.astype(np.uint8)
    return rim


# ---------------------------------------------------------------------------
# 5. Thrombus candidate + bizonytalan régió
# ---------------------------------------------------------------------------
@dataclass
class SeparationResult:
    lumen: np.ndarray
    outer_vessel: np.ndarray
    calcified_plaque: np.ndarray
    thrombus_candidate: np.ndarray
    wall_rim_candidate: np.ndarray
    uncertain_region: np.ndarray
    plaque_threshold_hu: float
    stats: dict[str, Any] = field(default_factory=dict)


def separate_masks(
    ct: np.ndarray,
    straight_lumen: np.ndarray,
    straight_outer: np.ndarray,
    straight_plaque: np.ndarray | None,
    res_mm: float,
    cfg: dict[str, Any],
) -> SeparationResult:
    plaque_in = straight_plaque if straight_plaque is not None else np.zeros_like(straight_lumen)

    # 1. lumen
    lumen = refine_lumen(straight_lumen, plaque_in, cfg)
    lu_mean, _, _ = _lumen_intensity(ct, lumen)

    # 2. outer vessel (poláris kontúr)
    outer = refine_outer(ct, straight_outer, lumen, res_mm, cfg)
    outer = (outer | lumen).astype(np.uint8)

    # 3. plakk
    plaque, thr = detect_plaque(ct, outer, lumen, cfg)
    plaque = (plaque & (lumen == 0)).astype(np.uint8)

    # 4. wall rim (segéd)
    rim = wall_rim_candidate(ct, outer, lumen, plaque, res_mm, cfg)

    # 5. thrombus candidate
    mural = (outer > 0) & (lumen == 0) & (plaque == 0)
    contrast_margin = float(cfg.get("thrombus_contrast_margin_hu", 80.0))
    thr_low = float(cfg.get("thrombus_lower_hu", 0.0))
    thr_high = lu_mean - contrast_margin
    homog = nd.uniform_filter((ct.astype(np.float32)), size=3)
    homog_std = np.sqrt(np.maximum(nd.uniform_filter(ct.astype(np.float32) ** 2, size=3) - homog**2, 0))
    max_std = float(cfg.get("thrombus_max_local_std", 60.0))

    intensity_ok = (ct >= thr_low) & (ct <= thr_high) & (homog_std <= max_std)
    thrombus = mural & intensity_ok & (rim == 0)
    # lumenhez kapcsolódás + tüske/zaj le
    lumen_dil = nd.binary_dilation(lumen > 0, iterations=int(cfg.get("thrombus_lumen_link_px", 2)))
    open_r = int(cfg.get("thrombus_open_px", 1))
    clean = np.zeros_like(thrombus, dtype=np.uint8)
    for l in range(thrombus.shape[0]):
        m = thrombus[l]
        if not m.any():
            continue
        if open_r > 0:
            m = binary_opening(m, disk(open_r))
        lab, n = nd.label(m)
        for i in range(1, n + 1):
            comp = lab == i
            if comp.sum() < int(cfg.get("thrombus_min_size_px", 8)):
                continue
            if (comp & lumen_dil[l]).any():
                clean[l][comp] = 1
    # 3D folytonosság: kis, hosszanti irányban nem folytonos komponensek ki
    thrombus = _keep_3d_persistent(clean, int(cfg.get("thrombus_min_slices", 3)))

    # bizonytalan régió: murális, de nem magabiztosan thrombus és nem vékony perem
    uncertain = (mural & (thrombus == 0) & (rim == 0)).astype(np.uint8)

    # hierarchia + diszjunkt végső címkék
    outer = (outer | lumen | plaque | thrombus).astype(np.uint8)
    for l in range(outer.shape[0]):
        if outer[l].any():
            outer[l] = nd.binary_fill_holes(outer[l]).astype(np.uint8)
    plaque = (plaque & (lumen == 0)).astype(np.uint8)
    thrombus = (thrombus & (lumen == 0) & (plaque == 0)).astype(np.uint8)

    stats = {
        "lumen_mean_hu": round(lu_mean, 1),
        "plaque_threshold_hu": round(thr, 1),
        "thrombus_hu_band": [round(thr_low, 1), round(thr_high, 1)],
    }
    return SeparationResult(
        lumen=lumen,
        outer_vessel=outer,
        calcified_plaque=plaque,
        thrombus_candidate=thrombus,
        wall_rim_candidate=rim,
        uncertain_region=uncertain,
        plaque_threshold_hu=thr,
        stats=stats,
    )


def _keep_3d_persistent(mask: np.ndarray, min_slices: int) -> np.ndarray:
    lab, n = nd.label(mask > 0, structure=np.ones((3, 3, 3)))
    if n == 0:
        return mask.astype(np.uint8)
    out = np.zeros_like(mask, dtype=np.uint8)
    for i in range(1, n + 1):
        zs = np.where((lab == i).any(axis=(1, 2)))[0]
        if len(zs) >= min_slices:
            out[lab == i] = 1
    return out
