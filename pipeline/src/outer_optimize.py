"""Outer-vessel kontúr optimalizálása kézi referenciához, multi-window jellemzőcsatornákkal.

Az eredeti HU-térfogatot NEM módosítja: a window/level beállítások csak HU-ból számolt
JELLEMZŐCSATORNÁK (a poláris intenzitásprofil nemlineáris újraskálázásai). A keskeny-alacsony
ablak kiemeli a thrombus→zsír külső határt (a nagy lumen→thrombus kontraszt ott már telített).

Az `outer_refine_polar` DP/segédfüggvényeit újrahasználja; azt a modult nem módosítja.
"""

from __future__ import annotations

import numpy as np
import scipy.ndimage as nd

from .mask_refine_straight import keep_central_3d
from .outer_refine_polar import _dp_ring, _polar, _rasterize

INF = 1e9


def _window(P, level, width):
    lo = level - width / 2.0
    return np.clip((P - lo) / max(width, 1.0), 0.0, 1.0)


def _grad_norm(Pw, d, valid):
    Nr = Pw.shape[1]
    g = np.zeros_like(Pw)
    g[:, d : Nr - d] = np.maximum(0.0, -(Pw[:, 2 * d :] - Pw[:, : Nr - 2 * d]))
    gv = np.where(valid, g, 0.0)
    mx = gv.max(axis=1, keepdims=True)
    mx[mx == 0] = 1.0
    return gv / mx


def _geom(H, W, cfg):
    cy, cx = H // 2, W // 2
    ntheta = int(cfg.get("n_angles", 180))
    Rmax = int(min(H, W) // 2 - 1)
    angles = np.linspace(0, 2 * np.pi, ntheta, endpoint=False)
    radii = np.arange(0, Rmax, 1.0)
    return cy, cx, angles, radii


def slice_cost(ct_sl, lumen_sl, prior_sl, cy, cx, angles, radii, res_mm, cfg):
    fat = float(cfg["fat_threshold_hu"])
    run = int(cfg.get("fat_run", 3))
    d = int(cfg.get("edge_delta_px", 2))
    k = int(cfg.get("trans_k_px", 3))
    w_far = float(cfg["w_far"])
    max_expand = float(cfg["max_expand_mm"]) / res_mm
    wall_min = max(1, int(round(float(cfg.get("wall_min_mm", 1.0)) / res_mm)))
    sigma = float(cfg.get("edge_smooth_sigma", 1.0))
    windows = cfg["windows"]  # [(level|None, width|None, weight), ...]

    P = _polar(ct_sl, cy, cx, angles, radii)
    Ps = nd.gaussian_filter1d(P, sigma, axis=1, mode="nearest")
    Plu = _polar(lumen_sl.astype(np.float32), cy, cx, angles, radii, order=0)
    Ppr = _polar(prior_sl.astype(np.float32), cy, cx, angles, radii, order=0)
    Nr = len(radii)
    Nth = len(angles)

    lumen_r = np.array([int(np.max(np.where(Plu[a] > 0)[0])) if Plu[a].any() else 2 for a in range(Nth)])
    r_min = lumen_r + wall_min
    caps = np.zeros(Nth, int)
    for a in range(Nth):
        prior_r = int(np.max(np.where(Ppr[a] > 0)[0])) if Ppr[a].any() else lumen_r[a]
        fat_b = Nr - 1
        r = max(r_min[a], 2)
        while r < Nr - run:
            if not (P[a, r : r + run] >= fat).any():
                fat_b = r
                break
            r += 1
        caps[a] = int(min(Nr - 1, max(r_min[a] + 1, min(fat_b + 3, prior_r + max_expand))))
    rr = np.arange(Nr)[None, :]
    valid = (rr >= r_min[:, None]) & (rr <= caps[:, None])

    # átmenet-kapu (cumsum): bent érszövet, kint zsír → kizárja a lumen→thrombus élt
    vessel = (P >= fat).astype(np.float32)
    bg = 1.0 - vessel
    csV = np.pad(np.cumsum(vessel, axis=1), ((0, 0), (1, 0)))
    csB = np.pad(np.cumsum(bg, axis=1), ((0, 0), (1, 0)))
    r = np.arange(Nr)
    lo_in = np.clip(r - k, 0, Nr)
    inside = (csV[:, r] - csV[:, lo_in]) / np.maximum(r - lo_in, 1)
    hi_out = np.clip(r + 1 + k, 0, Nr)
    outside = (csB[:, hi_out] - csB[:, np.clip(r + 1, 0, Nr)]) / np.maximum(hi_out - (r + 1), 1)
    trans = inside * outside

    # multi-window él-csatornák
    edge = np.zeros_like(Ps)
    for lev, wid, wt in windows:
        if wt == 0:
            continue
        Pw = Ps if lev is None else nd.gaussian_filter1d(_window(P, lev, wid), sigma, axis=1, mode="nearest")
        edge = edge + wt * _grad_norm(Pw, d, valid)
    emax = edge.max(axis=1, keepdims=True)
    emax[emax == 0] = 1.0
    score = (edge / emax) * trans
    far = rr / max(radii[-1], 1)
    cost = np.where(valid, -score + w_far * far, INF)
    return cost, lumen_r, caps


def refine_2d(ct_sl, lumen_sl, prior_sl, res_mm, cfg):
    H, W = ct_sl.shape
    cy, cx, angles, radii = _geom(H, W, cfg)
    cost, _, _ = slice_cost(ct_sl, lumen_sl, prior_sl, cy, cx, angles, radii, res_mm, cfg)
    R = _dp_ring(cost, int(cfg["maxstep_px"]))
    mask = _rasterize(R[None, :], H, W, angles)[0]
    mask = (mask | (lumen_sl > 0)).astype(np.uint8)
    if mask.any():
        mask = nd.binary_fill_holes(mask).astype(np.uint8)
    return mask, R, angles, radii


def refine_3d(ct, lumen, prior, res_mm, cfg):
    L, H, W = ct.shape
    cy, cx, angles, radii = _geom(H, W, cfg)
    ntheta = len(angles)
    costs = [None] * L
    for l in range(L):
        if lumen[l].any():
            costs[l] = slice_cost(ct[l], lumen[l], prior[l], cy, cx, angles, radii, res_mm, cfg)[0]
    R = np.zeros((L, ntheta))
    for l in range(L):
        if costs[l] is not None:
            R[l] = _dp_ring(costs[l], int(cfg["maxstep_px"]))
    for _ in range(max(0, int(cfg.get("iterations", 2)) - 1)):
        Rp = nd.gaussian_filter1d(R, float(cfg.get("longitudinal_sigma", 2.0)), axis=0, mode="nearest")
        for l in range(L):
            if costs[l] is not None:
                R[l] = _dp_ring(
                    costs[l], int(cfg["maxstep_px"]), prior_r=Rp[l], gamma=float(cfg.get("longitudinal_weight", 0.4))
                )
    outer = _rasterize(R, H, W, angles)
    outer = (outer | (lumen > 0)).astype(np.uint8)
    outer = keep_central_3d(outer)
    for l in range(L):
        if outer[l].any():
            outer[l] = nd.binary_fill_holes(outer[l]).astype(np.uint8)
    return outer, R, angles


def radii_of_mask(mask2d, cy, cx, angles, radii):
    pol = nd.map_coordinates(
        mask2d.astype(np.float32),
        [
            (cy + radii[None, :] * np.sin(angles[:, None])).ravel(),
            (cx + radii[None, :] * np.cos(angles[:, None])).ravel(),
        ],
        order=0,
    ).reshape(len(angles), len(radii))
    out = np.zeros(len(angles))
    for a in range(len(angles)):
        w = np.where(pol[a] > 0)[0]
        out[a] = w[-1] if len(w) else 0
    return out


def radial_error(auto2d, ref2d, cy, cx, angles, radii, res_mm):
    ra = radii_of_mask(auto2d, cy, cx, angles, radii)
    rr = radii_of_mask(ref2d, cy, cx, angles, radii)
    return (ra - rr) * res_mm  # mm, előjeles (poz = túlszegmentálás)
