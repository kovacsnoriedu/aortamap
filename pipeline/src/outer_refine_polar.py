"""Outer-vessel külső kontúr JOINT-optimalizált poláris finomítása a straightened térben.

KÜLÖN modul — a lumen-, unfolding-, backprojection- és spektrális modulokat NEM módosítja.
A `mask_refine_straight` plakk/wall-rim segédfüggvényeit újrahasználja (nem módosítja).

Módszer (a merőleges keresztmetszetek poláris reprezentációjában):
  - minden szögirányban több határjelölt: radiális gradiens (kifelé eső intenzitáscsökkenés),
    belső→külső átmenet-támogatás (érszövet bent, zsír kint), CONVCT (+ opcionális VMI70) csatorna;
  - a végső ZÁRT kontúr NEM független sugárküszöbözés, hanem szögirányú simasági korláttal (max lépés)
    végzett dinamikus programozás (Viterbi, körkörös), majd hosszanti (3D) folytonossági iteráció;
  - felső korlát a priori outer + max_expand és az első tartós zsír-szakasz → nem terjed csontba/szervbe;
  - nem kényszerít kör/ovális alakot.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import scipy.ndimage as nd
from skimage.draw import polygon as sk_polygon

from .mask_refine_straight import detect_plaque, keep_central_3d, wall_rim_candidate

logger = logging.getLogger("pcct")
INF = 1e9


# ---------------------------------------------------------------------------
# Poláris mintavétel + adatköltség
# ---------------------------------------------------------------------------
def _polar(img, cy, cx, angles, radii, order=1):
    A, R = np.meshgrid(angles, radii, indexing="ij")
    ys = cy + R * np.sin(A)
    xs = cx + R * np.cos(A)
    p = nd.map_coordinates(img, [ys.ravel(), xs.ravel()], order=order, mode="constant", cval=img.min())
    return p.reshape(len(angles), len(radii))


def _slice_costs(ct_sl, lumen_sl, prior_sl, vmi_sl, cy, cx, angles, radii, res_mm, cfg):
    """(Nθ,Nr) adatköltség + (Nθ,) lumen-sugár és cap."""
    fat = float(cfg.get("fat_threshold_hu", -30.0))
    run = int(cfg.get("fat_run", 3))
    d = int(cfg.get("edge_delta_px", 2))
    k = int(cfg.get("trans_k_px", 3))
    w_far = float(cfg.get("w_far", 0.15))
    w_vmi = float(cfg.get("vmi_edge_weight", 0.0))
    max_expand = float(cfg.get("max_expand_mm", 4.0)) / res_mm
    wall_min = max(1, int(round(float(cfg.get("wall_min_mm", 1.0)) / res_mm)))
    sigma = float(cfg.get("edge_smooth_sigma", 1.0))

    P = _polar(ct_sl, cy, cx, angles, radii, order=1)
    Ps = nd.gaussian_filter1d(P, sigma, axis=1, mode="nearest")
    Plu = _polar(lumen_sl.astype(np.float32), cy, cx, angles, radii, order=0)
    Ppr = _polar(prior_sl.astype(np.float32), cy, cx, angles, radii, order=0)
    Nr = len(radii)
    Nth = len(angles)

    # radiális gradiens (kifelé eső csökkenés)
    edge = np.zeros_like(Ps)
    edge[:, d : Nr - d] = np.maximum(0.0, -(Ps[:, 2 * d :] - Ps[:, : Nr - 2 * d]))
    if w_vmi > 0 and vmi_sl is not None:
        V = nd.gaussian_filter1d(_polar(vmi_sl, cy, cx, angles, radii, order=1), sigma, axis=1)
        ev = np.zeros_like(V)
        ev[:, d : Nr - d] = np.maximum(0.0, -(V[:, 2 * d :] - V[:, : Nr - 2 * d]))
        edge = edge + w_vmi * ev

    # átmenet-támogatás: bent érszövet (>=fat) a [r-k, r) ablakban, kint zsír (<fat) a (r, r+k] ablakban.
    # Cumsum-alapú, egyértelmű ablakok — ez ZÁRJA KI a lumen→thrombus élt (ott a "kint" még érszövet).
    vessel = (P >= fat).astype(np.float32)
    bg = 1.0 - vessel
    csV = np.pad(np.cumsum(vessel, axis=1), ((0, 0), (1, 0)))  # csV[:,i]=Σ vessel[:, :i]
    csB = np.pad(np.cumsum(bg, axis=1), ((0, 0), (1, 0)))
    r = np.arange(Nr)
    lo_in = np.clip(r - k, 0, Nr)
    inside = (csV[:, r] - csV[:, lo_in]) / np.maximum(r - lo_in, 1)  # bent érszövet-hányad
    hi_out = np.clip(r + 1 + k, 0, Nr)
    outside = (csB[:, hi_out] - csB[:, np.clip(r + 1, 0, Nr)]) / np.maximum(hi_out - (r + 1), 1)  # kint zsír-hányad
    trans = inside * outside

    lumen_r = np.array([int(np.max(np.where(Plu[a] > 0)[0])) if Plu[a].any() else 2 for a in range(Nth)])
    r_min = lumen_r + wall_min  # a keresés a lumenen TÚL kezdődik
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
    # a határpontszám a vessel→zsír átmenetre KAPUZOTT él (multiplikatív): a lumen éle trans≈0 → kizárva
    edge_v = np.where(valid, edge, 0.0)
    emax = edge_v.max(axis=1, keepdims=True)
    emax[emax == 0] = 1.0
    score = (edge_v / emax) * trans
    far = rr / max(radii[-1], 1)
    cost = -score + w_far * far
    cost = np.where(valid, cost, INF)
    return cost, lumen_r, caps


# ---------------------------------------------------------------------------
# Dinamikus programozás (körkörös, max-lépés simaság) + hosszanti prior
# ---------------------------------------------------------------------------
def _dp_ring(cost, maxstep, prior_r=None, gamma=0.0):
    """Zárt kontúr r(θ) min-költségű útja szögirányú max-lépés korláttal."""
    Nth, Nr = cost.shape
    data = cost.copy()
    if prior_r is not None and gamma > 0:
        rr = np.arange(Nr)[None, :]
        data = np.where(data >= INF, INF, data + gamma * (rr - prior_r[:, None]) ** 2)
    C2 = np.concatenate([data, data], axis=0)  # duplikálás a körkörös záráshoz
    M = 2 * Nth
    accum = np.full((M, Nr), INF)
    accum[0] = C2[0]
    win = 2 * maxstep + 1
    for i in range(1, M):
        prev_min = nd.minimum_filter1d(accum[i - 1], win, mode="nearest")
        accum[i] = np.minimum(C2[i] + prev_min, INF)
    # visszakövetés (mohó, a max-lépés ablakban)
    path = np.zeros(M, int)
    path[M - 1] = int(np.argmin(accum[M - 1]))
    for i in range(M - 1, 0, -1):
        r = path[i]
        lo, hi = max(0, r - maxstep), min(Nr, r + maxstep + 1)
        path[i - 1] = lo + int(np.argmin(accum[i - 1, lo:hi]))
    return path[Nth : 2 * Nth].astype(float)  # a második másolat = teljes wrap-kontextus


def _rasterize(R, H, W, angles):
    L = R.shape[0]
    cy, cx = H // 2, W // 2
    out = np.zeros((L, H, W), np.uint8)
    for l in range(L):
        ys = cy + R[l] * np.sin(angles)
        xs = cx + R[l] * np.cos(angles)
        rr, cc = sk_polygon(ys, xs, shape=(H, W))
        out[l, rr, cc] = 1
    return out


@dataclass
class OuterResult:
    outer: np.ndarray
    radii: np.ndarray  # (L, Nθ) px
    angles: np.ndarray
    channel: str


def refine_outer_polar(ct, lumen, res_mm, cfg, prior_outer, vmi=None) -> OuterResult:
    L, H, W = ct.shape
    cy, cx = H // 2, W // 2
    ntheta = int(cfg.get("n_angles", 180))
    Rmax = int(min(H, W) // 2 - 1)
    angles = np.linspace(0, 2 * np.pi, ntheta, endpoint=False)
    radii = np.arange(0, Rmax, 1.0)
    maxstep = int(cfg.get("maxstep_px", 3))
    sigma_l = float(cfg.get("longitudinal_sigma", 2.0))
    gamma = float(cfg.get("longitudinal_weight", 0.4))
    iters = int(cfg.get("iterations", 2))
    channel = "CONVCT+VMI70" if (vmi is not None and float(cfg.get("vmi_edge_weight", 0.0)) > 0) else "CONVCT"

    costs, lumr = [], []
    for l in range(L):
        if not lumen[l].any():
            costs.append(None)
            lumr.append(None)
            continue
        c, lr, cap = _slice_costs(
            ct[l], lumen[l], prior_outer[l], vmi[l] if vmi is not None else None, cy, cx, angles, radii, res_mm, cfg
        )
        costs.append(c)
        lumr.append(lr)

    R = np.zeros((L, ntheta), float)
    for l in range(L):
        if costs[l] is not None:
            R[l] = _dp_ring(costs[l], maxstep)
    # hosszanti (3D) folytonossági iterációk
    for _ in range(max(0, iters - 1)):
        Rprior = nd.gaussian_filter1d(R, sigma_l, axis=0, mode="nearest")
        for l in range(L):
            if costs[l] is not None:
                R[l] = _dp_ring(costs[l], maxstep, prior_r=Rprior[l], gamma=gamma)

    outer = _rasterize(R, H, W, angles)
    outer = (outer | (lumen > 0)).astype(np.uint8)
    outer = keep_central_3d(outer)
    for l in range(L):
        if outer[l].any():
            outer[l] = nd.binary_fill_holes(outer[l]).astype(np.uint8)
    logger.info("Outer poláris DP kész (%s): %d szelet", channel, int((outer.reshape(L, -1).sum(1) > 0).sum()))
    return OuterResult(outer=outer, radii=R, angles=angles, channel=channel)


# ---------------------------------------------------------------------------
# Plakk / thrombus / uncertain újraszámítása az új outer alapján
# ---------------------------------------------------------------------------
@dataclass
class SepResult:
    calcified_plaque: np.ndarray
    wall_rim_candidate: np.ndarray
    thrombus_candidate: np.ndarray
    uncertain_mural_region: np.ndarray
    stats: dict = field(default_factory=dict)


def recompute_plaque_thrombus(ct, lumen, outer, res_mm, cfg) -> SepResult:
    """A jó lumen megtartásával; a thrombus NEM az egész outer−lumen, a bizonytalan
    murális szövet uncertain_mural_region."""
    lu_vals = ct[lumen > 0]
    lu_mean = float(lu_vals.mean()) if lu_vals.size else 300.0

    plaque, thr = detect_plaque(ct, outer, lumen, cfg)
    plaque = (plaque & (lumen == 0)).astype(np.uint8)
    rim = wall_rim_candidate(ct, outer, lumen, plaque, res_mm, cfg)

    mural = (outer > 0) & (lumen == 0) & (plaque == 0)
    margin = float(cfg.get("thrombus_contrast_margin_hu", 80.0))
    thr_low = float(cfg.get("thrombus_lower_hu", 0.0))
    thr_high = lu_mean - margin
    homog = nd.uniform_filter(ct.astype(np.float32), size=3)
    homog_std = np.sqrt(np.maximum(nd.uniform_filter(ct.astype(np.float32) ** 2, size=3) - homog**2, 0))
    max_std = float(cfg.get("thrombus_max_local_std", 60.0))
    intensity_ok = (ct >= thr_low) & (ct <= thr_high) & (homog_std <= max_std)

    from skimage.morphology import binary_opening, disk

    lumen_dil = nd.binary_dilation(lumen > 0, iterations=int(cfg.get("thrombus_lumen_link_px", 2)))
    open_r = int(cfg.get("thrombus_open_px", 1))
    thrombus = mural & intensity_ok & (rim == 0)
    clean = np.zeros_like(thrombus, np.uint8)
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
    thrombus = _keep_3d(clean, int(cfg.get("thrombus_min_slices", 3)))
    uncertain = (mural & (thrombus == 0) & (rim == 0)).astype(np.uint8)
    thrombus = (thrombus & (lumen == 0) & (plaque == 0)).astype(np.uint8)
    return SepResult(
        calcified_plaque=plaque,
        wall_rim_candidate=rim,
        thrombus_candidate=thrombus,
        uncertain_mural_region=uncertain,
        stats={"lumen_mean_hu": round(lu_mean, 1), "plaque_threshold_hu": round(thr, 1)},
    )


def _keep_3d(mask, min_slices):
    lab, n = nd.label(mask > 0, structure=np.ones((3, 3, 3)))
    if n == 0:
        return mask.astype(np.uint8)
    out = np.zeros_like(mask, np.uint8)
    for i in range(1, n + 1):
        if len(np.where((lab == i).any(axis=(1, 2)))[0]) >= min_slices:
            out[lab == i] = 1
    return out


# ---------------------------------------------------------------------------
# Metrikák
# ---------------------------------------------------------------------------
def eval_metrics_2d(pred, ref, res_mm):
    """Dice, HD95, ASSD (mm), területeltérés %, túl/alul-szegmentálás (mm²)."""
    a = pred > 0
    b = ref > 0
    inter = int((a & b).sum())
    sa = int(a.sum())
    sb = int(b.sum())
    dice = 2 * inter / (sa + sb) if (sa + sb) else float("nan")
    px = res_mm * res_mm
    over = int((a & ~b).sum()) * px
    under = int((b & ~a).sum()) * px
    area_diff = 100 * (sa - sb) / sb if sb else float("nan")
    hd95 = assd = float("nan")
    if a.any() and b.any():
        from scipy.ndimage import binary_erosion, distance_transform_edt

        sar = a ^ binary_erosion(a)
        sbr = b ^ binary_erosion(b)
        da = distance_transform_edt(~a, sampling=res_mm)
        db = distance_transform_edt(~b, sampling=res_mm)
        d_ab = db[sar]
        d_ba = da[sbr]
        both = np.concatenate([d_ab, d_ba])
        assd = float(both.mean())
        hd95 = float(np.percentile(both, 95))
    return {
        "dice": round(dice, 4),
        "hd95_mm": round(hd95, 2),
        "assd_mm": round(assd, 2),
        "area_diff_pct": round(area_diff, 1),
        "over_seg_mm2": round(over, 1),
        "under_seg_mm2": round(under, 1),
    }


def contour_quality(R, angles):
    """Referencia-mentes minőség: szögirányú tüskésség + hosszanti jitter."""
    valid = R.sum(axis=1) > 0
    Rv = R[valid]
    if len(Rv) < 3:
        return {"spikiness": float("nan"), "longitudinal_jitter": float("nan")}
    d2 = Rv[:, np.r_[1 : Rv.shape[1], 0]] - 2 * Rv + Rv[:, np.r_[Rv.shape[1] - 1, 0 : Rv.shape[1] - 1]]
    spike = float(np.mean(d2**2))
    jit = float(np.mean(np.std(np.diff(Rv, axis=0), axis=0)))
    return {"spikiness": round(spike, 3), "longitudinal_jitter": round(jit, 3)}


def bone_leak_fraction(outer, ct, bone_hu=300.0):
    """Az outer-perem azon hányada, amely csont-HU (>bone_hu) mellett fut (kifolyás jelző)."""
    from scipy.ndimage import binary_erosion

    frac = []
    for l in range(outer.shape[0]):
        o = outer[l] > 0
        if not o.any():
            continue
        ring = o ^ binary_erosion(o)
        near_bone = nd.binary_dilation(ct[l] > bone_hu, iterations=1) & ring
        frac.append(near_bone.sum() / max(1, ring.sum()))
    return round(float(np.mean(frac)) if frac else 0.0, 4)
