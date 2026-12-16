"""Outer-vessel + thrombus finomítás a KIEGYENESÍTETT térben — kétrezsimes, alak-stabil.

A specifikáció szerint (a straightened, centerline-ra merőleges keresztmetszeteken):

OUTER (refine_outer_two_regime):
  - biztonságos belső maszkból (lumen + erős thrombusprior) indul;
  - poláris/radiális "balloon" növesztés a lumen-centroid körül;
  - KÉT REZSIM külön kezelve: normál/vékony falú szakaszon konzervatív, sima, lumenközeli határ;
    thrombusos/aneurysmás szakaszon tágulás, HA azt több egymást követő szelet + a TS–lumen
    különbség + az alacsonyabb HU-jú murális régió + a 3D folytonosság is alátámasztja;
  - második refine passz: ahol túl szűk maradt → kifelé nő, ahol kifolyt → visszahúzódik
    (robusztus hosszanti mediánhoz reconcile);
  - alak-cleanup: tüske-eltávolítás (szög-medián), radiális + hosszanti simítás, falvastagság-korlát.

THROMBUS (refine_thrombus):
  - kezdő thrombus = murális + HU-sáv + homogenitás + lumenkapcsolat + 3D folytonosság;
  - MÁSODIK KITERJESZTÉSI passz: a megtalált thrombus környezetében hasonló intenzitású,
    hasonló textúrájú, radiálisan szomszédos, a szomszéd szeleteken is jelen lévő murális
    régió óvatos bevonása (HU-hasonlósághoz kapuzott 3D region grow);
  - GYENGE alak/folytonossági prior: az excentrikus/aszimmetrikus növekedés ENGEDETT (nincs
    szimmetrizálás, nincs merev ovális kényszer), de a rövid, tüskés, cikkcakkos, levált vagy
    hirtelen megjelenő nyúlványok büntetve (opening + 3D perzisztencia + simítás).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import scipy.ndimage as nd
from skimage.draw import polygon as sk_polygon
from skimage.morphology import closing as sk_closing
from skimage.morphology import disk
from skimage.morphology import opening as sk_opening

logger = logging.getLogger("pcct")


# ---------------------------------------------------------------------------
# Poláris segédek
# ---------------------------------------------------------------------------
def _centroid(mask2d: np.ndarray, H: int, W: int) -> tuple[float, float]:
    ys, xs = np.where(mask2d)
    if len(ys) == 0:
        return H / 2.0, W / 2.0
    return float(ys.mean()), float(xs.mean())


def _polar(
    img: np.ndarray, cy: float, cx: float, angles: np.ndarray, radii: np.ndarray, order: int = 1, cval: float = -1000.0
) -> np.ndarray:
    A, R = np.meshgrid(angles, radii, indexing="ij")
    ys = cy + R * np.sin(A)
    xs = cx + R * np.cos(A)
    prof = nd.map_coordinates(img, [ys.ravel(), xs.ravel()], order=order, mode="constant", cval=cval)
    return prof.reshape(len(angles), len(radii))


def _outer_radius_of_mask(mask_prof: np.ndarray) -> np.ndarray:
    """Minden szögre a legkülső sugár, ahol a maszk jelen van (0 ha nincs)."""
    ntheta, nr = mask_prof.shape
    out = np.zeros(ntheta)
    for a in range(ntheta):
        idx = np.where(mask_prof[a] > 0.5)[0]
        out[a] = float(idx[-1]) if len(idx) else 0.0
    return out


def rasterize_from_radii(R: np.ndarray, centers: np.ndarray, H: int, W: int, angles: np.ndarray) -> np.ndarray:
    """r(θ,L) + per-szelet centroid → kitöltött, zárt maszk (L,H,W)."""
    L = R.shape[0]
    out = np.zeros((L, H, W), np.uint8)
    for l in range(L):
        if R[l].max() <= 0:
            continue
        cy, cx = centers[l]
        ys = cy + R[l] * np.sin(angles)
        xs = cx + R[l] * np.cos(angles)
        rr, cc = sk_polygon(ys, xs, shape=(H, W))
        out[l, rr, cc] = 1
    return out


def keep_central_3d(mask: np.ndarray) -> np.ndarray:
    m = mask > 0
    lab, n = nd.label(m, structure=np.ones((3, 3, 3)))
    if n == 0:
        return np.zeros_like(mask, dtype=np.uint8)
    cy, cx = m.shape[1] // 2, m.shape[2] // 2
    keep = set(np.unique(lab[:, cy, cx])) - {0}
    if not keep:
        sizes = np.bincount(lab.ravel())
        sizes[0] = 0
        keep = {int(np.argmax(sizes))}
    return np.isin(lab, list(keep)).astype(np.uint8)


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


def _keep_lumen_connected_3d(mask: np.ndarray, lumen_dil: np.ndarray, min_slices: int, min_comp_px: int) -> np.ndarray:
    """Csak a LUMENHEZ kapcsolódó (a dilatált lumennel érintkező), többszeletes, elég nagy 3D
    komponensek maradnak — a kis levált szigetek és a zsírba/szomszéd szervbe futó részek ki."""
    lab, n = nd.label(mask > 0, structure=np.ones((3, 3, 3)))
    if n == 0:
        return mask.astype(np.uint8)
    out = np.zeros_like(mask, dtype=np.uint8)
    for i in range(1, n + 1):
        comp = lab == i
        zs = np.where(comp.any(axis=(1, 2)))[0]
        if len(zs) < min_slices or int(comp.sum()) < min_comp_px:
            continue
        if (comp & (lumen_dil > 0)).any():  # közvetlenül a lumenhez csatlakozik
            out[comp] = 1
    return out


# ---------------------------------------------------------------------------
# OUTER — kétrezsimes radiális határ
# ---------------------------------------------------------------------------
@dataclass
class OuterResult:
    outer: np.ndarray
    R: np.ndarray  # r(θ,L) px
    centers: np.ndarray  # (L,2) cy,cx
    lum_r: np.ndarray  # lumen sugár (θ,L)
    regime_thrombotic: np.ndarray  # (θ,L) bool: tágulási rezsim
    stats: dict = field(default_factory=dict)


def refine_outer_two_regime(
    ct: np.ndarray,
    lumen: np.ndarray,
    ts_prior: np.ndarray | None,
    thrombus_prior: np.ndarray | None,
    res_mm: float,
    cfg: dict[str, Any],
) -> OuterResult:
    L, H, W = ct.shape
    ntheta = int(cfg.get("n_angles", 240))
    Rmax = int(min(H, W) // 2 - 1)
    angles = np.linspace(0, 2 * np.pi, ntheta, endpoint=False)
    radii = np.arange(0, Rmax, 1.0)

    fat_hu = float(cfg.get("fat_threshold_hu", -30.0))
    fat_run = int(cfg.get("fat_run", 4))
    lu_vals = ct[lumen > 0]
    lu_mean = float(np.median(lu_vals)) if lu_vals.size else 300.0
    mural_margin = float(cfg.get("mural_contrast_margin_hu", 80.0))
    mural_lo = float(cfg.get("mural_lower_hu", -20.0))
    # relatív (lumen-kontraszthoz) ÉS abszolút lágyszövet-plafon: a murális/thrombus HU abszolút
    # ~<130, függetlenül a lumen kontrasztjától (erős PCCT-kontrasztnál a relatív egyedül 600+ lenne)
    mural_hi = min(lu_mean - mural_margin, float(cfg.get("mural_abs_ceiling_hu", 130.0)))

    thin_wall = float(cfg.get("normal_wall_mm", 1.6)) / res_mm  # normál rezsim vékony fal
    min_wall = float(cfg.get("min_wall_mm", 0.6)) / res_mm
    max_wall = float(cfg.get("max_wall_mm", 30.0)) / res_mm  # abszolút falvastagság-korlát
    max_expand = float(cfg.get("max_expand_mm", 28.0)) / res_mm
    mural_frac_thr = float(cfg.get("mural_frac_threshold", 0.35))  # ennyi murális hányad = tágulási rezsim
    ts_margin = float(cfg.get("ts_prior_margin_mm", 1.0)) / res_mm

    R0 = np.zeros((L, ntheta), np.float32)
    lum_r = np.zeros((L, ntheta), np.float32)
    regime = np.zeros((L, ntheta), bool)
    centers = np.zeros((L, 2), np.float32)

    for l in range(L):
        lm = lumen[l] > 0
        cy, cx = _centroid(lm, H, W)
        centers[l] = (cy, cx)
        if not lm.any():
            continue
        hu = _polar(ct[l], cy, cx, angles, radii, order=1, cval=ct[l].min())
        lp = _polar(lm.astype(np.float32), cy, cx, angles, radii, order=0, cval=0)
        lr = _outer_radius_of_mask(lp)
        tp = None
        if ts_prior is not None:
            tpp = _polar(ts_prior[l].astype(np.float32), cy, cx, angles, radii, order=0, cval=0)
            tp = _outer_radius_of_mask(tpp)
        thp = None
        if thrombus_prior is not None:
            thpp = _polar(thrombus_prior[l].astype(np.float32), cy, cx, angles, radii, order=0, cval=0)
            thp = _outer_radius_of_mask(thpp)
        lum_r[l] = lr
        nr = len(radii)
        l0 = np.maximum(lr, 1).astype(int)  # (ntheta,)
        # --- zsír-alapú külső határ a lumenen túl (vektorizált, tartós run) ---
        fat = hu < fat_hu
        cf = np.concatenate([np.zeros((ntheta, 1)), np.cumsum(fat, axis=1)], axis=1)
        nseg = nr - fat_run + 1
        rr = np.arange(nseg)
        runsum = cf[:, rr + fat_run] - cf[:, rr]  # (ntheta, nseg)
        sustained = np.zeros((ntheta, nr), bool)
        sustained[:, :nseg] = runsum >= fat_run - 0.5
        ridx = np.arange(nr)
        beyond = sustained & (ridx[None, :] > l0[:, None])
        has = beyond.any(1)
        fat_b = np.where(has, beyond.argmax(1), nr - 1).astype(float)
        # --- murális bizonyíték a lumenperemen TÚL (l0+1 .. fat_b), cumsum ---
        # a lumen közvetlen pereme részleges-térfogatú → kihagyjuk (l0+1-től indulunk)
        mural = (hu >= mural_lo) & (hu <= mural_hi)
        cm = np.concatenate([np.zeros((ntheta, 1)), np.cumsum(mural, axis=1)], axis=1)
        lo_i = np.clip(l0 + 1, 0, nr)
        hi_i = np.clip(fat_b.astype(int), lo_i, nr)
        mural_cnt = cm[np.arange(ntheta), hi_i] - cm[np.arange(ntheta), lo_i]
        seglen = np.maximum(hi_i - lo_i, 1)
        mural_frac = mural_cnt / seglen
        min_mural = float(cfg.get("min_mural_px", 2))  # ennyi murális voxel kell a táguláshoz
        # --- rezsim + cél-sugár ---
        ts_support = (tp > l0 + ts_margin) if tp is not None else np.zeros(ntheta, bool)
        th_support = (thp > l0 + 1) if thp is not None else np.zeros(ntheta, bool)
        thrombotic = ((mural_cnt >= min_mural) & (mural_frac >= mural_frac_thr)) | ts_support | th_support
        regime[l] = thrombotic
        # cél-sugár. FONTOS: ahol NINCS zsírsík (has=False, az aorta szomszéd szervhez simul),
        # NE táguljunk vakon max_expand-ig (kifolyás!), hanem az anatómiai prior (TS / thrombus-prior)
        # a korlát; zsírsík esetén a zsírhatár a cél.
        ts_edge = tp if tp is not None else np.zeros(ntheta)
        th_edge = thp if thp is not None else np.zeros(ntheta)
        prior_edge = np.minimum(np.maximum(ts_edge, th_edge), l0 + max_expand)
        target_thromb = np.where(has, np.minimum(fat_b, l0 + max_expand), np.maximum(l0 + thin_wall, prior_edge))
        target = np.where(thrombotic, target_thromb, l0 + thin_wall)
        if thp is not None:
            target = np.where(th_support, np.maximum(target, np.minimum(thp, l0 + max_expand)), target)
        R0[l] = np.maximum(target, l0 + min_wall)

    # --- 2. refine passz: robusztus hosszanti reconcile (leak vissza, szűkület ki) ---
    wall = R0 - lum_r
    cont = int(cfg.get("continuity_slices", 4))
    tol = float(cfg.get("reconcile_tol_mm", 3.0)) / res_mm
    wall_medL = nd.median_filter(wall, size=(2 * cont + 1, 1), mode="nearest")
    off = np.abs(wall - wall_medL) > tol
    wall = np.where(off, wall_medL, wall)  # egy-szeletes leak/összeesés cseréje

    # --- alak-cleanup: szög-medián (tüske) + kifelé-tüske klip + gauss (θ wrap, L) + falkorlát ---
    amed = int(cfg.get("angular_median_bins", 7))
    if amed > 1:
        wall = nd.median_filter(wall, size=(1, amed), mode="wrap")
    # kifelé álló tüskék levágása a szög-median envelopehoz (a rövid, cikkcakkos nyúlvány ellen)
    ang_med = nd.median_filter(wall, size=(1, max(amed, 9)), mode="wrap")
    spike_tol = float(cfg.get("outer_spike_tol_mm", 2.5)) / res_mm
    wall = np.minimum(wall, ang_med + spike_tol)
    wall = nd.gaussian_filter1d(wall, float(cfg.get("smooth_theta", 3.0)), axis=1, mode="wrap")
    wall = nd.gaussian_filter1d(wall, float(cfg.get("smooth_l", 2.0)), axis=0, mode="nearest")
    wall = np.clip(wall, min_wall, max_wall)
    R = lum_r + wall

    outer = rasterize_from_radii(R, centers, H, W, angles)
    outer = (outer | (lumen > 0)).astype(np.uint8)
    # per-szelet morfológiai simítás: opening (tüske/nyúlvány le) + closing (bevágás kitöltve)
    op = int(cfg.get("outer_open_px", 2))
    cl = int(cfg.get("outer_close_px", 2))
    for l in range(L):
        if not outer[l].any():
            continue
        m = outer[l] > 0
        if op > 0:
            m = sk_opening(m, disk(op))
        if cl > 0:
            m = sk_closing(m, disk(cl))
        m = m | (lumen[l] > 0)  # a lument mindig tartalmazza
        outer[l] = nd.binary_fill_holes(m).astype(np.uint8)
    outer = keep_central_3d(outer)

    frac_thromb = float(regime.mean())
    return OuterResult(
        outer=outer,
        R=R,
        centers=centers,
        lum_r=lum_r.T,
        regime_thrombotic=regime.T,
        stats={
            "lumen_mean_hu": round(lu_mean, 1),
            "mural_hu_band": [round(mural_lo, 1), round(mural_hi, 1)],
            "frac_rays_thrombotic": round(frac_thromb, 3),
        },
    )


# ---------------------------------------------------------------------------
# OUTER — KÖZÖS r(z,θ) felület (aktív kontúr) + két-független-bizonyíték kapu
# ---------------------------------------------------------------------------
@dataclass
class JointOuterResult:
    outer: np.ndarray
    R: np.ndarray  # r(z,θ)
    lum_r: np.ndarray  # (z,θ)
    baseline: np.ndarray  # konzervatív alap (lumen + vékony fal)
    cap: np.ndarray  # anatómiai felső korlát (zsír/csont/gáz/TS)
    n_evidence: np.ndarray  # (z,θ) hány független bizonyíték támogatja a tágulást
    window_stability: dict  # melyik HU-ablakon legstabilabb a hosszanti határ
    stats: dict = field(default_factory=dict)
    R_precut: np.ndarray | None = None  # a barrier-vágás ELŐTTI r(z,θ) (QC)
    barrier_line: np.ndarray | None = None  # a legerősebb barrier sugara (z,θ) (QC)
    centers: np.ndarray | None = None  # (L,2) per-szelet lumen-centroid


def _radial_features(ct_slice, lm, cy, cx, angles, radii, fat_hu, windows):
    """Poláris HU + neg. radiális gradiens több HU-ablakon (a küszöbök NYERS HU-n)."""
    hu = _polar(ct_slice, cy, cx, angles, radii, order=1, cval=ct_slice.min())
    lp = _polar(lm.astype(np.float32), cy, cx, angles, radii, order=0, cval=0)
    lr = _outer_radius_of_mask(lp)
    grads = {}
    for name, (lo, hi) in windows.items():
        w = np.clip((hu - lo) / max(hi - lo, 1.0), 0.0, 1.0)  # ablak csak a gradienshez
        g = -np.gradient(w, axis=1)  # kifelé csökkenő intenzitás = pozitív
        grads[name] = np.maximum(g, 0.0)
    return hu, lr, grads


def _fill_surface(obs: np.ndarray, valid: np.ndarray, angles: np.ndarray) -> np.ndarray:
    """A hiányzó (nem-megfigyelt) (z,θ) pontokat SZÖGIRÁNYBAN (wrap), majd hosszanti irányban
    interpolálja a megfigyelt értékekből → folytonos felület a zsír-mentes réseken át is."""
    L, T = obs.shape
    out = obs.copy()
    ext_a = np.concatenate([angles, angles + 2 * np.pi, angles + 4 * np.pi])
    for z in range(L):
        v = valid[z]
        if v.sum() >= 2:
            xs = angles[v]
            ys = obs[z][v]
            xe = np.concatenate([xs, xs + 2 * np.pi, xs + 4 * np.pi])
            ye = np.tile(ys, 3)
            out[z] = np.interp(angles + 2 * np.pi, xe, ye)
        elif v.sum() == 1:
            out[z] = obs[z][v][0]
        else:
            out[z] = np.nan
    # hosszanti kitöltés a maradék NaN sorokra (θ-oszloponként)
    for t in range(T):
        col = out[:, t]
        m = np.isfinite(col)
        if m.sum() >= 2:
            out[:, t] = np.interp(np.arange(L), np.where(m)[0], col[m])
        elif m.sum() == 1:
            out[:, t] = col[m][0]
    return out


def refine_outer_joint(
    ct: np.ndarray,
    lumen: np.ndarray,
    ts_prior: np.ndarray | None,
    thrombus_prior: np.ndarray | None,
    res_mm: float,
    cfg: dict[str, Any],
    exclusion: np.ndarray | None = None,
    plaque: np.ndarray | None = None,
) -> JointOuterResult:
    """Közös r(z,θ) outer-felület. Az outer a TELJES aorta-keresztmetszet külső burka:
    outer = lumen + thrombus + érfal + meszes plakk → a valódi ér-tartalom→periaorticus zsír
    HATÁRIG tart (NEM a thrombus/alacsony-HU régió széléig). A meszes/kontrasztos fal NEM kizárás,
    hanem az outer része. A HOSSZANTI folytonosság az elsődleges határbizonyíték: a megfigyelt
    zsír-határt robusztusan simítjuk z és θ mentén, a szervbe-folyást (a szomszédoknál sokkal nagyobb
    zsír-obs) outlierként eldobva; a zsír-mentes réseket a folytonosság tölti ki. Csak a VASTAG,
    távoli csigolya kizáró; a vékony fal-meszesedést az outer körülzárja.
    """
    L, H, W = ct.shape
    ntheta = int(cfg.get("n_angles", 240))
    Rmax = int(min(H, W) // 2 - 1)
    angles = np.linspace(0, 2 * np.pi, ntheta, endpoint=False)
    radii = np.arange(0, Rmax, 1.0)
    nr = len(radii)

    fat_hu = float(cfg.get("fat_threshold_hu", -30.0))
    fat_run = int(cfg.get("fat_run", 4))
    bone_hu = float(cfg.get("bone_threshold_hu", 300.0))
    bone_run = int(cfg.get("bone_run_min", 6))  # csak VASTAG csont (csigolya) kizár
    gas_hu = float(cfg.get("gas_threshold_hu", -350.0))
    gas_run = int(cfg.get("gas_run_min", 5))
    thin_wall = float(cfg.get("normal_wall_mm", 1.6)) / res_mm
    min_wall = float(cfg.get("min_wall_mm", 0.6)) / res_mm
    max_expand = float(cfg.get("max_expand_mm", 40.0)) / res_mm
    windows = {"soft": (-160.0, 240.0), "wall": (-50.0, 350.0), "angio": (100.0, 700.0)}

    lum_r = np.zeros((L, ntheta), np.float32)
    obs = np.zeros((L, ntheta), np.float32)  # megfigyelt zsír-határ (ér-tartalom→zsír)
    has_fat = np.zeros((L, ntheta), bool)
    cap = np.full((L, ntheta), nr - 1.0, np.float32)
    ts_r_all = np.zeros((L, ntheta), np.float32)
    centers = np.zeros((L, 2), np.float32)
    win_energy = {k: 0.0 for k in windows}
    barrier = np.zeros((L, ntheta, nr), np.float32)  # külső-határ él-erősség (gyenge is), a leak-vágáshoz
    drop_soft = float(cfg.get("barrier_drop_hu", 22.0))  # ekkora TARTÓS kifelé-csökkenés = külső él-jelölt
    b_ki = int(cfg.get("barrier_inner_k", 3))
    b_ko = int(cfg.get("barrier_outer_k", 7))
    b_gap = 1

    def _first_run(mask_bnd, runlen):  # első tartós run kezdete (θ,r)-ből
        cf = np.concatenate([np.zeros((ntheta, 1)), np.cumsum(mask_bnd, axis=1)], axis=1)
        nseg = nr - runlen + 1
        rs = cf[:, np.arange(nseg) + runlen] - cf[:, np.arange(nseg)]
        sust = np.zeros((ntheta, nr), bool)
        sust[:, :nseg] = rs >= runlen - 0.5
        return sust

    for l in range(L):
        lm = lumen[l] > 0
        cy, cx = _centroid(lm, H, W)
        centers[l] = (cy, cx)
        if not lm.any():
            continue
        hu, lr, grads = _radial_features(ct[l], lm, cy, cx, angles, radii, fat_hu, windows)
        lum_r[l] = lr
        l0 = np.maximum(lr, 1).astype(int)
        ridx = np.arange(nr)
        guard = int(round(min_wall)) + 1
        beyond = ridx[None, :] > (l0[:, None] + guard)
        # BARRIER (külső-határ él-jelölt, GYENGE is): radiális neg-gradiens * TARTÓS kifelé HU-csökkenés.
        # A belső élek (lumen→thrombus, thrombus→sűrűbb fal, →meszes) NEM csökkennek kifelé → nem barrier;
        # a valódi külső határnál kifelé periaorticus (zsír/lágyrész) → tartós csökkenés → barrier.
        chu = np.concatenate([np.zeros((ntheta, 1)), np.cumsum(hu, axis=1)], axis=1)
        gsm = nd.uniform_filter1d(hu, size=3, axis=1, mode="nearest")
        neg_grad = np.maximum(-(gsm[:, 1:] - gsm[:, :-1]), 0.0)
        neg_grad = np.concatenate([neg_grad, neg_grad[:, -1:]], axis=1)
        inner_m = np.zeros((ntheta, nr))
        outer_m = np.zeros((ntheta, nr))
        for r in range(b_ki, nr - b_gap - b_ko):
            inner_m[:, r] = (chu[:, r] - chu[:, r - b_ki]) / b_ki
            outer_m[:, r] = (chu[:, r + b_gap + b_ko] - chu[:, r + b_gap]) / b_ko
        drp = inner_m - outer_m  # tartós kifelé-csökkenés
        b = neg_grad * (drp >= drop_soft)
        b[~beyond] = 0.0
        barrier[l] = b
        within = ridx[None, :] <= (l0[:, None] + max_expand)
        # MEGFIGYELÉS: a legelső tartós periaorticus zsír a lumenen túl = az ér-tartalom külső határa
        # (a köztes thrombus/fal/meszesedés mind NEM-zsír → beleesik az outerbe)
        fat_sust = _first_run(hu < fat_hu, fat_run) & beyond & within
        has_fat[l] = fat_sust.any(1)
        obs[l] = np.where(has_fat[l], fat_sust.argmax(1).astype(float), np.nan)
        # VASTAG csont (csigolya) / GÁZ (bél) = hard kizárás; vékony fal-meszesedés NEM
        bone_sust = _first_run(hu > bone_hu, bone_run) & beyond
        gas_sust = _first_run(hu < gas_hu, gas_run) & beyond
        bone_c = np.where(bone_sust.any(1), bone_sust.argmax(1), nr - 1).astype(float)
        gas_c = np.where(gas_sust.any(1), gas_sust.argmax(1), nr - 1).astype(float)
        cap[l] = np.minimum(np.minimum(bone_c, gas_c), l0 + max_expand)
        if ts_prior is not None:
            tpp = _polar(ts_prior[l].astype(np.float32), cy, cx, angles, radii, order=0, cval=0)
            ts_r_all[l] = _outer_radius_of_mask(tpp)
            # TS-prior + generózus margó FELSŐ korlátként: a durva, zsírsík-nélküli szervbe-folyást
            # levágja, de a valós (excentrikus) thrombust TS+slack-ig meghagyja. Ahol nincs TS
            # (ts_r=0), a TS-korlát nem köt.
            ts_slack = float(cfg.get("max_thrombus_beyond_ts_mm", 12.0)) / res_mm
            ts_bound = np.where(ts_r_all[l] > 0, ts_r_all[l] + ts_slack, cap[l])
            cap[l] = np.minimum(cap[l], np.maximum(ts_bound, l0 + thin_wall))
        if exclusion is not None:
            ep = _polar(exclusion[l].astype(np.float32), cy, cx, angles, radii, order=0, cval=0)
            ex_b = (ep > 0) & beyond
            cap[l] = np.minimum(cap[l], np.where(ex_b.any(1), ex_b.argmax(1), nr - 1).astype(float))
        for name, g in grads.items():  # melyik ablak stabilabb hosszanti él
            win_energy[name] += float(g[beyond].sum())

    baseline = lum_r + thin_wall

    # --- ANTI-LEAK: a szomszédokhoz képest kiugró zsír-obs = szervbe folyás → megfigyeletlen ---
    valid = has_fat & np.isfinite(obs)
    obs_f = np.where(valid, obs, np.nan)
    med = nd.median_filter(np.nan_to_num(obs_f, nan=0.0), size=(7, 15), mode="nearest")
    # ott legyen érvényes a median, ahol elég megfigyelés van a környéken
    vcount = nd.uniform_filter(valid.astype(float), size=(7, 15), mode="nearest") * (7 * 15)
    med_ok = vcount >= 8
    leak_tol = float(cfg.get("leak_tol_mm", 6.0)) / res_mm
    leak = valid & med_ok & (obs > med + leak_tol)  # obs >> helyi medián → leak
    valid = valid & ~leak

    # --- HOSSZANTI-ELSŐDLEGES közös felület: megfigyelt zsír-határ → folytonos kitöltés → simítás ---
    obs_c = np.clip(np.where(valid, obs, np.nan), baseline, cap)
    R = _fill_surface(obs_c, valid, angles)  # szög+hosszanti interpoláció a réseken
    # ahol sehol sincs megfigyelés a törzsben: TS-prior, különben baseline
    isn = ~np.isfinite(R)
    R = np.where(isn, np.maximum(ts_r_all, baseline), R)
    R = np.clip(R, baseline, cap).astype(np.float32)
    # robusztus hosszanti + szög simítás (fokozatos aneurysma-tágulás megőrzése, tüske le)
    R = nd.median_filter(R, size=(int(cfg.get("long_med", 5)), int(cfg.get("ang_med2", 7))), mode="nearest")
    R = nd.gaussian_filter1d(R, float(cfg.get("smooth_l", 2.5)), axis=0, mode="nearest")
    R = nd.gaussian_filter1d(R, float(cfg.get("smooth_theta", 3.0)), axis=1, mode="wrap")
    R = np.clip(R, baseline, cap)
    R_precut = R.copy()

    # === BARRIER-MODELL: lokalizált kifolyások visszavágása az utolsó FOLYTONOS külső határig ===
    # (1) a barrier folytonosság-erősítése: z+θ menti simítás → a gyenge DE folytonos él megerősödik,
    #     az elszigetelt zaj-él elhalványul.
    barrier_c = nd.gaussian_filter(
        barrier, sigma=(float(cfg.get("barrier_smooth_z", 1.5)), float(cfg.get("barrier_smooth_theta", 1.5)), 0.0)
    )
    b_thr = float(cfg.get("barrier_thr", 8.0))
    # (2) robusztus, kiugrás-mentes határ NAGY ablakos mediánnal (a lokalizált leak KISEBBSÉG → kimarad,
    #     a SZÉLES aneurysma-dudor benne marad).
    lz = int(cfg.get("leak_median_z", 21))
    lt = int(cfg.get("leak_median_theta", 31))
    jump_tol = float(cfg.get("leak_jump_tol_mm", 4.0)) / res_mm
    # KÉTLÉPÉSES medián: az 1. kör leakjeit kizárva TISZTÁBB folytonos-határ referencia (a nagy,
    # tartós leak ne befolyásolja a mediánt) — így a nagy kiugrások is a valós határhoz vágódnak.
    med0 = nd.median_filter(R, size=(lz, lt), mode="nearest")
    R_noleak = np.where(R > med0 + jump_tol, med0, R)
    med_R = nd.median_filter(R_noleak, size=(lz, lt), mode="nearest")
    snap_tol = float(cfg.get("leak_snap_tol_mm", 3.0)) / res_mm
    protrusion = R > med_R + jump_tol
    # (3) a protrusion-sugarakon: a legKÜLSŐ erős barrier a [baseline, med_R+snap] sávban → oda vágunk vissza
    band_hi = np.minimum(np.minimum(med_R + snap_tol, R), cap)
    ridx3 = np.arange(nr)[None, None, :]
    qb = (barrier_c > b_thr) & (ridx3 >= baseline[:, :, None]) & (ridx3 <= band_hi[:, :, None])
    has_b = qb.any(2)
    outermost_b = (nr - 1 - np.argmax(qb[:, :, ::-1], axis=2)).astype(np.float32)
    R_cut = np.where(has_b, outermost_b, med_R)  # ha nincs barrier a sávban → a folytonos medián
    R = np.where(protrusion, np.minimum(R, R_cut), R)  # CSAK vág (sosem tágít)
    n_cut = int(protrusion.sum())
    # a vágások összemosása (folytonos marad), a valós (nem-protrusion) határ érintetlen
    R = nd.gaussian_filter1d(R, 1.5, axis=0, mode="nearest")
    R = nd.gaussian_filter1d(R, 1.5, axis=1, mode="wrap")
    R = np.clip(R, baseline, cap)
    barrier_line = np.where(barrier_c.max(2) > b_thr, barrier_c.argmax(2).astype(np.float32), np.nan)

    outer = rasterize_from_radii(R, centers, H, W, angles)
    outer = (outer | (lumen > 0)).astype(np.uint8)
    # a meszes plakk (ha van) az outer RÉSZE: az érfallal összefüggő plakkot bezárjuk
    if plaque is not None:
        pl_near = nd.binary_dilation(outer > 0, iterations=int(cfg.get("plaque_link_px", 3))) & (plaque > 0)
        outer = (outer | pl_near).astype(np.uint8)
    op = int(cfg.get("outer_open_px", 1))
    cl = int(cfg.get("outer_close_px", 3))
    for l in range(L):
        if not outer[l].any():
            continue
        m = outer[l] > 0
        if op > 0:
            m = sk_opening(m, disk(op))
        if cl > 0:
            m = sk_closing(m, disk(cl))
        m = m | (lumen[l] > 0)
        outer[l] = nd.binary_fill_holes(m).astype(np.uint8)
    outer = keep_central_3d(outer)

    win_stab = {k: round(v, 1) for k, v in win_energy.items()}
    best_win = max(win_energy, key=win_energy.get) if win_energy else "soft"
    stats = {
        "frac_fat_boundary_obs": round(float(has_fat.mean()), 3),
        "frac_leaks_removed": round(float(leak.mean()), 4),
        "barrier_leak_cut_rays": int(n_cut),
        "barrier_leak_cut_frac": round(float(n_cut) / max(int((lum_r > 0).sum()), 1), 4),
        "window_energy": win_stab,
        "most_stable_window": best_win,
    }
    return JointOuterResult(
        outer=outer,
        R=R,
        lum_r=lum_r,
        baseline=baseline,
        cap=cap,
        n_evidence=valid.astype(int),
        window_stability=win_stab,
        stats=stats,
        R_precut=R_precut,
        barrier_line=barrier_line,
        centers=centers,
    )


def edge_stop_snap(outer_v5: np.ndarray, ct: np.ndarray, lumen: np.ndarray, res_mm: float, cfg: dict[str, Any]):
    """BOUNDED lokális edge-stop / contour-snapping a v5 outer kontúron (a v5 a prior).

    Csak ott húzza VISSZA a kontúrt, ahol a kontúron BELÜL (egy kis, bounded sávban) erős KÜLSŐ
    szövethatár (barrier: gradiens + tartós kifelé HU-csökkenés → periaorticus a határon kívül) van,
    ÉS azt több szomszédos szög + szomszédos szelet is támogatja. Sosem tágít, a visszahúzás
    <= snap_max_pullback_mm. A thrombust/valódi aneurysmát NEM érinti: a barrier csak akkor tüzel,
    ha a határon KÍVÜL periaorticus (HU-csökkenés) van — thrombusnál nincs kifelé-csökkenés → nincs snap.
    """
    L, H, W = ct.shape
    ntheta = int(cfg.get("n_angles", 240))
    Rmax = int(min(H, W) // 2 - 1)
    angles = np.linspace(0, 2 * np.pi, ntheta, endpoint=False)
    radii = np.arange(0, Rmax, 1.0)
    nr = len(radii)
    fat_hu = float(cfg.get("fat_threshold_hu", -30.0))
    windows = {"soft": (-160.0, 240.0)}
    drop_soft = float(cfg.get("barrier_drop_hu", 22.0))
    b_ki = int(cfg.get("barrier_inner_k", 3))
    b_ko = int(cfg.get("barrier_outer_k", 7))
    b_gap = 1
    max_pull = float(cfg.get("snap_max_pullback_mm", 4.0)) / res_mm
    min_gap = float(cfg.get("snap_min_gap_px", 1.0))
    b_thr = float(cfg.get("snap_barrier_thr", 12.0))

    lum_r = np.zeros((L, ntheta), np.float32)
    R_v5 = np.zeros((L, ntheta), np.float32)
    barrier = np.zeros((L, ntheta, nr), np.float32)
    centers = np.zeros((L, 2), np.float32)
    for l in range(L):
        lm = lumen[l] > 0
        cy, cx = _centroid(lm, H, W)
        centers[l] = (cy, cx)
        if not lm.any():
            continue
        hu, lr, _ = _radial_features(ct[l], lm, cy, cx, angles, radii, fat_hu, windows)
        op = _polar(outer_v5[l].astype(np.float32), cy, cx, angles, radii, order=0, cval=0)
        lum_r[l] = lr
        R_v5[l] = _outer_radius_of_mask(op)
        l0 = np.maximum(lr, 1).astype(int)
        ridx = np.arange(nr)
        beyond = ridx[None, :] > (l0[:, None] + int(round(float(cfg.get("min_wall_mm", 0.6)) / res_mm)) + 1)
        chu = np.concatenate([np.zeros((ntheta, 1)), np.cumsum(hu, axis=1)], axis=1)
        gsm = nd.uniform_filter1d(hu, size=3, axis=1, mode="nearest")
        neg_grad = np.maximum(-(gsm[:, 1:] - gsm[:, :-1]), 0.0)
        neg_grad = np.concatenate([neg_grad, neg_grad[:, -1:]], axis=1)
        inner_m = np.zeros((ntheta, nr))
        outer_m = np.zeros((ntheta, nr))
        for r in range(b_ki, nr - b_gap - b_ko):
            inner_m[:, r] = (chu[:, r] - chu[:, r - b_ki]) / b_ki
            outer_m[:, r] = (chu[:, r + b_gap + b_ko] - chu[:, r + b_gap]) / b_ko
        b = neg_grad * ((inner_m - outer_m) >= drop_soft)
        b[~beyond] = 0.0
        barrier[l] = b

    # folytonosság-erősítés (szomszédos szög + szelet támogatás)
    barrier_c = nd.gaussian_filter(
        barrier, sigma=(float(cfg.get("barrier_smooth_z", 1.5)), float(cfg.get("barrier_smooth_theta", 1.5)), 0.0)
    )
    # CSAK a LOKÁLISAN kidudorodó sugarakat snappeljük: a sima, folytonos határt (a szomszédok
    # mediánját) NEM érintjük — így nem globális zsugorítás, csak a maradék pár-mm-es túlnyúlás javul.
    lz = int(cfg.get("snap_median_z", 15))
    lt = int(cfg.get("snap_median_theta", 25))
    med_R = nd.median_filter(R_v5, size=(lz, lt), mode="nearest")
    small_jump = float(cfg.get("snap_small_jump_mm", 1.5)) / res_mm
    bulge = R_v5 > med_R + small_jump  # lokális kidudorodás a sima határhoz képest
    # a kidudorodó sugárnál a legKÜLSŐ erős barrier a [max(med_R, R_v5-max_pull), R_v5-min_gap] sávban
    band_lo = np.maximum(np.maximum(R_v5 - max_pull, med_R - 1.0), lum_r + 1)
    band_hi = R_v5 - min_gap
    ridx3 = np.arange(nr)[None, None, :]
    within = (ridx3 >= band_lo[:, :, None]) & (ridx3 <= band_hi[:, :, None])
    cand = np.where(within, barrier_c, 0.0)
    strongest = cand.max(2)
    r_snap = cand.argmax(2).astype(np.float32)
    ok = bulge & (strongest > b_thr)  # csak kidudorodás + erős barrier
    R_new = np.where(ok, r_snap, R_v5)
    R_new = np.clip(R_new, np.maximum(R_v5 - max_pull, med_R - 1.0), R_v5)  # BOUNDED, csak vissza
    # enyhe simítás (a snap ne legyen szögről-szögre ugráló)
    R_new = nd.median_filter(R_new, size=(1, 3), mode="wrap")
    R_new = nd.gaussian_filter1d(R_new, 1.0, axis=1, mode="wrap")
    R_new = np.clip(R_new, lum_r + 1, R_v5)

    outer_new = rasterize_from_radii(R_new, centers, H, W, angles)
    outer_new = (outer_new | (lumen > 0)).astype(np.uint8)
    outer_new = keep_central_3d(outer_new)
    for l in range(L):
        if outer_new[l].any():
            outer_new[l] = nd.binary_fill_holes(outer_new[l]).astype(np.uint8)
    n_snap = int(ok.sum())
    stats = {"snap_rays": n_snap, "snap_frac": round(n_snap / max(int((lum_r > 0).sum()), 1), 4)}
    return outer_new, stats


def clean_lumen(lumen: np.ndarray):
    """Lumen zajtisztítás: per-szelet LEGNAGYOBB összefüggő komponens + kis lyukak kitöltése +
    3D központi komponens; a fő lumenalakot NEM változtatja, csak a különálló kis szigeteket viszi el."""
    L = lumen.shape[0]
    out = np.zeros_like(lumen, dtype=np.uint8)
    islands = 0
    holes = 0
    for l in range(L):
        m = lumen[l] > 0
        if not m.any():
            continue
        lab, n = nd.label(m)
        sizes = np.bincount(lab.ravel())
        sizes[0] = 0
        keep = int(np.argmax(sizes))
        main = lab == keep
        islands += int(n - 1)
        filled = nd.binary_fill_holes(main)
        holes += int(filled.sum() - main.sum())
        out[l] = filled.astype(np.uint8)
    out3 = keep_central_3d(out)
    if int(out3.sum()) < 0.5 * int(out.sum()):  # ha a központi-3D túl sokat vágna → maradjon per-szelet
        out3 = out
    stats = {
        "islands_removed": int(islands),
        "holes_filled_px": int(holes),
        "lumen_px_before": int((lumen > 0).sum()),
        "lumen_px_after": int((out3 > 0).sum()),
    }
    return out3, stats


def _low_order_ref(r: np.ndarray, angles: np.ndarray, order: int = 2, iters: int = 4, k: float = 2.5):
    """Robusztus low-order (ellipszis-szerű) referencia-profil: harmonikus 0..order illesztés, a
    POZITÍV reziduumokat (protrusion) egyoldalasan lesúlyozva → a fő ovális tömeget képviseli."""
    cols = [np.ones_like(angles)]
    for h in range(1, order + 1):
        cols += [np.cos(h * angles), np.sin(h * angles)]
    X = np.stack(cols, axis=1)
    w = np.ones_like(r)
    fit = r.copy()
    for _ in range(iters):
        Wm = X * w[:, None]
        beta, *_ = np.linalg.lstsq(Wm, r * w, rcond=None)
        fit = X @ beta
        resid = r - fit
        s = np.median(np.abs(resid)) + 1e-6
        rr = resid / (k * s)
        w = np.where(resid > 0, 1.0 / (1.0 + rr**2), 1.0)  # protrusion (r>fit) lesúlyozva
    return fit


def _angular_run_width(exc_row: np.ndarray) -> np.ndarray:
    """Minden θ-hoz a KÖRKÖRÖS összefüggő True-run szélessége (szög-bin), amelyben benne van."""
    n = len(exc_row)
    out = np.zeros(n, np.float32)
    if not exc_row.any() or exc_row.all():
        return np.full(n, float(n) if exc_row.all() else 0.0, np.float32)
    # dupla tömb a wrap-hez
    d = np.concatenate([exc_row, exc_row])
    i = 0
    runs = []
    while i < 2 * n:
        if d[i]:
            j = i
            while j < 2 * n and d[j]:
                j += 1
            runs.append((i, j))
            i = j
        else:
            i += 1
    for a, b in runs:
        w = b - a
        for k in range(a, b):
            out[k % n] = max(out[k % n], min(w, n))
    return out


def shape_aware_debulge(outer: np.ndarray, ct: np.ndarray, lumen: np.ndarray, res_mm: float, cfg: dict[str, Any]):
    """SHAPE-AWARE bounded protrusion-eltávolítás: a lumen+outer együtt sima, csillagkonvex alak.
    Poláris r(θ) a lumen-centroid körül → robusztus r_smooth (széles szög-medián+gauss). Csak a
    KESKENY, gyenge-él-támogatású, nem-perzisztens lokális kidudorodásokat húzza vissza r_smooth felé
    (bounded); a SZÉLES, több szögön+szeleten át fennálló, jó él-támogatású valódi aneurysmát megőrzi.
    Nincs kemény circularity prior, nincs globális zsugorítás.
    """
    L, H, W = ct.shape
    ntheta = int(cfg.get("n_angles", 240))
    Rmax = int(min(H, W) // 2 - 1)
    angles = np.linspace(0, 2 * np.pi, ntheta, endpoint=False)
    radii = np.arange(0, Rmax, 1.0)
    nr = len(radii)
    fat_hu = float(cfg.get("fat_threshold_hu", -30.0))
    excess_tol = float(cfg.get("debulge_excess_tol_mm", 2.0)) / res_mm
    max_corr = float(cfg.get("debulge_max_corr_mm", 4.0)) / res_mm
    wide_ang = int(cfg.get("debulge_smooth_ang_bins", 41))
    sig_ang = float(cfg.get("debulge_smooth_ang_sigma", 4.0))
    narrow_deg = float(cfg.get("debulge_narrow_max_deg", 45.0))
    narrow_bins = narrow_deg / 360.0 * ntheta
    zwin = int(cfg.get("debulge_persist_z", 7))

    R = np.zeros((L, ntheta), np.float32)
    edge = np.zeros((L, ntheta), np.float32)
    lum_r = np.zeros((L, ntheta), np.float32)
    centers = np.zeros((L, 2), np.float32)
    for l in range(L):
        lm = lumen[l] > 0
        cy, cx = _centroid(lm, H, W)
        centers[l] = (cy, cx)
        if not lm.any():
            continue
        hu = _polar(ct[l], cy, cx, angles, radii, order=1, cval=ct[l].min())
        op = _polar(outer[l].astype(np.float32), cy, cx, angles, radii, order=0, cval=0)
        lp = _polar(lm.astype(np.float32), cy, cx, angles, radii, order=0, cval=0)
        R[l] = _outer_radius_of_mask(op)
        lum_r[l] = _outer_radius_of_mask(lp)
        gsm = nd.uniform_filter1d(hu, size=3, axis=1, mode="nearest")
        neg_grad = np.maximum(-(gsm[:, 1:] - gsm[:, :-1]), 0.0)
        neg_grad = np.concatenate([neg_grad, neg_grad[:, -1:]], axis=1)
        ri = np.clip(R[l].astype(int), 0, nr - 1)
        edge[l] = neg_grad[np.arange(ntheta), ri]  # él-támogatás a kontúrnál

    # robusztus sima referencia-profil (széles szög-medián + gauss) — a keskeny nyúlvány kimarad
    R_med = nd.median_filter(R, size=(1, wide_ang), mode="wrap")
    R_smooth = nd.gaussian_filter1d(R_med, sig_ang, axis=1, mode="wrap")
    R_smooth = np.minimum(R_smooth, R)  # a referencia ne legyen a kontúron kívül
    excess = R - R_smooth
    exc = excess > excess_tol
    # keskenység: a körkörös excess-run szélessége θ-nként
    run_w = np.stack([_angular_run_width(exc[l]) for l in range(L)], axis=0)
    narrow = np.clip(1.0 - run_w / max(narrow_bins, 1.0), 0.0, 1.0)  # keskeny → 1
    # perzisztencia: a szomszéd szeleteken is megvan-e (θ-nál)
    persist = nd.uniform_filter(exc.astype(float), size=(zwin, 1), mode="nearest")
    not_persist = np.clip(1.0 - persist / 0.6, 0.0, 1.0)  # nem-perzisztens → 1
    # gyenge él-támogatás
    e90 = np.percentile(edge[edge > 0], 90) if (edge > 0).any() else 1.0
    weak_edge = np.clip(1.0 - edge / (e90 + 1e-6), 0.0, 1.0)
    # görbület (θ-menti 2. differencia)
    curv = np.abs(np.roll(R, 1, 1) + np.roll(R, -1, 1) - 2 * R)
    curv_n = np.clip(curv / (float(cfg.get("debulge_curv_ref_px", 3.0))), 0.0, 1.0)
    # gyanú: van excess ÉS (keskeny VAGY gyenge-él VAGY nem-perzisztens), görbülettel súlyozva
    w_susp = 0.4 * narrow + 0.35 * weak_edge + 0.25 * not_persist
    w_susp = np.clip(w_susp + 0.15 * curv_n, 0.0, 1.0)
    susp = np.where(exc, w_susp, 0.0)
    # BOUNDED korrekció r_smooth felé (csak befelé, sosem kifelé)
    corr = susp * np.minimum(excess, max_corr)
    R_new = R - corr
    R_new = np.maximum(R_new, R_smooth)  # nem megy a széles alak alá (nincs túl-zsugorítás)
    R_new = np.maximum(R_new, R - max_corr)  # bounded
    R_new = np.minimum(R_new, R)
    R_new = nd.gaussian_filter1d(R_new, 1.0, axis=1, mode="wrap")
    R_new = np.clip(R_new, lum_r + 1, R)

    outer_new = rasterize_from_radii(R_new, centers, H, W, angles)
    outer_new = (outer_new | (lumen > 0)).astype(np.uint8)
    outer_new = keep_central_3d(outer_new)
    for l in range(L):
        if outer_new[l].any():
            outer_new[l] = nd.binary_fill_holes(outer_new[l]).astype(np.uint8)
    corrected = corr > 0.5
    stats = {
        "debulge_rays": int(corrected.sum()),
        "debulge_frac": round(int(corrected.sum()) / max(int((lum_r > 0).sum()), 1), 4),
        "max_corr_mm": round(float(corr.max() * res_mm), 2),
    }
    return outer_new, R, R_smooth, R_new, centers, stats


_SHAPE_PRESETS = {
    # excess_tol_mm, max_corr_mm, keep_broad_deg (ennél szélesebb excess = valódi aneurysma → tartás),
    # ear_max_deg (ennél keskenyebb-közepesebb = oldalsó fül → erős vágás), edge_w, persist_w
    "conservative": dict(
        excess_tol_mm=2.0,
        max_corr_mm=5.0,
        keep_broad_deg=110.0,
        ear_max_deg=60.0,
        edge_w=0.6,
        persist_w=0.5,
        ref_blend=0.55,
    ),
    "strict": dict(
        excess_tol_mm=1.2,
        max_corr_mm=9.0,
        keep_broad_deg=140.0,
        ear_max_deg=100.0,
        edge_w=0.45,
        persist_w=0.4,
        ref_blend=0.8,
    ),
}


def strict_shape_regularize(
    outer: np.ndarray, ct: np.ndarray, lumen: np.ndarray, res_mm: float, cfg: dict[str, Any], mode: str = "strict"
):
    """SZIGORÚBB ovality/ellipticity prior: az outer legyen egyetlen sima, ovális, csillagkonvex fő
    test. A fő tömeget egy robusztus LOW-ORDER (ellipszis-szerű) r_ref képviseli; a kontúrt ehhez
    kötjük. A keskeny/közepes OLDALSÓ FÜLEKET (limited szög, r_ref fölött nagy excess, gyenge él,
    nem-perzisztens) erősen visszavágjuk; a SZÉLES, több szögön+szeleten át, jó él-támogatású valódi
    aneurysmát megtartjuk. Két mód: 'conservative' / 'strict'.
    """
    p = _SHAPE_PRESETS.get(mode, _SHAPE_PRESETS["strict"])
    L, H, W = ct.shape
    ntheta = int(cfg.get("n_angles", 240))
    Rmax = int(min(H, W) // 2 - 1)
    angles = np.linspace(0, 2 * np.pi, ntheta, endpoint=False)
    radii = np.arange(0, Rmax, 1.0)
    nr = len(radii)
    excess_tol = float(cfg.get("shape_excess_tol_mm", p["excess_tol_mm"])) / res_mm
    max_corr = float(cfg.get("shape_max_corr_mm", p["max_corr_mm"])) / res_mm
    keep_broad_bins = p["keep_broad_deg"] / 360.0 * ntheta
    ear_bins = p["ear_max_deg"] / 360.0 * ntheta
    zwin = int(cfg.get("shape_persist_z", 7))

    R = np.zeros((L, ntheta), np.float32)
    edge = np.zeros((L, ntheta), np.float32)
    lum_r = np.zeros((L, ntheta), np.float32)
    centers = np.zeros((L, 2), np.float32)
    r_ref = np.zeros((L, ntheta), np.float32)
    for l in range(L):
        lm = lumen[l] > 0
        cy, cx = _centroid(lm, H, W)
        centers[l] = (cy, cx)
        if not lm.any():
            continue
        hu = _polar(ct[l], cy, cx, angles, radii, order=1, cval=ct[l].min())
        op = _polar(outer[l].astype(np.float32), cy, cx, angles, radii, order=0, cval=0)
        lp = _polar(lm.astype(np.float32), cy, cx, angles, radii, order=0, cval=0)
        R[l] = _outer_radius_of_mask(op)
        lum_r[l] = _outer_radius_of_mask(lp)
        gsm = nd.uniform_filter1d(hu, size=3, axis=1, mode="nearest")
        ng = np.maximum(-(gsm[:, 1:] - gsm[:, :-1]), 0.0)
        ng = np.concatenate([ng, ng[:, -1:]], axis=1)
        ri = np.clip(R[l].astype(int), 0, nr - 1)
        edge[l] = ng[np.arange(ntheta), ri]
        r_ref[l] = _low_order_ref(R[l], angles, order=2)  # ellipszis-szerű fő test
    # a sima referencia (v7-szerű) alsó korlátként — ne menjünk a broad alak alá
    R_smooth = nd.gaussian_filter1d(nd.median_filter(R, size=(1, 41), mode="wrap"), 4.0, axis=1, mode="wrap")
    r_ref = np.minimum(r_ref, R)  # a ref ne legyen a kontúron kívül

    excess = R - r_ref
    exc = excess > excess_tol
    run_w = np.stack([_angular_run_width(exc[l]) for l in range(L)], axis=0)
    persist = nd.uniform_filter(exc.astype(float), size=(zwin, 1), mode="nearest")
    e90 = np.percentile(edge[edge > 0], 90) if (edge > 0).any() else 1.0
    edge_n = np.clip(edge / (e90 + 1e-6), 0.0, 1.0)
    # KEEP (mennyire tartsuk meg az excesst): széles ÉS perzisztens ÉS él-támogatott = valódi aneurysma
    broad_score = np.clip(run_w / max(keep_broad_bins, 1.0), 0.0, 1.0)
    keep = (
        broad_score
        * ((1 - p["persist_w"]) + p["persist_w"] * np.clip(persist / 0.6, 0, 1))
        * ((1 - p["edge_w"]) + p["edge_w"] * edge_n)
    )
    keep = np.clip(keep, 0.0, 1.0)
    # OLDALSÓ FÜL erős preferálása: keskeny-közepes run + gyenge él → keep tovább csökken
    ear = np.clip(1.0 - run_w / max(ear_bins, 1.0), 0.0, 1.0) * (1.0 - edge_n)
    keep = np.clip(keep - p["ref_blend"] * ear, 0.0, 1.0)
    # cél: r_ref + keep*excess (ahol nincs excess, marad R); BOUNDED. A valódi (magas keep) broad
    # aneurysmát a keep tartja meg (target≈R); az oldalsó fület (alacsony keep) r_ref felé húzza.
    target = np.where(exc, r_ref + keep * excess, R)
    R_new = np.maximum(target, R - max_corr)  # bounded visszahúzás (max_corr)
    R_new = np.minimum(R_new, R)
    R_new = np.maximum(R_new, lum_r + 1)
    R_new = nd.gaussian_filter1d(R_new, float(cfg.get("shape_out_smooth_theta", 1.5)), axis=1, mode="wrap")
    R_new = nd.gaussian_filter1d(R_new, float(cfg.get("shape_out_smooth_l", 1.0)), axis=0, mode="nearest")
    R_new = np.clip(R_new, lum_r + 1, R)

    outer_new = rasterize_from_radii(R_new, centers, H, W, angles)
    outer_new = (outer_new | (lumen > 0)).astype(np.uint8)
    outer_new = keep_central_3d(outer_new)
    for l in range(L):
        if outer_new[l].any():
            outer_new[l] = nd.binary_fill_holes(outer_new[l]).astype(np.uint8)
    corr = R - R_new
    stats = {
        "mode": mode,
        "shape_rays": int((corr > 0.5).sum()),
        "shape_frac": round(int((corr > 0.5).sum()) / max(int((lum_r > 0).sum()), 1), 4),
        "max_corr_mm": round(float(corr.max() * res_mm), 2),
    }
    return outer_new, R, R_smooth, r_ref, R_new, centers, stats


def surface3d_regularize(
    outer_v8: np.ndarray, ct: np.ndarray, lumen: np.ndarray, outer_v5: np.ndarray, res_mm: float, cfg: dict[str, Any]
):
    """3D CSŐFELSZÍN-regularizáció R(z,θ) formában (nem független szeletek). A füleket a KÖRNYEZŐ
    3D felszínhez (nem az ellipszishez) húzza vissza → a valódi, több szeleten át fokozatos aneurysmás
    aszimmetria MARAD. Hard bounds: R_lumen+min_shell ≤ R ≤ R_v5 (a permisszív v5 határ). Minimum-shell
    topológia: dilate(lumen,1) ⊆ outer (csak a kis lokális gyűrű-megszakadásokat zárja, nem vastagít
    globálisan). Bemenet: v8_strict outer + a v5 outer (felső korlát) + tisztított lumen.
    """
    L, H, W = ct.shape
    ntheta = int(cfg.get("n_angles", 240))
    Rmax = int(min(H, W) // 2 - 1)
    angles = np.linspace(0, 2 * np.pi, ntheta, endpoint=False)
    radii = np.arange(0, Rmax, 1.0)
    nr = len(radii)
    min_shell = float(cfg.get("min_shell_mm", 0.8)) / res_mm
    max_corr = float(cfg.get("s3d_max_corr_mm", 6.0)) / res_mm
    sig_z = float(cfg.get("s3d_smooth_z", 2.5))
    sig_th = float(cfg.get("s3d_smooth_theta", 2.5))
    wide_ang = int(cfg.get("s3d_ang_med_bins", 31))
    zwin = int(cfg.get("s3d_persist_z", 7))
    tol = float(cfg.get("s3d_excess_tol_mm", 1.5)) / res_mm
    lam_ell = float(cfg.get("s3d_ellipse_weak", 0.15))

    R8 = np.zeros((L, ntheta), np.float32)
    R5 = np.zeros((L, ntheta), np.float32)
    Rl = np.zeros((L, ntheta), np.float32)
    edge = np.zeros((L, ntheta), np.float32)
    r_ref = np.zeros((L, ntheta), np.float32)
    centers = np.zeros((L, 2), np.float32)
    for l in range(L):
        lm = lumen[l] > 0
        cy, cx = _centroid(lm, H, W)
        centers[l] = (cy, cx)
        if not lm.any():
            continue
        hu = _polar(ct[l], cy, cx, angles, radii, order=1, cval=ct[l].min())
        R8[l] = _outer_radius_of_mask(_polar(outer_v8[l].astype(np.float32), cy, cx, angles, radii, order=0, cval=0))
        R5[l] = _outer_radius_of_mask(_polar(outer_v5[l].astype(np.float32), cy, cx, angles, radii, order=0, cval=0))
        Rl[l] = _outer_radius_of_mask(_polar(lm.astype(np.float32), cy, cx, angles, radii, order=0, cval=0))
        gsm = nd.uniform_filter1d(hu, size=3, axis=1, mode="nearest")
        ng = np.maximum(-(gsm[:, 1:] - gsm[:, :-1]), 0.0)
        ng = np.concatenate([ng, ng[:, -1:]], axis=1)
        ri = np.clip(R8[l].astype(int), 0, nr - 1)
        edge[l] = ng[np.arange(ntheta), ri]
        r_ref[l] = _low_order_ref(R8[l], angles, order=2)

    # HARD BOUNDS
    R_lo = Rl + min_shell
    R_hi = np.maximum(R5, R_lo)  # a v5 a permisszív felső korlát
    R = np.clip(R8, R_lo, R_hi).astype(np.float32)

    # KÖRNYEZŐ 3D FELSZÍN (θ wrap + z gauss) — a valódi broad aneurysmát követi, a fület nem
    R_s3 = nd.gaussian_filter1d(R, sig_th, axis=1, mode="wrap")
    R_s3 = nd.gaussian_filter1d(R_s3, sig_z, axis=0, mode="nearest")
    excess = R - R_s3  # eltérés a sima 3D felszíntől

    # 3D FÜL-GYANÚ: θ-outlier + z-nem-perzisztens + gyenge él + nagy görbület
    ang_med = nd.median_filter(R, size=(1, wide_ang), mode="wrap")
    theta_out = np.clip((R - ang_med) / max(tol, 1e-3), 0.0, 1.0)
    persist = nd.uniform_filter((excess > tol).astype(float), size=(zwin, 1), mode="nearest")
    not_persist = np.clip(1.0 - persist / 0.5, 0.0, 1.0)
    e90 = np.percentile(edge[edge > 0], 90) if (edge > 0).any() else 1.0
    weak_edge = np.clip(1.0 - edge / (e90 + 1e-6), 0.0, 1.0)
    lap_th = np.abs(np.roll(R, 1, 1) + np.roll(R, -1, 1) - 2 * R)
    lap_z = np.zeros_like(R)
    lap_z[1:-1] = np.abs(R[:-2] + R[2:] - 2 * R[1:-1])
    curv = np.clip((lap_th + lap_z) / float(cfg.get("s3d_curv_ref_px", 3.0)), 0.0, 1.0)
    protr = np.where(
        excess > tol, np.clip(0.35 * theta_out + 0.3 * not_persist + 0.2 * weak_edge + 0.15 * curv, 0, 1), 0.0
    )

    # a fület a KÖRNYEZŐ 3D felszínhez húzza (nem ellipszishez); BOUNDED
    R_new = R - protr * np.minimum(np.maximum(excess, 0.0), max_corr)
    # GYENGE másodlagos ellipszis-prior csak a gyanús+gyenge-él helyeken
    R_new = R_new - lam_ell * protr * weak_edge * np.clip(R_new - r_ref, 0.0, max_corr)
    # enyhe 3D simítás (a hirtelen radiális ugrások ellen), majd bounds
    R_new = nd.gaussian_filter1d(R_new, float(cfg.get("s3d_out_smooth_z", 1.5)), axis=0, mode="nearest")
    R_new = nd.gaussian_filter1d(R_new, float(cfg.get("s3d_out_smooth_theta", 1.5)), axis=1, mode="wrap")
    R_new = np.clip(R_new, R_lo, R_hi)

    outer_new = rasterize_from_radii(R_new, centers, H, W, angles)
    outer_new = (outer_new | (lumen > 0)).astype(np.uint8)
    for l in range(L):
        if outer_new[l].any():
            outer_new[l] = nd.binary_fill_holes(outer_new[l]).astype(np.uint8)
    outer_new = keep_central_3d(outer_new)
    # MINIMUM-SHELL topológia: dilate(lumen,1) ⊆ outer (csak a lokális megszakadásokat zárja)
    shell_vox = int(cfg.get("min_shell_vox", 1))
    lum_dil = nd.binary_dilation(lumen > 0, iterations=shell_vox)
    n_break = int((lum_dil & ~(outer_new > 0)).sum())
    outer_new = (outer_new | lum_dil).astype(np.uint8)
    for l in range(L):
        if outer_new[l].any():
            outer_new[l] = nd.binary_fill_holes(outer_new[l]).astype(np.uint8)

    corr = R8 - R_new
    stats = {
        "s3d_rays": int((corr > 0.5).sum()),
        "s3d_frac": round(int((corr > 0.5).sum()) / max(int((Rl > 0).sum()), 1), 4),
        "max_corr_mm": round(float(np.abs(corr).max() * res_mm), 2),
        "shell_break_voxels_fixed": n_break,
    }
    return outer_new, R8, R5, Rl, R_new, r_ref, centers, stats


def _band_contrast_field(hu: np.ndarray, b: int, nr: int, ntheta: int):
    """Band-contrast step-edge score (θ,r): |mean_inner − mean_outer| / (band-szórás + zajpadló).
    Homogén környezetben (kis szórás) egy HALVÁNY, de konzisztens lépcső is magas score-t ad."""
    chu = np.concatenate([np.zeros((ntheta, 1)), np.cumsum(hu, axis=1)], axis=1)
    chu2 = np.concatenate([np.zeros((ntheta, 1)), np.cumsum(hu**2, axis=1)], axis=1)

    def _mean_std(lo, hi):  # [lo,hi) átlag/szórás cumsumból
        cnt = np.maximum(hi - lo, 1)
        m = (chu[:, hi] - chu[:, lo]) / cnt
        v = np.maximum((chu2[:, hi] - chu2[:, lo]) / cnt - m**2, 0.0)
        return m, np.sqrt(v)

    bc = np.zeros((ntheta, nr), np.float32)
    r = np.arange(nr)
    for rr in range(b, nr - b):
        mi, si = _mean_std(rr - b, rr)
        mo, so = _mean_std(rr, rr + b)
        bc[:, rr] = np.abs(mi - mo) / (0.5 * (si + so) + 15.0)  # 15 HU zajpadló
    return bc


def lowcontrast_guard(
    outer_v9: np.ndarray, ct: np.ndarray, lumen: np.ndarray, outer_v5: np.ndarray, res_mm: float, cfg: dict[str, Any]
):
    """ASZIMMETRIKUS bizonytalansági guard: ahol a HATÁR-BIZONYOSSÁG ALACSONY, a kifelé tágulás
    KONZERVATÍV. A kontúr kifelé csak POZITÍV bizonyítékkal mehet: erős band-contrast/él VAGY több
    szomszédos z-szeleten perzisztens (halvány) él. Low confidence → R_final ≲ R_pred + kis margó.
    A több szeleten át támogatott valódi aneurysmás tágulat megmarad. Bounds/min-shell/3D-folytonosság
    a v9-ből megőrizve; nincs globális shrink (csak a bizonyíték-nélküli kifelé-túllövést húzza vissza).
    """
    L, H, W = ct.shape
    ntheta = int(cfg.get("n_angles", 240))
    Rmax = int(min(H, W) // 2 - 1)
    angles = np.linspace(0, 2 * np.pi, ntheta, endpoint=False)
    radii = np.arange(0, Rmax, 1.0)
    nr = len(radii)
    min_shell = float(cfg.get("min_shell_mm", 0.8)) / res_mm
    small_margin = float(cfg.get("lcg_small_margin_mm", 1.5)) / res_mm
    extra_margin = float(cfg.get("lcg_extra_margin_mm", 10.0)) / res_mm  # magas conf-nál ennyi extra kifelé
    bc_ref = float(cfg.get("lcg_bc_ref", 1.0))  # band-contrast referencia (conf=1)
    zk = int(cfg.get("lcg_persist_z", 4))
    scales = [int(x) for x in cfg.get("lcg_band_scales", [3, 5, 8])]

    R9 = np.zeros((L, ntheta), np.float32)
    R5 = np.zeros((L, ntheta), np.float32)
    Rl = np.zeros((L, ntheta), np.float32)
    bc_all = np.zeros((L, ntheta, nr), np.float32)  # multi-scale band-contrast mező
    grad_all = np.zeros((L, ntheta, nr), np.float32)
    centers = np.zeros((L, 2), np.float32)
    for l in range(L):
        lm = lumen[l] > 0
        cy, cx = _centroid(lm, H, W)
        centers[l] = (cy, cx)
        if not lm.any():
            continue
        hu = _polar(ct[l], cy, cx, angles, radii, order=1, cval=ct[l].min())
        R9[l] = _outer_radius_of_mask(_polar(outer_v9[l].astype(np.float32), cy, cx, angles, radii, 0, 0))
        R5[l] = _outer_radius_of_mask(_polar(outer_v5[l].astype(np.float32), cy, cx, angles, radii, 0, 0))
        Rl[l] = _outer_radius_of_mask(_polar(lm.astype(np.float32), cy, cx, angles, radii, 0, 0))
        bc = np.zeros((ntheta, nr), np.float32)  # multi-scale: skálák maximuma
        for b in scales:
            bc = np.maximum(bc, _band_contrast_field(hu, b, nr, ntheta))
        bc_all[l] = bc
        gsm = nd.uniform_filter1d(hu, size=3, axis=1, mode="nearest")
        ng = np.maximum(-(gsm[:, 1:] - gsm[:, :-1]), 0.0)
        ng = np.concatenate([ng, ng[:, -1:]], axis=1)
        grad_all[l] = ng

    # PREDICTIVE surface: a környező R9 robusztus z+θ mediánja (nagy ablak → a self-hozzájárulás kicsi)
    R_pred = nd.median_filter(
        R9, size=(int(cfg.get("lcg_pred_z", 9)), int(cfg.get("lcg_pred_theta", 15))), mode="nearest"
    )

    ridx = np.arange(L)[:, None]
    tidx = np.arange(ntheta)[None, :]
    ri9 = np.clip(R9.astype(int), 0, nr - 1)
    bc_R9 = bc_all[ridx, tidx, ri9]  # band-contrast a v9-határnál
    # 3D PERZISZTENCIA: ugyanazon a sugáron a szomszédos z-szeleteken is van-e él?
    persist = np.zeros((L, ntheta), np.float32)
    cnt = 0
    for dz in range(-zk, zk + 1):
        zc = np.clip(np.arange(L) + dz, 0, L - 1)
        persist += bc_all[zc[:, None], tidx, ri9]
        cnt += 1
    persist /= max(cnt, 1)
    # CONFIDENCE: erős egyszeletes él VAGY perzisztens halvány él → magas
    conf = np.clip(np.maximum(bc_R9, persist) / (bc_ref + 1e-6), 0.0, 1.0)

    # ASZIMMETRIKUS GUARD: kifelé (R9 > R_pred) csak a conf által engedett mértékben
    over = R9 - R_pred
    allow = small_margin + extra_margin * conf  # low conf → csak small_margin
    R_guarded = R_pred + np.minimum(np.maximum(over, 0.0), allow)
    R_final = np.where(over > 0, np.minimum(R9, R_guarded), R9).astype(np.float32)
    # bounds + enyhe 3D simítás (a v9-folytonosság megőrzése)
    R_lo = Rl + min_shell
    R_hi = np.maximum(R5, R_lo)
    R_final = np.clip(R_final, R_lo, R_hi)
    R_final = nd.gaussian_filter1d(R_final, 1.0, axis=1, mode="wrap")
    R_final = nd.gaussian_filter1d(R_final, 1.0, axis=0, mode="nearest")
    R_final = np.clip(R_final, R_lo, R_hi)

    outer_new = rasterize_from_radii(R_final, centers, H, W, angles)
    outer_new = (outer_new | (lumen > 0)).astype(np.uint8)
    for l in range(L):
        if outer_new[l].any():
            outer_new[l] = nd.binary_fill_holes(outer_new[l]).astype(np.uint8)
    outer_new = keep_central_3d(outer_new)
    lum_dil = nd.binary_dilation(lumen > 0, iterations=int(cfg.get("min_shell_vox", 1)))
    outer_new = (outer_new | lum_dil).astype(np.uint8)
    for l in range(L):
        if outer_new[l].any():
            outer_new[l] = nd.binary_fill_holes(outer_new[l]).astype(np.uint8)

    pulled = (over > 0) & ((R9 - R_final) > 0.5)  # ahol a low-conf guard visszahúzott
    stats = {
        "lcg_pulled_rays": int(pulled.sum()),
        "lcg_pulled_frac": round(int(pulled.sum()) / max(int((Rl > 0).sum()), 1), 4),
        "max_pullback_mm": round(float((R9 - R_final).max() * res_mm), 2),
        "mean_conf": round(float(conf[Rl > 0].mean()), 3),
    }
    dbg = {
        "R9": R9,
        "R5": R5,
        "Rl": Rl,
        "R_pred": R_pred,
        "R_final": R_final,
        "bc_R9": bc_R9,
        "persist": persist,
        "conf": conf,
        "pulled": pulled,
        "bc_all": bc_all,
        "grad_all": grad_all,
        "centers": centers,
    }
    return outer_new, dbg, stats


def _band_fields(hu: np.ndarray, b: int, nr: int, ntheta: int):
    """(θ,r) mezők: abszolút HU-lépcső (belső−külső átlag), külső-band variancia, neg-gradiens,
    valamint a BELSŐ-band átlag (a lumen-fal-lépcső kizárásához: ott a belső oldal kontrasztos)."""
    chu = np.concatenate([np.zeros((ntheta, 1)), np.cumsum(hu, axis=1)], axis=1)
    chu2 = np.concatenate([np.zeros((ntheta, 1)), np.cumsum(hu**2, axis=1)], axis=1)
    step = np.zeros((ntheta, nr), np.float32)
    var_out = np.zeros((ntheta, nr), np.float32)
    inner_mean = np.zeros((ntheta, nr), np.float32)
    for rr in range(b, nr - b):
        mi = (chu[:, rr] - chu[:, rr - b]) / b
        mo = (chu[:, rr + b] - chu[:, rr]) / b
        vo = np.maximum((chu2[:, rr + b] - chu2[:, rr]) / b - mo**2, 0.0)
        step[:, rr] = np.abs(mi - mo)
        var_out[:, rr] = vo
        inner_mean[:, rr] = mi
    gsm = nd.uniform_filter1d(hu, size=3, axis=1, mode="nearest")
    ng = np.maximum(-(gsm[:, 1:] - gsm[:, :-1]), 0.0)
    ng = np.concatenate([ng, ng[:, -1:]], axis=1)
    return step, var_out, ng, inner_mean


def homogeneous_guard_strict(
    outer_v10: np.ndarray, ct: np.ndarray, lumen: np.ndarray, outer_v5: np.ndarray, res_mm: float, cfg: dict[str, Any]
):
    """SZIGORÚBB, SZELEKTÍV homogén-túllövés guard. Külön detektálja azt a hibamódot, amikor az outer
    több mm-t belenő egy HOMOGÉN régióba, miközben beljebb van egy halvány, z-perzisztens valós határ.
    conf_out = AND-szerű (abszolút-HU-lépcső × gradiens × z-perzisztencia; NEM variance-normalizált, így
    a homogén halvány határ közepes/gyenge confidence). homogeneous_overshoot_score = nagy(R−R_pred) +
    homogén hozzávett régió + kevés gradiens + fal-vastagság-outlier + beljebbi perzisztens halvány határ.
    Magas score + R>R_pred esetén AGRESSZÍV (5-6mm bounded) visszahúzás a beljebbi határhoz; máshol nem.
    """
    L, H, W = ct.shape
    ntheta = int(cfg.get("n_angles", 240))
    Rmax = int(min(H, W) // 2 - 1)
    angles = np.linspace(0, 2 * np.pi, ntheta, endpoint=False)
    radii = np.arange(0, Rmax, 1.0)
    nr = len(radii)
    min_shell = float(cfg.get("min_shell_mm", 0.8)) / res_mm
    b = int(cfg.get("hg_band_px", 5))
    zk = int(cfg.get("hg_persist_z", 4))
    step_lo = float(cfg.get("hg_step_lo_hu", 25.0))
    step_hi = float(cfg.get("hg_step_hi_hu", 80.0))
    grad_ref = float(cfg.get("hg_grad_ref", 40.0))
    var_ref = float(cfg.get("hg_var_ref", 900.0))
    over_ref = float(cfg.get("hg_over_ref_mm", 3.0)) / res_mm
    T_ref = float(cfg.get("hg_thick_ref_mm", 4.0)) / res_mm
    homo_thr = float(cfg.get("hg_homo_thr", 0.45))
    small_allow = float(cfg.get("hg_small_allow_mm", 0.75)) / res_mm
    max_pull = float(cfg.get("hg_max_pullback_mm", 6.0)) / res_mm
    a_e, a_p, a_pl = 0.45, 0.4, 0.15

    R10 = np.zeros((L, ntheta), np.float32)
    R5 = np.zeros((L, ntheta), np.float32)
    Rl = np.zeros((L, ntheta), np.float32)
    step_all = np.zeros((L, ntheta, nr), np.float32)
    var_all = np.zeros((L, ntheta, nr), np.float32)
    grad_all = np.zeros((L, ntheta, nr), np.float32)
    inner_all = np.zeros((L, ntheta, nr), np.float32)
    centers = np.zeros((L, 2), np.float32)
    for l in range(L):
        lm = lumen[l] > 0
        cy, cx = _centroid(lm, H, W)
        centers[l] = (cy, cx)
        if not lm.any():
            continue
        hu = _polar(ct[l], cy, cx, angles, radii, order=1, cval=ct[l].min())
        R10[l] = _outer_radius_of_mask(_polar(outer_v10[l].astype(np.float32), cy, cx, angles, radii, 0, 0))
        R5[l] = _outer_radius_of_mask(_polar(outer_v5[l].astype(np.float32), cy, cx, angles, radii, 0, 0))
        Rl[l] = _outer_radius_of_mask(_polar(lm.astype(np.float32), cy, cx, angles, radii, 0, 0))
        s, v, g, im = _band_fields(hu, b, nr, ntheta)
        step_all[l] = s
        var_all[l] = v
        grad_all[l] = g
        inner_all[l] = im

    step_persist = nd.uniform_filter1d(step_all, size=2 * zk + 1, axis=0, mode="nearest")  # z-perzisztens lépcső
    R_pred = nd.median_filter(
        R10, size=(int(cfg.get("hg_pred_z", 9)), int(cfg.get("hg_pred_theta", 15))), mode="nearest"
    )
    ridx = np.arange(L)[:, None]
    tidx = np.arange(ntheta)[None, :]
    ri10 = np.clip(R10.astype(int), 0, nr - 1)

    # --- AND-szerű kifelé-konfidencia a v10-határnál (NEM variance-normalizált) ---
    step_R10 = step_all[ridx, tidx, ri10]
    grad_R10 = grad_all[ridx, tidx, ri10]
    persist_R10 = step_persist[ridx, tidx, ri10]
    edge_conf = np.clip((step_R10 - step_lo) / (step_hi - step_lo), 0.0, 1.0)  # abszolút HU-lépcső
    grad_conf = np.clip(grad_R10 / grad_ref, 0.0, 1.0)
    persist_conf = np.clip(persist_R10 / step_hi, 0.0, 1.0)
    plaus = np.clip(1.0 - np.abs(R10 - R_pred) / (3.0 * over_ref), 0.0, 1.0)
    conf_out = (
        (np.maximum(edge_conf, 0.05) ** a_e)
        * (np.maximum(persist_conf, 0.05) ** a_p)
        * (np.maximum(0.3 + 0.7 * grad_conf, 0.05) ** 0.2)
        * (np.maximum(plaus, 0.2) ** a_pl)
    )

    # --- beljebbi boundary-jelölt: perzisztens halvány lépcső a lumen-faltól ELKÜLÖNÜLVE ---
    # KRITIKUS: a keresés a lumen-fal MÖGÖTT kezdődik (inner_guard), különben a nagy lumen→thrombus
    # lépcsőt fogná be jelöltként. A jelölt csak akkor VALÓS, ha jóval a lumen fölött van.
    inner_guard = float(cfg.get("hg_inner_guard_mm", 3.0)) / res_mm
    lo_i = np.clip((Rl + inner_guard).astype(int), 0, nr - 1)
    hi_i = np.clip((R10 - 2).astype(int), 0, nr - 1)  # a jelenlegi határ ALATT
    r_all = np.arange(nr)[None, None, :]
    inband = (r_all >= lo_i[:, :, None]) & (r_all <= hi_i[:, :, None])
    # a lumen-fal-lépcső KIZÁRÁSA: a jelölt belső oldala már LÁGYSZÖVET (nem kontrasztos lumen)
    soft_inside = inner_all < float(cfg.get("hg_contrast_floor_hu", 180.0))
    thr_ok = inband & (step_persist > float(cfg.get("hg_inner_thr", 18.0))) & soft_inside
    has_cand = thr_ok.any(2)
    first_r = np.where(has_cand, thr_ok.argmax(2), R10).astype(np.float32)  # legBELSŐ elég erős jelölt
    R_inner = np.where(has_cand, first_r, R10)
    inner_strength = np.clip(np.where(inband, step_persist, 0.0).max(2) / step_hi, 0.0, 1.0)
    gap_ok = (R10 - R_inner) > (float(cfg.get("hg_min_gap_mm", 2.0)) / res_mm)  # érdemi távolság

    # a hozzávett [R_inner, R10] sáv (a valós beljebbi határon TÚLi rész) homogén/strukturálatlan-e?
    def _band_mean(field, ai, bi):
        c = np.concatenate([np.zeros((L, ntheta, 1)), np.cumsum(field, axis=2)], axis=2)
        a = np.clip(ai.astype(int), 0, nr)
        bb = np.clip(bi.astype(int), 0, nr)
        cnt = np.maximum(bb - a, 1)
        return (c[ridx, tidx, bb] - c[ridx, tidx, a]) / cnt

    band_var = _band_mean(var_all, R_inner, R10)
    band_grad = _band_mean(grad_all, R_inner, R10)
    over = np.clip((R10 - R_pred) / over_ref, 0.0, 1.0)
    homo = np.clip(1.0 - band_var / var_ref, 0.0, 1.0)  # a TÚLnyúlt rész homogén
    low_struct = np.clip(1.0 - band_grad / grad_ref, 0.0, 1.0)
    T = R10 - Rl
    T_med = nd.median_filter(T, size=(9, 15), mode="nearest")
    T_out = np.clip((T - T_med) / T_ref, 0.0, 1.0)
    # homo_score CSAK ott, ahol VAN valódi beljebbi határ (has_cand & gap_ok); a thrombus-közepet nem vágja
    valid_inner = (has_cand & gap_ok).astype(float)
    homo_score = np.where(
        (R10 > R_pred) & (valid_inner > 0),
        np.clip(0.3 * over + 0.2 * homo + 0.2 * low_struct + 0.1 * T_out + 0.2 * inner_strength, 0.0, 1.0),
        0.0,
    )

    # --- SZIGORÚ guard: CSAK valós beljebbi határ + magas homo-score + gyenge kifelé-conf esetén ---
    strict = (homo_score > homo_thr) & (valid_inner > 0) & (conf_out < float(cfg.get("hg_conf_gate", 0.5)))
    R_inner_s = nd.gaussian_filter1d(R_inner, 1.5, axis=1, mode="wrap")  # a jelölt szög-simítása (kevésbé cakkos)
    target_strict = np.maximum(R_inner_s, Rl + min_shell)
    R_strict = np.maximum(target_strict, R10 - max_pull)  # bounded 6mm
    R_final = np.where(strict, np.minimum(R10, R_strict), R10).astype(np.float32)
    # nem-strict helyeken a v10 enyhe guardja marad (a v10 már bounded); itt nem nyúlunk hozzá
    R_lo = Rl + min_shell
    R_hi = np.maximum(R5, R_lo)
    R_final = np.clip(R_final, R_lo, R_hi)
    R_final = nd.gaussian_filter1d(R_final, 1.0, axis=1, mode="wrap")
    R_final = nd.gaussian_filter1d(R_final, 1.0, axis=0, mode="nearest")
    R_final = np.clip(R_final, R_lo, R_hi)

    outer_new = rasterize_from_radii(R_final, centers, H, W, angles)
    outer_new = (outer_new | (lumen > 0)).astype(np.uint8)
    outer_new = keep_central_3d(outer_new)
    lum_dil = nd.binary_dilation(lumen > 0, iterations=int(cfg.get("min_shell_vox", 1)))
    outer_new = (outer_new | lum_dil).astype(np.uint8)
    for l in range(L):
        if outer_new[l].any():
            outer_new[l] = nd.binary_fill_holes(outer_new[l]).astype(np.uint8)

    pulled = strict & ((R10 - R_final) > 0.5)
    stats = {
        "hg_strict_rays": int(strict.sum()),
        "hg_pulled_rays": int(pulled.sum()),
        "hg_pulled_frac": round(int(pulled.sum()) / max(int((Rl > 0).sum()), 1), 4),
        "max_pullback_mm": round(float((R10 - R_final).max() * res_mm), 2),
        "mean_conf_out": round(float(conf_out[Rl > 0].mean()), 3),
        "mean_homo_score": round(float(homo_score[Rl > 0].mean()), 3),
    }
    dbg = {
        "R10": R10,
        "R5": R5,
        "Rl": Rl,
        "R_pred": R_pred,
        "R_inner": R_inner,
        "R_final": R_final,
        "conf_out": conf_out,
        "homo_score": homo_score,
        "step_all": step_all,
        "var_all": var_all,
        "grad_all": grad_all,
        "step_persist": step_persist,
        "step_R10": step_R10,
        "band_var": band_var,
        "persist_R10": persist_R10,
        "strict": strict,
        "pulled": pulled,
        "centers": centers,
    }
    return outer_new, dbg, stats


# ---------------------------------------------------------------------------
# THROMBUS — kezdő maszk + második kiterjesztési passz + cleanup
# ---------------------------------------------------------------------------
def _local_std(ct: np.ndarray, size: int = 3) -> np.ndarray:
    m = nd.uniform_filter(ct.astype(np.float32), size=size)
    m2 = nd.uniform_filter(ct.astype(np.float32) ** 2, size=size)
    return np.sqrt(np.maximum(m2 - m**2, 0))


def refine_thrombus(
    ct: np.ndarray, lumen: np.ndarray, outer: np.ndarray, plaque: np.ndarray | None, cfg: dict[str, Any]
) -> tuple[np.ndarray, dict]:
    plaque = plaque if plaque is not None else np.zeros_like(lumen)
    mural = (outer > 0) & (lumen == 0) & (plaque == 0)
    lu_vals = ct[lumen > 0]
    lu_mean = float(np.median(lu_vals)) if lu_vals.size else 300.0
    margin = float(cfg.get("thrombus_contrast_margin_hu", 80.0))
    lo = float(cfg.get("thrombus_lower_hu", -20.0))
    # relatív + abszolút plafon (a thrombus abszolút ~<110 HU; erős kontrasztnál a relatív túl magas)
    hi = min(lu_mean - margin, float(cfg.get("thrombus_abs_ceiling_hu", 110.0)))
    max_std = float(cfg.get("thrombus_max_local_std", 65.0))
    std = _local_std(ct, 3)

    band = (ct >= lo) & (ct <= hi) & (std <= max_std)
    lumen_dil = nd.binary_dilation(lumen > 0, iterations=int(cfg.get("thrombus_lumen_link_px", 2)))

    # --- kezdő thrombus: murális + sáv + lumenkapcsolat, tüske le, 3D perzisztens ---
    open_r = int(cfg.get("thrombus_open_px", 1))
    min_sz = int(cfg.get("thrombus_min_size_px", 8))
    seed = np.zeros_like(mural, dtype=np.uint8)
    base = mural & band
    for l in range(base.shape[0]):
        m = base[l]
        if not m.any():
            continue
        if open_r > 0:
            m = sk_opening(m, disk(open_r))
        lab, n = nd.label(m)
        for i in range(1, n + 1):
            comp = lab == i
            if comp.sum() >= min_sz and (comp & lumen_dil[l]).any():
                seed[l][comp] = 1
    seed = _keep_3d_persistent(seed, int(cfg.get("thrombus_min_slices", 3)))
    n_seed = int(seed.sum())

    # --- MÁSODIK KITERJESZTÉSI passz: HU-hasonlósághoz kapuzott 3D region grow a murálison belül ---
    sim = float(cfg.get("expand_sim_margin_hu", 55.0))
    n_iter = int(cfg.get("expand_iters", 6))
    struct = np.ones((3, 3, 3))
    front = seed.astype(bool)
    allowed = mural & band  # csak murális, HU-sávban maradunk
    glob_ref = float(np.median(ct[front])) if front.any() else hi
    for _ in range(n_iter):
        if not front.any():
            break
        # per-szelet thrombus-medián referencia (követi a HU-drift-et az aorta mentén; a növekvő
        # él ritka környezetében sem esik 0-ra, mint a lokális ablak-medián)
        ref = np.full(front.shape[0], glob_ref, np.float32)
        for l in range(front.shape[0]):
            if front[l].any():
                ref[l] = float(np.median(ct[l][front[l]]))
        grow = nd.binary_dilation(front, structure=struct) & allowed & (~front)
        # hasonló intenzitás a szelet thrombus-mediánjához (homogenitás-prior) + radiálisan/
        # szeletenként szomszédos (a dilation miatt) + a szomszéd szeleteken is jelen (3D struct)
        accept = grow & (np.abs(ct - ref[:, None, None]) <= sim)
        if not accept.any():
            break
        front |= accept
    thrombus = front.astype(np.uint8)

    # --- cleanup (3-5. pont): zsír kizárás + tüske le + ÖSSZEFÜGGŐSÉG + csak lumen-kapcsolt 3D komp ---
    close_r = int(cfg.get("thrombus_close_px", 2))
    fat_hu = float(cfg.get("fat_threshold_hu", -30.0))
    thrombus = (thrombus & (ct >= fat_hu)).astype(np.uint8)  # ne tartalmazzon zsírt (6. pont)
    clean = np.zeros_like(thrombus)
    for l in range(thrombus.shape[0]):
        m = thrombus[l] > 0
        if not m.any():
            continue
        if open_r > 0:
            m = sk_opening(m, disk(open_r))  # vékony tüskék/nyúlványok le (4. pont)
        if close_r > 0:
            m = sk_closing(m, disk(close_r))  # bevágás kitöltve → simább, zártabb
        m = m & mural[l]  # az outer és lumen közötti régióban marad (3. pont)
        clean[l] = m.astype(np.uint8)
    # 3D closing a szomszédos töredékek ÁTHIDALÁSÁRA (összefüggőbb) — a murálison belül tartva
    cz = int(cfg.get("thrombus_close3d_px", 1))
    if cz > 0:
        clean = (nd.binary_closing(clean > 0, structure=np.ones((3, 3, 3)), iterations=cz) & mural).astype(np.uint8)
    # CSAK a domináns, LUMENHEZ KAPCSOLÓDÓ, TÖBBSZELETES 3D komponensek (5. pont); szigetek ki
    thrombus = _keep_lumen_connected_3d(
        clean, lumen_dil, int(cfg.get("thrombus_min_slices", 3)), int(cfg.get("thrombus_min_comp3d_px", 300))
    )
    thrombus = (thrombus & (lumen == 0) & (plaque == 0)).astype(np.uint8)

    lab_n = nd.label(thrombus, structure=np.ones((3, 3, 3)))[1]
    stats = {
        "thrombus_seed_px": n_seed,
        "thrombus_final_px": int(thrombus.sum()),
        "thrombus_hu_band": [round(lo, 1), round(hi, 1)],
        "expand_gain_px": int(thrombus.sum()) - n_seed,
        "n_components_3d": int(lab_n),
    }
    return thrombus, stats
