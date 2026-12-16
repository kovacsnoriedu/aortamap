"""E1/E2/E7 kiserlet-modul (a clx.py-ra epul). A repo fuggvenyeit csak importaljuk (read-only)."""

from __future__ import annotations
import sys

sys.dont_write_bytecode = True
import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi
import clx

INPUT_SETS = {2: [1, 20], 3: [1, 10, 20], 5: [1, 5, 10, 15, 20], 8: [1, 3, 5, 8, 10, 13, 15, 20]}  # 1-alapu CP indexek
H_SET = [2, 4, 6, 7, 9, 11, 12, 14, 16, 17, 18, 19]


# --------------------------------------------------------------------------------------- slab-adaptiv lumen-tartomany
def lumen_domain_adaptive(mask: np.ndarray, ct_iso: sitk.Image, slab_mm: float = 15.0, info: dict | None = None):
    ct = sitk.GetArrayFromImage(ct_iso).astype(np.float32)
    cts = ndi.gaussian_filter(ct, 1.0)
    nz = mask.shape[0]
    zs = np.where(mask.any((1, 2)))[0]
    step = max(int(round(slab_mm)), 3)
    centers, thr, nocon = [], [], []
    for z0 in range(zs.min(), zs.max() + 1, step):
        sl = slice(z0, min(z0 + step, nz))
        v = cts[sl][mask[sl]]
        if v.size < 200:
            continue
        p85 = float(np.percentile(v, 85))
        centers.append(0.5 * (z0 + min(z0 + step, nz) - 1))
        if p85 - 50.0 < 25.0:
            thr.append(np.nan)
            nocon.append(True)
        else:
            thr.append(float(np.clip(0.5 * (p85 + 50.0), 90.0, 300.0)))
            nocon.append(False)
    centers = np.array(centers)
    thr = np.array(thr)
    nocon = np.array(nocon)
    zthr = np.full(nz, np.inf)
    ok = np.isfinite(thr)
    if ok.any():
        zthr = np.interp(np.arange(nz), centers[ok], thr[ok])
    # a no-contrast slabokon (a kozeppontjuk korul) a teljes TS marad
    nc_z = np.zeros(nz, bool)
    for c, f in zip(centers, nocon):
        if f:
            nc_z[int(max(c - step / 2, 0)) : int(min(c + step / 2 + 1, nz))] = True
    lum = mask & (cts >= zthr[:, None, None])
    lum[nc_z] = mask[nc_z]
    lum = ndi.binary_closing(lum, structure=ndi.generate_binary_structure(3, 1), iterations=1)
    lum = clx.largest_cc(lum & mask)
    lum = ndi.binary_fill_holes(lum) & mask
    if info is not None:
        info.update(
            {
                "slabs": int(len(centers)),
                "no_contrast_slabs": int(nocon.sum()),
                "slab_thresholds_hu": [None if not np.isfinite(t) else round(float(t), 0) for t in thr],
                "lumen_over_mask": round(float(lum.sum() / max(mask.sum(), 1)), 3),
            }
        )
    return lum


# --------------------------------------------------------------------------------------- via-pontos Eikonal
def _snap(p_lps, dom, ct_iso, edt_cache):
    idx = clx.phys_to_idx_xyz(np.asarray(p_lps)[None], ct_iso)[0]
    zyx = np.rint(idx[::-1]).astype(int)
    zyx = np.clip(zyx, 0, np.array(dom.shape) - 1)
    if dom[tuple(zyx)]:
        return zyx, 0.0
    if "ind" not in edt_cache:
        d, ind = ndi.distance_transform_edt(~dom, return_indices=True)
        edt_cache["d"], edt_cache["ind"] = d, ind
    j = edt_cache["ind"][:, zyx[0], zyx[1], zyx[2]]
    return np.array(j), float(edt_cache["d"][tuple(zyx)])


def _segment(dom, a, b, power):
    """Szakasz-ut; a kivagas margoja novekszik (60 -> 120 mm -> teljes), ha a cel a kivagasban nem erheto el
    (pl. aortaiv csucsa tobb mint a margo magasabban van a vegpontoknal)."""
    for margin in (60, 120, None):
        r = _segment_crop(dom, a, b, power, margin)
        if r is not None:
            return r
    return None


def _segment_crop(dom, a, b, power, margin):
    if margin is None:
        lo = np.zeros(3, int)
        hi = np.array(dom.shape)
    else:
        lo = np.maximum(np.minimum(a, b) - margin, 0)
        hi = np.minimum(np.maximum(a, b) + margin + 1, np.array(dom.shape))
    sl = tuple(slice(int(l), int(h)) for l, h in zip(lo, hi))
    sub = dom[sl]
    la, lb = a - lo, b - lo
    lab, _ = ndi.label(sub, structure=ndi.generate_binary_structure(3, 1))
    if lab[tuple(la)] == 0 or lab[tuple(la)] != lab[tuple(lb)]:
        return None
    m = lab == lab[tuple(la)]
    dbf = ndi.distance_transform_edt(m).astype(np.float32)
    F = np.maximum(dbf / dbf.max(), 0.02) ** power
    T, it, ch = clx.eikonal(F, m, la)
    path = clx.trace_gradient(T, m, lb, la, step_vox=0.3)
    if len(path) < 3:
        return None
    return path + lo


def centerline_via(
    dom: np.ndarray,
    ts_mask: np.ndarray,
    ct_iso: sitk.Image,
    cps_lps: np.ndarray,
    idx1: list[int],
    power: float = 2.0,
    snap_fallback_mm: float = 6.0,
):
    """Szakaszonkenti Eikonal-ut a megadott kontrollpontokon (1-alapu indexek, a gorbe sorrendjeben) at.
    Visszaad: (raw_lps, info). A szakasz a `dom` tartomanyban fut; ha egy pont >snap_fallback_mm-re van a tartomanytol, vagy a
    szakasz nem erheto el, a TS-maszk a visszaeses (naplozva)."""
    caches = {"dom": {}, "ts": {}}
    segs, info = [], {"snap_mm": [], "fallback_segments": [], "n_segments": len(idx1) - 1}
    pts = [cps_lps[i - 1] for i in idx1]
    for k in range(len(pts) - 1):
        used = "dom"
        a, da = _snap(pts[k], dom, ct_iso, caches["dom"])
        b, db = _snap(pts[k + 1], dom, ct_iso, caches["dom"])
        res = None
        if max(da, db) <= snap_fallback_mm:
            res = _segment(dom, a, b, power)
        if res is None:
            used = "ts"
            a, da = _snap(pts[k], ts_mask, ct_iso, caches["ts"])
            b, db = _snap(pts[k + 1], ts_mask, ct_iso, caches["ts"])
            res = _segment(ts_mask, a, b, power)
            info["fallback_segments"].append(int(k))
        info["snap_mm"].append([round(float(da), 1), round(float(db), 1)])
        if res is None:
            info.setdefault("failed_segments", []).append(int(k))
            continue
        res = res[::-1]  # a trace b->a iranyu: a->b sorrendre forditjuk
        segs.append(res if len(segs) == 0 else res[1:])
    if not segs:
        raise RuntimeError("egyik szakasz sem sikerult")
    path = np.concatenate(segs, 0)
    return clx.idx_xyz_to_phys(path[:, ::-1], ct_iso), info


# --------------------------------------------------------------------------------------- A lepesenkenti rogzites
def a_stages(mask_arr: np.ndarray, image: sitk.Image, cfg: dict):
    """A jelenlegi `extract_centerline_3d_phys` lepesei MASOLVA (repo-fuggvenyekkel), a kozbenso gorbek rogzitesevel.
    S0: nyers min-koltsegu ut (hurok-eltavolitas utan); S1: Gauss-simitas + arc-ujramintazas; S2: robusztus spline + ujramintazas;
    S3: medialis recenter (+Gauss); S4: vegso hurok-eltavolitas + trim (= a repo kimenete)."""
    import src.centerline_3d as C3
    import src.unfolding as U
    from skimage.graph import route_through_array
    from scipy.interpolate import splev
    from scipy.ndimage import gaussian_filter1d

    sp = image.GetSpacing()
    szyx = (sp[2], sp[1], sp[0])
    step = float(cfg.get("arc_step_mm", 1.0))
    prefer = None
    ctarr = sitk.GetArrayFromImage(image)
    if bool(cfg.get("centerline3d_prefer_contrast", True)):
        prefer = (mask_arr > 0) & (ctarr >= float(cfg.get("centerline3d_contrast_hu", 150.0)))
    # --- extract_centerline_3d ---
    mask_full = C3._largest_cc(mask_arr > 0)
    zz, yy, xx = np.where(mask_full)
    pad = 2
    off = np.array([max(0, zz.min() - pad), max(0, yy.min() - pad), max(0, xx.min() - pad)])
    hi = np.array(
        [
            min(mask_full.shape[0], zz.max() + 1 + pad),
            min(mask_full.shape[1], yy.max() + 1 + pad),
            min(mask_full.shape[2], xx.max() + 1 + pad),
        ]
    )
    mask = mask_full[off[0] : hi[0], off[1] : hi[1], off[2] : hi[2]]
    pref = (prefer > 0)[off[0] : hi[0], off[1] : hi[1], off[2] : hi[2]] & mask if prefer is not None else None
    dt = ndi.distance_transform_edt(mask, sampling=szyx)
    dt_max = float(dt.max())
    cost = np.where(mask, (dt_max - dt + 0.5) ** float(cfg.get("centerline3d_cost_power", 2.0)), np.inf).astype(
        np.float64
    )
    if pref is not None and pref.any():
        cost[mask & ~pref] *= float(cfg.get("centerline3d_prefer_penalty", 5.0))
    dom = pref if (pref is not None and pref.sum() > 0.3 * mask.sum()) else mask
    dom = C3._largest_cc(dom)
    seed = np.array(np.unravel_index(int(np.argmax(np.where(dom, dt, -1))), dt.shape))
    A = C3._geodesic_far(dom, seed)
    B = C3._geodesic_far(dom, A)
    src, tgt = (A, B) if A[0] >= B[0] else (B, A)
    idx_path, _ = route_through_array(cost, list(src), list(tgt), fully_connected=True, geometric=True)
    path = C3._remove_loops(np.array(idx_path, float), szyx)
    S0 = U.index_xyz_to_phys((path + off[None, :])[:, ::-1], image)
    phys = path * np.array(szyx)[None, :]
    seg = np.linalg.norm(np.diff(phys, axis=0), axis=1)
    total = float(seg.sum())
    arc_step = min(step, 0.5)
    sig = max(1.0, float(cfg.get("centerline3d_smooth_mm", 6.0)) / max(np.mean(seg), 1e-3))
    path_s = gaussian_filter1d(path, sig, axis=0, mode="nearest")
    phys_s = path_s * np.array(szyx)[None, :]
    arc_s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(phys_s, axis=0), axis=1))])
    n = max(int(total / arc_step) + 1, 4)
    u = np.linspace(0, arc_s[-1], n)
    res_vox = np.stack([np.interp(u, arc_s, path_s[:, k]) for k in range(3)], axis=1) + off[None, :]
    if bool(cfg.get("centerline3d_ascending_z", True)) and res_vox[0, 0] > res_vox[-1, 0]:
        res_vox = res_vox[::-1]
    S1 = U.index_xyz_to_phys(res_vox[:, ::-1], image)
    # --- extract_centerline_3d_phys: spline ---
    pts_phys = S1
    s_ = float(cfg.get("spline_smoothing", 0.0)) or len(pts_phys) * 2.0
    tck = U._robust_splprep(
        pts_phys,
        s_,
        k=3,
        iters=int(cfg.get("centerline_robust_iters", 3)),
        tukey_c=float(cfg.get("centerline_tukey_c", 4.0)),
    )
    dense = np.array(splev(np.linspace(0, 1, 4000), tck)).T
    arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(dense, axis=0), axis=1))])
    tot = float(arc[-1])
    n2 = max(4, int(round(tot / step)) + 1)
    u_new = np.interp(np.linspace(0, tot, n2), arc, np.linspace(0, 1, len(dense)))
    pts = np.array(splev(u_new, tck)).T
    S2 = pts.copy()
    ts_ = float(cfg.get("tangent_smooth_sigma", 2.0))
    pts_s = gaussian_filter1d(pts, ts_, axis=0, mode="nearest") if ts_ > 0 and len(pts) >= 5 else pts
    der = np.gradient(pts_s, axis=0)
    tang = der / (np.linalg.norm(der, axis=1, keepdims=True) + 1e-9)
    # --- recenter ---
    if bool(cfg.get("centerline3d_recenter", True)):
        rec_mask = mask_arr
        if bool(cfg.get("centerline3d_prefer_contrast", True)):
            _con = (mask_arr > 0) & (ctarr >= float(cfg.get("centerline3d_contrast_hu", 150.0)))
            if _con.sum() > 0.3 * (mask_arr > 0).sum():
                rec_mask = _con
        pv = np.stack(U.phys_to_index_zyx(pts, image), axis=1)
        pv = C3.recenter_medial(
            pv,
            tang,
            rec_mask,
            szyx,
            iters=int(cfg.get("centerline3d_recenter_iters", 2)),
            rad_mm=float(cfg.get("centerline3d_recenter_rad_mm", 12.0)),
            slab_mm=float(cfg.get("centerline3d_recenter_slab_mm", 2.0)),
            step=float(cfg.get("centerline3d_recenter_step", 0.7)),
        )
        pts = U.index_xyz_to_phys(pv[:, ::-1], image)
        if ts_ > 0 and len(pts) >= 5:
            pts = gaussian_filter1d(pts, ts_, axis=0, mode="nearest")
    S3 = pts.copy()
    # --- vegso hurok-eltavolitas + trim ---
    if bool(cfg.get("centerline3d_remove_loops", True)) and len(pts) > 20:
        pts2 = C3._remove_loops(pts, (1.0, 1.0, 1.0), close_mm=5.0, min_gap=5)
        if 8 <= len(pts2) < len(pts):
            tck2 = U._robust_splprep(pts2, len(pts2) * 2.0, k=3, iters=2)
            dense = np.array(splev(np.linspace(0, 1, 3000), tck2)).T
            arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(dense, axis=0), axis=1))])
            n3 = max(4, int(round(arc[-1] / step)) + 1)
            u2 = np.interp(np.linspace(0, arc[-1], n3), arc, np.linspace(0, 1, len(dense)))
            pts = np.array(splev(u2, tck2)).T
    trim = int(round(float(cfg.get("centerline3d_end_trim_mm", 2.0)) / step))
    if trim > 0 and len(pts) > 2 * trim + 4:
        pts = pts[trim : len(pts) - trim]
    S4 = pts
    return {"S0_raw_mcp": S0, "S1_gauss6": S1, "S2_spline": S2, "S3_recenter": S3, "S4_final": S4}


# --------------------------------------------------------------------------------------- ertekeles
def holdout(cps, path, input_idx, h_idx=H_SET, far_mm=12.0):
    """Az ertekelo pontok (H) tavolsaga az uttol (mm). input_idx: 1-alapu bemeneti indexek (kizarva az ertekelesbol)."""
    assert not (set(h_idx) & set(input_idx)), "bemeneti pont az ertekelo halmazban!"
    d, _ = clx.poly_dist(cps[np.array(h_idx) - 1], path)
    inp = cps[np.array(input_idx) - 1] if len(input_idx) else np.zeros((0, 3))
    far = np.ones(len(h_idx), bool)
    if len(inp):
        dd = np.linalg.norm(cps[np.array(h_idx) - 1][:, None, :] - inp[None], axis=2).min(1)
        far = dd >= far_mm
    out = {
        "mean": float(d.mean()),
        "median": float(np.median(d)),
        "p90": float(np.percentile(d, 90)),
        "max": float(d.max()),
        "per_point": [round(float(x), 2) for x in d],
    }
    if far.any():
        out["far_mean"] = float(d[far].mean())
        out["far_max"] = float(d[far].max())
        out["far_n"] = int(far.sum())
    return out


def sections(pts, outer_f, lum_f, ct_iso, half=40.0, res=1.0):
    """Kiegyenesitett keresztmetszetek (parallel-transport keret): terulet + centroid a kozepponthoz kepest (mm)."""
    T = clx.tangents(pts, 2.0)
    N, B = clx.section_basis(T)
    g = np.arange(-half, half + res / 2, res)
    U_, V_ = np.meshgrid(g, g)
    n = len(g)
    c = n // 2
    out = {k: np.full(len(pts), np.nan) for k in ("lum_area", "out_area", "lum_u", "lum_v", "out_u", "out_v")}
    out["border"] = np.zeros(len(pts), bool)
    st = ndi.generate_binary_structure(2, 1)
    for i, p in enumerate(pts):
        P = p[None, None, :] + U_[..., None] * N[i] + V_[..., None] * B[i]
        idx = clx.phys_to_idx_xyz(P.reshape(-1, 3), ct_iso)
        co = [idx[:, 2], idx[:, 1], idx[:, 0]]
        for name, vol in (("lum", lum_f), ("out", outer_f)):
            m = ndi.map_coordinates(vol, co, order=1, mode="constant", cval=0).reshape(n, n) >= 0.5
            lab, nl = ndi.label(m, structure=st)
            l0 = lab[c, c]
            if l0 == 0 and nl:
                dd, ind = ndi.distance_transform_edt(lab == 0, return_indices=True)
                if dd[c, c] <= 5.0 / res:
                    l0 = lab[ind[0][c, c], ind[1][c, c]]
            if l0 == 0:
                continue
            comp = lab == l0
            ys, xs = np.nonzero(comp)
            out[name + "_area"][i] = comp.sum() * res * res
            out[name + "_u"][i] = (xs.mean() - c) * res
            out[name + "_v"][i] = (ys.mean() - c) * res
            if name == "out" and (ys.min() == 0 or xs.min() == 0 or ys.max() == n - 1 or xs.max() == n - 1):
                out["border"][i] = True
    return out


def section_summary(sec):
    r = {}
    for k in ("lum", "out"):
        off = np.hypot(sec[k + "_u"], sec[k + "_v"])
        ok = np.isfinite(off)
        r[k + "_off_mean"] = float(np.nanmean(off)) if ok.any() else None
        r[k + "_off_p95"] = float(np.nanpercentile(off, 95)) if ok.any() else None
        c = np.stack([sec[k + "_u"], sec[k + "_v"]], 1)
        d2 = c[2:] - 2 * c[1:-1] + c[:-2]
        okk = np.isfinite(d2).all(1)
        r[k + "_centroid_jitter_rms_mm"] = float(np.sqrt((d2[okk] ** 2).sum(1).mean())) if okk.any() else None
        r[k + "_area_median_mm2"] = float(np.nanmedian(sec[k + "_area"])) if ok.any() else None
    r["frac_sections_outer_touch_roi"] = float(sec["border"].mean())
    r["n_sections"] = int(len(sec["border"]))
    return r


def m3_ends(cps, path, edit_curve):
    """Vegpont-hiba: az ut vegeinek tavolsaga CP1/CP20-tol; az utolso 30 mm max. tavolsaga a szerkesztett gorbetol."""
    d_first = [float(np.linalg.norm(path[0] - cps[0])), float(np.linalg.norm(path[0] - cps[-1]))]
    d_last = [float(np.linalg.norm(path[-1] - cps[0])), float(np.linalg.norm(path[-1] - cps[-1]))]
    # melyik veg melyik CP-hez tartozik
    if d_first[0] + d_last[1] <= d_first[1] + d_last[0]:
        e1, e2 = d_first[0], d_last[1]
        a, b = path[:1], path[-1:]
    else:
        e1, e2 = d_last[0], d_first[1]
        a, b = path[-1:], path[:1]
    s = clx.arclen(path)
    head = path[s <= 30.0]
    tail = path[s >= s[-1] - 30.0]
    dh = clx.poly_dist(head, edit_curve)[0].max()
    dt_ = clx.poly_dist(tail, edit_curve)[0].max()
    return {
        "end_to_CP1_mm": e1,
        "end_to_CP20_mm": e2,
        "last30mm_max_dev_from_edit_curve_mm": float(max(dh, dt_)),
        "length_mm": float(s[-1]),
    }
