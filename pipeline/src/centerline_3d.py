"""Valódi 3D centerline-extrakció a teljes aortán (ascendens → ív → descendens → hasi), NEM per-szeletes/z-monoton.

Elv: a 3D-összefüggő aorta-lumenben minimális-költségű út (skimage MCP / route_through_array), a költség a
lokális távolságtranszformációból (DT) származik → a pálya a lumen KÖZEPÉN marad, és CSAK a valódi 3D
lumen-összeköttetésen (az aortaíven át) halad — nem ugrik át a térben közeli ascendens↔descendens között
(mert a lumenen kívül a költség végtelen). A source/target a lumen két geodéziai végpontja (aortagyök és iliaca/disztális).

Teljesítmény: a maszk befoglaló dobozára vágunk a lassú MCP előtt, a koordinátákat a végén visszatoljuk.
"""

from __future__ import annotations
import numpy as np
import scipy.ndimage as nd


def _largest_cc(mask):
    lbl, n = nd.label(mask, structure=np.ones((3, 3, 3)))
    if n <= 1:
        return mask
    sizes = np.bincount(lbl.ravel())
    sizes[0] = 0
    return lbl == sizes.argmax()


def _geodesic_far(mask, seed_idx):
    """A lumenen belüli geodéziailag legtávolabbi voxel a seed-től (MCP_Geometric)."""
    from skimage.graph import MCP_Geometric

    c = np.where(mask, 1.0, np.inf)
    m = MCP_Geometric(c)
    dist, _ = m.find_costs([list(seed_idx)])
    dist = np.where(np.isfinite(dist) & mask, dist, -1)
    far = np.unravel_index(int(np.argmax(dist)), dist.shape)
    return np.array(far)


def recenter_medial(pts_vox, tang_lps_xyz, aorta_mask, spacing_zyx, *, iters=2, rad_mm=12.0, slab_mm=2.0, step=0.7):
    """Mediális újra-centrírozás: minden centerline pontot a TANGENSRE MERŐLEGES vékony korongban a lokális
    (a saját ér-szárán belüli) DT-súlyozott középponthoz húz. A lokális összefüggő komponensre (CC) szűkítés
    megakadályozza, hogy az ívnél a térben közeli SZOMSZÉDOS szárba ugorjon. A maszkon kívülre esett (horgadt)
    pontokat visszahúzza. Bemenet/kimenet: (N,3) voxel-index (z,y,x); tang_lps_xyz: (N,3) LPS-tangens (x,y,z)."""
    sp = np.array(spacing_zyx)
    dt = nd.distance_transform_edt(aorta_mask, sampling=spacing_zyx)
    Z, Y, X = aorta_mask.shape
    rvox = int(np.ceil(rad_mm / float(min(sp))))
    struct = np.ones((3, 3, 3))
    pts = pts_vox.astype(float).copy()
    for _ in range(max(1, iters)):
        out = pts.copy()
        for i, p in enumerate(pts):
            zi, yi, xi = int(round(p[0])), int(round(p[1])), int(round(p[2]))
            z0, z1 = max(zi - rvox, 0), min(zi + rvox + 1, Z)
            y0, y1 = max(yi - rvox, 0), min(yi + rvox + 1, Y)
            x0, x1 = max(xi - rvox, 0), min(xi + rvox + 1, X)
            sub = aorta_mask[z0:z1, y0:y1, x0:x1]
            subdt = dt[z0:z1, y0:y1, x0:x1]
            if not sub.any():
                continue
            lab, n = nd.label(sub, structure=struct)
            li, lj, lk = zi - z0, yi - y0, xi - x0
            lp = (
                lab[li, lj, lk] if (0 <= li < sub.shape[0] and 0 <= lj < sub.shape[1] and 0 <= lk < sub.shape[2]) else 0
            )
            if lp == 0:  # p a maszkon kívül → legközelebbi maszkvoxel szára
                idxs = np.argwhere(sub)
                d2 = ((idxs - np.array([li, lj, lk])) ** 2).sum(1)
                nn = idxs[d2.argmin()]
                lp = lab[nn[0], nn[1], nn[2]]
            cc = lab == lp
            gz, gy, gx = np.mgrid[z0:z1, y0:y1, x0:x1]
            rel = np.stack([(gz - p[0]) * sp[0], (gy - p[1]) * sp[1], (gx - p[2]) * sp[2]], axis=-1)
            t = tang_lps_xyz[i] * sp
            t = t / (np.linalg.norm(t) + 1e-9)  # egységvektor mm-térben
            along = np.abs(np.tensordot(rel, t, axes=([3], [0])))
            plane = cc & (along <= slab_mm)
            if not plane.any():
                plane = cc
            w = subdt * plane
            if w.sum() <= 0:
                continue
            cz = (gz * w).sum() / w.sum()
            cy = (gy * w).sum() / w.sum()
            cx = (gx * w).sum() / w.sum()
            out[i] = p + step * (np.array([cz, cy, cx]) - p)
        pts = out
    return pts


def _remove_loops(path, spacing_zyx, close_mm=5.0, min_gap=5):
    """Az önmetsző/visszaforduló szakaszokat (hurok) kivágja: ha a pálya min_gap lépés után close_mm-en belül
    visszatér önmagához, a köztes hurkot átugorja → monoton, önmetszés-mentes arc marad."""
    sp = np.array(spacing_zyx)[None, :]
    P = np.asarray(path, float)
    N = len(P)
    result = [0]
    idx = 0
    while idx < N - 1:
        rest = P[idx + 1 :]
        d = np.linalg.norm((rest - P[idx]) * sp, axis=1)
        near = np.where(d < close_mm)[0]  # rest-relatív indexek
        far = near[near >= min_gap]
        idx = idx + 1 + int(far[-1]) if len(far) else idx + 1  # a legkésőbbi visszatérésen túlra ugrunk
        result.append(idx)
    return P[np.array(sorted(set(result)))]


def extract_centerline_3d(
    aorta_mask: np.ndarray,
    spacing_zyx,
    *,
    smooth_mm=6.0,
    arc_step_mm=0.5,
    cost_power=2.0,
    pad=2,
    return_endpoints=False,
    prefer=None,
    prefer_penalty=5.0,
):
    """(z,y,x) aorta-lumen maszk -> egyenletes arc-lépésű 3D centerline (voxel-index koordináták, folytonos).

    spacing_zyx: (sz, sy, sx) mm. A visszaadott pontok VOXEL-index (z,y,x) koordináták (subpixel),
    a TELJES térfogat koordinátarendszerében (a belső bbox-vágás visszatolva).
    """
    from skimage.graph import route_through_array

    mask_full = _largest_cc(aorta_mask > 0)
    if not mask_full.any():
        raise RuntimeError("Üres aorta-maszk a 3D centerline-hez.")

    # --- befoglaló dobozra vágás (a lassú MCP gyorsítása) ---
    zz, yy, xx = np.where(mask_full)
    off = np.array([max(0, zz.min() - pad), max(0, yy.min() - pad), max(0, xx.min() - pad)])
    hi = np.array(
        [
            min(mask_full.shape[0], zz.max() + 1 + pad),
            min(mask_full.shape[1], yy.max() + 1 + pad),
            min(mask_full.shape[2], xx.max() + 1 + pad),
        ]
    )
    mask = mask_full[off[0] : hi[0], off[1] : hi[1], off[2] : hi[2]]
    pref = None
    if prefer is not None:
        pref = (prefer > 0)[off[0] : hi[0], off[1] : hi[1], off[2] : hi[2]] & mask

    # anizotrop DT (mm) → a lumen KÖZEPÉT preferáló költség; lumenen kívül végtelen
    dt = nd.distance_transform_edt(mask, sampling=spacing_zyx)
    dt_max = float(dt.max()) if dt.max() > 0 else 1.0
    cost = np.where(mask, (dt_max - dt + 0.5) ** cost_power, np.inf).astype(np.float64)
    if pref is not None and pref.any():
        # a KONTRASZTOS vért preferáljuk: a non-kontraszt aorta-voxel drágább → a pálya a lumenben marad
        cost[mask & ~pref] *= float(prefer_penalty)

    # source/target: a két geodéziai végpont; ha van kontraszt-preferencia, a végpontokat a KONTRASZTOS
    # tartományon belül keressük (a geodéziai-legtávolabbi a kontraszton), különben a veering-tip lehet a vég.
    dom = pref if (pref is not None and pref.sum() > 0.3 * mask.sum()) else mask
    dom = _largest_cc(dom)
    seed = np.array(np.unravel_index(int(np.argmax(np.where(dom, dt, -1))), dt.shape))
    A = _geodesic_far(dom, seed)
    B = _geodesic_far(dom, A)
    src, tgt = (A, B) if A[0] >= B[0] else (B, A)  # magasabb z = "proximális" (superior)

    idx_path, _ = route_through_array(cost, list(src), list(tgt), fully_connected=True, geometric=True)
    path = np.array(idx_path, float)  # (N,3) voxel-index (z,y,x), cropped
    path = _remove_loops(path, spacing_zyx)  # önmetsző hurkok kivágása (monoton arc)

    # arc-hossz szerinti simítás + egyenletes újramintázás (fizikai mm-ben)
    phys = path * np.array(spacing_zyx)[None, :]
    seg = np.linalg.norm(np.diff(phys, axis=0), axis=1)
    total = float(np.sum(seg))
    if total < arc_step_mm * 3:
        raise RuntimeError("3D centerline túl rövid.")
    from scipy.ndimage import gaussian_filter1d

    sig = max(1.0, smooth_mm / max(np.mean(seg), 1e-3))
    path_s = gaussian_filter1d(path, sig, axis=0, mode="nearest")
    phys_s = path_s * np.array(spacing_zyx)[None, :]
    arc_s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(phys_s, axis=0), axis=1))])
    n = max(int(total / arc_step_mm) + 1, 4)
    u = np.linspace(0, arc_s[-1], n)
    res = np.stack([np.interp(u, arc_s, path_s[:, k]) for k in range(3)], axis=1)  # (n,3) voxel (z,y,x) cropped

    # bbox-offset visszatolása a TELJES térfogatba
    res += off[None, :]
    if return_endpoints:
        return res, src + off, tgt + off
    return res
