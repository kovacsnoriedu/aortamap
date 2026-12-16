"""Saját Eikonal-alapú középvonal-kinyerés (a dolgozat 4.3.1 alfejezete).

Lépések: 1 mm-es izotróp rács, legnagyobb 6-összefüggő komponens, D távolságtranszformáció, automatikus
végpontok két egységsebességű Eikonal-számítással, F = max(D/Dmax; 0,02)^2 sebességmező, elsőrendű upwind
megoldó Dijkstra-inicializálással, RK4 visszakövetés 0,3 voxeles lépéssel, 0,5 mm-es újramintavételezés,
sigma = 6 mm Gauss-simítás tükrözött végekkel, 1 mm-es újramintavételezés. Koordináták: LPS, mm.
"""

from __future__ import annotations

import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi

SMOOTHING_SIGMA_MM = 6.0


def _lps_to_idx_matrix(img: sitk.Image):
    d = np.array(img.GetDirection()).reshape(3, 3)
    sp = np.array(img.GetSpacing())
    return d, sp, np.array(img.GetOrigin())


def phys_to_idx_xyz(pts_lps: np.ndarray, img: sitk.Image) -> np.ndarray:
    """(n,3) LPS mm -> folytonos index (x,y,z). Tetszoleges direction-matrixra helyes."""
    d, sp, o = _lps_to_idx_matrix(img)
    return ((pts_lps - o) @ d) / sp  # d ortonormalt: d^-1 = d^T ; row-vector forma


def idx_xyz_to_phys(idx_xyz: np.ndarray, img: sitk.Image) -> np.ndarray:
    d, sp, o = _lps_to_idx_matrix(img)
    return (idx_xyz * sp) @ d.T + o


def to_iso(ct: sitk.Image, mask_arr: np.ndarray, margin_mm: float = 25.0, h: float = 1.0):
    """A maszk bbox-a + margo koruli kivagas, majd h-mm izotrop ujramintavetel (CT: linearis; maszk: linearis>0.5)."""
    zz, yy, xx = (
        np.where(mask_arr.any(axis=(1, 2)))[0],
        np.where(mask_arr.any(axis=(0, 2)))[0],
        np.where(mask_arr.any(axis=(0, 1)))[0],
    )
    sp = np.array(ct.GetSpacing())
    lo = np.array([xx.min(), yy.min(), zz.min()]) - np.ceil(margin_mm / sp).astype(int)
    hi = np.array([xx.max(), yy.max(), zz.max()]) + np.ceil(margin_mm / sp).astype(int) + 1
    lo = np.maximum(lo, 0)
    hi = np.minimum(hi, np.array(ct.GetSize()))
    ctc = sitk.RegionOfInterest(ct, size=[int(v) for v in (hi - lo)], index=[int(v) for v in lo])
    mk = sitk.GetImageFromArray(mask_arr.astype(np.uint8))
    mk.CopyInformation(ct)
    mkc = sitk.RegionOfInterest(mk, size=[int(v) for v in (hi - lo)], index=[int(v) for v in lo])
    size = np.maximum(np.round(np.array(ctc.GetSize()) * np.array(ctc.GetSpacing()) / h).astype(int), 1)

    def res(img, interp, pix):
        r = sitk.ResampleImageFilter()
        r.SetOutputSpacing((h, h, h))
        r.SetSize([int(v) for v in size])
        r.SetOutputOrigin(img.GetOrigin())
        r.SetOutputDirection(img.GetDirection())
        r.SetInterpolator(interp)
        r.SetDefaultPixelValue(pix)
        return r.Execute(img)

    ct_iso = res(sitk.Cast(ctc, sitk.sitkFloat32), sitk.sitkLinear, -1024)
    # linearis maszk-atmintavetel elott kis elosimitas a hasonlo anizotrop tartomanyban nem szukseges (>0.5 kuszob)
    mk_iso = res(sitk.Cast(mkc, sitk.sitkFloat32), sitk.sitkLinear, 0)
    m = sitk.GetArrayFromImage(mk_iso) > 0.5
    return ct_iso, m


def arclen(p):
    return np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])


def resample_uniform(p: np.ndarray, step: float = 1.0) -> np.ndarray:
    """Determinisztikus egyenletes ivhossz-ujramintazas (lineáris), az elso pontbol indulva."""
    keep = np.concatenate([[True], np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-9])
    p = p[keep]
    s = arclen(p)
    t = np.arange(0, s[-1] + 1e-9, step)
    return np.stack([np.interp(t, s, p[:, k]) for k in range(3)], 1)


def smooth_polyline(p: np.ndarray, sigma_mm: float, step: float = 0.5) -> np.ndarray:
    """Gauss-simitas ivhossz menten, paratlan (pont-)tukrozessel a vegeken (a vegpontok nem huzodnak be)."""
    q = resample_uniform(p, step)
    s = max(sigma_mm / step, 1e-6)
    r = int(np.ceil(4 * s))
    n = len(q)
    if n < 3 or sigma_mm <= 0:
        return q
    r = min(r, n - 1)
    head = 2 * q[0] - q[1 : r + 1][::-1]
    tail = 2 * q[-1] - q[-r - 1 : -1][::-1]
    ext = np.vstack([head, q, tail])
    out = ndi.gaussian_filter1d(ext, s, axis=0, mode="nearest", truncate=4.0)
    return out[r : r + n]


def finalize(raw_lps: np.ndarray, sigma_mm: float = 3.0, step: float = 1.0) -> np.ndarray:
    """KOZOS (modul-)utofeldolgozas az uj modszerekhez: ivhossz-simitas + 1 mm-es determinisztikus ujramintazas;
    folyamatos iranyitas: novekvo z (mint a meglevo pipeline)."""
    p = np.asarray(raw_lps, float)
    if p[0, 2] > p[-1, 2]:
        p = p[::-1]
    sm = smooth_polyline(p, sigma_mm, 0.5)
    return resample_uniform(sm, step)


def _compact(mask: np.ndarray):
    """A maszk voxelei kompakt indexeken + 6-szomszedsagi tabla (a kivul eso szomszed -> N, ahol T=BIG)."""
    N = int(mask.sum())
    ids = -np.ones(mask.shape, np.int32)
    ids[mask] = np.arange(N, dtype=np.int32)
    pad = np.pad(ids, 1, mode="constant", constant_values=-1)
    nbr = []
    for ax in range(3):
        for sgn in (-1, 1):
            sl = [slice(1, -1)] * 3
            sl[ax] = slice(0, -2) if sgn < 0 else slice(2, None)
            nb = pad[tuple(sl)][mask]
            nbr.append(np.where(nb < 0, N, nb).astype(np.int64))
    return ids, N, nbr


def eikonal(
    F: np.ndarray, mask: np.ndarray, src_idx_zyx, h: float = 1.0, max_iter: int = 3000, tol: float = 2e-3, _cache={}
):
    """|grad T| = 1/F a maszkon belul, T(src)=0 (elsorendu upwind/Godunov-semma, izotrop racs, h mm).
    Inicializalas: Dijkstra (skimage MCP_Geometric = felso becsles), majd monoton iteracio T <- min(T, update) a konvergenciaig.
    Visszaad: (T float32 [inf a maszkon kivul], iteraciok szama, vegso max valtozas)."""
    from skimage.graph import MCP_Geometric

    key = (mask.shape, int(mask.sum()), hash(mask.tobytes()))
    if _cache.get("key") != key:
        _cache.clear()
        _cache.update({"key": key, "shape": mask.shape, "val": _compact(mask)})
    ids, N, nbr = _cache["val"]
    cost = np.where(mask, h / np.maximum(F, 1e-6), np.inf).astype(np.float64)
    m = MCP_Geometric(cost, fully_connected=True)
    T0, _ = m.find_costs([tuple(int(v) for v in src_idx_zyx)])
    BIG = 1e9
    Tc = np.empty(N + 1, np.float64)
    Tc[N] = BIG
    t0 = T0[mask]
    Tc[:N] = np.where(np.isfinite(t0), t0, BIG)
    f = h / np.maximum(F[mask].astype(np.float64), 1e-6)
    f2 = f * f
    s_id = int(ids[tuple(int(v) for v in src_idx_zyx)])
    ch = np.inf
    it = 0
    for it in range(1, max_iter + 1):
        a0 = np.minimum(Tc[nbr[0]], Tc[nbr[1]])
        a1 = np.minimum(Tc[nbr[2]], Tc[nbr[3]])
        a2 = np.minimum(Tc[nbr[4]], Tc[nbr[5]])
        a = np.sort(np.stack([a0, a1, a2], 0), axis=0)
        b0, b1, b2 = a[0], a[1], a[2]
        t1 = b0 + f
        d2 = 2 * f2 - (b1 - b0) ** 2
        t2 = 0.5 * (b0 + b1 + np.sqrt(np.maximum(d2, 0)))
        S = b0 + b1 + b2
        Q = b0 * b0 + b1 * b1 + b2 * b2
        t3 = (S + np.sqrt(np.maximum(S * S - 3 * (Q - f2), 0))) / 3.0
        upd = np.where(t1 <= b1, t1, np.where((t2 <= b2) & (d2 >= 0), t2, t3))
        new = np.minimum(Tc[:N], upd)
        new[s_id] = 0.0
        ch = float(np.max(Tc[:N] - new))
        Tc[:N] = new
        if ch < tol:
            break
    T = np.full(mask.shape, np.inf, np.float32)
    T[mask] = Tc[:N].astype(np.float32)
    T[T >= 1e8] = np.inf
    return T, it, ch


def trace_gradient(T: np.ndarray, mask: np.ndarray, start_zyx, src_zyx, step_vox: float = 0.3):
    """Visszakovetes a -grad(T) menten RK4-gyel (trilinearis gradiens-interpolacio). Leall: a forras 1.5 voxelen belul,
    racson kivul, vagy ha a T mar nem csokken. (voxel-z,y,x)"""
    inside = mask & np.isfinite(T)
    idx = ndi.distance_transform_edt(~inside, return_distances=False, return_indices=True)
    Tfill = np.where(inside, T, 0.0)[tuple(idx)].astype(np.float64)
    g = np.stack(np.gradient(Tfill), 0)
    shp = np.array(T.shape) - 1.0

    def vel(p):
        v = np.array([ndi.map_coordinates(g[k], p[:, None], order=1, mode="nearest")[0] for k in range(3)])
        n = np.linalg.norm(v)
        return -v / n if n > 1e-12 else np.zeros(3)

    p = np.array(start_zyx, float)
    src = np.array(src_zyx, float)
    path = [p.copy()]
    t_start = float(ndi.map_coordinates(Tfill, p[:, None], order=1, mode="nearest")[0])
    max_steps = int(6 * max(t_start, 10) / step_vox)
    for _ in range(max_steps):
        k1 = vel(p)
        k2 = vel(p + 0.5 * step_vox * k1)
        k3 = vel(p + 0.5 * step_vox * k2)
        k4 = vel(p + step_vox * k3)
        d = (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
        if np.linalg.norm(d) < 1e-9:
            break
        p_new = np.clip(
            p + step_vox * d, 0.0, shp
        )  # a kivagas szelen a koordinatat rogzitjuk (nincs idoelotti leallas)
        if np.linalg.norm(p_new - p) < 1e-6:  # beragadt a szelen
            break
        p = p_new
        path.append(p.copy())
        if np.linalg.norm(p - src) < 1.5:
            path.append(src.copy())
            break
    return np.array(path)


def largest_cc(m: np.ndarray, conn: int = 3) -> np.ndarray:
    """Legnagyobb osszefuggo komponens; conn=3: 26-szomszedsag, conn=1: 6-szomszedsag (az Eikonal-solver 6-szomszedos stencilje
    miatt a C modszer 6-osszefuggo tartomanyon dolgozik: csak atlosan kapcsolodo voxel nem lehet vegpont)."""
    lab, n = ndi.label(m, structure=ndi.generate_binary_structure(3, conn))
    if n <= 1:
        return m.copy()
    sizes = ndi.sum(m, lab, range(1, n + 1))
    return lab == (1 + int(np.argmax(sizes)))


def center_endpoint(T, dbf, mask, E, cap_mm=4.0):
    """A vegpontot a hozza tartozo 'kupak' (a vegponttol <= cap_mm geodetikus tavolsagra levo, osszefuggo voxelek) legnagyobb
    DBF-ertekere (beirt gomb kozepe) huzzuk: a levagott FOV-felszinen / a bifurkacio vegen igy nem a falra kerul."""
    e = tuple(int(v) for v in E)
    cap = mask & np.isfinite(T) & (T >= T[e] - cap_mm)
    lab, _ = ndi.label(cap, structure=np.ones((3, 3, 3)))
    cap = lab == lab[e]
    d = np.where(cap, dbf, -1.0)
    return np.array(np.unravel_index(int(np.argmax(d)), d.shape))


def centerline_eikonal(
    mask: np.ndarray,
    ct_iso: sitk.Image,
    h: float = 1.0,
    power: float = 2.0,
    sigma_mm: float = 3.0,
    info: dict | None = None,
):
    """C modszer: fuggetlen Eikonal-alapu centerline.
      1) DBF = EDT(maszk); forras P = a legnagyobb beirt gomb kozepe (cikk: 'point source');
      2) DPF: egyseg-sebessegu Eikonal P-bol; E1 = a geodetikusan legtavolabbi pont; majd Eikonal E1-bol, E2 = a tole
         legtavolabbi pont (geodetikus atmero 'double sweep'; a DPF lokalis maximumai csak diagnosztika);
      3) vegpontok beirt-gomb-kozepre igazitasa (kupak);
      4) DTF: sebesseg ~ (DBF/DBFmax)^p, forras E1; RK4 visszakovetes E2-bol a -grad(DTF) mentén;
      5) kozos utofeldolgozas (ivhossz-simitas sigma_mm + 1 mm-es determinisztikus ujramintazas).
    Nincs kontraszt-prior, nincs medialis ujra-centriroz, nincs spline."""
    m = largest_cc(mask, conn=1)
    dbf = ndi.distance_transform_edt(m, sampling=h).astype(np.float32)
    P = np.array(np.unravel_index(int(np.argmax(dbf)), dbf.shape))
    ones = np.ones_like(dbf)
    T0, it0, ch0 = eikonal(ones, m, P, h)
    # diagnosztika: DPF lokalis maximumai (cikk 2.2), nem-maximum-elnyomas 15 mm
    mx = ndi.maximum_filter(np.where(np.isfinite(T0), T0, -1), size=5)
    cand = np.argwhere((T0 >= mx - 1e-6) & np.isfinite(T0) & (T0 > 0.15 * np.nanmax(T0[np.isfinite(T0)])))
    order = np.argsort(-T0[tuple(cand.T)])
    picked = []
    for i in order:
        c = cand[i]
        if all(np.linalg.norm((c - q) * h) > 15.0 for q in picked):
            picked.append(c)
        if len(picked) >= 8:
            break
    E1r = np.array(np.unravel_index(int(np.nanargmax(np.where(np.isfinite(T0), T0, -1))), T0.shape))
    E1 = center_endpoint(T0, dbf, m, E1r)
    T1, it1, ch1 = eikonal(ones, m, E1, h)
    E2r = np.array(np.unravel_index(int(np.nanargmax(np.where(np.isfinite(T1), T1, -1))), T1.shape))
    E2 = center_endpoint(T1, dbf, m, E2r)
    F = np.maximum(dbf / dbf.max(), 0.02) ** power
    T, it2, ch2 = eikonal(F, m, E1, h)
    path = trace_gradient(T, m, E2, E1, step_vox=0.3)
    raw = idx_xyz_to_phys(path[:, ::-1], ct_iso)
    if info is not None:
        info.update(
            {
                "source_vox": P.tolist(),
                "n_dpf_local_maxima_after_nms": len(picked),
                "dpf_local_maxima_mm": [round(float(T0[tuple(c)]), 1) for c in picked],
                "trunk_endpoints_vox_zyx": [E1.tolist(), E2.tolist()],
                "geodesic_diameter_mm": float(T1[tuple(E2r)]),
                "eikonal_iters": [it0, it1, it2],
                "eikonal_final_change": [ch0, ch1, ch2],
                "dbf_max_mm": float(dbf.max()),
                "raw_path_pts": int(len(raw)),
            }
        )
    return raw, finalize(raw, sigma_mm, 1.0)


def extract_from_lumen(lumen: np.ndarray, ct: sitk.Image, step_mm: float):
    """Középvonal a finomított lumenmaszkból: (pontok, egységnyi érintők, hossz mm-ben)."""
    ct_iso, mask_iso = to_iso(ct, lumen > 0, 25.0, 1.0)
    raw, _ = centerline_eikonal(mask_iso, ct_iso, sigma_mm=3.0)
    points = resample_uniform(finalize(raw, SMOOTHING_SIGMA_MM, 1.0), step_mm)
    tangents = np.gradient(points, axis=0)
    tangents /= np.linalg.norm(tangents, axis=1, keepdims=True) + 1e-9
    return points, tangents, float(arclen(points)[-1])
