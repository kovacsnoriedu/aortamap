"""Centerline-kiserleti keretrendszer (KULON tesztmappa; a meglevo alkalmazasokat / adatokat NEM modositja).

Minden fizikai koordinata LPS [mm] (SimpleITK/DICOM). A repo (`pcct_aorta_pipeline`) fuggvenyeit CSAK importaljuk (read-only),
bytecode irasa letiltva, hogy a repoban ne keletkezzen fajl.
"""

from __future__ import annotations
import sys

sys.dont_write_bytecode = True
import json, time
from pathlib import Path
import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parent  # csomagolt valtozat: a forras-gyoker (src/unfolding.py itt van)
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
VB = FE = None  # fejlesztoi adatutak nincsenek a csomagban
CASES = {}
UNF_CFG = REPO / "config/vszek_3d_centerline.yaml"


# ----------------------------------------------------------------------------------------------- geometria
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


def geometry_report(ct: sitk.Image, mask: sitk.Image, ref_pts: np.ndarray) -> dict:
    rep = {
        "size": list(ct.GetSize()),
        "spacing": [round(s, 4) for s in ct.GetSpacing()],
        "origin": [round(o, 3) for o in ct.GetOrigin()],
        "direction_is_identity": bool(np.allclose(ct.GetDirection(), np.eye(3).ravel(), atol=1e-6)),
        "mask_geometry_equals_ct": bool(
            mask.GetSize() == ct.GetSize()
            and np.allclose(mask.GetSpacing(), ct.GetSpacing())
            and np.allclose(mask.GetOrigin(), ct.GetOrigin())
            and np.allclose(mask.GetDirection(), ct.GetDirection())
        ),
    }
    idx = phys_to_idx_xyz(ref_pts, ct)
    sz = np.array(ct.GetSize())
    rep["ref_points_in_volume_frac"] = float(((idx >= -0.5) & (idx <= sz - 0.5)).all(1).mean())
    rep["fov_mm"] = [round(float(a * b), 1) for a, b in zip(ct.GetSize(), ct.GetSpacing())]
    # index<->phys round trip
    p = idx_xyz_to_phys(idx[:5], ct)
    rep["roundtrip_phys_err_mm"] = float(np.abs(p - ref_pts[:5]).max())
    return rep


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


# ----------------------------------------------------------------------------------------------- referencia
def load_ref(case_final_dir: Path, step_mm: float = 1.0):
    import src.unfolding as U

    cps = U.load_markup_points_lps(case_final_dir / "centerline_edit.mrk.json")
    pts, length = U.resample_edit_centerline(cps, step_mm)
    return np.asarray(pts, float), cps


# ----------------------------------------------------------------------------------------------- gorbe-segedek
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


def tangents(p: np.ndarray, sigma_samples: float = 2.0) -> np.ndarray:
    q = ndi.gaussian_filter1d(p, sigma_samples, axis=0, mode="nearest") if sigma_samples > 0 else p
    d = np.gradient(q, axis=0)
    return d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-12)


# ----------------------------------------------------------------------------------------------- Eikonal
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


def lumen_domain(mask: np.ndarray, ct_iso: sitk.Image, info: dict | None = None):
    """Kontrasztos lumen a TS-maszkon belul: adaptiv kuszob = fele-fele a lumen-median (a maszk belsejebol) es a lagyresz (60 HU)
    kozott, [120, 300] HU-ra szoritva; legnagyobb osszefuggo komponens, 1 voxeles zaras + lyukkitoltes (kalcifikacio)."""
    ct = sitk.GetArrayFromImage(ct_iso).astype(np.float32)
    cts = ndi.gaussian_filter(ct, 1.0)
    dbf = ndi.distance_transform_edt(mask)
    core = dbf >= 3.0
    if core.sum() < 200:
        core = dbf >= 1.5
    v = cts[core]
    hi = v[v > 100]
    base = hi if hi.size > 0.05 * v.size else v
    med = float(np.median(base))
    thr = float(np.clip(0.5 * (med + 60.0), 120.0, 300.0))
    lum = mask & (cts >= thr)
    lum = ndi.binary_closing(lum, structure=ndi.generate_binary_structure(3, 1), iterations=1)
    lum = largest_cc(lum & mask)
    lum = ndi.binary_fill_holes(lum) & mask
    if info is not None:
        info.update(
            {
                "lumen_median_hu": round(med, 1),
                "lumen_threshold_hu": round(thr, 1),
                "lumen_voxels": int(lum.sum()),
                "lumen_over_mask": round(float(lum.sum() / max(mask.sum(), 1)), 3),
            }
        )
    return lum


# ----------------------------------------------------------------------------------------------- A modszer (repo, valtozatlanul)
def centerline_baseline(mask_arr: np.ndarray, image: sitk.Image, step_out: float = 1.0):
    """A meglevo pipeline `extract_centerline_3d_phys` hivasa a repo configjaval (a repo fuggvenyei valtozatlanok)."""
    import yaml
    import src.unfolding as U

    cfg = yaml.safe_load(open(UNF_CFG, encoding="utf-8"))["unfolding"]
    pts, tang, length, meta, trunk = U.extract_centerline_3d_phys(mask_arr.astype(np.uint8), image, cfg)
    return np.asarray(pts, float), resample_uniform(np.asarray(pts, float), step_out), meta


# ----------------------------------------------------------------------------------------------- B modszer: maszk-kiegeszites
def complete_mask(
    mask: np.ndarray, ct_iso: sitk.Image, max_grow_mm: float = 6.0, h: float = 1.0, info: dict | None = None
):
    """KONZERVATIV, CT-intenzitassal es geometriaval korlatozott helyi kiegeszites a TS-aortamaszkon.
    Csak olyan voxelt ad hozza, amely (i) a TS-maszkkal osszefuggoen, legfeljebb `max_grow_mm`-re van tole,
    (ii) a maszk belso (kontrasztos) HU-statisztikajabol szarmaztatott savba esik, (iii) nem alkot a szomszedos
    szakasznal lenyegesen nagyobb keresztmetszetu, bulbus-szeru kinovest, (iv) a nyitas (1 voxel) utan is megmarad."""
    ct = sitk.GetArrayFromImage(ct_iso).astype(np.float32)
    cts = ndi.gaussian_filter(ct, 1.0)
    m0 = largest_cc(mask)
    dbf0 = ndi.distance_transform_edt(m0, sampling=h)
    core = dbf0 >= 3.0
    if core.sum() < 200:
        core = dbf0 >= 1.5
    vals = cts[core]
    hi_c = vals[vals > 100]
    base = hi_c if hi_c.size > 0.05 * vals.size else vals
    med = float(np.median(base))
    sd = float(np.clip(1.4826 * np.median(np.abs(base - med)), 20.0, 40.0))
    # v2: szuk sav (heterogen lumen-HU eseten a MAD-szoras felfujna a savot -> szivuregbe/ereken at szivarog)
    lo = max(0.8 * med, med - 4.0 * sd, 150.0)
    hi = min(max(med + 5 * sd, 1.15 * med), 1000.0)
    cand = (cts >= lo) & (cts <= hi)
    # korlatos regiono-novesztes: iteracios dilatacio a jeloltek kozott, max_grow_mm lepessel
    cur = m0.copy()
    st = ndi.generate_binary_structure(3, 1)
    for _ in range(int(round(max_grow_mm / h))):
        nxt = ndi.binary_dilation(cur, structure=st) & (cand | m0)
        if (nxt == cur).all():
            break
        cur = nxt
    add = cur & ~m0
    # (iv) nyitas az additiv reszen: a vekony hidakat eldobja
    add_open = ndi.binary_opening(add, structure=st)
    # (iii) bulbus-szeru kinoves ellenorzese: az uj voxel beirt sugara nem lehet >1.3x a kornyezo eredeti max. sugaranak (+1 mm)
    both = m0 | add_open
    dbf1 = ndi.distance_transform_edt(both, sampling=h)
    rref = ndi.maximum_filter(dbf0, size=int(round(40 / h)))
    ok = add_open & (dbf1 <= 1.3 * rref + 1.0)
    out = m0 | ok
    out = largest_cc(out)
    out = ndi.binary_fill_holes(out)
    if info is not None:
        info.update(
            {
                "lumen_hu_median": round(med, 1),
                "lumen_hu_sd": round(sd, 1),
                "band_lo": round(lo, 1),
                "band_hi": round(hi, 1),
                "added_voxels_1mm": int((out & ~m0).sum()),
                "orig_voxels_1mm": int(m0.sum()),
                "added_fraction": round(float((out & ~m0).sum() / max(m0.sum(), 1)), 4),
                "candidate_before_filters_vox": int(add.sum()),
                "after_opening_vox": int(add_open.sum()),
            }
        )
    return out


# ----------------------------------------------------------------------------------------------- metrikak
def _sample(vol, pts_lps, img, order=1, cval=0.0):
    idx = phys_to_idx_xyz(pts_lps, img)  # x,y,z
    return ndi.map_coordinates(vol, [idx[:, 2], idx[:, 1], idx[:, 0]], order=order, mode="constant", cval=cval)


def section_basis(t):
    """Egyseges, determinisztikus normal/binormalis kozelites (parallel transport)."""
    n = len(t)
    t = t / (np.linalg.norm(t, axis=1, keepdims=True) + 1e-12)
    ref = np.array([0.0, 1.0, 0.0]) if abs(t[0, 1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    N = np.zeros_like(t)
    B = np.zeros_like(t)
    N[0] = ref - np.dot(ref, t[0]) * t[0]
    N[0] /= np.linalg.norm(N[0])
    B[0] = np.cross(t[0], N[0])
    for i in range(1, n):
        v = np.cross(t[i - 1], t[i])
        s = np.linalg.norm(v)
        if s < 1e-9:
            Ni = N[i - 1]
        else:
            k = v / s
            ang = np.arctan2(s, np.dot(t[i - 1], t[i]))
            Ni = (
                N[i - 1] * np.cos(ang)
                + np.cross(k, N[i - 1]) * np.sin(ang)
                + k * np.dot(k, N[i - 1]) * (1 - np.cos(ang))
            )
        Ni = Ni - np.dot(Ni, t[i]) * t[i]
        Ni /= np.linalg.norm(Ni)
        N[i] = Ni
        B[i] = np.cross(t[i], Ni)
    return N, B


def cross_section_stats(pts, mask_f, img, nray=36, rmax=60.0, dr=0.5):
    """Merőleges sikmetszetben sugarak a maszk faláig. Visszaad: (r_min, r_mean, centroid_offset, area, closed) soronkent."""
    T = tangents(pts, 2.0)
    N, B = section_basis(T)
    ang = np.linspace(0, 2 * np.pi, nray, endpoint=False)
    rs = np.arange(0, rmax + dr, dr)
    out = np.zeros((len(pts), 5))
    out[:] = np.nan
    for i, p in enumerate(pts):
        d = np.cos(ang)[:, None] * N[i] + np.sin(ang)[:, None] * B[i]  # (nray,3)
        P = p[None, None, :] + rs[None, :, None] * d[:, None, :]  # (nray,nr,3)
        v = _sample(mask_f, P.reshape(-1, 3), img, order=1).reshape(nray, len(rs))
        inside = v >= 0.5
        if not inside[:, 0].all():
            out[i] = (0, 0, np.nan, 0, 0)
            continue
        first_out = np.where(~inside, 1, 0).argmax(1)
        closed = (~inside).any(1)
        R = np.where(closed, rs[first_out] - dr / 2, np.nan)
        if (~closed).any():
            out[i] = (np.nanmin(R) if closed.any() else np.nan, np.nan, np.nan, np.nan, 0)
            continue
        poly = np.stack([R * np.cos(ang), R * np.sin(ang)], 1)
        x, y = poly[:, 0], poly[:, 1]
        x2, y2 = np.roll(x, -1), np.roll(y, -1)
        cr = x * y2 - x2 * y
        A = 0.5 * cr.sum()
        if abs(A) < 1e-6:
            out[i] = (R.min(), R.mean(), np.nan, 0, 1)
            continue
        cx = ((x + x2) * cr).sum() / (6 * A)
        cy = ((y + y2) * cr).sum() / (6 * A)
        out[i] = (R.min(), R.mean(), float(np.hypot(cx, cy)), abs(A), 1)
    return out


def poly_dist(a, b, step=0.25):
    """a pontjainak tavolsaga a b polyline-tol (suru mintavetelezessel)."""
    bb = resample_uniform(b, step)
    d, j = cKDTree(bb).query(a)
    return d, j


def curvature_stats(p, sigma_mm=0.0):
    q = p if sigma_mm <= 0 else smooth_polyline(p, sigma_mm, 1.0)
    q = resample_uniform(q, 1.0)
    if len(q) < 5:
        return {}
    t = np.diff(q, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    cosang = np.clip((t[:-1] * t[1:]).sum(1), -1, 1)
    ang = np.degrees(np.arccos(cosang))  # fok / mm
    kappa = np.radians(ang)  # 1/mm (arc=1 mm)
    return {
        "turn_deg_per_mm_max": float(ang.max()),
        "turn_deg_per_mm_p95": float(np.percentile(ang, 95)),
        "n_turn_gt_20deg": int((ang > 20).sum()),
        "min_radius_of_curvature_mm": float(1.0 / max(kappa.max(), 1e-9)),
        "curvature_p95_per_mm": float(np.percentile(kappa, 95)),
    }


def evaluate(pts, mask_iso, ct_iso, ref, lumen_iso=None, tag=""):
    """Surrogate minosegi mutatok EGY centerline-ra (1 mm-es mintakkal). NEM pontossag-allitas."""
    r = {}
    s = arclen(pts)
    r["length_mm"] = float(s[-1])
    r["n_pts"] = int(len(pts))
    r["z_range_mm"] = [float(pts[:, 2].min()), float(pts[:, 2].max())]
    mf = mask_iso.astype(np.float32)
    ctv = sitk.GetArrayFromImage(ct_iso).astype(np.float32)
    ct_s = ndi.gaussian_filter(ctv, 1.0)
    inside = _sample(mf, pts, ct_iso, order=0) > 0.5
    r["inside_mask_frac"] = float(inside.mean())
    hu = _sample(ct_s, pts, ct_iso, order=1, cval=-1024)
    r["inside_contrast_lumen_frac(HU>=150)"] = float((hu >= 150).mean())
    # kozeppontossag
    cs = cross_section_stats(pts, mf, ct_iso)
    ok = np.isfinite(cs[:, 2]) & (cs[:, 4] > 0)
    r["n_sections_closed"] = int(ok.sum())
    if ok.any():
        rm = cs[ok, 1]
        r["centroid_offset_mm_mean"] = float(np.mean(cs[ok, 2]))
        r["centroid_offset_mm_p95"] = float(np.percentile(cs[ok, 2], 95))
        r["centroid_offset_mm_max"] = float(np.max(cs[ok, 2]))
        rel = cs[ok, 2] / np.maximum(rm, 1e-6)
        r["centroid_offset_rel_mean"] = float(rel.mean())
        r["centroid_offset_rel_p95"] = float(np.percentile(rel, 95))
        r["wall_dist_min_over_mean_median"] = float(np.median(cs[ok, 0] / np.maximum(rm, 1e-6)))
    if lumen_iso is not None:
        cl = cross_section_stats(pts, lumen_iso.astype(np.float32), ct_iso)
        okl = np.isfinite(cl[:, 2]) & (cl[:, 4] > 0)
        r["lumen_sections_closed_frac"] = float(okl.mean())
        if okl.any():
            r["lumen_centroid_offset_mm_mean"] = float(np.mean(cl[okl, 2]))
            r["lumen_centroid_offset_mm_p95"] = float(np.percentile(cl[okl, 2], 95))
            r["lumen_centroid_offset_mm_max"] = float(np.max(cl[okl, 2]))
            r["lumen_centroid_offset_rel_mean"] = float(np.mean(cl[okl, 2] / np.maximum(cl[okl, 1], 1e-6)))
        r["inside_lumen_domain_frac"] = float(
            (_sample(lumen_iso.astype(np.float32), pts, ct_iso, order=0) > 0.5).mean()
        )
    # referenciahoz viszonyitva (kezzel javitott centerline; HORGONYZOTT -> nem fuggetlen igazsag)
    if ref is not None and len(ref) > 5:
        d_to_ref, _ = poly_dist(pts, ref)
        d_ref_to_m, _ = poly_dist(ref, pts)
        r["to_ref_mean_mm"] = float(d_to_ref.mean())
        r["to_ref_p95_mm"] = float(np.percentile(d_to_ref, 95))
        r["to_ref_max_mm"] = float(d_to_ref.max())
        r["ref_covered_within_3mm_frac"] = float((d_ref_to_m <= 3.0).mean())
        r["ref_covered_within_5mm_frac"] = float((d_ref_to_m <= 5.0).mean())
        r["method_beyond_ref_gt5mm_frac"] = float((d_to_ref > 5.0).mean())
        ref_in = _sample(mf, ref, ct_iso, order=0) > 0.5
        ref_hu = _sample(ct_s, ref, ct_iso, order=1, cval=-1024)
        r["ref_points_in_mask_frac"] = float(ref_in.mean())
        miss = (~ref_in) & (ref_hu >= 150)
        r["ref_visible_contrast_but_not_in_mask_frac"] = float(miss.mean())
        # leghosszabb folyamatos kimaradas
        runs, cur = 0, 0
        for v in miss:
            cur = cur + 1 if v else 0
            runs = max(runs, cur)
        r["ref_visible_missed_longest_run_mm"] = float(runs)
    r.update({f"curv_{k}": v for k, v in curvature_stats(pts).items()})
    r.update({f"curv_sm5_{k}": v for k, v in curvature_stats(pts, 5.0).items()})
    return r, cs
