"""Centerline QC / korrekcios eszkoz — Qt-mentes MAG (headless tesztelheto).

A valasztott modszer valtozatlan: C Eikonal (DBF^2 sebesseg, 6-osszefuggo tartomany, ivhossz-Gauss simitas, 1 mm-es determinisztikus
ujramintazas), kontrollpontokkal (via-pontok / vegpontok) korrigalhato (E1/E2). A meglevo fuggvenyeket HASZNALJUK, nem irjuk ujra:
  * centerline : _centerline_test/src/clx.py, clx2.py   (centerline_eikonal, finalize, eikonal, trace_gradient, _snap, _segment, ...)
  * straightening: venonet/pcct_aorta_pipeline/src/unfolding.py (resample_edit_centerline, parallel_transport_frames, build_sample_coords,
    sample_volume, straightened_image) — a validalt parameterekkel (arc 0.5 mm, ROI 140 mm, felbontas 0.5 mm).
A pipeline fajljait / adatait ez a modul SOHA nem modositja; minden kimenet a sajat <out> mappaba megy.

Koordinatak: minden fizikai pont LPS [mm]. A CT-n a nezet 1 mm-es izotrop, a maszk bbox + 25 mm margo koruli kivagason (clx.to_iso) dolgozik.
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True
import datetime as _dt
import getpass
import hashlib
import json
import platform
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

import clx  # noqa: E402  (beszurja a pipeline repo utvonalat is)
import clx2  # noqa: E402
import src.unfolding as U  # noqa: E402  (a pipeline validalt straightening kodja)

TOOL_VERSION = "centerline_qc 1.0"
import appenv  # noqa: E402

DEFAULT_OUT_ROOT = appenv.STRAIGHTENING

# --- a validalt straightening parameterei (a final_dataset_edited-del azonos; lasd _app_build/straighten_app) ---
ARC_STEP_MM = 0.5
ROI_MM = 140.0
RES_MM = 0.5
# --- centerline parameterek (a javasolt vegleges strategia: sigma 6-10 mm, DBF^2) ---
DEFAULT_SIGMA_MM = 6.0
DEFAULT_POWER = 2.0
ISO_H = 1.0
ISO_MARGIN_MM = 25.0
SNAP_FALLBACK_MM = 6.0
DOMAINS = (
    "vessel",
    "lumen",
)  # vessel = a TS-aorta legnagyobb 6-osszefuggo komponense; lumen = szakaszonkenti adaptiv kontrasztos lumen

PRESETS = {}  # a csomagban nincsenek elore definialt (fejlesztoi) esetek


# ----------------------------------------------------------------------------------------------- segedek
def sha1_array(a: np.ndarray, decimals: int = 4) -> str:
    return hashlib.sha1(np.round(np.asarray(a, np.float64), decimals).tobytes()).hexdigest()


def sha256_file(p: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def now_iso() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def provenance() -> dict:
    import scipy
    import skimage

    files = {}
    for p in (Path(clx.__file__), Path(clx2.__file__), Path(U.__file__), Path(__file__)):
        try:
            files[p.name] = sha256_file(p)[:16]
        except Exception:
            files[p.name] = None
    bi = appenv.SRC_DIR / "build_info.json"  # csomagolt valtozat: a build forras-hash-ei (a .pyc-k nem hash-elhetok)
    try:
        build_info = json.loads(bi.read_text(encoding="utf-8")) if bi.exists() else None
    except Exception:
        build_info = None
    return {
        "tool": TOOL_VERSION,
        "build_info": build_info,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "skimage": skimage.__version__,
        "SimpleITK": sitk.Version_VersionString(),
        "source_sha256_16": files,
        "straightening_params": {"arc_step_mm": ARC_STEP_MM, "roi_mm": ROI_MM, "res_mm": RES_MM},
        "user": getpass.getuser(),
        "host": platform.node(),
    }


def arclen(p: np.ndarray) -> np.ndarray:
    return clx.arclen(p)


def orient_z_up(p: np.ndarray) -> np.ndarray:
    """A pipeline konvencioja: novekvo z a gorbe menten (clx.finalize is ezt hasznalja)."""
    return p[::-1].copy() if p[0, 2] > p[-1, 2] else p


# ----------------------------------------------------------------------------------------------- eset betoltese
@dataclass
class Case:
    name: str
    ct_path: Path
    mask_path: Path
    out_dir: Path
    ref_path: Path | None
    ct: sitk.Image
    ct_iso: sitk.Image
    M: np.ndarray  # vessel domain (iso, bool zyx)
    ref_curve: np.ndarray | None  # kezzel szerkesztett referencia (1 mm), ha van
    geometry: dict
    ct_arr: np.ndarray  # ct_iso float32 zyx
    _lum: np.ndarray | None = None
    _lum_info: dict = field(default_factory=dict)

    def domain(self, name: str) -> np.ndarray:
        if name == "vessel":
            return self.M
        if name == "lumen":
            if self._lum is None:
                self._lum = clx2.lumen_domain_adaptive(self.M, self.ct_iso, info=self._lum_info)
            return self._lum
        raise ValueError(name)

    @property
    def session_dir(self) -> Path:
        return self.out_dir / "session"

    @property
    def approved_dir(self) -> Path:
        return self.out_dir / "approved"

    @property
    def straight_dir(self) -> Path:
        return self.out_dir / "straightened"

    def phys_to_idx(self, pts_lps: np.ndarray) -> np.ndarray:
        """LPS (n,3) -> iso-index (x,y,z) folytonos."""
        return clx.phys_to_idx_xyz(np.atleast_2d(np.asarray(pts_lps, float)), self.ct_iso)

    def idx_to_phys(self, idx_xyz: np.ndarray) -> np.ndarray:
        return clx.idx_xyz_to_phys(np.atleast_2d(np.asarray(idx_xyz, float)), self.ct_iso)


def _case_name(ct_path: Path) -> str:
    stem = ct_path.name[:-7] if ct_path.name.endswith(".nii.gz") else ct_path.stem
    return f"{ct_path.parent.name}_{stem}"


def load_case(
    name: str | None = None,
    ct: str | Path | None = None,
    mask: str | Path | None = None,
    ref: str | Path | None = None,
    out: str | Path | None = None,
    log=print,
) -> Case:
    """Betolti az ORIGINAL CT-t + az aorta-maszkot. name = elore definialt eset (PRESETS), vagy ct/mask explicit."""
    ref_path = Path(ref) if ref else None
    if name and name in PRESETS and ct is None:
        rd, fd = PRESETS[name]
        ct, mask = rd / "ct_original.nii.gz", rd / "ts_aorta.nii.gz"
        if ref_path is None and (fd / "centerline_edit.mrk.json").exists():
            ref_path = fd / "centerline_edit.mrk.json"
    if ct is None or mask is None:
        raise ValueError("CT-t es aorta-maszkot kell megadni (vagy --case <PRESET>)")
    ct_path, mask_path = Path(ct), Path(mask)
    name = name or _case_name(ct_path)
    out_dir = Path(out) if out else DEFAULT_OUT_ROOT / name
    log(f"CT betoltese: {ct_path}")
    ct_img = sitk.ReadImage(str(ct_path))
    m_img = sitk.ReadImage(str(mask_path))
    same = (
        m_img.GetSize() == ct_img.GetSize()
        and np.allclose(m_img.GetSpacing(), ct_img.GetSpacing(), atol=1e-4)
        and np.allclose(m_img.GetOrigin(), ct_img.GetOrigin(), atol=1e-3)
        and np.allclose(m_img.GetDirection(), ct_img.GetDirection(), atol=1e-5)
    )
    if not same:
        raise ValueError(f"a maszk geometriaja nem egyezik a CT-vel (meret/spacing/origo/irany): {mask_path}")
    ts = sitk.GetArrayFromImage(m_img) > 0
    if not ts.any():
        raise ValueError("ures aorta-maszk")
    ct_iso, M = clx.to_iso(ct_img, ts, ISO_MARGIN_MM, ISO_H)
    M = clx.largest_cc(M, conn=1)  # a C modszer 6-osszefuggo tartomanyon dolgozik
    geom = {
        "ct_size": list(ct_img.GetSize()),
        "ct_spacing": [round(s, 4) for s in ct_img.GetSpacing()],
        "iso_size": list(ct_iso.GetSize()),
        "iso_spacing_mm": ISO_H,
        "direction_is_identity": bool(np.allclose(ct_img.GetDirection(), np.eye(3).ravel(), atol=1e-6)),
        "vessel_voxels_iso": int(M.sum()),
    }
    ref_curve = None
    if ref_path is not None and ref_path.exists():
        try:
            cps = U.load_markup_points_lps(ref_path)
            ref_curve = orient_z_up(np.asarray(U.resample_edit_centerline(cps, 1.0)[0], float))
        except Exception as exc:
            log(f"referencia gorbe nem olvashato ({exc})")
    ct_arr = sitk.GetArrayFromImage(ct_iso).astype(np.float32)
    return Case(name, ct_path, mask_path, out_dir, ref_path, ct_img, ct_iso, M, ref_curve, geom, ct_arr)


# ----------------------------------------------------------------------------------------------- centerline
@dataclass
class CLResult:
    raw: np.ndarray  # nyers Eikonal-ut (LPS)
    final: np.ndarray  # simitott, 1 mm-es (LPS), novekvo z
    domain_per_pt: np.ndarray  # pontonkent: 'vessel' / 'lumen' / 'vessel(fallback)' / 'line'
    info: dict

    @property
    def s(self) -> np.ndarray:
        return arclen(self.final)


def auto_original(
    case: Case, domain: str = "vessel", power: float = DEFAULT_POWER, log=print, use_cache: bool = True
) -> tuple[np.ndarray, dict]:
    """A 'eredeti' (automatikus, kontrollpont nelkuli) C Eikonal nyers utja. Gyorsitotar: <out>/session/original_auto_<domain>.npz
    (a CT/maszk/parameterek hash-evel ervenyesitve)."""
    cache = case.session_dir / f"original_auto_{domain}.npz"
    key = {
        "ct": case.ct_path.name,
        "mask": case.mask_path.name,
        "mask_vox": int(case.M.sum()),
        "domain": domain,
        "power": power,
        "iso": ISO_H,
        "margin": ISO_MARGIN_MM,
    }
    if use_cache and cache.exists():
        try:
            z = np.load(cache, allow_pickle=False)
            if json.loads(str(z["key"])) == key:
                log(f"eredeti (auto) centerline: gyorsitotarbol ({cache.name})")
                return z["raw"], json.loads(str(z["info"]))
        except Exception:
            pass
    dom = case.domain(domain)
    t0 = time.time()
    info: dict = {}
    log(f"eredeti (auto) C Eikonal centerline szamitasa ({domain} tartomany)… (~30-60 s)")
    raw, _ = clx.centerline_eikonal(dom, case.ct_iso, power=power, sigma_mm=3.0, info=info)
    info["seconds"] = round(time.time() - t0, 1)
    case.session_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, raw=raw, key=json.dumps(key), info=json.dumps(info, default=float))
    return raw, info


def finalize_curve(raw: np.ndarray, sigma_mm: float) -> np.ndarray:
    """Kozos utofeldolgozas (clx.finalize): ivhossz-Gauss + 1 mm-es ujramintazas, novekvo z."""
    return clx.finalize(raw, float(sigma_mm), 1.0)


def init_control_points(curve: np.ndarray, spacing_mm: float = 40.0) -> np.ndarray:
    """Kezdeti kontrollpontok a gorbebol: ket vegpont + ~spacing_mm-enkent egyenletesen (a gorbe pontjai, ivhossz szerint)."""
    s = arclen(curve)
    n = max(2, int(round(s[-1] / spacing_mm)) + 1)
    t = np.linspace(0, s[-1], n)
    return np.stack([np.interp(t, s, curve[:, k]) for k in range(3)], 1)


class Corrector:
    """Kontrollpontos Eikonal-ujraszamitas SZEGMENS-GYORSITOTARRAL: csak azok a szakaszok szamolodnak ujra, amelyek vegpontja
    (a tartomanyra snap-elt voxel) megvaltozott. Az Eikonal-szakaszokat a clx2._snap/_segment (valtozatlan) szamolja."""

    def __init__(self, case: Case):
        self.case = case
        self.seg_cache: dict = {}
        self.snap_caches: dict = {}

    def _snapc(self, name: str) -> dict:
        return self.snap_caches.setdefault(name, {})

    def snap_distances(self, cps: np.ndarray, domain: str) -> np.ndarray:
        dom = self.case.domain(domain)
        out = []
        for p in cps:
            _, d = clx2._snap(p, dom, self.case.ct_iso, self._snapc(domain))
            out.append(d)
        return np.array(out)

    def compute(
        self,
        cps: np.ndarray,
        domain: str = "vessel",
        sigma_mm: float = DEFAULT_SIGMA_MM,
        power: float = DEFAULT_POWER,
        log=lambda *a: None,
    ) -> CLResult:
        cps = np.asarray(cps, float)
        if len(cps) < 2:
            raise ValueError("legalabb 2 kontrollpont kell (a ket vegpont)")
        case = self.case
        dom, ts = case.domain(domain), case.M
        segs, seg_info, seg_used = [], [], []
        hits = 0
        for k in range(len(cps) - 1):
            used = domain
            a, da = clx2._snap(cps[k], dom, case.ct_iso, self._snapc(domain))
            b, db = clx2._snap(cps[k + 1], dom, case.ct_iso, self._snapc(domain))
            key = (domain, tuple(int(v) for v in a), tuple(int(v) for v in b), power, "dom")
            res = None
            if max(da, db) <= SNAP_FALLBACK_MM:
                if key in self.seg_cache:
                    res = self.seg_cache[key]
                    hits += 1
                else:
                    res = clx2._segment(dom, a, b, power)
                    self.seg_cache[key] = res
            if res is None:
                used = "vessel(fallback)" if domain != "vessel" else "vessel"
                a, da = clx2._snap(cps[k], ts, case.ct_iso, self._snapc("vessel"))
                b, db = clx2._snap(cps[k + 1], ts, case.ct_iso, self._snapc("vessel"))
                key = (domain, tuple(int(v) for v in a), tuple(int(v) for v in b), power, "ts")
                if key in self.seg_cache:
                    res = self.seg_cache[key]
                    hits += 1
                else:
                    res = clx2._segment(ts, a, b, power)
                    self.seg_cache[key] = res
            failed = res is None
            if failed:  # elerhetetlen szakasz: egyenes (jelolve), hogy a gorbe folytonos maradjon
                path = np.stack([np.linspace(a[i], b[i], max(int(np.linalg.norm(b - a)) + 2, 3)) for i in range(3)], 1)
                used = "line"
                res = path[::-1]
            seg = res[::-1]  # a trace b->a: a->b sorrendre forditjuk
            segs.append(seg if len(segs) == 0 else seg[1:])
            seg_used.append(used)
            seg_info.append(
                {"k": k, "snap_mm": [round(float(da), 1), round(float(db), 1)], "domain_used": used, "failed": failed}
            )
        path = np.concatenate(segs, 0)
        raw = clx.idx_xyz_to_phys(path[:, ::-1], case.ct_iso)
        seg_len = np.array([len(s) for s in segs])
        seg_of_raw = np.repeat(np.arange(len(segs)), seg_len)
        final = clx.finalize(raw, float(sigma_mm), 1.0)
        # a vegso gorbe pontjaihoz a legkozelebbi nyers pont szakaszanak tartomanya
        _, jr = cKDTree(raw).query(final)
        dom_pt = np.array([seg_used[seg_of_raw[j]] for j in jr])
        idx = case.phys_to_idx(cps)
        inside = ((idx >= -0.5) & (idx <= np.array(case.ct_iso.GetSize()) - 0.5)).all(1)
        info = {
            "segments": seg_info,
            "cache_hits": hits,
            "n_segments": len(segs),
            "cp_inside_volume": inside.tolist(),
            "n_fallback": int(sum(1 for s in seg_info if "fallback" in s["domain_used"])),
            "n_failed": int(sum(1 for s in seg_info if s["failed"])),
            "domain": domain,
            "sigma_mm": float(sigma_mm),
            "power": float(power),
        }
        return CLResult(raw, final, dom_pt, info)


# ----------------------------------------------------------------------------------------------- kontrollpont-muveletek
def cp_arclengths(cps: np.ndarray, curve: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Minden kontrollpont (legkozelebbi) ivhossz-pozicioja a gorben + tavolsaga a gorbetol."""
    d, j = cKDTree(curve).query(cps)
    return arclen(curve)[j], d


def insertion_index(cps: np.ndarray, p: np.ndarray, curve: np.ndarray) -> int:
    """Az uj pont sorrend-helye: a gorbe menti pozicioja szerint (a CP-k sorrendje = a gorbe iranya, novekvo z)."""
    s_cp, _ = cp_arclengths(cps, curve)
    s_p, _ = cp_arclengths(np.atleast_2d(p), curve)
    return int(np.searchsorted(s_cp, s_p[0]))


def normalize_cps(cps: np.ndarray) -> np.ndarray:
    return orient_z_up(np.asarray(cps, float))


def deviation(a: np.ndarray, b: np.ndarray) -> dict:
    """Az 'a' gorbe (mintai) tavolsaga a 'b' gorbetol (mm) + szimmetrikus osszegzes. d_a: 'a' mintaira (ivhossz-sorrendben)."""
    d_ab, _ = clx.poly_dist(a, b)
    d_ba, _ = clx.poly_dist(b, a)
    return {
        "d_a": d_ab,
        "mean": float(d_ab.mean()),
        "p95": float(np.percentile(d_ab, 95)),
        "max": float(d_ab.max()),
        "sym_hausdorff": float(max(d_ab.max(), d_ba.max())),
        "len_a": float(arclen(a)[-1]),
        "len_b": float(arclen(b)[-1]),
        "end0_mm": float(np.linalg.norm(a[0] - b[0])),
        "end1_mm": float(np.linalg.norm(a[-1] - b[-1])),
    }


def qc_indicators(case: Case, res: CLResult) -> dict:
    """Pontonkenti / osszesitett QC-jelzok a gorbere (NEM pontossag-allitas)."""
    p = res.final
    inside_v = float((clx._sample(case.M.astype(np.float32), p, case.ct_iso, 0) > 0.5).mean())
    out = {
        "length_mm": float(arclen(p)[-1]),
        "inside_vessel_frac": round(inside_v, 3),
        "n_fallback_segments": res.info.get("n_fallback", 0),
        "n_failed_segments": res.info.get("n_failed", 0),
    }
    try:
        out["curvature"] = clx.curvature_stats(p, 5.0)
    except Exception:
        out["curvature"] = {}
    if case.ref_curve is not None:
        dv = deviation(p, case.ref_curve)
        out["vs_reference"] = {k: round(v, 2) for k, v in dv.items() if k != "d_a"}
    return out


# ----------------------------------------------------------------------------------------------- gyors elonezet (1 mm iso CT-bol)
def _frames(pts: np.ndarray):
    T = clx.tangents(pts, 2.0)
    N, B = clx.section_basis(T)
    return T, N, B


def quick_preview(case: Case, final: np.ndarray, half: float = 40.0, res: float = 1.0) -> dict:
    """Kiegyenesitett elonezet: ket hosszanti sik (N es B irany) + keresztmetszet-generator az 1 mm-es iso CT-bol (clx-keretekkel).
    A teljes (validalt, 0.5 mm) kiegyenesites a 'Straighten' gombbal keszul — ez csak gyors vizualis ellenorzes."""
    pts = clx.resample_uniform(final, res)
    T, N, B = _frames(pts)
    g = np.arange(-half, half + res / 2, res)

    def sample(P):
        return clx._sample(case.ct_arr, P.reshape(-1, 3), case.ct_iso, 1, -1024.0).reshape(P.shape[:-1])

    pN = pts[:, None, :] + g[None, :, None] * N[:, None, :]
    pB = pts[:, None, :] + g[None, :, None] * B[:, None, :]
    return {
        "plane_N": sample(pN),
        "plane_B": sample(pB),
        "pts": pts,
        "N": N,
        "B": B,
        "grid": g,
        "res": res,
        "section": lambda i: sample(
            pts[i][None, None, :] + g[:, None, None] * N[i][None, None, :] + g[None, :, None] * B[i][None, None, :]
        ),
    }


# ----------------------------------------------------------------------------------------------- straightening (validalt unfolding)
def straighten(
    case: Case, final: np.ndarray, out_dir: Path | None = None, log=print, progress=None, chunk: int = 48
) -> dict:
    """A VALIDALT unfolding-fuggvenyekkel (U.resample_edit_centerline -> parallel_transport_frames -> build_sample_coords -> map_coordinates)
    kiegyenesiti az ORIGINAL CT-t. A mintavetelezes szeletcsoportonkent (memoria), az eredmeny bit-azonos a U.sample_volume-mal."""
    from scipy.ndimage import map_coordinates

    out_dir = Path(out_dir or case.straight_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    pts, length = U.resample_edit_centerline(
        np.asarray(final, float), ARC_STEP_MM
    )  # centripetalis Catmull-Rom a (suru) pontokon at, 0.5 mm
    der = np.gradient(pts, axis=0)
    tang = der / (np.linalg.norm(der, axis=1, keepdims=True) + 1e-9)
    N, B = U.parallel_transport_frames(tang)
    L = len(pts)
    arr = sitk.GetArrayFromImage(case.ct).astype(np.float32)
    cval = float(arr.min())
    out = None
    for a in range(0, L, chunk):
        b = min(a + chunk, L)
        coords, H, W = U.build_sample_coords(pts[a:b], N[a:b], B[a:b], ROI_MM, RES_MM)
        idx = U.phys_to_index_zyx(coords.reshape(-1, 3), case.ct)
        vals = map_coordinates(arr, idx, order=1, mode="constant", cval=cval, prefilter=False).reshape(b - a, H, W)
        if out is None:
            out = np.empty((L, H, W), np.float32)
        out[a:b] = vals
        if progress:
            progress(b / L)
    sct = out_dir / "straightened_ct.nii.gz"
    sitk.WriteImage(U.straightened_image(out, RES_MM, ARC_STEP_MM, False), str(sct), useCompression=True)
    np.savez_compressed(out_dir / "straighten_frames.npz", centerline_lps=pts, tangents=tang, normal=N, binormal=B)
    info = {
        "centerline_sha1": sha1_array(final),
        "n_slices": int(L),
        "shape": list(out.shape),
        "length_mm": float(length),
        "params": {
            "arc_step_mm": ARC_STEP_MM,
            "roi_mm": ROI_MM,
            "res_mm": RES_MM,
            "interp": "linear",
            "cval": "ct.min()",
        },
        "seconds": round(time.time() - t0, 1),
        "created": now_iso(),
        "file": str(sct),
        "ct_source": str(case.ct_path),
    }
    (out_dir / "straighten_info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    log(f"kiegyenesites kesz: {sct}  ({L} szelet, {info['seconds']} s)")
    return info


def load_straightened(out_dir: Path) -> tuple[np.ndarray, dict] | None:
    p = Path(out_dir) / "straightened_ct.nii.gz"
    ip = Path(out_dir) / "straighten_info.json"
    if not (p.exists() and ip.exists()):
        return None
    return sitk.GetArrayFromImage(sitk.ReadImage(str(p))), json.loads(ip.read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------------------------- IO
def write_mrk(path: Path, pts_lps: np.ndarray, name: str = "centerline", label: str = "CP") -> None:
    """3D Slicer Markups Curve (.mrk.json), LPS mm — a pipeline load_markup_points_lps-e visszaolvassa."""
    cps = [
        {
            "id": str(i + 1),
            "label": f"{label}{i + 1}",
            "description": "",
            "associatedNodeID": "",
            "position": [float(v) for v in p],
            "orientation": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            "selected": True,
            "locked": False,
            "visibility": True,
            "positionStatus": "defined",
        }
        for i, p in enumerate(np.asarray(pts_lps, float))
    ]
    doc = {
        "@schema": "https://raw.githubusercontent.com/slicer/slicer/master/Modules/Loadable/Markups/Resources/Schema/markups-schema-v1.0.3.json#",
        "markups": [
            {
                "type": "Curve",
                "name": name,
                "coordinateSystem": "LPS",
                "coordinateUnits": "mm",
                "locked": False,
                "fixedNumberOfControlPoints": False,
                "labelFormat": "%N-%d",
                "lastUsedControlPointNumber": len(cps),
                "controlPoints": cps,
            }
        ],
    }
    Path(path).write_text(json.dumps(doc, indent=1), encoding="utf-8")


def read_cps(path: Path) -> np.ndarray:
    return normalize_cps(U.load_markup_points_lps(path))


def save_session(case: Case, cps: np.ndarray, params: dict, extra: dict | None = None) -> Path:
    """Piszkozat (autosave): a kontrollpontok + parameterek. NEM 'approved'."""
    case.session_dir.mkdir(parents=True, exist_ok=True)
    doc = {
        "case": case.name,
        "saved": now_iso(),
        "control_points_lps": np.asarray(cps, float).tolist(),
        "params": params,
        **(extra or {}),
    }
    p = case.session_dir / "control_points_draft.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    tmp.replace(p)
    return p


def load_session(case: Case) -> dict | None:
    p = case.session_dir / "control_points_draft.json"
    if not p.exists():
        return None
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        d["control_points_lps"] = np.asarray(d["control_points_lps"], float)
        return d
    except Exception:
        return None


def approve(
    case: Case,
    cps: np.ndarray,
    res: CLResult,
    orig_final: np.ndarray,
    params: dict,
    straighten_info: dict | None,
    note: str = "",
) -> Path:
    """VEGLEGES (approved) kimenet: <out>/approved/ (kontrollpontok, centerline, meta, es — ha aktualis — a kiegyenesitett CT). Az elozo approved tartalom <out>/approved/_history/<ts>/ ala kerul (nem veszik el)."""
    d = case.approved_dir
    d.mkdir(parents=True, exist_ok=True)
    prev = [p for p in d.iterdir() if p.is_file()]
    if prev:
        h = d / "_history" / _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        h.mkdir(parents=True, exist_ok=True)
        for p in prev:
            shutil.move(str(p), str(h / p.name))
    final = res.final
    s = arclen(final)
    write_mrk(d / "control_points_final.mrk.json", cps, name=f"{case.name}_control_points", label="CP")
    write_mrk(d / "centerline_final.mrk.json", final, name=f"{case.name}_centerline_final", label="C")
    np.save(d / "centerline_final.npy", final)
    np.save(d / "centerline_original_auto.npy", orig_final)
    with open(d / "centerline_final.csv", "w", encoding="utf-8") as f:
        f.write("idx,arc_mm,x_lps,y_lps,z_lps,domain\n")
        for i, (p, si, dm) in enumerate(zip(final, s, res.domain_per_pt)):
            f.write(f"{i},{si:.3f},{p[0]:.4f},{p[1]:.4f},{p[2]:.4f},{dm}\n")
    U.write_centerline_vtp(final, d / "centerline_final.vtp")
    dv = deviation(final, orig_final)
    cur_sha = sha1_array(final)
    st_ok = bool(straighten_info and straighten_info.get("centerline_sha1") == cur_sha)
    st_copy = None
    if st_ok:  # a VEGLEGES kiegyenesitett terfogat is az approved mappaba kerul (csak ha az aktualis gorbehez tartozik)
        for fn in ("straightened_ct.nii.gz", "straighten_info.json", "straighten_frames.npz"):
            src = case.straight_dir / fn
            if src.exists():
                shutil.copy2(src, d / fn)
        if (d / "straightened_ct.nii.gz").exists():
            st_copy = {"file": "straightened_ct.nii.gz", "sha256_16": sha256_file(d / "straightened_ct.nii.gz")[:16]}
    meta = {
        "case": case.name,
        "approved_at": now_iso(),
        "note": note,
        "method": "C Eikonal (DBF^2), kontrollpontokkal korrigalt",
        "params": params,
        "n_control_points": int(len(cps)),
        "control_points_lps": np.asarray(cps, float).tolist(),
        "centerline": {
            "n_points": int(len(final)),
            "length_mm": float(s[-1]),
            "sha1": cur_sha,
            "orientation": "z novekvo, 1 mm-es mintak, LPS mm",
        },
        "vs_original_auto": {k: round(float(v), 3) for k, v in dv.items() if k != "d_a"},
        "domain_counts": {k: int((res.domain_per_pt == k).sum()) for k in sorted(set(res.domain_per_pt.tolist()))},
        "solver_info": {k: v for k, v in res.info.items() if k != "cp_inside_volume"},
        "qc": qc_indicators(case, res),
        "straightening": (
            {**straighten_info, "current_for_this_centerline": st_ok, "approved_copy": st_copy}
            if straighten_info
            else {"done": False}
        ),
        "inputs": {
            "ct": str(case.ct_path),
            "aorta_mask": str(case.mask_path),
            "reference_curve": str(case.ref_path) if case.ref_path else None,
            "ct_sha256_16": sha256_file(case.ct_path)[:16],
            "mask_sha256_16": sha256_file(case.mask_path)[:16],
        },
        "geometry": case.geometry,
        "provenance": provenance(),
        "files": sorted(p.name for p in d.iterdir() if p.is_file()) + ["final_meta.json", "APPROVED.json"],
    }
    (d / "final_meta.json").write_text(json.dumps(meta, indent=1, default=float), encoding="utf-8")
    (d / "APPROVED.json").write_text(
        json.dumps(
            {
                "approved": True,
                "case": case.name,
                "approved_at": meta["approved_at"],
                "user": getpass.getuser(),
                "centerline_sha1": cur_sha,
                "straightening_current": st_ok,
                "note": note,
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    return d


def case_status(name: str, out_root: Path | None = None) -> dict:
    """Egy elore definialt eset allapota: new / draft / approved (az <out> mappa alapjan)."""
    out = Path(out_root or DEFAULT_OUT_ROOT) / name
    ap = out / "approved" / "APPROVED.json"
    dr = out / "session" / "control_points_draft.json"
    st = {"case": name, "state": "new", "out": str(out)}
    try:
        if ap.exists():
            a = json.loads(ap.read_text(encoding="utf-8"))
            st.update(
                state="approved",
                approved_at=a.get("approved_at"),
                straightening_current=a.get("straightening_current"),
                centerline_sha1=a.get("centerline_sha1"),
            )
        elif dr.exists():
            d = json.loads(dr.read_text(encoding="utf-8"))
            st.update(state="draft", saved=d.get("saved"), n_control_points=len(d.get("control_points_lps", [])))
    except Exception as exc:
        st["error"] = str(exc)
    return st
