"""Altalanos (betegfuggetlen) OFFLINE spektralis feldolgozo: DICOM spektralis sorozatok -> a meglevo Stage2 straightened app-racsra.

A P10 (P10) altal kialakitott modszer ALTALANOSITASA — nincs betegspecifikus kod:
  1. a straightening-transzformacio (coords_phys_lps) reprodukalasa a centerline_edit.mrk.json-bol + VALIDALAS (A..D), hiba eseten MEGALL
  2. DICOM-sorozatok indexelese + osztalyozas METAADATBOL (ImageType / SeriesDescription), scout-szures, intenzitas-transzformacio
  3. minden csatorna mintavetelezese UGYANAZZAL a fizikai LPS-leképezessel, csatornankent EGY trilinearis interpolacio; ervenytelen = NaN + _valid
  4. regisztracios QC (3D szubvoxel eltolasbecsles, kontur-teszt, ROI-statisztika)
  5. spectral_manifest.json (a GUI ezt tolti)

READ-ONLY a DICOM-okra es a meglevo pipeline fajlokra; minden kimenet <out-root>/<case>/ ala kerul.

Hasznalat:
  python longitudinal/spectral_pipeline.py --case P08 \
      --dicom-root "<DICOM-mappa>/P08" [--ts-mask <aorta_totalsegmentator_raw.nii.gz>] \
      [--native-ref <ct_original_native.nii.gz>] [--out-root <kimeneti_mappa>] [--steps all|transform|index|resample|qc|manifest]
"""

from __future__ import annotations
import argparse, glob, json, os, re, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
VENONET = Path(os.environ.get("AORTA_VENONET", str(Path(__file__).resolve().parents[1])))
FINAL_DATASET = Path(os.environ.get("AORTA_FINAL_DATASET", str(VENONET / "outputs/final_dataset_edited")))
DEFAULT_OUT_ROOT = Path(os.environ.get("AORTA_SPECTRAL_OUT", str(REPO.parent / "spectral_processed")))

# a validalt straightening parameterei (config/vszek_3d_centerline.yaml; run_edited_pipeline) — minden esetre azonos
ARC, ROI, RES = 0.5, 140.0, 0.5
PAD_HU = -1100.0  # ez ALATTI natív ertek = padding / rekonstrukcios latomezon kivuli (pl. -8192, -6026); a levego ~-1000, a legalacsonyabb valos ertek ~-1060
AXIAL = np.array([1, 0, 0, 0, 1, 0], float)
CHUNK = 40


def log(*a):
    print(*a, flush=True)


def _np_default(o):
    if hasattr(o, "item"):
        return o.item()
    if hasattr(o, "tolist"):
        return o.tolist()
    return str(o)


# ===================================================================== osztalyozas METAADATBOL
def classify_series(desc: str, itype: str):
    """(key, type, energy_keV, certainty, note) vagy None (nem spektralis / nem felismert). Csak metaadatbol, sorozatszam nelkul."""
    d = desc.upper()
    t = itype.upper()
    conv = "ORIGINAL" in t and "PRIMARY" in t
    m = re.search(r"ME\s*_?(\d{2,3})\s*KEV", t) or re.search(r"(?<![A-Z])ME\s*_?(\d{2,3})(?!\d)", d)
    if "VMI" in t and m:
        kev = int(m.group(1))
        if conv:
            return (
                f"ME{kev}_conv",
                "monoenergetic_VMI",
                kev,
                f"biztos (ImageType: ORIGINAL..VMI\\ME{kev}KEV)",
                "ORIGINAL (nem MPR) VMI",
            )
        return (f"ME{kev}", "monoenergetic_VMI", kev, f"biztos (leiras/ImageType: VMI, ME{kev})", "MPR VMI")
    if "MAT_SPECIFIC" in t and "IODINE" in d:
        return (
            "IODINE",
            "iodine_map",
            None,
            "biztos (tipus) / EGYSEG ISMERETLEN",
            "ImageType MAT_SPECIFIC + leiras 'Iodine map'",
        )
    if "MAT_REMOVED" in t:
        if re.search(r"\bVNC\b", d):
            return (
                "VNC",
                "vnc",
                None,
                "a SeriesDescription szerint VNC (ImageType MAT_REMOVED); fuggetlenul NEM igazolt",
                "leiras: VNC",
            )
        return (
            "MAT_REMOVED",
            "material_removed",
            None,
            "BIZONYTALAN: ImageType MAT_REMOVED, a leiras nem nevezi meg a tipust",
            "nem azonosithato VNC/VNCa/Ca-removed",
        )
    return None


# ===================================================================== eset-feloldas
class Case:
    def __init__(
        self,
        case: str,
        out_root: Path,
        run_dir: str | None = None,
        ts_mask: str | None = None,
        native_ref: str | None = None,
        anat_key: str = "ANAT",
    ):
        self.case = case
        self.fd = FINAL_DATASET / case
        if not self.fd.exists():
            raise SystemExit(f"HIBA: nincs final_dataset_edited/{case}: {self.fd}")
        runs = sorted(glob.glob(str(REPO / "results" / case / "run_*")))
        self.run = Path(run_dir) if run_dir else (Path(runs[-1]) if runs else None)
        if self.run is None or not (self.run / "inference" / "ct.npy").exists():
            raise SystemExit(f"HIBA: nincs Stage2 run (inference/ct.npy) ehhez: {case}")
        sp = json.loads((self.run / "inference" / "spacing.json").read_text(encoding="utf-8"))
        self.img = int(sp["img_size"])
        self.fov = float(sp["crop_fov_mm"])
        self.out = Path(out_root) / case
        (self.out / "spectral").mkdir(parents=True, exist_ok=True)
        (self.out / "qc").mkdir(exist_ok=True)
        self.ts_mask = Path(ts_mask) if ts_mask else None
        self.native_ref = Path(native_ref) if native_ref else None
        self.anat_key = anat_key

    def J(self, name):
        return json.loads((self.out / name).read_text(encoding="utf-8"))


# ===================================================================== 1) transzformacio
def _import_unfolding():
    sys.path.insert(0, str(VENONET))
    from src import unfolding as U

    return U


def app_grid_index(L_hw=281, img=256, fov=120.0):
    """az app-racs frakcionalis indexei a 281x281 straightened racson (a load_from_nifti pontos leirasa: kozepso crop, bilinearis resize)"""
    cy = L_hw // 2
    rh = int(round(fov / RES / 2))
    y0 = cy - rh
    s = (2 * rh) / img
    o = (np.arange(img) + 0.5) * s - 0.5 + y0
    return np.meshgrid(o, o, indexing="ij"), (y0, y0 + 2 * rh)


def step_transform(C: Case, force=False):
    import SimpleITK as sitk
    from scipy.ndimage import map_coordinates

    U = _import_unfolding()
    t0 = time.time()
    ct_img = sitk.ReadImage(str(C.fd / "original_ct.nii.gz"))
    cps = U.load_markup_points_lps(str(C.fd / "centerline_edit.mrk.json"))
    points, length = U.resample_edit_centerline(cps, ARC)
    der = np.gradient(points, axis=0)
    tang = der / (np.linalg.norm(der, axis=1, keepdims=True) + 1e-9)
    N, B = U.parallel_transport_frames(tang)
    coords, H, W = U.build_sample_coords(points, N, B, ROI, RES)
    L = coords.shape[0]
    log(f"[transform] {len(cps)} kontrollpont -> {L} minta, hossz {length:.1f} mm ({time.time() - t0:.0f}s)")
    rep = {
        "case": C.case,
        "run": C.run.name,
        "checks": {},
        "params": {
            "arc_step_mm": ARC,
            "roi_mm": ROI,
            "res_mm": RES,
            "app_img": C.img,
            "app_fov_mm": C.fov,
            "L": int(L),
        },
        "original_ct_geometry": {
            "size": list(ct_img.GetSize()),
            "spacing": [round(v, 5) for v in ct_img.GetSpacing()],
            "origin": [round(v, 3) for v in ct_img.GetOrigin()],
        },
    }

    # A) rekonstrualt vs mentett straightened
    st_saved = sitk.GetArrayFromImage(sitk.ReadImage(str(C.fd / "straightened_ct.nii.gz"))).astype(np.float32)
    st_rep = U.sample_volume(coords, ct_img, order=1).astype(np.float32)
    A = {
        "shape_saved": list(st_saved.shape),
        "shape_rep": list(st_rep.shape),
        "shape_equal": bool(st_saved.shape == st_rep.shape),
    }
    if A["shape_equal"]:
        d = np.abs(st_saved - st_rep)
        A.update(
            max_abs_diff_HU=float(d.max()),
            mean_abs_diff_HU=float(d.mean()),
            frac_voxels_exact=float((d == 0).mean()),
            frac_within_0p5HU=float((d <= 0.5).mean()),
        )
    A["pass"] = bool(A["shape_equal"] and A.get("frac_within_0p5HU", 0) > 0.999)
    rep["checks"]["A_rekonstrualt_vs_mentett_straightened"] = A
    log("  A)", A)

    # B) app-racs analitikus leképezes vs Stage2 ct.npy
    (gy, gx), (y0, y1) = app_grid_index(H, C.img, C.fov)
    app_coords = np.empty((L, C.img, C.img, 3), np.float32)
    for z in range(L):
        for k in range(3):
            app_coords[z, :, :, k] = map_coordinates(coords[z, :, :, k], [gy, gx], order=1, mode="nearest")
    ct_npy = np.load(C.run / "inference/ct.npy").astype(np.float32)
    app_rep = np.empty((L, C.img, C.img), np.float32)
    for z in range(L):
        app_rep[z] = map_coordinates(np.clip(st_rep[z], -160, 440), [gy, gx], order=1, mode="nearest")
    app_rep = (app_rep + 160.0) / 600.0
    if ct_npy.shape != app_rep.shape:
        Bc = {"pass": False, "note": f"shape {ct_npy.shape} != {app_rep.shape}"}
    else:
        dB = np.abs(app_rep - ct_npy)
        Bc = {
            "mean_abs_diff_HU_equiv": float(dB.mean() * 600),
            "p99_abs_diff_norm": float(np.percentile(dB, 99)),
            "max_abs_diff_norm": float(dB.max()),
            "corr": float(np.corrcoef(app_rep.ravel()[::7], ct_npy.ravel()[::7])[0, 1]),
        }
        Bc["pass"] = bool(Bc["mean_abs_diff_HU_equiv"] < 3.0)
    rep["checks"]["B_app_racs_vs_stage2_ct_npy"] = Bc
    log("  B)", Bc)

    # C) geometriai invariansok
    mid = H // 2
    C_ = {
        "center_vs_centerline_max_mm": float(np.abs(coords[:, mid, mid, :] - points).max()),
        "axis_step_mm_u": float(np.linalg.norm(coords[:, mid, mid + 1] - coords[:, mid, mid], axis=1).mean()),
        "axis_step_mm_v": float(np.linalg.norm(coords[:, mid + 1, mid] - coords[:, mid, mid], axis=1).mean()),
        "slice_step_mm_mean": float(np.linalg.norm(np.diff(points, axis=0), axis=1).mean()),
        "frame_orthonormal_max_err": float(
            max(
                np.abs(np.einsum("ij,ij->i", N, B)).max(),
                np.abs(np.einsum("ij,ij->i", N, tang)).max(),
                np.abs(np.einsum("ij,ij->i", B, tang)).max(),
                np.abs(np.linalg.norm(N, axis=1) - 1).max(),
            )
        ),
        "z_order_first_to_last_LPS_z": [float(points[0, 2]), float(points[-1, 2])],
        "control_point_to_curve_max_mm": float(max(np.min(np.linalg.norm(points - cp, axis=1)) for cp in cps)),
    }
    C_["pass"] = bool(
        C_["center_vs_centerline_max_mm"] < 1e-3
        and abs(C_["axis_step_mm_u"] - RES) < 1e-3
        and abs(C_["axis_step_mm_v"] - RES) < 1e-3
        and abs(C_["slice_step_mm_mean"] - ARC) < 0.02
        and C_["frame_orthonormal_max_err"] < 1e-3
        and C_["control_point_to_curve_max_mm"] < 0.5
    )
    rep["checks"]["C_geometriai_invariansok"] = C_
    log("  C)", C_)

    # D) anatomiai (fuggetlen nativ TS aorta) — a kriteriumok ELOZETESEN rogzitettek (a P10-diagnozisbol): nem TS-vs-outer Dice
    seg = sitk.GetArrayFromImage(sitk.ReadImage(str(C.fd / "segmentation.nii.gz"))).astype(np.uint8)
    lum = seg == 1
    outer = seg > 0
    D = {
        "criteria": "A PRIORI (P10-diagnozisbol): TS_inside_outer>0.98 ES lumen_inside_TS>0.98 ES oldalirany Dice-csucs |offset|<0.5 mm (1 mm-es lepes, mindket tengelyen). "
        "A TS-vs-outer Dice csak tajekoztato (a TS ~lumen, az outer a trombust is tartalmazza)."
    }
    if C.ts_mask and C.ts_mask.exists():
        ts_img = sitk.ReadImage(str(C.ts_mask))
        ts0 = U.sample_volume(coords, ts_img, order=0).astype(bool)
        dice = lambda a, b: float(2 * (a & b).sum() / max(a.sum() + b.sum(), 1))
        cont = lambda a, b: float((a & b).sum() / max(a.sum(), 1))
        D.update(
            ts_geometry={"size": list(ts_img.GetSize()), "spacing": [round(v, 5) for v in ts_img.GetSpacing()]},
            TS_inside_outer=cont(ts0, outer),
            lumen_inside_TS=cont(lum, ts0),
            dice_TS_vs_lumen=dice(ts0, lum),
            dice_TS_vs_outer_INFO_ONLY=dice(ts0, outer),
        )
        sens = {}
        for nm, vec in (("u_B", B), ("v_N", N)):
            for sh in (-1.0, 0.0, 1.0):
                t = U.sample_volume(coords + (sh * vec)[:, None, None, :].astype(np.float32), ts_img, order=0).astype(
                    bool
                )
                sens[f"{nm}_{sh:+.0f}mm"] = dice(t, lum)
        par = lambda m, z, p: (m - p) / (2 * (m - 2 * z + p)) if abs(m - 2 * z + p) > 1e-12 else 0.0
        off_u = par(sens["u_B_-1mm"], sens["u_B_+0mm"], sens["u_B_+1mm"])
        off_v = par(sens["v_N_-1mm"], sens["v_N_+0mm"], sens["v_N_+1mm"])
        D.update(
            lateral_dice_vs_lumen=sens,
            lateral_peak_offset_mm_parabola={"u_B": round(off_u, 3), "v_N": round(off_v, 3)},
            lateral_peak_at_zero=bool(
                sens["u_B_+0mm"] >= max(sens["u_B_-1mm"], sens["u_B_+1mm"])
                and sens["v_N_+0mm"] >= max(sens["v_N_-1mm"], sens["v_N_+1mm"])
            ),
        )
        D["pass"] = bool(
            D["TS_inside_outer"] > 0.98 and D["lumen_inside_TS"] > 0.98 and abs(off_u) < 0.5 and abs(off_v) < 0.5
        )
    else:
        D["pass"] = None
        D["note"] = "nincs TS maszk megadva -> D) kihagyva (NEM minosul sikeresnek)"
    rep["checks"]["D_anatomiai_nativ_TS_aorta"] = D
    log("  D)", {k: v for k, v in D.items() if k != "criteria"})

    gates = [rep["checks"][k]["pass"] for k in rep["checks"] if k.startswith(("A", "B", "C"))]
    rep["overall_pass"] = bool(all(gates) and D["pass"] in (True, None))
    rep["overall_note"] = "A,B,C kapuk; D: " + (
        "megfelelt" if D["pass"] else "nem megfelelt" if D["pass"] is False else "nem futott (nincs TS)"
    )
    (C.out / "transform_validation.json").write_text(
        json.dumps(rep, ensure_ascii=False, indent=2, default=_np_default), encoding="utf-8"
    )
    np.savez_compressed(
        C.out / "straighten_frames.npz",
        points=points.astype(np.float64),
        N=N,
        B=B,
        tang=tang,
        arc_step_mm=ARC,
        roi_mm=ROI,
        res_mm=RES,
    )
    np.save(C.out / "app_grid_coords_lps.npy", app_coords)
    np.save(C.out / "app_grid_ct_reproduced.npy", app_rep.astype(np.float16))
    # segmentacio az app-racson (nearest)
    seg_app = np.empty((L, C.img, C.img), np.uint8)
    for z in range(L):
        seg_app[z] = map_coordinates(seg[z], [gy, gx], order=0, mode="nearest")
    np.save(C.out / "seg_app.npy", seg_app)
    log(f"[transform] overall_pass={rep['overall_pass']} ({rep['overall_note']})")
    if not rep["overall_pass"] and not force:
        raise SystemExit(
            "MEGALLAS: a transzformacio validalasa nem sikeres/nem egyertelmu — a feldolgozas NEM folytatodik (--force-transform felulirja, de nem ajanlott)."
        )
    return rep


# ===================================================================== 2) indexeles + intenzitas
def step_index(C: Case, dicom_root: Path):
    import pydicom

    t0 = time.time()
    root = Path(dicom_root)
    series = defaultdict(list)
    for p in glob.glob(str(root / "**" / "*"), recursive=True):
        if not os.path.isfile(p) or p.lower().endswith(".txt") or os.path.basename(p).startswith("."):
            continue
        try:
            ds = pydicom.dcmread(p, stop_before_pixels=True, force=True)
        except Exception:
            continue
        uid = getattr(ds, "SeriesInstanceUID", None)
        if uid is None or getattr(ds, "SOPInstanceUID", None) is None:
            continue
        series[str(uid)].append((p, ds))
    log(f"[index] {sum(len(v) for v in series.values())} DICOM fajl, {len(series)} sorozat ({time.time() - t0:.0f}s)")
    index, report, unclassified = {}, {}, []
    study_uids, for_uids = set(), set()
    for uid, items in series.items():
        ds0 = items[0][1]
        desc = str(getattr(ds0, "SeriesDescription", ""))
        itype = "\\".join(str(x) for x in getattr(ds0, "ImageType", []))
        cls = classify_series(desc, itype)
        study_uids.add(str(ds0.StudyInstanceUID))
        for_uids.add(str(getattr(ds0, "FrameOfReferenceUID", "")))
        if cls is None:
            unclassified.append(
                {
                    "series_number": str(getattr(ds0, "SeriesNumber", "")),
                    "SeriesDescription": desc,
                    "ImageType": itype,
                    "n_files": len(items),
                }
            )
            continue
        key, typ, kev, cert, why = cls
        if key in index:
            key = (
                f"{key}__s{getattr(ds0, 'SeriesNumber', '')}"  # utkozes (ket azonos tipusu sorozat) -> nem irjuk felul
            )
        ax, scouts = [], []
        for p, ds in items:
            iop = np.array([float(x) for x in getattr(ds, "ImageOrientationPatient", [0] * 6)])
            (ax if np.allclose(iop, AXIAL, atol=1e-3) else scouts).append((p, ds))
        if not ax:
            unclassified.append(
                {
                    "series_number": str(getattr(ds0, "SeriesNumber", "")),
                    "SeriesDescription": desc,
                    "note": "nincs axialis (IOP=1,0,0,0,1,0) szelet",
                }
            )
            continue
        d0 = ax[0][1]
        zs = np.array([float(d.ImagePositionPatient[2]) for _, d in ax])
        order = np.argsort(zs)
        zs_s = zs[order]
        dz = np.diff(zs_s)
        med = float(np.median(dz)) if len(dz) else 0.0
        xy = np.array([[float(d.ImagePositionPatient[0]), float(d.ImagePositionPatient[1])] for _, d in ax])
        gaps = np.where(dz > 1.5 * med)[0]
        sl = sorted({float(getattr(d, "RescaleSlope", 1)) for _, d in ax})
        ic = sorted({float(getattr(d, "RescaleIntercept", 0)) for _, d in ax})
        rw = getattr(d0, "RealWorldValueMappingSequence", None)
        rwvm = None
        if rw is not None and len(rw):
            it = rw[0]
            u = it.MeasurementUnitsCodeSequence[0] if getattr(it, "MeasurementUnitsCodeSequence", None) else None
            rwvm = {
                "unit_code": str(getattr(u, "CodeValue", "")),
                "unit_scheme": str(getattr(u, "CodingSchemeDesignator", "")),
                "unit_meaning": str(getattr(u, "CodeMeaning", "")),
                "LUTLabel": str(getattr(it, "LUTLabel", "")),
                "LUTExplanation": str(getattr(it, "LUTExplanation", "")),
                "slope": float(getattr(it, "RealWorldValueSlope", 1)),
                "intercept": float(getattr(it, "RealWorldValueIntercept", 0)),
            }
            rwvm["equals_rescale"] = bool(
                len(sl) == 1
                and len(ic) == 1
                and abs(rwvm["slope"] - sl[0]) < 1e-9
                and abs(rwvm["intercept"] - ic[0]) < 1e-9
            )
        report[key] = {
            "series_number": str(getattr(ds0, "SeriesNumber", "")),
            "channel": key,
            "type": typ,
            "energy_keV": kev,
            "classification_certainty": cert,
            "classified_by": why,
            "n_files": len(items),
            "n_axial": len(ax),
            "excluded_non_axial": [
                {
                    "file": os.path.basename(p),
                    "InstanceNumber": int(getattr(d, "InstanceNumber", -1)),
                    "IOP": [round(float(x), 3) for x in d.ImageOrientationPatient],
                }
                for p, d in scouts
            ],
            "unique_rows_cols": sorted({(int(d.Rows), int(d.Columns)) for _, d in ax}),
            "unique_pixel_spacing": sorted({tuple(round(float(x), 6) for x in d.PixelSpacing) for _, d in ax}),
            "z_range_mm": [round(float(zs_s[0]), 3), round(float(zs_s[-1]), 3)],
            "z_step_median_mm": round(med, 4),
            "z_step_min_max_mm": [round(float(dz.min()), 4), round(float(dz.max()), 4)] if len(dz) else None,
            "duplicate_z": int((np.abs(dz) < 1e-4).sum()),
            "n_z_gaps": int(len(gaps)),
            "ipp_xy_spread_mm": [round(float(np.ptp(xy[:, 0])), 4), round(float(np.ptp(xy[:, 1])), 4)],
            "ipp_xy_first": [round(float(xy[0, 0]), 3), round(float(xy[0, 1]), 3)],
            "rescale": {
                "slopes": sl,
                "intercepts": ic,
                "RescaleType": sorted({str(getattr(d, "RescaleType", "-")) for _, d in ax}),
                "BitsStored": int(getattr(d0, "BitsStored", 0)),
                "PixelRepresentation": int(getattr(d0, "PixelRepresentation", 0)),
            },
            "has_RealWorldValueMapping": rw is not None,
            "RealWorldValueMapping": rwvm,
            "PixelPaddingValue_tag": str(getattr(d0, "PixelPaddingValue", None)),
            "PixelPaddingRangeLimit_tag": str(getattr(d0, "PixelPaddingRangeLimit", None)),
            "SeriesDescription": desc,
            "ImageType": itype,
            "Kernel": str(getattr(d0, "ConvolutionKernel", "")),
            "SliceThickness": str(getattr(d0, "SliceThickness", "")),
            "StudyDate": str(getattr(d0, "StudyDate", "")),
            "Manufacturer": str(getattr(d0, "Manufacturer", "")),
            "Model": str(getattr(d0, "ManufacturerModelName", "")),
            "StudyUID_tail": str(d0.StudyInstanceUID)[-12:],
            "FoR_tail": str(getattr(d0, "FrameOfReferenceUID", ""))[-12:],
        }
        index[key] = {
            "series_number": report[key]["series_number"],
            "type": typ,
            "energy_keV": kev,
            "classification_certainty": cert,
            "slices": [
                {"file": ax[i][0], "z": float(zs[i]), "instance": int(getattr(ax[i][1], "InstanceNumber", -1))}
                for i in order
            ],
            "rows": int(d0.Rows),
            "cols": int(d0.Columns),
            "pixel_spacing": [float(x) for x in d0.PixelSpacing],
            "ipp_xy_first": report[key]["ipp_xy_first"],
            "z_step_median": med,
        }
        log(
            f"  {key:12s} #{report[key]['series_number']:>5} axial={len(ax):4d} scout_excl={len(scouts)} dz={med:.3f} gaps={len(gaps)} dup={report[key]['duplicate_z']} "
            f"px={report[key]['unique_pixel_spacing'][0][0]:.4f} {report[key]['unique_rows_cols'][0]} rescale={sl}/{ic}/{report[key]['rescale']['RescaleType']} z[{report[key]['z_range_mm'][0]},{report[key]['z_range_mm'][1]}]"
        )
    meta = {"unclassified_series": unclassified, "n_study_uids": len(study_uids), "n_for_uids": len(for_uids)}
    (C.out / "series_index.json").write_text(json.dumps(index, ensure_ascii=False), encoding="utf-8")
    (C.out / "intensity_report.json").write_text(
        json.dumps({**report, "__meta__": meta}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if unclassified:
        log("  NEM osztalyozott / kihagyott sorozatok:", unclassified)
    return index


# ===================================================================== 3) mintavetel
def _bounds(idx, n, margin=2):
    return max(0, int(np.floor(np.nanmin(idx))) - margin), min(n - 1, int(np.ceil(np.nanmax(idx))) + margin)


def _sample(vol, zi, ri, ci, valid, L, pad=None):
    """egyetlen trilinearis interpolacio. Ha `pad` (bool, a natív padding-voxelek) adott, az a minta, amelynek BARMELY trilinearis szomszedja padding, ervenytelen
    (padhit). Vissza: (ertek [NaN ahol nem ervenyes], padhit)."""
    from scipy.ndimage import map_coordinates

    out = np.full(zi.shape, np.nan, np.float32)
    padhit = np.zeros(zi.shape, bool)
    padf = pad.astype(np.float32) if pad is not None else None
    for a in range(0, L, CHUNK):
        b = min(L, a + CHUNK)
        pts = np.stack([zi[a:b].ravel(), ri[a:b].ravel(), ci[a:b].ravel()], 0)
        s = map_coordinates(vol, pts, order=1, mode="nearest").reshape(zi[a:b].shape).astype(np.float32)
        if padf is not None:
            padhit[a:b] = map_coordinates(padf, pts, order=1, mode="nearest").reshape(zi[a:b].shape) > 1e-6
        out[a:b] = np.where(valid[a:b] & ~padhit[a:b], s, np.nan)
    return out, padhit


def step_resample(C: Case):
    import SimpleITK as sitk, pydicom

    coords = np.load(C.out / "app_grid_coords_lps.npy")
    L = coords.shape[0]
    X, Y, Z = coords[..., 0], coords[..., 1], coords[..., 2]
    index = C.J("series_index.json")
    results = {}
    for name, info in index.items():
        t0 = time.time()
        sl = info["slices"]
        z = np.array([s["z"] for s in sl])
        nz = len(z)
        rows, cols = info["rows"], info["cols"]
        dy, dx = info["pixel_spacing"]
        ipx, ipy = info["ipp_xy_first"]
        dz = info["z_step_median"]
        z0 = z[0]
        zdev = float(np.abs(z - (z0 + dz * np.arange(nz))).max())
        if zdev >= 0.01:
            raise SystemExit(f"{name}: nem egyenletes z-racs (max elteres {zdev} mm) — a feldolgozas megall")
        zi = ((Z - z0) / dz).astype(np.float32)
        ri = ((Y - ipy) / dy).astype(np.float32)
        ci = ((X - ipx) / dx).astype(np.float32)
        valid = (zi >= 0) & (zi <= nz - 1) & (ri >= 0) & (ri <= rows - 1) & (ci >= 0) & (ci <= cols - 1)
        vfrac = float(valid.mean())
        log(
            f"[resample] {name}: nativ {nz}x{rows}x{cols} dz={dz:.3f} px=({dy:.4f},{dx:.4f}) | ervenyes {100 * vfrac:.1f}%"
        )
        if vfrac == 0:
            results[name] = {"valid_fraction": 0.0}
            continue
        z_lo, z_hi = _bounds(zi[valid], nz)
        r_lo, r_hi = _bounds(ri[valid], rows)
        c_lo, c_hi = _bounds(ci[valid], cols)
        vol = np.empty((z_hi - z_lo + 1, r_hi - r_lo + 1, c_hi - c_lo + 1), np.float32)
        for k, zz in enumerate(range(z_lo, z_hi + 1)):
            ds = pydicom.dcmread(sl[zz]["file"])
            vol[k] = (ds.pixel_array.astype(np.float32) * float(ds.RescaleSlope) + float(ds.RescaleIntercept))[
                r_lo : r_hi + 1, c_lo : c_hi + 1
            ]
        pad = vol < PAD_HU
        out, padhit = _sample(vol, zi - z_lo, ri - r_lo, ci - c_lo, valid, L, pad)
        n_geom = int(valid.sum())
        valid = valid & ~padhit
        vfrac_geom = vfrac
        vfrac = float(valid.mean())
        np.save(C.out / "spectral" / f"{name}.npy", out)
        np.save(C.out / "spectral" / f"{name}_valid.npy", valid.astype(np.uint8))
        zv = np.where(valid.reshape(L, -1).any(1))[0]
        zf = np.where(valid.reshape(L, -1).all(1))[0]
        results[name] = {
            "file": f"spectral/{name}.npy",
            "valid_file": f"spectral/{name}_valid.npy",
            "valid_fraction": vfrac,
            "valid_fraction_geometric_only": vfrac_geom,
            "padding_excluded_voxels": int(n_geom - valid.sum()),
            "padding_threshold_HU": PAD_HU,
            "valid_slices_any": [int(zv.min()), int(zv.max())],
            "n_slices_fully_valid": int(len(zf)),
            "fully_valid_range": [int(zf.min()), int(zf.max())] if len(zf) else None,
        }
        log(
            f"    VEGLEGES lefedettseg (padding kizarasa utan): {100 * vfrac:.1f}% (geometriai: {100 * vfrac_geom:.1f}%, padding miatt kizart voxel: {results[name]['padding_excluded_voxels']})"
        )
        del vol
        log(
            f"    kesz ({time.time() - t0:.0f}s): z-szeletek (barmely px) {results[name]['valid_slices_any']}, teljesen ervenyes {len(zf)}/{L}"
        )

    def anat(path, key, desc):
        ct_img = sitk.ReadImage(str(path))
        sz, sp, org = ct_img.GetSize(), ct_img.GetSpacing(), ct_img.GetOrigin()
        if tuple(round(v, 3) for v in ct_img.GetDirection()) != (1, 0, 0, 0, 1, 0, 0, 0, 1):
            raise SystemExit(f"{key}: nem identitas iranykosinusz — nem tamogatott")
        arr = sitk.GetArrayFromImage(ct_img)
        zi = ((Z - org[2]) / sp[2]).astype(np.float32)
        ri = ((Y - org[1]) / sp[1]).astype(np.float32)
        ci = ((X - org[0]) / sp[0]).astype(np.float32)
        valid = (zi >= 0) & (zi <= sz[2] - 1) & (ri >= 0) & (ri <= sz[1] - 1) & (ci >= 0) & (ci <= sz[0] - 1)
        z_lo, z_hi = _bounds(zi[valid], sz[2])
        r_lo, r_hi = _bounds(ri[valid], sz[1])
        c_lo, c_hi = _bounds(ci[valid], sz[0])
        vol = arr[z_lo : z_hi + 1, r_lo : r_hi + 1, c_lo : c_hi + 1].astype(np.float32)
        del arr
        p1 = float(np.percentile(vol, 1))
        log(f"[resample] {key}: nativ {sz} sp={[round(v, 4) for v in sp]} p1={p1:.0f} HU (HU-skala: p1 < -200 vart)")
        pad = vol < PAD_HU
        out, padhit = _sample(vol, zi - z_lo, ri - r_lo, ci - c_lo, valid, L, pad)
        n_geom = int(valid.sum())
        valid = valid & ~padhit
        np.save(C.out / "spectral" / f"{key}.npy", out)
        np.save(C.out / "spectral" / f"{key}_valid.npy", valid.astype(np.uint8))
        results[key] = {
            "file": f"spectral/{key}.npy",
            "valid_file": f"spectral/{key}_valid.npy",
            "valid_fraction": float(valid.mean()),
            "padding_excluded_voxels": int(n_geom - valid.sum()),
            "native_geometry": {
                "size": list(sz),
                "spacing": [round(v, 5) for v in sp],
                "origin": [round(v, 3) for v in org],
            },
            "native_p1_HU": p1,
            "description": desc,
        }

    anat(
        C.fd / "original_ct.nii.gz",
        C.anat_key,
        "a pipeline original_ct.nii.gz (anatomiai CT), nativbol egyetlen interpolacioval",
    )
    if C.native_ref and C.native_ref.exists():
        anat(
            C.native_ref,
            C.anat_key + "_NATIVEREF",
            "alternativ anatomiai referencia (a nativ DICOM-racs), a pipeline in-plane atmintazasanak ellenorzesehez",
        )
    (C.out / "resample_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2, default=_np_default), encoding="utf-8"
    )
    return results


# ===================================================================== 4) QC
def _gradmag(v, m):
    from scipy.ndimage import gaussian_gradient_magnitude, binary_erosion

    lo, hi = np.percentile(v[m], [1, 99.5]) if m.any() else (0, 1)
    f = np.where(m, np.clip(v, lo, hi), np.median(v[m]) if m.any() else 0)
    g = gaussian_gradient_magnitude(f.astype(np.float32), sigma=1.0, mode="nearest")
    em = binary_erosion(m, iterations=3)
    g *= em
    g -= g[m].mean() if m.any() else 0
    return g * em


def _estimate_shift(R, M, pad=10, maxs=6):
    s = [n + 2 * pad for n in R.shape]
    cc = np.fft.irfftn(np.conj(np.fft.rfftn(R, s)) * np.fft.rfftn(M, s), s) / (
        np.sqrt((R**2).sum() * (M**2).sum()) + 1e-12
    )
    rng = [np.r_[0 : maxs + 1, s_ - maxs : s_] for s_ in s]
    sub = cc[np.ix_(*rng)]
    k = np.unravel_index(np.argmax(sub), sub.shape)
    res = []
    for ax in range(3):
        n = len(rng[ax])
        i = k[ax]
        vals = []
        for dlt in (-1, 0, 1):
            kk = list(k)
            kk[ax] = (i + dlt) % n
            vals.append(sub[tuple(kk)])
        a, b, c = vals
        den = a - 2 * b + c
        off = 0.5 * (a - c) / den if abs(den) > 1e-12 else 0.0
        pos = rng[ax][i]
        pos = pos if pos <= s[ax] // 2 else pos - s[ax]
        res.append(float(pos + off))
    return tuple(res), float(sub[k])


def step_qc(C: Case):
    from scipy.ndimage import binary_erosion, binary_dilation, shift as ndshift

    PX_IN = C.fov / C.img
    PX_Z = RES
    SP = C.out / "spectral"
    res = C.J("resample_results.json")
    A = C.anat_key
    chans = [k for k in res if res[k].get("valid_fraction", 0) > 0]
    vol = {c: np.load(SP / f"{c}.npy", mmap_mode="r") for c in chans}
    val = {c: np.load(SP / f"{c}_valid.npy", mmap_mode="r").astype(bool) for c in chans}
    seg = np.load(C.out / "seg_app.npy")
    L = seg.shape[0]
    lumen = seg == 1
    outer = seg > 0
    # onteszt
    zb = slice(int(0.23 * L), int(0.55 * L))
    R0 = _gradmag(np.asarray(vol[A][zb]), val[A][zb])
    known = (0.0, 1.3, -0.7)
    est, n0 = _estimate_shift(R0, ndshift(R0, known, order=1, mode="constant"))
    selftest = {
        "known_voxel_zyx": known,
        "estimated_voxel_zyx": [round(e, 3) for e in est],
        "abs_err_voxel": [round(abs(e - k), 3) for e, k in zip(est, known)],
        "ncc": round(n0, 3),
    }
    selftest["pass"] = bool(max(selftest["abs_err_voxel"]) < 0.15)
    log("[qc] onteszt:", selftest)
    edges = np.linspace(0.05 * L, 0.97 * L, 4).astype(int)
    blocks = [slice(edges[i], edges[i + 1]) for i in range(3)]
    reg = {}
    for c in chans:
        if c == A:
            continue
        reg[c] = []
        for bl in blocks:
            m = val[A][bl] & val[c][bl]
            if m.mean() < 0.5:
                reg[c].append(
                    {
                        "z_block": [int(bl.start), int(bl.stop)],
                        "note": f"<50% ervenyes ({100 * m.mean():.0f}%) -> kihagyva",
                    }
                )
                continue
            (dz, dy, dx), ncc = _estimate_shift(
                _gradmag(np.asarray(vol[A][bl]), m), _gradmag(np.asarray(vol[c][bl]), m)
            )
            reg[c].append(
                {
                    "z_block": [int(bl.start), int(bl.stop)],
                    "valid_frac": round(float(m.mean()), 3),
                    "shift_voxel_zyx": [round(dz, 3), round(dy, 3), round(dx, 3)],
                    "shift_mm_zyx": [round(dz * PX_Z, 3), round(dy * PX_IN, 3), round(dx * PX_IN, 3)],
                    "ncc": round(ncc, 3),
                }
            )
        log(f"[qc] reg {c:12s}", [(r.get("shift_mm_zyx"), r.get("ncc")) for r in reg[c]])
    core = binary_erosion(lumen, structure=np.ones((1, 3, 3)), iterations=2)
    ring_in = binary_dilation(lumen, structure=np.ones((1, 3, 3)), iterations=2)
    ring = binary_dilation(lumen, structure=np.ones((1, 3, 3)), iterations=5) & ~ring_in
    sel = np.where(core.reshape(L, -1).any(1))[0][::4]
    par = lambda a, b, c: 0.5 * (a - c) / (a - 2 * b + c) if abs(a - 2 * b + c) > 1e-9 else 0.0
    lat = {}
    for c in chans:
        grid = np.zeros((7, 7))
        sel_c = [
            z for z in sel if not ((core[z] | ring[z]) & ~(val[c][z] & np.isfinite(np.asarray(vol[c][z])))).any()
        ]  # csonka (reszben ervenytelen) mag/gyuru kizarva
        if len(sel_c) < 8:
            sel_c = sel
        for iy, dy in enumerate(range(-3, 4)):
            for ix, dx in enumerate(range(-3, 4)):
                sc = sr = 0.0
                nc = nr = 0
                for z in sel_c:
                    v = np.asarray(vol[c][z])
                    ok = val[c][z] & np.isfinite(v)
                    a = np.roll(core[z], (dy, dx), (0, 1)) & ok
                    b = np.roll(ring[z], (dy, dx), (0, 1)) & ok
                    sc += v[a].sum()
                    nc += a.sum()
                    sr += v[b].sum()
                    nr += b.sum()
                grid[iy, ix] = abs(sc / max(nc, 1) - sr / max(nr, 1))
        iy, ix = np.unravel_index(np.argmax(grid), grid.shape)
        fy = par(grid[iy - 1, ix], grid[iy, ix], grid[iy + 1, ix]) if 0 < iy < 6 else 0.0
        fx = par(grid[iy, ix - 1], grid[iy, ix], grid[iy, ix + 1]) if 0 < ix < 6 else 0.0
        lat[c] = {
            "peak_dy_dx_px": [int(iy - 3), int(ix - 3)],
            "refined_dy_dx_px": [round(float(iy - 3 + fy), 2), round(float(ix - 3 + fx), 2)],
            "contrast_at_peak": round(float(grid[iy, ix]), 1),
            "contrast_at_0": round(float(grid[3, 3]), 1),
            "contrast_range_over_shifts": [round(float(grid.min()), 1), round(float(grid.max()), 1)],
            "n_slices_used": int(len(sel_c)),
            "n_slices_candidate": int(len(sel)),
        }
        log(
            f"[qc] lateral {c:12s} csucs={lat[c]['peak_dy_dx_px']} finom={lat[c]['refined_dy_dx_px']} @0={lat[c]['contrast_at_0']} max={lat[c]['contrast_at_peak']}"
        )
    plaque = seg == 2
    thr = seg == 4
    wallthr = seg == 3

    def stats(c, m):
        v = np.asarray(vol[c])
        mm = m & val[c] & np.isfinite(v)
        if mm.sum() < 50:
            return None
        x = v[mm]
        return {
            "n": int(mm.sum()),
            "mean": round(float(x.mean()), 1),
            "sd": round(float(x.std()), 1),
            "p5": round(float(np.percentile(x, 5)), 1),
            "p95": round(float(np.percentile(x, 95)), 1),
        }

    roi_stats = {
        c: {
            "lumen": stats(c, lumen),
            "calcified_plaque(label2)": stats(c, plaque),
            "wall+thrombus(label3)": stats(c, wallthr),
            "thrombus(label4)": stats(c, thr),
        }
        for c in chans
    }
    # anyagtipus-bizonyitek: a lumen jodtartalma megmarad-e a material-removed jelleg csatornakon (CSAK ez; a 'csont' ROI szennyezett volt, nem hasznaljuk)
    evid = {}
    idx = C.J("series_index.json")
    a_l = roi_stats[A]["lumen"]
    for c, info in idx.items():
        if info["type"] in ("vnc", "material_removed") and c in roi_stats and roi_stats[c]["lumen"] and a_l:
            kept = roi_stats[c]["lumen"]["mean"] > 0.7 * a_l["mean"]
            evid[c] = {
                "lumen_mean_ANAT_vs_channel_HU": [a_l["mean"], roi_stats[c]["lumen"]["mean"]],
                "iodine_in_lumen_retained": bool(kept),
                "interpretation": (
                    "a lumen jodtartalma MEGMARAD -> NEM jod-szubtrahalt (VNC-szeru) kep"
                    if kept
                    else "a lumen jodtartalma eltunt -> jod-szubtrahalt (VNC-szeru)"
                ),
                "caveat": "csak intenzitas-bizonyitek; a gyartoi rekonstrukcios mod nem igazolt",
            }
    # jodterkep-viszony: IODINE ~ a*(VMI_x - VNC) + b  (a jod-egyseg EMPIRIKUS ellenorzese; a deklaralt egyseg HU, de a tartalom jodnak tulajdonithato HU-egyenertek)
    iodine_rel = {}
    roi_ = binary_dilation(outer, structure=np.ones((1, 3, 3)), iterations=10)
    for ik, info in idx.items():
        if info["type"] != "iodine_map" or ik not in vol:
            continue
        pk = next((k for k, v in idx.items() if v["type"] in ("vnc", "material_removed") and k in vol), None)
        vmis = sorted(
            [
                (v["energy_keV"], k)
                for k, v in idx.items()
                if v["type"] == "monoenergetic_VMI" and k in vol and v["energy_keV"]
            ]
        )
        if pk is None or not vmis:
            continue
        ok = roi_ & val[ik] & val[pk]
        for _, k in vmis:
            ok &= val[k]
        zs_ = np.where(ok.reshape(L, -1).any(1))[0][::4]
        if len(zs_) < 5:
            continue
        I = np.concatenate([np.asarray(vol[ik][z])[ok[z]] for z in zs_])
        Vn = np.concatenate([np.asarray(vol[pk][z])[ok[z]] for z in zs_])
        fits = {}
        for kev, k in vmis:
            D = np.concatenate([np.asarray(vol[k][z])[ok[z]] for z in zs_]) - Vn
            sl, ic_ = np.polyfit(D, I, 1)
            r = np.corrcoef(D, I)[0, 1]
            fits[k] = {
                "energy_keV": kev,
                "slope": round(float(sl), 4),
                "intercept": round(float(ic_), 2),
                "R2": round(float(r * r), 4),
                "rmse_fit_HU": round(float(np.sqrt(np.mean((I - (sl * D + ic_)) ** 2))), 1),
                "rmse_no_fit_HU": round(float(np.sqrt(np.mean((I - D) ** 2))), 1),
            }
        kevs = [f["energy_keV"] for f in fits.values()]
        slopes = [f["slope"] for f in fits.values()]
        ref = None
        if len(kevs) >= 2 and np.all(np.diff(slopes) > 0) and slopes[0] <= 1.0 <= slopes[-1]:
            ref = round(float(np.interp(1.0, slopes, kevs)), 1)
        iodine_rel[ik] = {
            "partner_channel": pk,
            "n_voxels": int(len(I)),
            "fits": fits,
            "implied_reference_keV_slope1": ref,
            "interpretation": (
                "IODINE ~ VMI(E*) - "
                + pk
                + ": a jodterkep jodnak tulajdonithato HU-egyenertek (E* ~ "
                + (f"{ref} keV" if ref else "nem becsulheto")
                + "), NEM szoveti HU, NEM mg/ml"
                if max(f["R2"] for f in fits.values()) > 0.95
                else "a (VMI - VNC) azonossag NEM teljesul (max R2 <= 0.95) — a jodterkep egysege/tartalma nem igazolt"
            ),
            "caveat": "empirikus osszefugges az erkornyezetben; nem gyartoi dokumentacio / fantom",
        }
        log(
            f"[qc] jodterkep-viszony {ik} ~ VMI - {pk}: "
            + "; ".join(f"{k}: a={f['slope']} R2={f['R2']}" for k, f in fits.items())
            + f" | E*={ref}"
        )
    qc = {
        "selftest_shift_estimator": selftest,
        "registration_vs_ANAT": reg,
        "lateral_contour_edge_test": lat,
        "roi_stats": roi_stats,
        "material_removed_evidence": evid,
        "iodine_relation": iodine_rel,
        "channels_qc": chans,
    }
    qc["independent_alignment"] = step_qc_independent(C, vol, val, seg, chans, idx, res, reg)
    (C.out / "qc_results.json").write_text(
        json.dumps(qc, ensure_ascii=False, indent=2, default=_np_default), encoding="utf-8"
    )
    _qc_figures(C, vol, val, seg, chans, lat)
    return qc


REG_SHIFT_WARN_MM = (
    0.05  # ~0.1 app-voxel: a P10-esetben igazolt illeszkedesi szint; efelett a csatorna FIGYELMEZTETEST kap
)


def step_qc_independent(C, vol, val, seg, chans, idx, res, reg):
    """A szegmentacios kontur-tol FUGGETLEN, kep-alapu illeszkedes-tesztek (a P10-kontrollon ~0-t adnak):
    (a) gradiens-eltolas csak az erkornyezetre, (b) a lumen sulyozott tomegkozeppontja kepről kepre,
    (c) a spektralis csatornak EGYMAS kozott (ref = a 70 keV-hez legkozelebbi, jol fedett VMI), (d) allando fizikai eltolas illesztese a blokk-eltolasokra."""
    from scipy.ndimage import binary_dilation

    PX = C.fov / C.img
    PXZ = RES
    A = C.anat_key
    L = seg.shape[0]
    lumen = seg == 1
    outer = seg > 0
    roi = binary_dilation(outer, structure=np.ones((1, 3, 3)), iterations=15)
    edges = np.linspace(0.05 * L, 0.97 * L, 4).astype(int)
    blocks = [slice(edges[i], edges[i + 1]) for i in range(3)]
    spec = [c for c in chans if c in idx]  # a tenyleges spektralis csatornak (nem az anatomiai referenciak)
    out = {"threshold_mm": REG_SHIFT_WARN_MM}
    # (a) erkornyezeti gradiens
    va = {}
    for c in chans:
        if c == A:
            continue
        lst = []
        for bl in blocks:
            m = val[A][bl] & val[c][bl] & roi[bl]
            if m.mean() < 0.01:
                lst.append(None)
                continue
            (dz, dy, dx), ncc = _estimate_shift(
                _gradmag(np.asarray(vol[A][bl]), m), _gradmag(np.asarray(vol[c][bl]), m)
            )
            lst.append(
                {"shift_mm_zyx": [round(dz * PXZ, 3), round(dy * PX, 3), round(dx * PX, 3)], "ncc": round(ncc, 3)}
            )
        va[c] = lst
    out["vessel_roi_gradient"] = va
    # (b) lumen tomegkozeppont
    roi8 = binary_dilation(lumen, structure=np.ones((1, 3, 3)), iterations=8)
    ring = roi8 & ~binary_dilation(lumen, structure=np.ones((1, 3, 3)), iterations=2)
    sel = list(np.where(lumen.reshape(L, -1).sum(1) > 200)[0][::3])
    yy, xx = np.mgrid[: seg.shape[1], : seg.shape[2]]

    def centroid(c, z):
        v = np.asarray(vol[c][z])
        ok = val[c][z] & np.isfinite(v)
        r = roi8[z] & ok
        if (roi8[z] & ~ok).any():
            return None  # reszben ervenytelen (csonka) ROI torzitana: kizarjuk
        if r.sum() < 100 or (ring[z] & ok).sum() < 50 or (lumen[z] & ok).sum() < 50:
            return None
        lo = np.median(v[ring[z] & ok])
        hi = np.median(v[lumen[z] & ok])
        if abs(hi - lo) < 20:
            return None
        w = np.where(r, np.clip((np.nan_to_num(v) - lo) / (hi - lo), 0, 1), 0.0)
        return (w * yy).sum() / w.sum(), (w * xx).sum() / w.sum()

    base = {z: centroid(A, z) for z in sel}
    vc = {}
    for c in chans:
        if c == A:
            continue
        d = [
            (b[0] - base[z][0], b[1] - base[z][1])
            for z in sel
            for b in [centroid(c, z)]
            if base[z] is not None and b is not None
        ]
        if len(d) < 10:
            vc[c] = None
            continue
        d = np.array(d)
        mean = d.mean(0) * PX
        vc[c] = {
            "n_slices": int(len(d)),
            "mean_dy_dx_mm": mean.round(3).tolist(),
            "sem_dy_dx_mm": (d.std(0) * PX / np.sqrt(len(d))).round(3).tolist(),
        }
    out["lumen_centroid"] = vc
    # (c) csatornak egymas kozott
    cand = sorted(
        [
            (abs((idx[c]["energy_keV"] or 999) - 70), c)
            for c in spec
            if idx[c]["type"] == "monoenergetic_VMI" and res[c]["valid_fraction"] > 0.5
        ]
    )
    ic = {}
    ref = cand[0][1] if cand else None
    if ref:
        for c in spec:
            if c == ref:
                continue
            lst = []
            for bl in blocks:
                m = val[ref][bl] & val[c][bl]
                if m.mean() < 0.3:
                    lst.append(None)
                    continue
                (dz, dy, dx), ncc = _estimate_shift(
                    _gradmag(np.asarray(vol[ref][bl]), m), _gradmag(np.asarray(vol[c][bl]), m)
                )
                lst.append(
                    {"shift_mm_zyx": [round(dz * PXZ, 3), round(dy * PX, 3), round(dx * PX, 3)], "ncc": round(ncc, 3)}
                )
            ic[c] = lst
    out["interchannel_vs_ref"] = {"ref": ref, "shifts": ic}
    # (d) allando fizikai eltolas (LPS mm) illesztese a globalis blokk-eltolasokra: shifts_frame = [t.tang, t.N, t.B]
    fr = np.load(C.out / "straighten_frames.npz")
    Nn, Bb, T = fr["N"], fr["B"], fr["tang"]
    rows, rhs = [], []
    for c in spec:
        for bl, r in zip(blocks, reg.get(c, [])):
            if "shift_mm_zyx" not in r:
                continue
            rows += [T[bl].mean(0), Nn[bl].mean(0), Bb[bl].mean(0)]
            rhs += list(r["shift_mm_zyx"])
    if rows:
        Am, b = np.array(rows), np.array(rhs)
        t = np.linalg.lstsq(Am, b, rcond=None)[0]
        resid = b - Am @ t
        out["rigid_translation_fit"] = {
            "t_LPS_mm": t.round(4).tolist(),
            "norm_mm": float(np.linalg.norm(t)),
            "resid_rms_mm": float(np.sqrt((resid**2).mean())),
            "data_rms_mm": float(np.sqrt((b**2).mean())),
            "explained_pct": float(100 * (1 - (resid**2).sum() / max((b**2).sum(), 1e-12))),
            "n": int(len(b)),
        }
    glob_shifts = [
        float(np.linalg.norm(r["shift_mm_zyx"])) for c in spec for r in reg.get(c, []) if "shift_mm_zyx" in r
    ]
    ic_shifts = [float(np.linalg.norm(r["shift_mm_zyx"])) for lst in ic.values() for r in lst if r]
    cen = [v for c, v in vc.items() if c in spec and v]
    out["summary"] = {
        "max_global_shift_vs_anatomical_mm": max(glob_shifts) if glob_shifts else None,
        "max_interchannel_shift_mm": max(ic_shifts) if ic_shifts else None,
        "flag_anatomical_offset": bool(glob_shifts and max(glob_shifts) > REG_SHIFT_WARN_MM),
        "lumen_centroid_dy_range_mm": [min(v["mean_dy_dx_mm"][0] for v in cen), max(v["mean_dy_dx_mm"][0] for v in cen)]
        if cen
        else None,
        "lumen_centroid_dx_range_mm": [min(v["mean_dy_dx_mm"][1] for v in cen), max(v["mean_dy_dx_mm"][1] for v in cen)]
        if cen
        else None,
    }
    log(
        f"[qc] fuggetlen tesztek: max globalis eltolas {out['summary']['max_global_shift_vs_anatomical_mm']} mm, csatornak egymas kozott {out['summary']['max_interchannel_shift_mm']} mm, "
        f"flag={out['summary']['flag_anatomical_offset']}; rigid fit {out.get('rigid_translation_fit', {}).get('norm_mm')} mm"
    )
    return out


def _qc_figures(C, vol, val, seg, chans, lat):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.ndimage import binary_dilation

    L = seg.shape[0]
    lumen = seg == 1
    outer = seg > 0
    show = [c for c in chans if not c.endswith("_NATIVEREF")]
    roi = binary_dilation(outer, structure=np.ones((1, 3, 3)), iterations=15)

    def window(c):
        m = roi & val[c] & np.isfinite(np.asarray(vol[c]))
        return tuple(np.percentile(np.asarray(vol[c])[m], [2, 99.5])) if m.sum() else (0, 1)

    win = {c: window(c) for c in show}
    lv = [int(L * f) for f in (0.2, 0.45, 0.7, 0.92)]
    cyx = C.img // 2
    hw = 80
    fig, ax = plt.subplots(len(lv), len(show), figsize=(2.6 * len(show), 2.7 * len(lv)))
    for r, z in enumerate(lv):
        for k, c in enumerate(show):
            a_ = ax[r, k]
            img = np.asarray(vol[c][z])
            vv = val[c][z]
            a_.imshow(
                np.where(vv, img, np.nan)[cyx - hw : cyx + hw, cyx - hw : cyx + hw],
                cmap="gray",
                vmin=win[c][0],
                vmax=win[c][1],
            )
            if (~vv).any():
                a_.imshow(
                    np.where(~vv, 1.0, np.nan)[cyx - hw : cyx + hw, cyx - hw : cyx + hw],
                    cmap="autumn",
                    alpha=0.35,
                    vmin=0,
                    vmax=1,
                )
            for m_, col in ((lumen[z], "cyan"), (outer[z], "orange")):
                if m_.any():
                    a_.contour(m_[cyx - hw : cyx + hw, cyx - hw : cyx + hw], levels=[0.5], colors=col, linewidths=0.7)
            a_.set_xticks([])
            a_.set_yticks([])
            if r == 0:
                a_.set_title(c, fontsize=9)
            if k == 0:
                a_.set_ylabel(f"z={z}", fontsize=8)
    fig.suptitle(
        "Azonos pipeline-kontur (cian=lumen, narancs=outer) minden csatornan; piros halo = ervenytelen", fontsize=10
    )
    fig.tight_layout()
    fig.savefig(C.out / "qc/qc_axial_all_channels.png", dpi=95)
    plt.close(fig)
    fig, ax = plt.subplots(len(show), 1, figsize=(14, 1.6 * len(show)))
    for k, c in enumerate(show):
        lo, hi = C.img // 2 - 80, C.img // 2 + 80
        sl_ = np.asarray(vol[c][:, :, C.img // 2]).T[lo:hi]
        vv = val[c][:, :, C.img // 2].T[lo:hi]
        ax[k].imshow(np.where(vv, sl_, np.nan), cmap="gray", vmin=win[c][0], vmax=win[c][1], aspect=0.8)
        if (~vv).any():
            ax[k].imshow(np.where(~vv, 1.0, np.nan), cmap="autumn", alpha=0.35, vmin=0, vmax=1, aspect=0.8)
        ax[k].contour(outer[:, :, C.img // 2].T[lo:hi], levels=[0.5], colors="orange", linewidths=0.6)
        ax[k].contour(lumen[:, :, C.img // 2].T[lo:hi], levels=[0.5], colors="cyan", linewidths=0.6)
        ax[k].set_ylabel(c, fontsize=8)
        ax[k].set_xticks([])
        ax[k].set_yticks([])
    fig.suptitle("Hosszanti metszet: lefedettseg es kontur-illeszkedes csatornankent", fontsize=10)
    fig.tight_layout()
    fig.savefig(C.out / "qc/qc_longitudinal_coverage.png", dpi=90)
    plt.close(fig)
    from skimage.feature import canny

    A = C.anat_key
    z = lv[1]
    edges = canny(np.clip((np.asarray(vol[A][z]) + 160) / 600, 0, 1), sigma=1.5)
    pick = [c for c in show if c != A][:4]
    fig, ax = plt.subplots(1, len(pick), figsize=(4 * len(pick), 4.4))
    for k, c in enumerate(pick):
        ax[k].imshow(
            np.where(val[c][z], np.asarray(vol[c][z]), np.nan)[cyx - 70 : cyx + 70, cyx - 70 : cyx + 70],
            cmap="gray",
            vmin=win[c][0],
            vmax=win[c][1],
        )
        ey, ex = np.nonzero(edges[cyx - 70 : cyx + 70, cyx - 70 : cyx + 70])
        ax[k].plot(ex, ey, "r.", ms=1.2, alpha=0.7)
        ax[k].set_title(f"{c} (piros = {A} elek)", fontsize=9)
        ax[k].set_xticks([])
        ax[k].set_yticks([])
    fig.tight_layout()
    fig.savefig(C.out / "qc/qc_edge_overlay.png", dpi=110)
    plt.close(fig)


# ===================================================================== 5) manifest
def step_manifest(C: Case, patient_label=None, notes=None):
    from scipy.ndimage import binary_dilation
    import pydicom

    SP = C.out / "spectral"
    irep = C.J("intensity_report.json")
    idx = C.J("series_index.json")
    r2 = C.J("resample_results.json")
    qc = C.J("qc_results.json")
    tv = C.J("transform_validation.json")
    seg = np.load(C.out / "seg_app.npy")
    outer = seg > 0
    roi = binary_dilation(outer, structure=np.ones((1, 3, 3)), iterations=15)
    L = seg.shape[0]
    A = C.anat_key
    channels = {}
    first = next(iter(idx.values()))
    d0 = pydicom.dcmread(first["slices"][0]["file"], stop_before_pixels=True)
    for c in qc["channels_qc"]:
        v = np.load(SP / f"{c}.npy", mmap_mode="r")
        vv = np.load(SP / f"{c}_valid.npy", mmap_mode="r").astype(bool)
        m = roi & vv & np.isfinite(np.asarray(v))
        lo, hi = (float(x) for x in np.percentile(np.asarray(v)[m], [2, 99.5])) if m.sum() else (None, None)
        if c in idx:
            r = irep[c]
            typ, kev, cert = r["type"], r["energy_keV"], r["classification_certainty"]
            note = f"Series #{r['series_number']} ({r['classified_by']}); {r['n_axial']} axialis szelet" + (
                f", {len(r['excluded_non_axial'])} nem-axialis (scout) kiszurve" if r["excluded_non_axial"] else ""
            )
        else:
            typ, kev, cert = "conventional_anatomical", None, "biztos"
            note = r2[c].get("description", "anatomiai referencia")
        ch = {
            "file": f"spectral/{c}.npy",
            "valid_file": f"spectral/{c}_valid.npy",
            "dtype": "float32",
            "shape": list(v.shape),
            "type": typ,
            "energy_keV": kev,
            "classification_certainty": cert,
            "notes": note,
            "invalid_voxels_value": "NaN (SOHA nem 0); a valid_file=1 jelzi az ervenyes mintavetelt",
            "coverage": r2.get(c, {}),
            "display_window_suggested": [lo, hi],
            "display_window_basis": "ROI (outer+15px) 2.-99.5. percentilis, csak ervenyes voxelek",
            "roi_stats": qc["roi_stats"].get(c),
        }
        if c in irep:
            r = irep[c]
            ch["native"] = {
                "series_number": r["series_number"],
                "SeriesDescription": r["SeriesDescription"],
                "ImageType": r["ImageType"],
                "Kernel": r["Kernel"],
                "n_axial_slices": r["n_axial"],
                "excluded_non_axial": r["excluded_non_axial"],
                "rows_cols": r["unique_rows_cols"],
                "pixel_spacing_mm": r["unique_pixel_spacing"],
                "z_step_mm": r["z_step_median_mm"],
                "z_range_mm": r["z_range_mm"],
                "ipp_xy_first": r["ipp_xy_first"],
                "z_gaps": r["n_z_gaps"],
                "duplicate_z": r["duplicate_z"],
            }
            rv = r.get("RealWorldValueMapping")
            base = (
                f"{rv['unit_meaning']} (DICOM RealWorldValueMapping, {rv['unit_scheme']} {rv['unit_code']}; LUTLabel {rv['LUTLabel']}, LUTExplanation '{rv['LUTExplanation']}'; RescaleType {r['rescale']['RescaleType']})"
                if rv
                else f"RescaleType {r['rescale']['RescaleType']} (nincs RealWorldValueMapping)"
            )
            unit = base + (
                "; JOD-TERKEP: a deklaralt egyseg HU, de ez jodnak tulajdonithato HU-egyenertek, NEM szoveti HU es NEM mg/ml"
                if typ == "iodine_map"
                else ""
            )
            ch["intensity_transform"] = {
                **r["rescale"],
                "has_RealWorldValueMapping": r["has_RealWorldValueMapping"],
                "RealWorldValueMapping": rv,
                "applied": "pixel*RescaleSlope + RescaleIntercept, EGYSZER (minden szeletre azonos)",
                "rwvm_equals_rescale_not_applied_twice": bool(rv and rv.get("equals_rescale")),
                "units": unit,
            }
        if c in qc["registration_vs_ANAT"]:
            ch["registration_vs_ANAT_gradient_xcorr"] = qc["registration_vs_ANAT"][c]
        ch["lateral_contour_test"] = qc["lateral_contour_edge_test"][c]
        ia = qc.get("independent_alignment") or {}
        ch["independent_alignment"] = {
            "vessel_roi_gradient": (ia.get("vessel_roi_gradient") or {}).get(c),
            "lumen_centroid": (ia.get("lumen_centroid") or {}).get(c),
        }
        if c in qc.get("material_removed_evidence", {}):
            ch["type_evidence"] = qc["material_removed_evidence"][c]
        if c in qc.get("iodine_relation", {}):
            ch["iodine_relation"] = qc["iodine_relation"][c]
        channels[c] = ch
    D = tv["checks"]["D_anatomiai_nativ_TS_aorta"]
    manifest = {
        "schema_version": 2,
        "case": C.case,
        "patient": patient_label or C.case,
        "study_date": str(d0.StudyDate),
        "scanner": f"{d0.Manufacturer} {d0.ManufacturerModelName}",
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "status": "RESEARCH ONLY - nem klinikailag validalt",
        "stage2_run": C.run.name,
        "coordinate_system": "DICOM/ITK LPS, mm (a pipeline coords_phys_lps-evel azonos)",
        "app_grid": {
            "shape": [L, C.img, C.img],
            "in_plane_mm_per_px": round(C.fov / C.img, 5),
            "z_step_mm": RES,
            "fov_mm": C.fov,
            "mapping": "app voxel = a straightened 281x281 racs kozepso kivagasa (fov), bilinearisan az app-meretre; frakcionalis index = (k+0.5)*s-0.5+y0",
            "same_grid_as": f"results/{C.case}/{C.run.name}/inference/ct.npy",
            "physical_coordinate_array": "app_grid_coords_lps.npy",
            "straightening_frames": "straighten_frames.npz (arc 0.5, roi 140, res 0.5)",
        },
        "padding_handling": {
            "method": f"HEURISZTIKA: a natív érték < {PAD_HU:.0f} HU = padding / rekonstrukciós látómezőn kívüli; a minta érvénytelen, ha BÁRMELY trilineáris szomszédja ilyen",
            "dicom_padding_tags": {
                k: {
                    "PixelPaddingValue": irep[k].get("PixelPaddingValue_tag"),
                    "PixelPaddingRangeLimit": irep[k].get("PixelPaddingRangeLimit_tag"),
                }
                for k in idx
            },
            "note": "PixelPaddingValue/PixelPaddingRangeLimit tag nincs a sorozatokban -> a padding csak az értékmintázatból azonosítható (nyers 0 -> -8192; VMI-ben máshol is erősen negatív értékek)",
            "excluded_voxels_per_channel": {k: r2[k].get("padding_excluded_voxels") for k in r2},
        },
        "native_anatomical_geometry": tv.get("original_ct_geometry"),
        "transform_validation": {
            "file": "transform_validation.json",
            "A": tv["checks"]["A_rekonstrualt_vs_mentett_straightened"],
            "B": tv["checks"]["B_app_racs_vs_stage2_ct_npy"],
            "C_pass": tv["checks"]["C_geometriai_invariansok"]["pass"],
            "D": D,
            "overall_pass": tv["overall_pass"],
            "overall_note": tv.get("overall_note"),
        },
        "segmentation_on_app_grid": {
            "file": "seg_app.npy",
            "labels": {"1": "lumen", "2": "calcified plaque", "3": "vessel wall + thrombus", "4": "thrombus"},
        },
        "registration_qc": {
            "selftest_shift_estimator": qc["selftest_shift_estimator"],
            "anatomical_alignment": qc.get("independent_alignment", {}).get("summary"),
            "rigid_translation_fit": qc.get("independent_alignment", {}).get("rigid_translation_fit"),
            "interchannel_vs_ref": qc.get("independent_alignment", {}).get("interchannel_vs_ref"),
            "summary": "gradiens-magnitudu 3D FFT-keresztkorrelacio csatorna vs anatomiai CT 3 z-blokkban; a becslo onteszt hibaja <=0.065 voxel -> a bizonyitek: eltolas < ~0.1 voxel",
            "lateral_contour_test_note": "csak ott informativ, ahol a lumen-gyuru kontraszt nagy es a referencia-csatorna csucsa 0-nal van; kulonben NEM diszkriminativ",
        },
        "channels": channels,
        "notes": list(notes or []),
    }
    if irep.get("__meta__", {}).get("unclassified_series"):
        manifest["unclassified_series_skipped"] = irep["__meta__"]["unclassified_series"]
    for c, e in qc.get("material_removed_evidence", {}).items():
        manifest[f"{c}_type"] = {
            "status": "UNCERTAIN" if idx[c]["type"] == "material_removed" else "DESCRIBED_NOT_VERIFIED",
            "evidence": e,
        }
    (C.out / "spectral_manifest.json").write_text(
        json.dumps(
            manifest, ensure_ascii=False, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)
        ),
        encoding="utf-8",
    )
    log("[manifest] kesz; csatornak:", list(channels))
    return manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", required=True)
    ap.add_argument("--dicom-root", required=True)
    ap.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT))
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--ts-mask", default=None)
    ap.add_argument("--native-ref", default=None)
    ap.add_argument("--anat-key", default="ANAT")
    ap.add_argument("--patient-label", default=None)
    ap.add_argument("--note", action="append", default=[])
    ap.add_argument("--steps", default="all")
    ap.add_argument("--force-transform", action="store_true")
    a = ap.parse_args()
    C = Case(a.case, Path(a.out_root), a.run_dir, a.ts_mask, a.native_ref, a.anat_key)
    steps = {"transform", "index", "resample", "qc", "manifest"} if a.steps == "all" else set(a.steps.split(","))
    log(f"=== {C.case} | Stage2 run {C.run.name} | out {C.out} ===")
    if "transform" in steps:
        step_transform(C, force=a.force_transform)
    if "index" in steps:
        step_index(C, Path(a.dicom_root))
    if "resample" in steps:
        step_resample(C)
    if "qc" in steps:
        step_qc(C)
    if "manifest" in steps:
        step_manifest(C, a.patient_label, a.note)


if __name__ == "__main__":
    main()
