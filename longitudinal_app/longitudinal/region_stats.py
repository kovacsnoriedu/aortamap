"""Regionalis osszesites a Stage 2 mar elmentett per-szelet meresebol (swise_metrics.csv). TORCH-MENTES, tiszta python
-> a GUI (PySide6, 3.12) ES a validacio is ezt hasznalja. NINCS uj meresi logika: a szelet-ertekek a Stage 2-bol jonnek.

wall area = outer vessel area - lumen area  (a modell csak 0/1/2-t ad, igy ez azonos a Stage 2 wall_mm2-vel).
Terfogat: V = sum_i(area_i * dz),  dz = z_spacing_mm a metadatabol (NEM hardcode).
"""

from __future__ import annotations
import csv, json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # appenv (a csomag gyokerben)
import appenv


def list_masks(run_dir):
    """Elerheto DISPLAY-maskok egy run-ban: {nev: path}. A run labels_*.npy-jei + (ha shape-egyezik) a manualis GT."""
    rd = Path(run_dir)
    inf = rd / "inference"
    masks = {}
    for p in sorted(inf.glob("labels_*.npy")):
        masks[p.stem.replace("labels_", "")] = str(p)  # pl. base, cal_0.84
    return masks


MANUAL_GT = "__MANUAL_GT__"  # a mask-comboban ezzel a sentinellel jeloljuk a manualis GT-t (kulon, illesztett betoltes)
CASE_STORE = appenv.RESULTS / "cases"  # GUI-bol generalt predikciok kozos helye


def case_store_masks(case):
    """A case-mappaban (results/cases/<case>/masks) generalt VEGLEGES predikciok: {label: path}. A '__thresholded' es a manual_gt kihagyva."""
    out = {}
    d = CASE_STORE / case / "masks"
    if not d.is_dir():
        return out
    for p in sorted(d.glob("prediction__*.npy")):
        if p.stem.endswith("__thresholded"):
            continue
        nm = p.stem[len("prediction__") :]  # run__thr_0.84
        parts = nm.split("__thr_")
        label = f"{parts[0]} | thr {parts[1]}" if len(parts) == 2 else nm
        out[label] = str(p)
    return out


SEG_MATRICES = str(
    appenv.DATA_ROOT / "seg_matrices"
)  # fejlesztoi cache nincs a csomagban (AORTA_SEG_MATRICES-szel megadhato)


def manual_gt_dir(case):
    """A kezzel javitott manual_mask.npy mappaja. Sorrend:
      1) HORDOZHATO hely (bundle): results/manual_gt/<case>/manual_mask.npy  -> igy a munkatars gepen is mukodik,
      2) AORTA_SEG_MATRICES kornyezeti valtozo (ha be van allitva),
      3) a fejlesztoi seg_matrices cache (SEG_MATRICES).
    None ha egyik sem talalhato."""
    import glob as _g, os

    base = case.split("__", 1)[-1]
    local = CASE_STORE.parent / "manual_gt" / case  # results/manual_gt/<case>/ (a bundle ide teszi)
    if (local / "manual_mask.npy").exists():
        return str(local)
    root = os.environ.get("AORTA_SEG_MATRICES", SEG_MATRICES)
    for cd in _g.glob(f"{root}/*"):
        if Path(cd).name.split("__", 1)[-1] == base and (Path(cd) / "manual_mask.npy").exists():
            return cd
    return None


def load_manual_gt(case, Z):
    """MANUALIS GT (manual_mask.npy) a TELJES Z-racsra illesztve a valid_slice_indices alapjan. NEM modositjuk/postprocesszaljuk.
    Vissza: (gt[Z,256,256] uint8 {0,1,2}, valid[Z] bool). A kizart szeleteken (nincs GT) gt=0, valid=False."""
    d = manual_gt_dir(case)
    if d is None:
        return None, None
    mm = np.load(Path(d) / "manual_mask.npy").astype(np.uint8)
    vsi = np.load(Path(d) / "valid_slice_indices.npy").astype(int)
    if mm.shape[1:] != (256, 256):
        raise ValueError(f"manual_mask in-plane {mm.shape[1:]} != (256,256) — nem toltom be.")
    if set(np.unique(mm).tolist()) - {0, 1, 2}:
        raise ValueError(f"manual_mask cimkek {np.unique(mm)} nem {{0,1,2}} — nem toltom be (nincs remap).")
    if len(vsi) != mm.shape[0]:
        raise ValueError(f"valid_slice_indices ({len(vsi)}) != manual_mask szeletszam ({mm.shape[0]}).")
    if vsi.max() >= Z:
        raise ValueError(f"valid_slice_indices max {vsi.max()} >= straightened Z {Z} — nem kompatibilis.")
    gt = np.zeros((Z, 256, 256), np.uint8)
    valid = np.zeros(Z, bool)
    for k, z in enumerate(vsi):
        gt[z] = mm[k]
        valid[z] = True
    return gt, valid


CC_DOC = (
    "Keep main vessel component only (slice-aware tracking + centerline prior): a fo aortat z/s menten KOVETJUK, "
    "nem szeletenkent fuggetlenul valasztunk. Seed: a legtobb lument tartalmazo, kozponthoz kozeli komponens; "
    "innen elore/hatra minden szeleten azt a (label>0) komponenst tartjuk meg, amely a score = 2·overlap(elozo) + "
    "proximity(centroid) + 0.5·size-continuity + centralitas(kepkozep prior) + 0.5·lumen-arany szerint a legjobb. "
    "A tavoli / nem folytonos / nem-kozponti false-positive komponensek igy kiesnek. Ha ket komponens score-ja tul "
    "kozeli (<0.3), a szelet 'component_tracking_uncertain' flaget kap (vizualis ellenorzeshez). Csak PREDIKCIOS "
    "maszkra; manual GT-t SOHA nem modositja; a raw predikcio valtozatlan marad. NEM a legnagyobb 2D komponenst tartja meg."
)


def keep_main_vessel_2d(label_vol):
    """REGI (per-szelet) valtozat — csak osszehasonlitashoz: szeletenkent a legtobb lument tartalmazo komponens."""
    from scipy.ndimage import label as _cclabel, sum as _ndsum

    out = np.zeros_like(label_vol)
    for z in range(label_vol.shape[0]):
        m = label_vol[z] > 0
        if not m.any():
            continue
        lab, n = _cclabel(m)
        if n <= 1:
            out[z] = label_vol[z]
            continue
        lum_per = _ndsum(label_vol[z] == 1, lab, index=np.arange(1, n + 1))
        keep = (
            (int(np.argmax(lum_per)) + 1)
            if float(lum_per.max()) > 0
            else (int(np.argmax(np.bincount(lab.ravel())[1:])) + 1)
        )
        out[z] = np.where(lab == keep, label_vol[z], 0)
    return out


def fill_interior_holes(label_vol):
    """A PREDIKCIOS maszkban a ver (label>0) belsejeben levo hatter-lyukakat FALnak (2) tolti ki, hogy a wall-threshold
    ne lyukassza ki a lumen/er belsejet (csak a kulso hatart trimmelje). A LUMEN (==1) pixeleket SEMMILYEN modon nem
    valtoztatja. Manual GT-re NEM hasznaljuk. Lyuk-mentes maszkon no-op."""
    from scipy.ndimage import binary_fill_holes

    out = label_vol.copy()
    for z in range(out.shape[0]):
        ves = out[z] > 0
        if not ves.any():
            continue
        holes = binary_fill_holes(ves) & ~ves
        if holes.any():
            out[z][holes] = 2
    return out


def _slice_components(label2d):
    """[(mask, cy, cx, area, lum)] a (label>0) osszefuggo komponensekre egy szeleten."""
    from scipy.ndimage import label as _cclabel

    V = label2d > 0
    if not V.any():
        return []
    lab, n = _cclabel(V)
    lum2d = label2d == 1
    res = []
    for c in range(1, n + 1):
        m = lab == c
        ys, xs = np.where(m)
        res.append((m, float(ys.mean()), float(xs.mean()), int(m.sum()), int(lum2d[m].sum())))
    return res


def track_main_vessel(label_vol, amb_gap=0.3):
    """Slice-aware tracking + centerline prior. Vissza: (out_label, uncertain[Z] bool). Lasd CC_DOC."""
    Z, H, W = label_vol.shape
    cy, cx = H / 2.0, W / 2.0
    diag = float(np.hypot(H, W))
    out = np.zeros_like(label_vol)
    uncertain = np.zeros(Z, bool)
    # 1) SEED: a legtobb (abszolut) lument tartalmazo, kozponthoz kozeli komponens
    seed_z, seed_mask, seed_cy, seed_cx, seed_area, best = -1, None, cy, cx, 1, -1e18
    seed_comps = {}
    for z in range(Z):
        cs = _slice_components(label_vol[z])
        seed_comps[z] = cs
        for m, mcy, mcx, area, lum in cs:
            if lum <= 0:
                continue
            s = lum - 3000.0 * (np.hypot(mcy - cy, mcx - cx) / diag)  # sok lumen + kozponti
            if s > best:
                best, seed_z, seed_mask, seed_cy, seed_cx, seed_area = s, z, m, mcy, mcx, area
    if seed_z < 0:  # sehol nincs lumen -> legcentralisabb komponens szeletenkent
        for z in range(Z):
            cs = seed_comps[z]
            if cs:
                m, mcy, mcx, area, lum = min(cs, key=lambda c: np.hypot(c[1] - cy, c[2] - cx))
                out[z] = np.where(m, label_vol[z], 0)
        return out, uncertain
    out[seed_z] = np.where(seed_mask, label_vol[seed_z], 0)

    def run(order, pm, pcy, pcx, parea):
        for z in order:
            cs = seed_comps[z]
            if not cs:
                continue
            scored = []
            for m, mcy, mcx, area, lum in cs:
                ov = float((pm & m).sum()) / max(int(pm.sum()), 1)
                prox = 1.0 - np.hypot(mcy - pcy, mcx - pcx) / diag
                sizec = 1.0 - abs(area - parea) / max(parea, 1)
                central = 1.0 - np.hypot(mcy - cy, mcx - cx) / diag
                lumr = lum / max(area, 1)
                scored.append((2.0 * ov + prox + 0.5 * max(sizec, -1.0) + central + 0.5 * lumr, m, mcy, mcx, area))
            scored.sort(key=lambda x: -x[0])
            _, m, mcy, mcx, area = scored[0]
            if len(scored) > 1 and (scored[0][0] - scored[1][0]) < amb_gap:
                uncertain[z] = True
            out[z] = np.where(m, label_vol[z], 0)
            pm, pcy, pcx, parea = m, mcy, mcx, area

    run(range(seed_z + 1, Z), seed_mask, seed_cy, seed_cx, seed_area)
    run(range(seed_z - 1, -1, -1), seed_mask, seed_cy, seed_cx, seed_area)
    return out, uncertain


def keep_main_vessel(label_vol):
    """A GUI mereshez: slice-aware tracking eredmenye (csak a maszk)."""
    return track_main_vessel(label_vol)[0]


def measure_volume(label_vol, px_mm, z_mm, valid=None):
    """Per-szelet sw-lista a MEGJELENITETT maszkbol, a KOZOS measure_core.measure_slice-szal (nincs uj meresi logika).
    Ahol valid[z] hamis (manual GT kizart szelet) -> NaN sor (s megvan, a metrikak NaN)."""
    from measure_core import measure_slice

    sw = []
    for z in range(label_vol.shape[0]):
        if valid is not None and not valid[z]:
            sw.append(
                dict(
                    s_idx=z,
                    s_mm=round(z * z_mm, 3),
                    lumen_mm2=float("nan"),
                    outer_mm2=float("nan"),
                    wall_mm2=float("nan"),
                    lumen_diam_mm=float("nan"),
                    outer_diam_mm=float("nan"),
                    wall_thick_mean_mm=float("nan"),
                )
            )
            continue
        m = measure_slice(label_vol[z], px_mm)
        sw.append(
            dict(
                s_idx=z,
                s_mm=round(z * z_mm, 3),
                lumen_mm2=m["lumen_mm2"],
                outer_mm2=m["outer_mm2"],
                wall_mm2=m["outer_mm2"] - m["lumen_mm2"],
                lumen_diam_mm=m["lumen_diam_mm"],
                outer_diam_mm=m["outer_diam_mm"],
                wall_thick_mean_mm=m["wall_thick_mean_mm"],
            )
        )
    return sw


def load_mask_file(path, expected_shape):
    """Tetszoleges mask betoltese (.npy vagy .nii.gz) SHAPE-ELLENORZESSEL. Ha nem egyezik -> ValueError (nincs csendes atmeretezes)."""
    p = Path(path)
    if p.suffix == ".npy":
        arr = np.load(p)
    else:
        import SimpleITK as sitk

        arr = sitk.GetArrayFromImage(sitk.ReadImage(str(p)))
    arr = np.asarray(arr)
    if tuple(arr.shape) != tuple(expected_shape):
        raise ValueError(
            f"Mask shape {arr.shape} != CT shape {tuple(expected_shape)} — nem toltom be (nincs csendes atmeretezes)."
        )
    return arr.astype(np.uint8)


def load_run(run_dir):
    """Egy Stage 2 run-mappa betoltese. Vissza: dict(case, paths, spacing, sw, ct, label, available_masks, ...)."""
    rd = Path(run_dir)
    sp = json.loads((rd / "inference" / "spacing.json").read_text(encoding="utf-8"))
    summ = json.loads((rd / "summary.json").read_text(encoding="utf-8")) if (rd / "summary.json").exists() else {}
    cfg = json.loads((rd / "config.json").read_text(encoding="utf-8")) if (rd / "config.json").exists() else {}
    z_mm = float(sp["z_spacing_mm"])
    px_mm = float(sp["in_plane_mm_per_px"])
    variant = summ.get("variant", f"cal_{sp.get('threshold', 0.84):.2f}")
    rows = list(csv.DictReader(open(rd / "wall_thickness" / "swise_metrics.csv", encoding="utf-8")))
    sw = []
    for r in rows:
        g = lambda k: float(r[k]) if r.get(k) not in ("", None) else float("nan")
        lum = g("lumen_mm2")
        out = g("outer_mm2")
        sw.append(
            dict(
                s_idx=int(r["s_idx"]),
                s_mm=float(r["s_mm"]),
                lumen_mm2=lum,
                outer_mm2=out,
                wall_mm2=(out - lum if (out == out and lum == lum) else float("nan")),
                lumen_diam_mm=g("lumen_diam_mm"),
                outer_diam_mm=g("outer_diam_mm"),
                wall_thick_mean_mm=g("wall_thick_mean_mm"),
            )
        )
    ct = np.load(rd / "inference" / "ct.npy") if (rd / "inference" / "ct.npy").exists() else None
    mask_path = rd / "inference" / f"labels_{variant}.npy"
    label = np.load(mask_path) if mask_path.exists() else None
    # --- nyers straightened CT feloldasa HORDOZHATOAN (a 'Run prediction'-hoz) ---
    # 1) a config.json abszolut utja (fejlesztoi gep), 2) bundle helyi masolat: results/straightened_ct/<case>.nii.gz
    case_name = rd.parent.name
    ct_path = cfg.get("straightened_ct", "")
    if not (ct_path and Path(ct_path).exists()):
        local_ct = CASE_STORE.parent / "straightened_ct" / f"{case_name}.nii.gz"
        if local_ct.exists():
            ct_path = str(local_ct)
    if not ct_path:
        ct_path = "(ismeretlen)"
    return dict(
        case=summ.get("case", rd.parent.name),
        run_dir=str(rd),
        z_mm=z_mm,
        px_mm=px_mm,
        img_size=int(sp.get("img_size", 256)),
        variant=variant,
        sw=sw,
        ct=ct,
        label=label,
        n=len(sw),
        ct_path=ct_path,
        mask_path=str(mask_path),
        spacing_source=sp.get("source", "nifti"),
        model_run=sp.get("model_run", ""),
        swise_csv=str(rd / "wall_thickness" / "swise_metrics.csv"),
    )


def slice_measure(sw, i):
    r = sw[i]
    return dict(
        lumen_mm2=r["lumen_mm2"],
        outer_mm2=r["outer_mm2"],
        wall_mm2=r["wall_mm2"],
        wall_thick_mean_mm=r["wall_thick_mean_mm"],
    )


def region_summary(sw, start, end, z_mm):
    """[start,end] INKLUZIV. Atlagok az eres szeleteken; terfogat V=sum(area*dz) minden szeleten (ures->0)."""
    start, end = int(start), int(end)
    lo, hi = max(0, min(start, end)), min(len(sw) - 1, max(start, end))
    sel = sw[lo : hi + 1]
    n = len(sel)
    length_mm = n * z_mm
    vessel = [r for r in sel if r["outer_mm2"] == r["outer_mm2"] and r["outer_mm2"] > 0]

    def amean(k):
        v = [r[k] for r in vessel if r[k] == r[k]]
        return float(np.mean(v)) if v else float("nan")

    def vol(k):
        return float(np.nansum([r[k] for r in sel]) * z_mm)  # mm^3  (area mm^2 * dz mm)

    lv, wv, ov = vol("lumen_mm2"), vol("wall_mm2"), vol("outer_mm2")
    return dict(
        start=lo,
        end=hi,
        n_slices=n,
        n_vessel=len(vessel),
        length_mm=length_mm,
        mean_lumen_mm2=amean("lumen_mm2"),
        mean_wall_mm2=amean("wall_mm2"),
        mean_outer_mm2=amean("outer_mm2"),
        mean_thick_mm=amean("wall_thick_mean_mm"),
        lumen_vol_mm3=lv,
        wall_vol_mm3=wv,
        outer_vol_mm3=ov,
        lumen_vol_ml=lv / 1000.0,
        wall_vol_ml=wv / 1000.0,
        outer_vol_ml=ov / 1000.0,
    )


def export_region(run, summ, out_path, fmt="json", postproc=False):
    rec = dict(
        patient=run["case"],
        run_dir=run["run_dir"],
        variant=run["variant"],
        z_spacing_mm=run["z_mm"],
        postprocessing=("keep_main_vessel_component" if postproc else "none"),
        postprocessing_doc=(CC_DOC if postproc else ""),
        ct_source=run.get("ct_path", ""),
        mask_source=run.get("mask_path", ""),
        measurement_source=run.get("swise_csv", ""),
        start_slice=summ["start"],
        end_slice=summ["end"],
        start_s_mm=round(run["sw"][summ["start"]]["s_mm"], 2),
        end_s_mm=round(run["sw"][summ["end"]]["s_mm"], 2),
        region_length_mm=round(summ["length_mm"], 2),
        n_slices=summ["n_slices"],
        mean_lumen_area_mm2=round(summ["mean_lumen_mm2"], 2),
        mean_wall_area_mm2=round(summ["mean_wall_mm2"], 2),
        mean_total_vessel_area_mm2=round(summ["mean_outer_mm2"], 2),
        mean_wall_thickness_mm=round(summ["mean_thick_mm"], 3),
        lumen_volume_mm3=round(summ["lumen_vol_mm3"], 1),
        lumen_volume_ml=round(summ["lumen_vol_ml"], 2),
        wall_volume_mm3=round(summ["wall_vol_mm3"], 1),
        wall_volume_ml=round(summ["wall_vol_ml"], 2),
        total_vessel_volume_mm3=round(summ["outer_vol_mm3"], 1),
        total_vessel_volume_ml=round(summ["outer_vol_ml"], 2),
    )
    out_path = Path(out_path)
    if fmt == "json":
        out_path.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rec.keys()))
            w.writeheader()
            w.writerow(rec)
    return rec
