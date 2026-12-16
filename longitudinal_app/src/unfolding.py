"""Centerline-alapú geometriai ág: fő aortatörzs kiegyenesítése (straightening / CPR).

KÜLÖN, OPCIONÁLIS ÁG — a meglévő axiális pipeline-t nem érinti. A `scripts/unfold_pipeline.py`
egy meglévő run-könyvtár kimeneteiből (ct + lumen + wall + plaque) dolgozik.

Fő lépések:
  1. Származtatott maszkok: outer_vessel, thrombus_candidate.
  2. Fő aortatörzs leválasztása az iliacákról/oldalágakról (per-szelet topológia).
  3. Automatikus végpontbecslés (nincs kézi pont): proximális stabil keresztmetszet
     középpontja → az első jelentős bifurcatio előtti keresztmetszet középpontja.
     A belső pontok a keresztmetszeti centroid + távolságtranszformáció-maximum
     (beírt kör közepe) + skeleton alapján, NEM szélső voxelek.
  4. Centerline (DT-max medial path) simítva, egyenletes fizikai arc-lépésközzel.
  5. Csavarodásmentes parallel-transport keret minden mintaponton.
  6. Kiegyenesített 3D térfogat: CT (lineáris) + maszkok (nearest).
  7. Teljes előre/vissza koordinátatérkép a visszavetítéshez.
  8. Round-trip QC (Dice, felszíni távolság, térfogatváltozás).

Bizonytalan ág-leválasztás/pontbecslés esetén NEM kér kézi pontot: QC-hibát jelöl,
és elmenti a becsült pontokat ellenőrzésre.

Koordináta-konvenció: minden fizikai koordináta LPS (DICOM/sitk), kivéve a VTP-t,
amelyet RAS-ban írunk, hogy 3D Slicerben a CT-re illeszkedjen.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import SimpleITK as sitk
from scipy.interpolate import splev, splprep
from scipy.ndimage import (binary_erosion, distance_transform_edt, label,
                           map_coordinates)
from scipy.ndimage import binary_fill_holes
from skimage.measure import regionprops

logger = logging.getLogger("pcct")


# ---------------------------------------------------------------------------
# Koordináta-transzformáció (fizikai LPS ↔ tömbindex)
# ---------------------------------------------------------------------------
def _affine(image: sitk.Image):
    O = np.array(image.GetOrigin(), float)               # (3,) xyz
    S = np.array(image.GetSpacing(), float)              # (3,) xyz
    D = np.array(image.GetDirection(), float).reshape(3, 3)
    return O, S, D


def phys_to_index_zyx(coords_phys: np.ndarray, image: sitk.Image) -> np.ndarray:
    """(N,3) LPS fizikai → (3,N) folytonos tömbindex [z,y,x] (map_coordinates-hez)."""
    O, S, D = _affine(image)
    delta = coords_phys - O[None, :]                     # (N,3)
    idx_scaled = delta @ np.linalg.inv(D).T              # = Dinv @ delta  (N,3) xyz*spacing
    idx_xyz = idx_scaled / S[None, :]                    # (N,3) folytonos index xyz
    return np.stack([idx_xyz[:, 2], idx_xyz[:, 1], idx_xyz[:, 0]], axis=0)


def index_xyz_to_phys(idx_xyz: np.ndarray, image: sitk.Image) -> np.ndarray:
    """(N,3) folytonos index xyz → (N,3) LPS fizikai."""
    O, S, D = _affine(image)
    return O[None, :] + (idx_xyz * S[None, :]) @ D.T


# ---------------------------------------------------------------------------
# Származtatott maszkok
# ---------------------------------------------------------------------------
def derive_masks(lumen: np.ndarray, wall: np.ndarray, plaque: np.ndarray | None):
    """outer_vessel (teljes ér keresztmetszet) és thrombus_candidate (murális lágyszövet)."""
    plaque = plaque if plaque is not None else np.zeros_like(lumen)
    outer = np.zeros_like(lumen, dtype=np.uint8)
    for z in range(lumen.shape[0]):
        comb = (lumen[z] > 0) | (wall[z] > 0) | (plaque[z] > 0)
        if comb.any():
            outer[z] = binary_fill_holes(comb).astype(np.uint8)
    thrombus = ((outer > 0) & (lumen == 0) & (plaque == 0)).astype(np.uint8)
    return outer, thrombus


# ---------------------------------------------------------------------------
# Fő törzs leválasztása + végpontbecslés
# ---------------------------------------------------------------------------
@dataclass
class TrunkResult:
    z_proximal: int
    z_distal: int
    centers_idx: dict[int, tuple[float, float]]   # z -> (y,x) beírt-kör közép
    start_phys: np.ndarray
    end_phys: np.ndarray
    uncertain: bool
    reasons: list[str] = field(default_factory=list)
    distal_mediality: float = 0.0                 # a disztális pont él-távolsága / ekv. sugár


def _largest_component(mask2d: np.ndarray, min_area: int):
    lab, n = label(mask2d)
    if n == 0:
        return None, 0
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    big = int(np.argmax(sizes))
    if sizes[big] < min_area:
        return None, 0
    return lab == big, int(sizes[big])


def _n_components(mask2d: np.ndarray, min_area: int) -> int:
    lab, n = label(mask2d)
    if n == 0:
        return 0
    sizes = np.bincount(lab.ravel())[1:]
    return int((sizes >= min_area).sum())


def _interior_center(comp: np.ndarray) -> tuple[float, float]:
    """Beírt kör közepe: a távolságtranszformáció maximuma (robusztusan a lumen belsejében)."""
    dt = distance_transform_edt(comp)
    yx = np.unravel_index(int(np.argmax(dt)), dt.shape)
    return float(yx[0]), float(yx[1])


def medial_center(comp: np.ndarray, top_frac: float = 0.10):
    """DT-súlyozott mediális pont: a legnagyobb distance-transform értékű voxelek felső
    `top_frac` hányadának DT-vel súlyozott középpontja (robusztusabb, mint a puszta argmax
    vagy a geometriai centroid; a maszkszéltől távol, a valódi medialis tengelyen marad).

    Visszaad: (cy, cx, medial_dist, equiv_r) — medial_dist = a pont távolsága a maszkszéltől,
    equiv_r = a keresztmetszet ekvivalens sugara (sqrt(terület/π)).
    """
    m = comp > 0
    area = int(m.sum())
    if area == 0:
        return float(comp.shape[0] / 2), float(comp.shape[1] / 2), 0.0, 0.0
    dt = distance_transform_edt(m)
    dmax = float(dt.max())
    if dmax <= 0:
        ys, xs = np.where(m)
        return float(ys.mean()), float(xs.mean()), 0.0, float(np.sqrt(area / np.pi))
    thr = max(dmax * (1.0 - 0.0), np.percentile(dt[m], 100 * (1.0 - top_frac)))
    core = dt >= thr
    ys, xs = np.where(core)
    w = dt[core]
    cy = float(np.average(ys, weights=w)); cx = float(np.average(xs, weights=w))
    # a súlyozott pont tényleges él-távolsága (a legközelebbi maszkszéltől)
    medial_dist = float(dt[int(round(cy)), int(round(cx))]) if m[int(round(cy)), int(round(cx))] else dmax
    equiv_r = float(np.sqrt(area / np.pi))
    return cy, cx, medial_dist, equiv_r


def isolate_main_trunk(lumen: np.ndarray, image: sitk.Image, cfg: dict[str, Any]) -> TrunkResult:
    min_area = int(cfg.get("min_component_area_px", 30))
    min_run = int(cfg.get("bifurcation_min_run", 8))
    pm = int(cfg.get("proximal_margin_slices", 3))
    dm = int(cfg.get("distal_margin_slices", 3))

    present = [z for z in range(lumen.shape[0]) if (lumen[z] > 0).sum() >= min_area]
    reasons: list[str] = []
    uncertain = False
    if len(present) < 2 * min_run:
        return _fallback_trunk(lumen, image, present, ["túl kevés lumen-szelet a törzshöz"])

    ncomp = {z: _n_components(lumen[z], min_area) for z in present}

    # Sustained ≥2 komponensű blokkok (iliac bifurcatio jelöltek)
    runs = []
    zsorted = present
    i = 0
    while i < len(zsorted):
        if ncomp[zsorted[i]] >= 2:
            j = i
            while j < len(zsorted) and ncomp[zsorted[j]] >= 2:
                j += 1
            if (j - i) >= min_run:
                runs.append((zsorted[i], zsorted[j - 1]))
            i = j
        else:
            i += 1

    zmin, zmax = present[0], present[-1]
    if not runs:
        reasons.append("nem található tartós bifurcatio (≥2 komponens) — iliac FOV-on kívül?")
        uncertain = True
        # Fallback: a teljes lumen z-tartomány, a törzs = legnagyobb komponens per szelet
        return _fallback_trunk(lumen, image, present, reasons)

    # Az anatómiai bifurcatio a valamely z-véghez legközelebbi tartós ≥2-komponensű blokk.
    # A törzs a blokk trunk-felőli élétől a szemközti (proximális) végig tart.
    def end_dist(r):
        return min(r[0] - zmin, zmax - r[1])
    block = min(runs, key=end_dist)

    if (zmax - block[1]) <= (block[0] - zmin):
        # a blokk a magas-z (disztális/iliac) végen → bifurcatio a blokk alsó éle
        bifurc_z = block[0]
        trunk_lo, trunk_hi = zmin, bifurc_z
        z_proximal, z_distal = zmin + pm, bifurc_z - dm
        proximal_low = True
    else:
        # a blokk az alacsony-z végen → bifurcatio a blokk felső éle
        bifurc_z = block[1]
        trunk_lo, trunk_hi = bifurc_z, zmax
        z_proximal, z_distal = zmax - pm, bifurc_z + dm
        proximal_low = False

    lo, hi = min(z_proximal, z_distal), max(z_proximal, z_distal)
    order = [z for z in present if lo <= z <= hi]
    if len(order) < min_run:
        reasons.append("a fő törzs túl rövid a becsült bifurcatio és proximális vég között")
        uncertain = True

    # Per-szelet beírt-kör közép a törzsön (a legnagyobb komponensen)
    centers: dict[int, tuple[float, float]] = {}
    for z in order:
        comp, _ = _largest_component(lumen[z], min_area)
        if comp is None:
            continue
        centers[z] = _interior_center(comp)

    if len(centers) < min_run:
        return _fallback_trunk(lumen, image, present, reasons + ["kevés érvényes centrum a törzsön"])

    zs = sorted(centers)
    z_prox_used = zs[0] if proximal_low else zs[-1]
    z_dist_used = zs[-1] if proximal_low else zs[0]
    start_phys = index_xyz_to_phys(
        np.array([[centers[z_prox_used][1], centers[z_prox_used][0], z_prox_used]], float), image)[0]
    end_phys = index_xyz_to_phys(
        np.array([[centers[z_dist_used][1], centers[z_dist_used][0], z_dist_used]], float), image)[0]

    return TrunkResult(z_proximal=z_prox_used, z_distal=z_dist_used, centers_idx=centers,
                       start_phys=start_phys, end_phys=end_phys,
                       uncertain=uncertain, reasons=reasons)


def _fallback_trunk(lumen, image, present, reasons) -> TrunkResult:
    """Best-effort: a lumen teljes z-tartománya, legnagyobb komponens per szelet, QC-hibával."""
    centers = {}
    min_area = 10
    for z in present:
        comp, _ = _largest_component(lumen[z], min_area)
        if comp is not None:
            centers[z] = _interior_center(comp)
    zs = sorted(centers)
    if not zs:
        raise RuntimeError("A lumen üres — nincs törzs a centerline-hoz.")
    sp = index_xyz_to_phys(np.array([[centers[zs[-1]][1], centers[zs[-1]][0], zs[-1]]], float), image)[0]
    ep = index_xyz_to_phys(np.array([[centers[zs[0]][1], centers[zs[0]][0], zs[0]]], float), image)[0]
    return TrunkResult(z_proximal=zs[-1], z_distal=zs[0], centers_idx=centers,
                       start_phys=sp, end_phys=ep, uncertain=True,
                       reasons=reasons + ["FALLBACK: bizonytalan törzs — pontok ellenőrzésre mentve"])


# ---------------------------------------------------------------------------
# Centerline (simított, egyenletes arc-lépésköz)
# ---------------------------------------------------------------------------
def extract_centerline(trunk: TrunkResult, image: sitk.Image, cfg: dict[str, Any]):
    step = float(cfg.get("arc_step_mm", 1.0))
    smoothing = float(cfg.get("spline_smoothing", 0.0)) or None

    zs = sorted(trunk.centers_idx)
    pts_idx = np.array([[trunk.centers_idx[z][1], trunk.centers_idx[z][0], z] for z in zs], float)
    pts_phys = index_xyz_to_phys(pts_idx, image)         # (M,3) LPS
    if trunk.z_proximal < trunk.z_distal:                # proximális→disztális rendezés
        pts_phys = pts_phys[::-1]

    # arc-hossz szerinti ROBUSZTUS (outlier-ellenálló) spline + egyenletes újramintázás
    if len(pts_phys) < 4:
        raise RuntimeError("Túl kevés pont a centerline splinehoz.")
    s = smoothing if smoothing is not None else len(pts_phys) * 2.0
    tck = _robust_splprep(pts_phys, s, k=3,
                          iters=int(cfg.get("centerline_robust_iters", 3)),
                          tukey_c=float(cfg.get("centerline_tukey_c", 4.0)))
    dense = np.array(splev(np.linspace(0, 1, 2000), tck)).T
    seg = np.linalg.norm(np.diff(dense, axis=0), axis=1)
    arc = np.concatenate([[0], np.cumsum(seg)])
    total = float(arc[-1])
    n = max(4, int(round(total / step)) + 1)
    target = np.linspace(0, total, n)
    u_new = np.interp(target, arc, np.linspace(0, 1, len(dense)))
    pts = np.array(splev(u_new, tck)).T                  # (n,3) LPS

    # Vég-tangens stabilizálás: a tangenst SIMÍTOTT, hosszabb lokális szakaszból számoljuk
    # (a spline-derivált a végeken instabil → oblik keresztmetszet).
    ts = float(cfg.get("tangent_smooth_sigma", 2.0))
    pts_s = pts.copy()
    if ts > 0 and len(pts) >= 5:
        from scipy.ndimage import gaussian_filter1d
        pts_s = gaussian_filter1d(pts, ts, axis=0, mode="nearest")
    der = np.gradient(pts_s, axis=0)
    tang = der / (np.linalg.norm(der, axis=1, keepdims=True) + 1e-9)

    # ASZIMMETRIKUS vég-trim: proximálisan MINIMÁLIS (kiterjesztés az aorta tetejéig), disztálisan
    # nagyobb (biztonságosan a bifurcatio/split ELŐTT maradjon). Melyik tömbvég a proximális?
    base = float(cfg.get("end_trim_mm", 5.0))
    ptrim_mm = float(cfg.get("end_trim_proximal_mm", base))
    dtrim_mm = float(cfg.get("end_trim_distal_mm", base))
    prox_at_0 = np.linalg.norm(pts[0] - trunk.start_phys) < np.linalg.norm(pts[-1] - trunk.start_phys)
    a_trim = int(round((ptrim_mm if prox_at_0 else dtrim_mm) / step))     # a 0. vég trimje
    b_trim = int(round((dtrim_mm if prox_at_0 else ptrim_mm) / step))     # az utolsó vég trimje
    if (a_trim + b_trim) > 0 and len(pts) > a_trim + b_trim + 4:
        pts = pts[a_trim:len(pts) - b_trim]
        tang = tang[a_trim:len(tang) - b_trim]
        total = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))
    return pts, tang, total


def extract_centerline_3d_phys(aorta_mask: np.ndarray, image: sitk.Image, cfg: dict[str, Any]):
    """VALÓDI 3D centerline az aortaíven át (ascendens→ív→descendens→hasi), a per-szeletes
    trunkot MEGKERÜLVE: a teljes 3D-összefüggő aortán (ts_aorta legnagyobb komponens) fut.

    Visszaad: (points_LPS (n,3), tangents (n,3), length_mm, meta, trunk_stub).
    A trunk_stub egy TrunkResult a QC-blokkhoz (start/end_phys, z_proximal/z_distal, uncertain).
    """
    from src.centerline_3d import extract_centerline_3d
    from scipy.ndimage import gaussian_filter1d

    sp = image.GetSpacing()
    spacing_zyx = (sp[2], sp[1], sp[0])
    step = float(cfg.get("arc_step_mm", 1.0))
    # KONTRASZT-PREFERENCIA: a centerline maradjon a KONTRASZTOS lumenben (ne térjen ki non-kontraszt szövetbe/
    # mis-szegmentált aorta-nyúlványba a disztális végen). A ct>küszöb az aortán belül = kontraszt-prior.
    prefer = None
    if bool(cfg.get("centerline3d_prefer_contrast", True)):
        ctarr = sitk.GetArrayFromImage(image)
        prefer = (aorta_mask > 0) & (ctarr >= float(cfg.get("centerline3d_contrast_hu", 150.0)))
    res_vox, src, tgt = extract_centerline_3d(
        aorta_mask, spacing_zyx,
        smooth_mm=float(cfg.get("centerline3d_smooth_mm", 6.0)),
        arc_step_mm=min(step, 0.5),
        cost_power=float(cfg.get("centerline3d_cost_power", 2.0)),
        prefer=prefer, prefer_penalty=float(cfg.get("centerline3d_prefer_penalty", 5.0)),
        return_endpoints=True)

    # Z-SORREND: a régi (kézzel jóváhagyott) kiegyenesítés konvenciója ascending image-z
    # (L=0 a legkisebb z-nél) — különben a straightened térfogat FEJJEL LEFELÉ áll. A route
    # src(magas z)→tgt(alacsony z) sorrendet ad, ezért alapból megfordítjuk.
    if bool(cfg.get("centerline3d_ascending_z", True)) and res_vox[0, 0] > res_vox[-1, 0]:
        res_vox = res_vox[::-1]

    # voxel (z,y,x) → index (x,y,z) → LPS
    pts_phys = index_xyz_to_phys(res_vox[:, ::-1], image)
    if len(pts_phys) < 4:
        raise RuntimeError("Túl kevés 3D centerline pont.")

    # robusztus spline + egyenletes újramintázás fizikai térben (a lépcsős voxel-út lesimítása)
    s = float(cfg.get("spline_smoothing", 0.0)) or len(pts_phys) * 2.0
    tck = _robust_splprep(pts_phys, s, k=3,
                          iters=int(cfg.get("centerline_robust_iters", 3)),
                          tukey_c=float(cfg.get("centerline_tukey_c", 4.0)))
    dense = np.array(splev(np.linspace(0, 1, 4000), tck)).T
    arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(dense, axis=0), axis=1))])
    total = float(arc[-1])
    n = max(4, int(round(total / step)) + 1)
    u_new = np.interp(np.linspace(0, total, n), arc, np.linspace(0, 1, len(dense)))
    pts = np.array(splev(u_new, tck)).T                  # (n,3) LPS proximal→distal

    ts = float(cfg.get("tangent_smooth_sigma", 2.0))
    pts_s = gaussian_filter1d(pts, ts, axis=0, mode="nearest") if ts > 0 and len(pts) >= 5 else pts
    der = np.gradient(pts_s, axis=0)
    tang = der / (np.linalg.norm(der, axis=1, keepdims=True) + 1e-9)

    # MEDIÁLIS ÚJRA-CENTRÍROZÁS: a min-költségű út a kanyar belsejét kissé levágja és a vékony disztális
    # végen kihorgadhat a falig; a merőleges síkban a lokális DT-középhez húzva a lumen KÖZEPÉRE kerül.
    if bool(cfg.get("centerline3d_recenter", True)):
        from src.centerline_3d import recenter_medial
        # A recentert a KONTRASZTOS lumenre végezzük (nem a teljes ts_aortára) → a spline által a disztális végen
        # non-kontraszt szövetbe tolt centerline visszaugrik a kontraszt-lumen közepére. Ahol nincs elég kontraszt
        # (gyenge szakasz), a teljes aortára esünk vissza.
        rec_mask = aorta_mask
        if bool(cfg.get("centerline3d_prefer_contrast", True)):
            _ct = sitk.GetArrayFromImage(image)
            _con = (aorta_mask > 0) & (_ct >= float(cfg.get("centerline3d_contrast_hu", 150.0)))
            if _con.sum() > 0.3 * (aorta_mask > 0).sum():
                rec_mask = _con
        pv = np.stack(phys_to_index_zyx(pts, image), axis=1)          # (N,3) voxel z,y,x
        pv = recenter_medial(pv, tang, rec_mask, spacing_zyx,
                             iters=int(cfg.get("centerline3d_recenter_iters", 2)),
                             rad_mm=float(cfg.get("centerline3d_recenter_rad_mm", 12.0)),
                             slab_mm=float(cfg.get("centerline3d_recenter_slab_mm", 2.0)),
                             step=float(cfg.get("centerline3d_recenter_step", 0.7)))
        pts = index_xyz_to_phys(pv[:, ::-1], image)                   # vissza LPS
        if ts > 0 and len(pts) >= 5:                                  # a centrírozás jitterjét lesimítjuk
            pts = gaussian_filter1d(pts, ts, axis=0, mode="nearest")
        der = np.gradient(pts, axis=0)
        tang = der / (np.linalg.norm(der, axis=1, keepdims=True) + 1e-9)

    # VÉGSŐ HUROK-ELTÁVOLÍTÁS a LPS centerline-on (a simítás/recenter után maradt önmetszés), majd újra-egyenletes arc.
    if bool(cfg.get("centerline3d_remove_loops", True)) and len(pts) > 20:
        from src.centerline_3d import _remove_loops
        pts2 = _remove_loops(pts, (1.0, 1.0, 1.0), close_mm=5.0, min_gap=5)
        if 8 <= len(pts2) < len(pts):                                 # volt hurok → újra-simítás + egyenletes arc
            tck2 = _robust_splprep(pts2, len(pts2) * 2.0, k=3, iters=2)
            dense = np.array(splev(np.linspace(0, 1, 3000), tck2)).T
            arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(dense, axis=0), axis=1))])
            n2 = max(4, int(round(arc[-1] / step)) + 1)
            u2 = np.interp(np.linspace(0, arc[-1], n2), arc, np.linspace(0, 1, len(dense)))
            pts = np.array(splev(u2, tck2)).T
            der = np.gradient(gaussian_filter1d(pts, ts, axis=0, mode="nearest") if ts > 0 else pts, axis=0)
            tang = der / (np.linalg.norm(der, axis=1, keepdims=True) + 1e-9)

    # MINIMÁLIS vég-trim (a teljes aortát megtartjuk; csak a legvégső instabil mintapontok)
    trim = int(round(float(cfg.get("centerline3d_end_trim_mm", 2.0)) / step))
    if trim > 0 and len(pts) > 2 * trim + 4:
        pts = pts[trim:len(pts) - trim]; tang = tang[trim:len(tang) - trim]
        total = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))

    trunk_stub = TrunkResult(
        z_proximal=int(src[0]), z_distal=int(tgt[0]), centers_idx={},
        start_phys=pts[0].copy(), end_phys=pts[-1].copy(), uncertain=False, reasons=[])
    meta = {"src_vox_zyx": src.tolist(), "tgt_vox_zyx": tgt.tolist(),
            "n_raw_path": int(len(res_vox)), "method": "3D-MCP-geodesic"}
    return pts, tang, total, meta, trunk_stub


def load_markup_points_lps(path) -> np.ndarray:
    """3D Slicer Markups .mrk.json kontrollpontjai → (K,3) LPS fizikai pontok, FÁJL-SORRENDBEN.
    RAS koordinátarendszer esetén LPS-re konvertál (x,y negálás). A sorrendet/irányt NEM változtatja."""
    import json
    j = json.loads(Path(path).read_text(encoding="utf-8"))
    m = j["markups"][0]
    cs = str(m.get("coordinateSystem", "LPS")).upper()
    P = np.array([c["position"] for c in m["controlPoints"]], float)
    if cs.startswith("RAS"):
        P[:, 0] *= -1.0; P[:, 1] *= -1.0
    return P


def resample_edit_centerline(cps_lps: np.ndarray, step_mm: float, alpha: float = 0.5, per_seg: int = 80):
    """A KÉZZEL JAVÍTOTT kontrollpontokon ÁTMENŐ, centripetális Catmull-Rom görbe, ívhossz szerint
    egyenletesen újramintázva `step_mm`-enként. A görbe pontosan a szerkesztett pontokon halad át
    (nincs recenter, nincs pálya-simítás); csak SŰRŰBB, ívhossz-arányos mintavétel történik.
    A pontsorrend és -irány pontosan a bemeneti kontrollpontoké marad. Visszaad: (pts (N,3) LPS, hossz_mm)."""
    P = np.asarray(cps_lps, float)
    K = len(P)
    if K < 2:
        raise RuntimeError("A centerline_edit-hez legalább 2 kontrollpont kell.")
    if K == 2:
        dense = np.linspace(P[0], P[1], per_seg)
    else:
        ext = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])       # fantompontok a végszegmensekhez
        pieces = []
        for i in range(1, len(ext) - 2):
            p0, p1, p2, p3 = ext[i - 1], ext[i], ext[i + 1], ext[i + 2]
            t0 = 0.0
            t1 = t0 + max(np.linalg.norm(p1 - p0) ** alpha, 1e-6)      # centripetális (alpha=0.5) csomók
            t2 = t1 + max(np.linalg.norm(p2 - p1) ** alpha, 1e-6)
            t3 = t2 + max(np.linalg.norm(p3 - p2) ** alpha, 1e-6)
            last = (i == len(ext) - 3)
            tt = np.linspace(t1, t2, per_seg, endpoint=last)
            for t in tt:
                A1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
                A2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
                A3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
                B1 = (t2 - t) / (t2 - t0) * A1 + (t - t0) / (t2 - t0) * A2
                B2 = (t3 - t) / (t3 - t1) * A2 + (t - t1) / (t3 - t1) * A3
                pieces.append((t2 - t) / (t2 - t1) * B1 + (t - t1) / (t2 - t1) * B2)
        dense = np.asarray(pieces)
    seg = np.linalg.norm(np.diff(dense, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(arc[-1])
    n = max(4, int(round(total / max(step_mm, 1e-3))) + 1)
    tgt = np.linspace(0.0, total, n)
    out = np.stack([np.interp(tgt, arc, dense[:, d]) for d in range(3)], axis=1)
    return out, total


def _robust_splprep(pts: np.ndarray, s: float, k: int = 3, iters: int = 3, tukey_c: float = 4.0):
    """IRLS-súlyozott spline-illesztés: a rövid, nagy-reziduumú pontokat (lokális
    kitüremkedés/outlier) Tukey-bisquare súllyal levágja, a tartós valódi görbületet követi.
    Így a centerline a lumen KÖZÉPSŐ medial axisát követi, nem a rövid kitüremkedés külső szélét.
    """
    m = len(pts)
    w = np.ones(m)
    tck = None
    for _ in range(max(1, iters)):
        tck, u = splprep(pts.T, w=w, s=s, k=k)
        fit = np.array(splev(u, tck)).T
        resid = np.linalg.norm(pts - fit, axis=1)
        med = np.median(resid)
        mad = np.median(np.abs(resid - med)) + 1e-6
        r = resid / (tukey_c * 1.4826 * mad)          # normalizált reziduum
        w = np.where(r < 1.0, (1.0 - r ** 2) ** 2, 0.0)   # Tukey bisquare
        w = np.clip(w, 1e-3, 1.0)
        # a végpontokat ne veszítsük el teljesen
        w[0] = max(w[0], 0.5); w[-1] = max(w[-1], 0.5)
    return tck


def parallel_transport_frames(tangents: np.ndarray):
    """Csavarodásmentes (rotation-minimizing) keret: normál + binormál."""
    n = len(tangents)
    N = np.zeros((n, 3)); B = np.zeros((n, 3))
    up = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(tangents[0], up)) > 0.9:
        up = np.array([0.0, 1.0, 0.0])
    N[0] = np.cross(tangents[0], up); N[0] /= np.linalg.norm(N[0]) + 1e-9
    B[0] = np.cross(tangents[0], N[0])
    for i in range(1, n):
        v = np.cross(tangents[i - 1], tangents[i])
        c = float(np.dot(tangents[i - 1], tangents[i]))
        s = np.linalg.norm(v)
        if s < 1e-8:
            N[i] = N[i - 1]
        else:
            k = v / s
            ang = np.arctan2(s, c)
            N[i] = (N[i - 1] * np.cos(ang) + np.cross(k, N[i - 1]) * np.sin(ang)
                    + k * np.dot(k, N[i - 1]) * (1 - np.cos(ang)))
            N[i] /= np.linalg.norm(N[i]) + 1e-9
        B[i] = np.cross(tangents[i], N[i]); B[i] /= np.linalg.norm(B[i]) + 1e-9
    return N, B


# ---------------------------------------------------------------------------
# Kiegyenesítés (straightening) + visszavetítés
# ---------------------------------------------------------------------------
def build_sample_coords(points, N, B, roi_mm: float, res_mm: float):
    """(L,H,W,3) LPS fizikai mintavételi koordináták a merőleges síkokon."""
    half = roi_mm / 2.0
    axis = np.arange(-half, half + 1e-6, res_mm)
    W = H = len(axis)
    U, V = np.meshgrid(axis, axis)                       # (H,W) B és N irány
    coords = (points[:, None, None, :]
              + V[None, :, :, None] * N[:, None, None, :]
              + U[None, :, :, None] * B[:, None, None, :])
    return coords, H, W


def sample_volume(coords_phys, image: sitk.Image, order: int) -> np.ndarray:
    """(L,H,W,3) fizikai → kiegyenesített (L,H,W) tömb map_coordinates-szal."""
    L, H, W, _ = coords_phys.shape
    flat = coords_phys.reshape(-1, 3)
    idx = phys_to_index_zyx(flat, image)                 # (3, N)
    arr = sitk.GetArrayFromImage(image).astype(np.float32)
    cval = float(arr.min()) if order >= 1 else 0
    out = map_coordinates(arr, idx, order=order, mode="constant", cval=cval, prefilter=False)
    return out.reshape(L, H, W)


def straightened_image(arr: np.ndarray, res_mm: float, step_mm: float,
                       is_mask: bool) -> sitk.Image:
    img = sitk.GetImageFromArray(arr.astype(np.uint8 if is_mask else np.float32))
    img.SetSpacing((res_mm, res_mm, step_mm))            # x=res(B), y=res(N), z=step(arc)
    return img


def backproject_mask(straight_mask: np.ndarray, coords_phys: np.ndarray,
                     original_image: sitk.Image) -> np.ndarray:
    """Kiegyenesített maszk → eredeti CT tömb (nearest scatter a tárolt koordinátákkal)."""
    ref = sitk.GetArrayFromImage(original_image)
    out = np.zeros(ref.shape, dtype=np.uint8)
    sel = straight_mask > 0
    if not sel.any():
        return out
    pts = coords_phys[sel]                               # (K,3)
    idx = phys_to_index_zyx(pts, original_image)         # (3,K) z,y,x folytonos
    zi = np.round(idx[0]).astype(int); yi = np.round(idx[1]).astype(int); xi = np.round(idx[2]).astype(int)
    ok = ((zi >= 0) & (zi < ref.shape[0]) & (yi >= 0) & (yi < ref.shape[1]) &
          (xi >= 0) & (xi < ref.shape[2]))
    out[zi[ok], yi[ok], xi[ok]] = 1
    return out


def keep_central_component(mask3d: np.ndarray) -> np.ndarray:
    """Minden kiegyenesített keresztmetszeten a centerline-hoz (ROI-közép) tartozó
    komponenst tartja meg → eltávolítja a periférián megjelenő oldalágakat/iliacákat."""
    out = np.zeros_like(mask3d, dtype=np.uint8)
    cy, cx = mask3d.shape[1] // 2, mask3d.shape[2] // 2
    for l in range(mask3d.shape[0]):
        m = mask3d[l] > 0
        if not m.any():
            continue
        lab, n = label(m)
        if n == 0:
            continue
        cid = int(lab[cy, cx])
        if cid == 0:
            best, bd = 0, 1e18
            for r in regionprops(lab):
                d = (r.centroid[0] - cy) ** 2 + (r.centroid[1] - cx) ** 2
                if d < bd:
                    bd, best = d, r.label
            cid = best
        if cid > 0:
            out[l] = (lab == cid).astype(np.uint8)
    return out


def touches_border(straight_mask: np.ndarray) -> bool:
    """Igaz, ha a maszk bármely keresztmetszet szélét eléri (ROI túl kicsi)."""
    m = straight_mask > 0
    if not m.any():
        return False
    return bool(m[:, 0, :].any() or m[:, -1, :].any() or m[:, :, 0].any() or m[:, :, -1].any())


def border_touch_slices(straight_mask: np.ndarray) -> list[int]:
    """Azon L-indexek, ahol a keresztmetszet eléri az ROI szélét."""
    m = straight_mask > 0
    out = []
    for l in range(m.shape[0]):
        s = m[l]
        if s[0, :].any() or s[-1, :].any() or s[:, 0].any() or s[:, -1].any():
            out.append(int(l))
    return out


# ---------------------------------------------------------------------------
# Round-trip metrikák
# ---------------------------------------------------------------------------
def _crop_to_union(a: np.ndarray, b: np.ndarray, margin: int = 4):
    """A két maszk együttes befoglaló dobozára vág (az EDT költsége így kicsi)."""
    u = (a > 0) | (b > 0)
    if not u.any():
        return a, b
    idx = np.array(np.where(u))
    lo = np.maximum(idx.min(1) - margin, 0)
    hi = np.minimum(idx.max(1) + margin + 1, np.array(a.shape))
    sl = tuple(slice(int(lo[i]), int(hi[i])) for i in range(3))
    return a[sl], b[sl]


def _surface_distance(a: np.ndarray, b: np.ndarray, spacing_zyx):
    a = a > 0; b = b > 0
    if not a.any() or not b.any():
        return float("nan"), float("nan")
    a, b = _crop_to_union(a, b)
    surf_a = a ^ binary_erosion(a)
    surf_b = b ^ binary_erosion(b)
    dt_b = distance_transform_edt(~b, sampling=spacing_zyx)
    dt_a = distance_transform_edt(~a, sampling=spacing_zyx)
    d_ab = dt_b[surf_a]; d_ba = dt_a[surf_b]
    both = np.concatenate([d_ab, d_ba])
    return float(both.mean()), float(both.max())


def roundtrip_metrics(orig: np.ndarray, back: np.ndarray, spacing_zyx) -> dict[str, float]:
    a = orig > 0; b = back > 0
    inter = int((a & b).sum()); va = int(a.sum()); vb = int(b.sum())
    dice = 2 * inter / (va + vb) if (va + vb) else float("nan")
    msd, hd = _surface_distance(a, b, spacing_zyx)
    vox = float(np.prod(spacing_zyx))
    return {"dice": round(dice, 4),
            "mean_surface_dist_mm": round(msd, 3),
            "hausdorff_mm": round(hd, 3),
            "vol_orig_mm3": round(va * vox, 1),
            "vol_back_mm3": round(vb * vox, 1),
            "vol_change_pct": round(100 * (vb - va) / va, 2) if va else float("nan")}


# ---------------------------------------------------------------------------
# VTP írás (RAS, hogy Slicerben a CT-re illeszkedjen)
# ---------------------------------------------------------------------------
def write_centerline_vtp(points_lps: np.ndarray, out_path: Path) -> None:
    ras = points_lps.copy()
    ras[:, 0] *= -1; ras[:, 1] *= -1                     # LPS → RAS
    n = len(ras)
    pts = " ".join(f"{p[0]:.4f} {p[1]:.4f} {p[2]:.4f}" for p in ras)
    conn = " ".join(str(i) for i in range(n))
    xml = f'''<?xml version="1.0"?>
<VTKFile type="PolyData" version="0.1" byte_order="LittleEndian">
 <PolyData>
  <Piece NumberOfPoints="{n}" NumberOfVerts="0" NumberOfLines="1" NumberOfStrips="0" NumberOfPolys="0">
   <Points>
    <DataArray type="Float32" NumberOfComponents="3" format="ascii">{pts}</DataArray>
   </Points>
   <Lines>
    <DataArray type="Int64" Name="connectivity" format="ascii">{conn}</DataArray>
    <DataArray type="Int64" Name="offsets" format="ascii">{n}</DataArray>
   </Lines>
  </Piece>
 </PolyData>
</VTKFile>
'''
    out_path.write_text(xml, encoding="utf-8")
