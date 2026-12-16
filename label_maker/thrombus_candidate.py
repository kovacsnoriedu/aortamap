"""Automatikus thrombus-JELOLT (nem ground truth!) az Aortic-AAE `noncalcified` predikciobol — Qt-mentes, headless tesztelheto logika.

    thrombus_candidate = AAE_noncalcified  ∩  current_wall_region  ∩  NOT lumen

* current_wall_region = a labeler JELENLEGI maszkjaban a `wall` (2-es) osztaly; lumen = 1-es osztaly. (A lumen/fal maszkot sosem modositjuk.)
* INVARIANS: a jelolt SOHA nem lóghat ki a jelenlegi fal-regiobol (és nem fed lument) — a kimenet vegen kikényszerítve + ellenorizve.
* Szelet-szintu kapu (NEM minden szeleten, ahol van AAE-`noncalcified`): ha az AAE-regio hatara kb. egybeesik a lumen hatarával
  (a lumenen kivuli, falon belüli AAE-terulet kicsi), azon a szeleten NINCS thrombus. Kuszobok KONFIGURALHATOK (ThrombusParams), nem beegetettek:
    min_abs_area_mm2        minimalis abszolut (lumenen kivuli) eltero terulet
    min_rel_area            minimalis relativ terulet-kulonbseg a lumen teruletehez kepest (0.10 = 10 %)
    min_component_area_mm2  opcionalis: szeleten beluli osszefuggo komponens minimalis merete (2D)
    min_thickness_mm        opcionalis: vekony (peremgyuru-szeru) strukturak eltavolitasa nyitassal (a hatar-eltolodas ellen)
    min_component_voxels_3d opcionalis: 3D osszefuggo komponens minimalis merete (voxel)
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

LUMEN, WALL = 1, 2
DEFAULT_PIXEL_MM = 120.0 / 256.0  # a labeler racsa: 120 mm FOV / 256 px = 0.46875 mm/px


@dataclass
class ThrombusParams:
    min_abs_area_mm2: float = 40.0
    min_rel_area: float = 0.15
    min_component_area_mm2: float = 20.0
    min_thickness_mm: float = 1.0  # (hangolva a kezi referenciara: 2.0 -> 1.0)
    min_component_voxels_3d: int = 0
    pixel_mm: float = DEFAULT_PIXEL_MM
    slice_step_mm: float = 0.5  # z-lepeskoz (terfogat-jelenteshez es a z-szabalyokhoz)
    # ---- morfologiai / topologiai utofeldolgozas (refine) — minden szabaly 0-val kikapcsolhato ----
    refine: bool = True  # False = az eredeti (nyers, kapu utani) jelolt
    outer_shell_mm: float = (
        1.5  # a kulso hatar menti fix vekony sav, ami MINDIG fal marad (a thrombus nem erhet ki a kulso hatarig)
    )
    close_mm: float = 5.0  # szelet-szintu zaras (kis rések összezárása), lemez-sugar ~ close_mm  (hangolva: 1.0 -> 5.0)
    max_hole_area_mm2: float = 100.0  # a jeloltben levo, ennel kisebb (lumenen kivuli) lyukak kitoltese
    z_gap_mm: float = (
        4.0  # ennyi z-hezagot (ill. kisebbet) athidal a jelolt (szeletek kozotti konzisztencia)  (hangolva: 2.0 -> 4.0)
    )
    min_z_extent_mm: float = (
        3.0  # a 3D komponens z-kiterjedese legalabb ennyi (egy-ket szeleten felbukkano jelenseg torlese)
    )
    min_component_volume_ml: float = 0.5  # kis izolalt 3D komponensek eltavolitasa
    keep_fraction_of_largest: float = (
        0.05  # a legnagyobb komponens ennyi hanyadanal kisebb komponensek elhagyasa (0 = ki)
    )

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ThrombusParams":
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)

    @classmethod
    def from_json(cls, path: Path) -> "ThrombusParams":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def save_json(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=1), encoding="utf-8")


DEFAULT_PARAMS_PATH = Path(__file__).with_name("thrombus_params.json")  # fejlesztoi hely (a kod mellett)


def _app_dir() -> Path:
    """A program mappaja: lefagyasztott (PyInstaller) exe-nal az exe mappaja, kulonben a kod mappaja. Nincs abszolut ut."""
    import sys

    return Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent


def params_search_paths() -> list:
    """A thrombus_params.json keresesi sorrendje: env LABELMAKER_THROMBUS_PARAMS ; <app>/config ; <app>/../config ; <app> ; a kod mappaja."""
    import os

    app = _app_dir()
    out = []
    env = os.environ.get("LABELMAKER_THROMBUS_PARAMS")
    if env:
        out.append(Path(env))
    out += [
        app / "config" / "thrombus_params.json",
        app.parent / "config" / "thrombus_params.json",
        app / "thrombus_params.json",
        Path(__file__).resolve().parent / "thrombus_params.json",
    ]
    return out


def load_default_params() -> "ThrombusParams":
    try:
        for pth in params_search_paths():
            if pth.exists():
                return ThrombusParams.from_json(pth)
    except Exception as exc:  # serult fajl: beepitett alapertekek, ne torjuk meg a labelert
        print(f"[thrombus] a parameter-fajl nem olvashato ({exc}); beepitett alapertekek")
    return ThrombusParams()


def _disk(radius_px: int) -> np.ndarray:
    r = max(int(radius_px), 0)
    yy, xx = np.ogrid[-r : r + 1, -r : r + 1]
    return (xx * xx + yy * yy) <= r * r


def region_masks(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(wall_region, lumen) logikai [Z,H,W] — a jelenlegi maszkbol."""
    return labels == WALL, labels == LUMEN


def inner_region(labels: np.ndarray, p: "ThrombusParams") -> np.ndarray:
    """A thrombus-re engedelyezett terulet: fal-regio, a KULSO hatar menti `outer_shell_mm` vastag savot kihagyva (az a sav marad fal).
    A kulso hatar = a (lumen ∪ fal) kitoltott alakzat pereme (label 0-val szomszedos); a lumen oldali (belso) hatar nem erintett."""
    wall = labels == WALL
    if not p.refine or p.outer_shell_mm <= 0:
        return wall
    out = np.zeros(wall.shape, bool)
    lim = float(p.outer_shell_mm) / float(p.pixel_mm)
    for z in range(wall.shape[0]):
        if not wall[z].any():
            continue
        vessel = ndi.binary_fill_holes(wall[z] | (labels[z] == LUMEN))
        dist = ndi.distance_transform_edt(vessel)
        out[z] = wall[z] & (dist > lim)
    return out


def _fill_small_holes(m: np.ndarray, allowed: np.ndarray, lumen: np.ndarray, max_px: float) -> tuple[np.ndarray, int]:
    """2D: a `m`-en belüli lyukak kitoltese, ha a lyuk lumenen kivuli, engedelyezett resze legfeljebb max_px. A lumen sosem toltodik ki."""
    filled = ndi.binary_fill_holes(m)
    holes = filled & ~m
    if not holes.any():
        return m, 0
    lab, n = ndi.label(holes, structure=ndi.generate_binary_structure(2, 1))
    out = m.copy()
    added = 0
    for i, sl in enumerate(ndi.find_objects(lab), start=1):
        comp = lab[sl] == i
        fill = comp & allowed[sl] & ~lumen[sl]
        if fill.any() and fill.sum() <= max_px:
            out[sl] |= fill
            added += int(fill.sum())
    return out, added


def compute_candidate(
    aae_nc: np.ndarray, labels: np.ndarray, params: ThrombusParams | None = None, slices=None
) -> tuple[np.ndarray, dict]:
    """aae_nc: bool/uint8 [Z,H,W] (AAE `noncalcified`, a labeler racson); labels: uint8 [Z,H,W] (1 lumen, 2 fal; a JELENLEGI maszk).
    Visszaad: (cand uint8 [Z,H,W], report). `slices`: opcionalis szeletlista (a tobbi szelet 0). A report szeletenkenti vektorokat tartalmaz.
    p.refine=True: a szelet-szintu lepeseket MINDEN szeleten futtatja (a 3D-s szabalyokhoz kell a kornyezet), a vegen szur `slices`-ra."""
    p = params or ThrombusParams()
    aae = np.asarray(aae_nc) > 0
    assert aae.shape == labels.shape, f"alak-eltérés: AAE {aae.shape} vs maszk {labels.shape}"
    Z = labels.shape[0]
    px2 = float(p.pixel_mm) ** 2
    r_px = int(round(p.min_thickness_mm / 2.0 / p.pixel_mm)) if p.min_thickness_mm > 0 else 0
    disk = _disk(r_px) if r_px >= 1 else None
    min_comp_px = int(np.ceil(p.min_component_area_mm2 / px2)) if p.min_component_area_mm2 > 0 else 0
    refine = bool(p.refine)
    close_r = int(round(p.close_mm / p.pixel_mm)) if (refine and p.close_mm > 0) else 0
    close_disk = _disk(close_r) if close_r >= 1 else None
    max_hole_px = p.max_hole_area_mm2 / px2 if (refine and p.max_hole_area_mm2 > 0) else 0.0
    want = None if slices is None else {int(z) for z in slices}
    zs = range(Z) if (slices is None or refine) else sorted(want)
    allowed_vol = inner_region(labels, p)  # refine=False: maga a fal-regio
    cand = np.zeros(labels.shape, np.uint8)
    rep = {
        k: np.zeros(Z, np.float32)
        for k in (
            "lumen_area_mm2",
            "aae_nc_total_mm2",
            "raw_in_wall_mm2",
            "raw_in_inner_mm2",
            "after_filters_mm2",
            "kept_area_mm2",
        )
    }
    rep["kept"] = np.zeros(Z, bool)
    rep["reason"] = np.array([""] * Z, dtype=object)
    st = ndi.generate_binary_structure(2, 1)
    holes_filled_px = 0
    for z in zs:
        L = labels[z]
        wall = L == WALL
        lumen = L == LUMEN
        a = aae[z]
        rep["lumen_area_mm2"][z] = lumen.sum() * px2
        rep["aae_nc_total_mm2"][z] = a.sum() * px2
        if not (wall.any() and a.any()):
            rep["reason"][z] = "no_wall_or_no_aae"
            continue
        raw_w = a & wall & ~lumen
        rep["raw_in_wall_mm2"][z] = raw_w.sum() * px2
        allowed = allowed_vol[z]
        raw = a & allowed & ~lumen  # a keplet: AAE ∩ (fal belso resze) ∩ NOT lumen (a kimenet MINDIG ennek reszhalmaza)
        rep["raw_in_inner_mm2"][z] = raw.sum() * px2
        if not raw.any():
            rep["reason"][z] = "aae_edge_matches_lumen" if not raw_w.any() else "only_outer_shell"
            continue
        m = raw
        if disk is not None:
            m = ndi.binary_opening(m, structure=disk) & raw
        if min_comp_px > 0 and m.any():
            lab, n = ndi.label(m, structure=st)
            if n:
                sizes = ndi.sum(m, lab, index=np.arange(1, n + 1))
                m = np.isin(lab, 1 + np.where(sizes >= min_comp_px)[0])
        if refine and m.any():
            if close_disk is not None:
                m = m | (
                    ndi.binary_closing(np.pad(m, close_r + 1), structure=close_disk)[
                        close_r + 1 : -(close_r + 1), close_r + 1 : -(close_r + 1)
                    ]
                    & allowed
                    & ~lumen
                )
            if max_hole_px > 0:
                m, nadd = _fill_small_holes(m, allowed, lumen, max_hole_px)
                holes_filled_px += nadd
        rep["after_filters_mm2"][z] = m.sum() * px2
        a_diff = rep["after_filters_mm2"][z]
        a_lum = rep["lumen_area_mm2"][z]
        if a_diff < p.min_abs_area_mm2:
            rep["reason"][z] = "below_min_abs_area"
            continue
        if a_lum > 0 and a_diff < p.min_rel_area * a_lum:
            rep["reason"][z] = "below_min_rel_area"
            continue
        cand[z] = m.astype(np.uint8)
        rep["kept"][z] = True
        rep["kept_area_mm2"][z] = a_diff
        rep["reason"][z] = "kept"
    if p.min_component_voxels_3d > 0 and cand.any():
        lab, n = ndi.label(cand > 0, structure=ndi.generate_binary_structure(3, 3))
        if n:
            sizes = ndi.sum(cand > 0, lab, index=np.arange(1, n + 1))
            keep_ids = 1 + np.where(sizes >= p.min_component_voxels_3d)[0]
            cand = (np.isin(lab, keep_ids)).astype(np.uint8)
            for z in zs:
                rep["kept"][z] = bool(cand[z].any())
                rep["kept_area_mm2"][z] = cand[z].sum() * px2
                if not rep["kept"][z] and rep["reason"][z] == "kept":
                    rep["reason"][z] = "below_min_3d_component"
    rep["refine_stats"] = {}
    if refine and cand.any():
        before_ml = float(cand.sum() * px2 * p.slice_step_mm * 1e-3)
        before_kept = cand.reshape(Z, -1).any(1)
        cand = _refine_3d(cand, labels, allowed_vol, p, rep, px2)
        # a z-hezag-athidalas / kozbenso szurok utan a lyukakat meg egyszer kitoltjuk (csak a lumenen kivuli, fal-belso resz)
        if max_hole_px > 0:
            lum3 = labels == LUMEN
            for z in np.where(cand.reshape(Z, -1).any(1))[0]:
                m, nadd = _fill_small_holes(cand[z] > 0, allowed_vol[z], lum3[z], max_hole_px)
                holes_filled_px += nadd
                cand[z] = m.astype(np.uint8)
        after_kept = cand.reshape(Z, -1).any(1)
        for z in range(Z):
            if after_kept[z] and not before_kept[z]:
                rep["reason"][z] = "z_bridged"
            elif before_kept[z] and not after_kept[z]:
                rep["reason"][z] = "removed_by_3d_rules"
        rep["refine_stats"].update(volume_before_refine_ml=before_ml, holes_filled_mm2=float(holes_filled_px * px2))
    if want is not None:  # csak a kert szeletek maradnak
        keep = np.zeros(Z, bool)
        keep[sorted(want)] = True
        cand[~keep] = 0
    enforce_invariant(cand, labels)
    if refine:
        bad_shell = (cand > 0) & ~allowed_vol
        if bad_shell.any():
            raise AssertionError(f"INVARIANS SERULT: {int(bad_shell.sum())} thrombus-voxel a kulso fal-savban")
    for z in range(Z):
        rep["kept"][z] = bool(cand[z].any())
        rep["kept_area_mm2"][z] = cand[z].sum() * px2
    rep["params"] = p.to_dict()
    rep["n_slices_kept"] = int(rep["kept"].sum())
    rep["volume_ml"] = float(cand.sum() * px2 * p.slice_step_mm * 1e-3)
    return cand, rep


def _refine_3d(
    cand: np.ndarray, labels: np.ndarray, allowed_vol: np.ndarray, p: "ThrombusParams", rep: dict, px2: float
) -> np.ndarray:
    """Szeletek kozotti konzisztencia + kis izolalt komponensek eltavolitasa (3D). Csak torol, ill. a (fal-belso ∖ lumen) reszen belul tolt ki."""
    Z = cand.shape[0]
    vox_ml = px2 * p.slice_step_mm * 1e-3
    c = cand > 0
    st = {}
    # (1) z-hezag athidalas: z-iranyu zaras (csak ott tolt, ahol MINDKET oldalon van thrombus ugyanazon a pixelen), a (fal-belso ∖ lumen) reszre vagva
    g = int(round(p.z_gap_mm / p.slice_step_mm)) if p.z_gap_mm > 0 else 0
    if g >= 1:
        r = int(np.ceil(g / 2.0))
        pad = 2 * r
        cp = np.pad(c, ((pad, pad), (0, 0), (0, 0)))
        cl = ndi.binary_closing(cp, structure=np.ones((2 * r + 1, 1, 1), bool))[pad:-pad]
        bridged = cl & ~c & allowed_vol & ~(labels == LUMEN)
        st["z_bridged_voxels"] = int(bridged.sum())
        c = c | bridged
    # (2) 3D komponensek: terfogat, z-kiterjedes, a legnagyobbhoz viszonyitott meret
    lab, n = ndi.label(c, structure=ndi.generate_binary_structure(3, 3))
    removed = []
    if n:
        sizes = np.asarray(ndi.sum(c, lab, index=np.arange(1, n + 1)), dtype=np.float64)
        objs = ndi.find_objects(lab)
        largest = sizes.max()
        min_z = int(np.ceil(p.min_z_extent_mm / p.slice_step_mm)) if p.min_z_extent_mm > 0 else 0
        keep_ids = []
        for i in range(n):
            zext = objs[i][0].stop - objs[i][0].start
            vol = sizes[i] * vox_ml
            why = None
            if p.min_component_volume_ml > 0 and vol < p.min_component_volume_ml:
                why = "kis terfogat"
            elif min_z and zext < min_z:
                why = "rovid z-kiterjedes"
            elif p.keep_fraction_of_largest > 0 and sizes[i] < p.keep_fraction_of_largest * largest:
                why = "a fo komponenshez kepest kicsi"
            if why is None:
                keep_ids.append(i + 1)
            else:
                removed.append(
                    {
                        "volume_ml": round(float(vol), 3),
                        "z0": int(objs[i][0].start),
                        "z1": int(objs[i][0].stop - 1),
                        "reason": why,
                    }
                )
        c = np.isin(lab, keep_ids) if keep_ids else np.zeros_like(c)
    st["n_components_kept"] = int(n - len(removed))
    st["components_removed"] = removed
    st["volume_removed_components_ml"] = float(sum(r_["volume_ml"] for r_ in removed))
    rep["refine_stats"].update(st)
    return c.astype(np.uint8)


def lumen_report(labels: np.ndarray) -> dict:
    """A lumen 3D-osszefuggosege (26-szomszedsag). A thrombus-utofeldolgozas a lument SOHA nem irja: a `labels` valtozatlan (hash-sel ellenorizheto)."""
    lum = labels == LUMEN
    lab, n = ndi.label(lum, structure=ndi.generate_binary_structure(3, 3))
    sizes = np.asarray(ndi.sum(lum, lab, index=np.arange(1, n + 1)), dtype=np.int64) if n else np.zeros(0, np.int64)
    return {
        "n_components": int(n),
        "largest_fraction": float(sizes.max() / sizes.sum()) if n else 0.0,
        "voxels": int(lum.sum()),
    }


def enforce_invariant(cand: np.ndarray, labels: np.ndarray) -> None:
    """A thrombus nem lóghat ki a fal-regiobol es nem fed lument. Ellenorzes (hiba, ha serul) — a compute_candidate a vegen mindig hivja."""
    bad = (cand > 0) & ~(labels == WALL)
    if bad.any():
        raise AssertionError(f"INVARIANS SERULT: {int(bad.sum())} thrombus-voxel a fal-región kívül / lumenben")


def clip_to_wall(thrombus: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Hatékony thrombus = nyers réteg ∩ a JELENLEGI fal-régió (ha a fal utólag változik, a thrombus automatikusan követi/levágódik)."""
    return ((thrombus > 0) & (labels == WALL)).astype(np.uint8)


# ---------------- perzisztencia (a labeler session mellett; a meglevo maszk-fajlokat nem irja felul) ----------------
THROMBUS_NAME = "thrombus_mask.npy"
THROMBUS_META = "thrombus_meta.json"


def save_layer(session_dir: Path, thrombus: np.ndarray, extra_meta: dict | None = None) -> None:
    session_dir = Path(session_dir)
    session_dir.mkdir(parents=True, exist_ok=True)
    tmp = session_dir / (THROMBUS_NAME + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, (thrombus > 0).astype(np.uint8))
    tmp.replace(session_dir / THROMBUS_NAME)
    if extra_meta is not None:
        (session_dir / THROMBUS_META).write_text(json.dumps(extra_meta, indent=1, default=str), encoding="utf-8")


def load_layer(session_dir: Path, shape) -> np.ndarray | None:
    p = Path(session_dir) / THROMBUS_NAME
    if not p.exists():
        return None
    arr = np.load(p, allow_pickle=False)
    return (arr > 0).astype(np.uint8) if tuple(arr.shape) == tuple(shape) else None


# ---------------- AAE-elozetes (prior) keresese / betoltese ----------------
AAE_NAME = "aae_labels.npy"  # [Z,H,W] uint8: 0 bg, 1 blood, 2 calcified, 3 noncalcified — a labeler racsan
AAE_META = "aae_meta.json"


def find_aae_dir(image_path: Path | None) -> Path | None:
    """Keresesi sorrend: <image_dir>/prelabel/aae_labels.npy (a beteg mappaja, kiadas) ; <image_dir>/aae_labels.npy ; env LABELMAKER_AAE_ROOT/<case>/ (opcionalis, fejlesztoi)"""
    import os

    cands: list[Path] = []
    if image_path is not None:
        cands.append(Path(image_path).parent / "prelabel")
        cands.append(Path(image_path).parent)
        case = Path(image_path).parent.name
        env = os.environ.get("LABELMAKER_AAE_ROOT")
        if env:
            cands.append(Path(env) / case)
    for d in cands:
        if (d / AAE_NAME).exists():
            return d
    return None


def load_aae(aae_dir: Path, image_shape) -> tuple[np.ndarray, dict]:
    arr = np.load(Path(aae_dir) / AAE_NAME, allow_pickle=False)
    if tuple(arr.shape) != tuple(image_shape):
        raise ValueError(f"az AAE-térkép alakja {arr.shape} != a kép alakja {tuple(image_shape)}")
    meta = {}
    mp = Path(aae_dir) / AAE_META
    if mp.exists():
        meta = json.loads(mp.read_text(encoding="utf-8"))
    return arr.astype(np.uint8), meta
