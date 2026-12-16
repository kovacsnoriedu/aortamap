"""Native visszavetites: a MODELL-racs (256, FOV120) straightened predikciot a mentett straightening-transzformacioval
az EREDETI (native) CT koordinatarendszerebe vetiti. A `src.unfolding` GEOMETRIAI transzformaciojat hasznalja
(nem egyszeru resample): `coords_phys_lps` (straightened voxel -> native LPS) + `backproject_mask`.

Koordinatarendszerek:
  - model-racs:   256x256, in-plane 0.46875 mm/px, a straightened CT kozponti FOV120 mm-e (crop+resize).
  - straightened: 281x281, 0.5 mm/px, z = ivhossz mm a centerline menten (a mentett transzformacio racsa).
  - native (LPS): az eredeti CT fizikai tere (mm), a coords_phys_lps ide kepez.

A transzformacio a `.../unfolded_edit*/straighten_transform.npz`-ben van (a final_dataset_edited NEM tartalmazza),
a helyes almappa a szeletszam-egyezes alapjan valaszthato (validalva: CT round-trip MAE ~ 0.001 HU).
"""
from __future__ import annotations
import glob, sys
from pathlib import Path
import numpy as np
import SimpleITK as sitk

PIPE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPE))
from src import unfolding as U  # noqa: E402

BATCH = PIPE / "outputs/vszek_batch/2026-08-04_uj_betegek"
# final_dataset_edited mappa -> vszek_batch forras (a run_edited_pipeline STUDIES alapjan)
SRCMAP = {
    "P01_kezeles_elott": "P01_ELOTT", "P01_kezeles_utan": "P01_UTAN",
    "P02_kezeles_elott": "P02_ELOTT", "P02_kezeles_utan": "P02_UTAN",
}


def find_transform(case_name: str, Z: int):
    """A case-hez tartozo straighten_transform.npz (a coords szeletszama == a final straightened Z). Vissza: (path, npz)."""
    src = SRCMAP.get(case_name)
    if src is None:
        raise KeyError(f"Nincs vszek_batch forras-terkep ehhez: {case_name}")
    cand = sorted(glob.glob(str(BATCH / src / "**/straighten_transform.npz"), recursive=True))
    for f in cand:
        z = np.load(f)["coords_phys_lps"].shape[0]
        if z == Z:
            return f, np.load(f)
    raise FileNotFoundError(f"Nincs szeletszam-egyezo ({Z}) transform itt: {BATCH/src}  (jeloltek: {cand})")


def model_grid_to_straight(vol256: np.ndarray, straight_hw: int, cfg: dict, order: int = 0) -> np.ndarray:
    """[L,256,256] modell-racs -> [L,straight_hw,straight_hw] (281) a straightened racson, a load_from_nifti crop INVERZE:
    resize 256->(FOV/orig_sp) px, majd a kozeppontba helyezes. orig in-plane spacing = 0.5 mm (a straightened CT-e)."""
    from skimage.transform import resize
    fov = float(cfg["crop_fov_mm"]); orig_sp = 0.5
    rh = int(round(fov / orig_sp / 2)); side = 2 * rh                # 120px kbf -> 240
    c = straight_hw // 2; lo, hi = c - rh, c + rh
    L = vol256.shape[0]; out = np.zeros((L, straight_hw, straight_hw), vol256.dtype)
    for l in range(L):
        r = resize(vol256[l], (side, side), order=order, mode="edge", anti_aliasing=False, preserve_range=True)
        out[l, lo:hi, lo:hi] = r.astype(vol256.dtype)
    return out


def backproject_labels(label256: np.ndarray, coords_phys, original_ct: sitk.Image, cfg: dict, classes=(1, 2)):
    """A modell-racs cimkekotetet native maszkokra vetiti osztalyonkent. Vissza: {cls: native_uint8_array}, straight281 dict."""
    H = coords_phys.shape[1]
    lab281 = model_grid_to_straight(label256, H, cfg, order=0)
    native = {}; straight = {}
    for c in classes:
        m281 = (lab281 == c).astype(np.uint8)
        native[c] = U.backproject_mask(m281, coords_phys, original_ct)   # native CT tomb (0/1)
        straight[c] = m281
    return native, straight, lab281


def roundtrip_qc(straight_mask281: np.ndarray, native_mask: np.ndarray, coords_phys, original_ct: sitk.Image):
    """straightened -> native -> straightened round-trip huseg. Vissza: dict(dice, msd_mm, hd_mm, vox-arany)."""
    nat_img = sitk.GetImageFromArray(native_mask.astype(np.uint8)); nat_img.CopyInformation(original_ct)
    back = U.sample_volume(coords_phys, nat_img, order=0) > 0.5        # native -> straightened ujra
    a = straight_mask281 > 0; b = back > 0
    inter = int((a & b).sum()); dice = 2 * inter / max(1, a.sum() + b.sum())
    return {"roundtrip_dice": round(float(dice), 4), "straight_px": int(a.sum()), "reproj_px": int(b.sum())}


def native_roundtrip_metrics(orig_native_mask: np.ndarray, back_native_mask: np.ndarray, original_ct: sitk.Image):
    """Ha van native referencia (pl. GT), a kesz U.roundtrip_metrics-et hasznaljuk (Dice/MSD/Hausdorff/terfogat)."""
    sp = original_ct.GetSpacing()
    return U.roundtrip_metrics(orig_native_mask, back_native_mask, (sp[2], sp[1], sp[0]))
