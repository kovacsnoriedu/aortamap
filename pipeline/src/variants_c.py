"""Lumenfinomítás relatív intenzitásszűréssel (a dolgozat 4.2 alfejezete, 4.1. lista).

Bemenet:
  * a CT-térfogat (HU);
  * A0: az 1. lépés (előtisztítás és adaptív régiónövesztés) maszkja, amelyet a
    ``lumen_refinement.refine_lumen_3d`` állít elő ``relative_intensity_filter: false`` beállítással.

Lépések:
  2. Szeletenként megkeressük a kontrasztos lumen magját a maszk világos tartományán belül, és a
     mag medián HU-értékéből (c_z) alsó küszöböt számítunk: T_z = max(c_z - 180, 0,55 c_z).
  3. Térbeli utótisztítás: legnagyobb 3D komponens, szeletenkénti méretszűrés és lyukkitöltés,
     majd ismét a legnagyobb 3D komponens.

A ``run_pipeline.py`` lumenlépése ezt a modult hívja az 1. lépés után.

Használat::

    python -m src.variants_c --ct ct.nii.gz --mask a0.nii.gz --out lumen.nii.gz
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy.ndimage import binary_fill_holes, distance_transform_edt
from scipy.ndimage import label as label_nd
from skimage.measure import label as label_2d

MARGIN_HU = 180.0  # ennyivel lehet a küszöb a lumenmag alatt
REL_FLOOR = 0.55  # a küszöb legalább a mag-medián ekkora hányada
CORE_RADIUS_PX = 4  # a lumenmagot mintázó korong sugara
BRIGHT_PERCENTILE = 80  # a maszk legfényesebb 20 %-a adja a referenciaértéket
BRIGHT_FRACTION = 0.5  # világos tartomány: HU >= 0,5 x referenciaérték
MIN_COMPONENT_PX = 15  # ennél kisebb szeletszintű komponens zajnak számít
REL_COMPONENT = 0.10  # a szelet legnagyobb komponenséhez viszonyított minimális méret


def lumen_core_medians(mask: np.ndarray, ct: np.ndarray, core_radius: int = CORE_RADIUS_PX) -> np.ndarray:
    """Szeletenként a lumenmag medián HU-értéke (NaN, ha a szelet nem értékelhető)."""
    height, width = mask.shape[1:]
    yy, xx = np.ogrid[:height, :width]
    medians = np.full(mask.shape[0], np.nan)
    for z in range(mask.shape[0]):
        m = mask[z]
        values = ct[z][m]
        if values.size < 50:
            continue
        t80 = np.percentile(values, BRIGHT_PERCENTILE)
        top = float(np.median(values[values >= t80]))
        bright = m & (ct[z] >= BRIGHT_FRACTION * top)
        if bright.sum() < 20:
            medians[z] = top
            continue
        # A mag középpontja a világos tartományba írható legnagyobb kör középpontja.
        distance = distance_transform_edt(bright)
        cy, cx = np.unravel_index(int(np.argmax(distance)), distance.shape)
        core = bright & ((yy - cy) ** 2 + (xx - cx) ** 2 <= core_radius**2)
        medians[z] = float(np.median(ct[z][core])) if core.sum() >= 5 else top
    return medians


def intensity_floors(medians: np.ndarray, margin: float = MARGIN_HU, rel: float = REL_FLOOR) -> np.ndarray:
    """Alsó intenzitásküszöb szeletenként; a hiányzó értékeket a globális medián pótolja."""
    fallback = float(np.nanmedian(medians)) if np.isfinite(medians).any() else 0.0
    core = np.where(np.isfinite(medians), medians, fallback)
    return np.maximum(core - margin, core * rel)


def largest_component_3d(mask: np.ndarray) -> np.ndarray:
    """A legnagyobb, 26-szomszédság szerint összefüggő komponens."""
    labels, count = label_nd(mask, structure=np.ones((3, 3, 3)))
    if count == 0:
        return mask
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return labels == int(np.argmax(sizes))


def filter_slice_components(mask: np.ndarray) -> np.ndarray:
    """Szeletenként megtartja a jelentős komponenseket, és kitölti a lyukaikat."""
    out = np.zeros_like(mask)
    for z in range(mask.shape[0]):
        if not mask[z].any():
            continue
        labels = label_2d(mask[z])
        sizes = np.bincount(labels.ravel())
        largest = int(sizes[1:].max())
        for index in range(1, labels.max() + 1):
            if sizes[index] >= MIN_COMPONENT_PX and sizes[index] >= REL_COMPONENT * largest:
                out[z] |= binary_fill_holes(labels == index)
    return out


def refine_lumen(a0: np.ndarray, ct: np.ndarray) -> np.ndarray:
    """A 2. és 3. lépés az 1. lépésben kapott ``a0`` maszkon."""
    a0 = a0.astype(bool)
    floors = intensity_floors(lumen_core_medians(a0, ct))
    bright = a0 & (ct >= floors[:, None, None])
    c1 = largest_component_3d(bright)
    return largest_component_3d(filter_slice_components(c1))


def main() -> None:
    parser = argparse.ArgumentParser(description="Lumenfinomítás relatív intenzitásszűréssel.")
    parser.add_argument("--ct", type=Path, required=True, help="CT NIfTI (HU)")
    parser.add_argument("--mask", type=Path, required=True, help="az 1. lépés maszkja (NIfTI)")
    parser.add_argument("--out", type=Path, required=True, help="finomított lumenmaszk (NIfTI)")
    args = parser.parse_args()

    ct_image = sitk.ReadImage(str(args.ct))
    mask = sitk.GetArrayFromImage(sitk.ReadImage(str(args.mask))) > 0
    result = refine_lumen(mask, sitk.GetArrayFromImage(ct_image))

    out_image = sitk.GetImageFromArray(result.astype(np.uint8))
    out_image.CopyInformation(ct_image)
    sitk.WriteImage(out_image, str(args.out))
    print(f"Kész: {args.out} ({int(result.sum())} voxel)")


if __name__ == "__main__":
    main()
