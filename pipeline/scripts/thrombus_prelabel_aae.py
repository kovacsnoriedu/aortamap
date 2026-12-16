"""Aortic-AAE predikció átvetítése a kiegyenesített keresztmetszetekre (a dolgozat 4.5.2 alfejezete).

Az Aortic-AAE előtanított, harmadik féltől származó nnU-Net modell; nem része a repónak. A modellt
a VNC (vagy natív) sorozaton kell futtatni, az eredménye egy NIfTI-címketérkép
(1 = vér, 2 = meszes, 3 = nem meszes szövet). Ez a szkript a predikciót legközelebbi szomszéd
interpolációval a kiegyenesített rácsra mintavételezi. A trombusjelölt további finomítása a
``label_maker/thrombus_candidate.py`` modulban történik.

A rács koordinátafájlja ``[Z, H, W, 3]`` alakú: minden kiegyenesített képpont LPS-pozíciója mm-ben.

Használat::

    python thrombus_prelabel_aae.py --prediction aae_pred.nii.gz --grid coords_lps.npy --out aae_labels.npy

A kimenet nem referenciaadat: kézi ellenőrzést igénylő előjelölés.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import SimpleITK as sitk


def map_to_grid(prediction: sitk.Image, coordinates: np.ndarray) -> np.ndarray:
    """A címketérkép mintavételezése a megadott fizikai pontokban; a képen kívül 0."""
    volume = sitk.GetArrayFromImage(prediction)  # [z, y, x]
    origin = np.array(prediction.GetOrigin())
    spacing = np.array(prediction.GetSpacing())
    direction = np.array(prediction.GetDirection()).reshape(3, 3)

    size_xyz = np.array(volume.shape[::-1])
    labels = np.zeros(coordinates.shape[:3], np.uint8)
    for z in range(coordinates.shape[0]):
        points = np.asarray(coordinates[z]).reshape(-1, 3)
        # Fizikai pont -> voxelindex (x, y, z): a direction mátrix inverze a transzponáltja.
        index = np.rint(((points - origin) @ direction) / spacing).astype(int)
        inside = np.all((index >= 0) & (index < size_xyz), axis=1)
        values = np.zeros(len(points), np.uint8)
        x, y, k = index[inside].T
        values[inside] = volume[k, y, x]
        labels[z] = values.reshape(labels.shape[1:])
    return labels


def main() -> None:
    parser = argparse.ArgumentParser(description="Aortic-AAE predikció átvetítése a kiegyenesített rácsra.")
    parser.add_argument("--prediction", type=Path, required=True, help="AAE-címketérkép (NIfTI)")
    parser.add_argument("--grid", type=Path, required=True, help="rácskoordináták [Z,H,W,3], LPS mm (.npy)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    labels = map_to_grid(sitk.ReadImage(str(args.prediction)), np.load(args.grid, mmap_mode="r"))
    np.save(args.out, labels)
    print(f"Kész: {args.out}; nem meszes szöveti voxelek: {int((labels == 3).sum())}")


if __name__ == "__main__":
    main()
