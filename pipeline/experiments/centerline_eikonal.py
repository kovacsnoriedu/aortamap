"""Saját Eikonal-alapú középvonal-kinyerés lumenmaszkból (a dolgozat 4.3.1 alfejezete).

Az algoritmus maga a ``longitudinal_app/clx.py`` modulban van (``eikonal``, ``trace_gradient``,
``centerline_eikonal``); ez a szkript a dolgozatban leírt beállításokkal futtatja: 1 mm-es izotróp
rács, automatikus végpontok, sigma = 6 mm Gauss-simítás, 1 mm-es újramintavételezés.

Használat::

    python centerline_eikonal.py --ct ct.nii.gz --mask lumen.nii.gz --out eikonal.npy
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "longitudinal_app"))
import clx  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Eikonal-alapú középvonal-kinyerés.")
    parser.add_argument("--ct", type=Path, required=True)
    parser.add_argument("--mask", type=Path, required=True, help="finomított lumenmaszk (NIfTI)")
    parser.add_argument("--out", type=Path, required=True, help="középvonalpontok, LPS mm (.npy)")
    args = parser.parse_args()

    ct = sitk.ReadImage(str(args.ct))
    mask = sitk.GetArrayFromImage(sitk.ReadImage(str(args.mask))) > 0
    ct_iso, mask_iso = clx.to_iso(ct, mask, 25.0, 1.0)

    raw, _ = clx.centerline_eikonal(mask_iso, ct_iso, sigma_mm=3.0)
    centerline = clx.finalize(raw, 6.0, 1.0)

    np.save(args.out, centerline)
    print(f"Kész: {args.out} ({len(centerline)} pont, {clx.arclen(centerline)[-1]:.1f} mm)")


if __name__ == "__main__":
    main()
