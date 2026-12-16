"""M1 tesztek: geometria megőrzése és a segédfüggvények helyessége.

Szintetikus SimpleITK képekkel dolgozik — nem igényel valódi DICOM-ot.
Futtatás:  python -m pytest tests/  (vagy) python tests/test_dicom_io.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src import dicom_io, utils  # noqa: E402


def _synthetic_image(shape=(8, 16, 16), spacing=(0.35, 0.35, 0.5), origin=(1.0, 2.0, 3.0)):
    arr = np.zeros(shape, dtype=np.int16)
    arr[3:6, 4:12, 4:12] = 300  # egy "aorta-szerű" fényes blokk
    img = sitk.GetImageFromArray(arr)
    img.SetSpacing(spacing)
    img.SetOrigin(origin)
    return img


def test_nifti_roundtrip_preserves_geometry(tmp_path: Path):
    img = _synthetic_image()
    out = tmp_path / "ct.nii.gz"
    dicom_io.save_nifti(img, out, overwrite=True)
    reloaded = sitk.ReadImage(str(out))

    ok, problems = utils.geometries_match(img, reloaded)
    assert ok, f"Geometria elveszett: {problems}"
    assert np.array_equal(sitk.GetArrayFromImage(img), sitk.GetArrayFromImage(reloaded))


def test_save_nifti_refuses_overwrite(tmp_path: Path):
    img = _synthetic_image()
    out = tmp_path / "ct.nii.gz"
    dicom_io.save_nifti(img, out, overwrite=True)
    try:
        dicom_io.save_nifti(img, out, overwrite=False)
    except FileExistsError:
        pass
    else:
        raise AssertionError("Nem dobott FileExistsError-t felülíráskor.")


def test_geometry_mismatch_detected():
    a = _synthetic_image(spacing=(0.35, 0.35, 0.5))
    b = _synthetic_image(spacing=(0.40, 0.40, 0.5))
    ok, problems = utils.geometries_match(a, b)
    assert not ok and any("spacing" in p for p in problems)


def test_clamp_hu_window_stays_in_hu():
    img = _synthetic_image()
    clamped = dicom_io.clamp_hu_window(img, window=944, level=268)  # [-204, 740]
    arr = sitk.GetArrayFromImage(clamped)
    assert arr.min() >= -204 - 1e-3
    assert arr.max() <= 740 + 1e-3
    # geometria változatlan
    ok, _ = utils.geometries_match(img, clamped)
    assert ok


def test_copy_geometry_sets_metadata():
    ref = _synthetic_image(spacing=(0.35, 0.35, 0.5), origin=(1.0, 2.0, 3.0))
    target = sitk.GetImageFromArray(np.zeros((8, 16, 16), dtype=np.uint8))
    utils.copy_geometry(ref, target)
    ok, problems = utils.geometries_match(ref, target)
    assert ok, problems


def test_has_nan_or_inf():
    arr = np.zeros((4, 4, 4), dtype=np.float32)
    arr[0, 0, 0] = np.inf
    img = sitk.GetImageFromArray(arr)
    assert utils.has_nan_or_inf(img)


if __name__ == "__main__":
    # Egyszerű, pytest nélküli futtatás.
    import tempfile

    no_tmp = [
        test_geometry_mismatch_detected,
        test_clamp_hu_window_stays_in_hu,
        test_copy_geometry_sets_metadata,
        test_has_nan_or_inf,
    ]
    with_tmp = [
        test_nifti_roundtrip_preserves_geometry,
        test_save_nifti_refuses_overwrite,
    ]
    for fn in no_tmp:
        fn()
        print(f"OK: {fn.__name__}")
    for fn in with_tmp:
        with tempfile.TemporaryDirectory() as d:
            fn(Path(d))
        print(f"OK: {fn.__name__}")
    print("\nMind lefutott.")
