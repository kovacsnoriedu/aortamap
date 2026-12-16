"""Algoritmus-tesztek szintetikus 2D/3D adatokon (nem igényel valódi DICOM-ot).

Lefedi: üres szelet, több komponens, növekedési zóna korlátozás, lumen–fal
átfedés eltávolítás, output labelértékek, geometria-egyezés, hibás bemenet.

Futtatás:  python -m pytest tests/test_pipeline.py -q
       vagy python tests/test_pipeline.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src import lumen_refinement as lr  # noqa: E402
from src import postprocessing as pp  # noqa: E402
from src import wall_segmentation as ws  # noqa: E402

SPACING = (0.6, 0.6)


def _disk_mask(shape, cy, cx, r):
    yy, xx = np.ogrid[: shape[0], : shape[1]]
    return ((yy - cy) ** 2 + (xx - cx) ** 2) <= r * r


def _synthetic_volume(nz=6, size=64):
    """CT: háttér -50 HU, aorta lumen (300 HU) kör, körülötte fal (60 HU) gyűrű.

    Enyhe zajt adunk, hogy a lumen szórása > 0 legyen (mint valós adatnál),
    így az adaptív küszöb értelmes tartományt ad.
    """
    rng = np.random.default_rng(0)
    ct = np.full((nz, size, size), -50.0, dtype=np.float32)
    raw = np.zeros((nz, size, size), dtype=np.uint8)
    for z in range(nz):
        if z == 0:  # üres szelet marad
            continue
        lumen = _disk_mask((size, size), 32, 32, 8)
        ring = _disk_mask((size, size), 32, 32, 12) & ~lumen
        ct[z][ring] = 60.0
        ct[z][lumen] = 300.0
    ct += rng.normal(0, 8.0, size=ct.shape).astype(np.float32)  # ~8 HU zaj
    for z in range(1, nz):
        raw[z][_disk_mask((size, size), 32, 32, 6)] = 1  # kicsit szűkebb nyers maszk
    return ct, raw


LUMEN_CFG = dict(
    component_strategy="all_valid",
    closing_radius_mm=0.6,
    min_component_size_px=5,
    threshold_mode="adaptive",
    fixed_lower_hu=160,
    fixed_upper_hu=450,
    intensity_std_multiplier_low=2.0,
    intensity_std_multiplier_high=2.0,
    min_lower_threshold_hu=80,
    max_upper_threshold_hu=800,
    constrain_growth=True,
    allowed_growth_radius_mm=1.5,
    fill_holes=True,
)

WALL_CFG = dict(
    method="geometric_annulus",
    wall_thickness_mm=3.0,
    lower_hu=0,
    upper_hu=200,
    gaussian_sigma_px=0.0,
    opening_radius_px=0,
    closing_radius_px=1,
    inner_bridge_radius_px=1,
    subtract_lumen=True,
)


def test_empty_slice_handled():
    ct, raw = _synthetic_volume()
    res = lr.refine_lumen_3d(ct, raw, SPACING, LUMEN_CFG)
    assert res.mask[0].sum() == 0  # üres szelet üres marad
    assert res.mask[3].sum() > 0  # tele szelet nem üres


def test_lumen_grows_to_full_lumen():
    ct, raw = _synthetic_volume()
    res = lr.refine_lumen_3d(ct, raw, SPACING, LUMEN_CFG)
    # a finomított lumen legyen nagyobb, mint a szűk nyers maszk
    assert res.mask[3].sum() > int((raw[3] > 0).sum())


def test_growth_zone_constrains():
    # egyenletesen fényes kép + FIX küszöb: korlátozás nélkül elárasztja az egészet
    ct = np.full((1, 64, 64), 300.0, dtype=np.float32)
    raw = np.zeros((1, 64, 64), dtype=np.uint8)
    raw[0][_disk_mask((64, 64), 32, 32, 6)] = 1
    fixed = {**LUMEN_CFG, "threshold_mode": "fixed", "fixed_lower_hu": 100, "fixed_upper_hu": 500}
    unc = lr.refine_lumen_3d(ct, raw, SPACING, {**fixed, "constrain_growth": False})
    con = lr.refine_lumen_3d(ct, raw, SPACING, {**fixed, "constrain_growth": True})
    assert con.mask.sum() < unc.mask.sum()


def test_multiple_components_all_valid_vs_largest():
    mask = np.zeros((40, 80), dtype=bool)
    mask[_disk_mask((40, 80), 20, 20, 8)] = True
    mask[_disk_mask((40, 80), 20, 60, 5)] = True
    allv = lr.retain_valid_components(mask, min_size=5)
    largest = lr.keep_largest_component(mask)
    assert allv.sum() > largest.sum()  # all_valid mindkét kört tartja
    assert largest.sum() < mask.sum()


def test_wall_excludes_lumen():
    ct, raw = _synthetic_volume()
    lumen = np.zeros_like(raw)
    for z in range(1, ct.shape[0]):
        lumen[z][_disk_mask(ct.shape[1:], 32, 32, 8)] = 1
    wres = ws.segment_wall_3d(ct, lumen, SPACING, WALL_CFG)
    overlap = (wres.mask > 0) & (lumen > 0)
    assert overlap.sum() == 0  # a fal nem fedi a lument
    assert wres.mask[3].sum() > 0  # van fal


def test_labelmap_values_and_disjoint():
    lumen = np.zeros((4, 32, 32), dtype=np.uint8)
    wall = np.zeros((4, 32, 32), dtype=np.uint8)
    lumen[1][_disk_mask((32, 32), 16, 16, 6)] = 1
    wall[1][_disk_mask((32, 32), 16, 16, 9) & ~_disk_mask((32, 32), 16, 16, 6)] = 1
    lbl = pp.build_labelmap(lumen, wall)
    assert set(np.unique(lbl)).issubset({0, 1, 2})
    assert np.all(lbl[lumen > 0] == 1)
    assert np.all(lbl[(wall > 0) & (lumen == 0)] == 2)


def test_shape_mismatch_raises():
    ct = np.zeros((4, 16, 16), dtype=np.float32)
    raw = np.zeros((4, 16, 8), dtype=np.uint8)
    try:
        lr.refine_lumen_3d(ct, raw, SPACING, LUMEN_CFG)
    except ValueError:
        return
    raise AssertionError("Nem dobott ValueError-t shape-eltérésnél.")


def test_consistency_flags_area_jump():
    mask = np.zeros((5, 40, 40), dtype=np.uint8)
    mask[1][_disk_mask((40, 40), 20, 20, 4)] = 1  # kis terület
    mask[2][_disk_mask((40, 40), 20, 20, 15)] = 1  # hirtelen nagy
    rep = pp.check_consistency_3d(mask, SPACING, {"max_area_jump_ratio": 2.0, "max_centroid_shift_mm": 8.0})
    assert 2 in rep.suspicious_slices


def test_labelmap_geometry_preserved():
    lumen = np.zeros((4, 16, 16), dtype=np.uint8)
    lumen[1, 6:10, 6:10] = 1
    wall = np.zeros_like(lumen)
    lbl = pp.build_labelmap(lumen, wall)
    ref = sitk.GetImageFromArray(np.zeros((4, 16, 16), dtype=np.uint8))
    ref.SetSpacing((0.6, 0.6, 1.0))
    ref.SetOrigin((1.0, 2.0, 3.0))
    img = sitk.GetImageFromArray(lbl)
    img.CopyInformation(ref)
    assert img.GetSpacing() == (0.6, 0.6, 1.0)
    assert img.GetOrigin() == (1.0, 2.0, 3.0)


def test_adaptive_wall_extends_on_thick_region():
    from src import wall_segmentation as ws2

    size = 96
    ct = np.full((1, size, size), -50.0, np.float32)
    lumen = np.zeros((1, size, size), np.uint8)
    lm = _disk_mask((size, size), 48, 48, 8)
    thick_wall = _disk_mask((size, size), 48, 48, 22) & ~lm  # vastag 60 HU szövet
    ct[0][thick_wall] = 60.0
    ct[0][lm] = 300.0
    ct += np.random.default_rng(1).normal(0, 4, ct.shape).astype(np.float32)
    lumen[0][lm] = 1
    base_cfg = dict(
        WALL_CFG,
        wall_thickness_mm=3.0,
        lower_hu=0,
        upper_hu=200,
        gaussian_sigma_px=0.0,
        closing_radius_px=1,
        inner_bridge_radius_px=0,
    )
    fixed = ws2.segment_wall_3d(ct, lumen, SPACING, {**base_cfg, "adaptive_outer": False})
    adapt = ws2.segment_wall_3d(ct, lumen, SPACING, {**base_cfg, "adaptive_outer": True, "max_wall_thickness_mm": 10.0})
    assert adapt.mask.sum() > fixed.mask.sum() * 1.3  # az adaptív érdemben nagyobb


def test_plaque_separate_and_disjoint():
    from src import plaque_detection as pdd

    size = 64
    ct = np.full((1, size, size), -50.0, np.float32)
    lm = _disk_mask((size, size), 32, 32, 8)
    ct[0 if False else 0][lm] = 300.0
    # meszes folt a lumen peremén, kívül (800 HU)
    calc = _disk_mask((size, size), 32, 41, 3)
    ct[0][calc] = 800.0
    lumen = np.zeros((1, size, size), np.uint8)
    lumen[0][lm & ~calc] = 1
    cfg = dict(lower_hu=350, upper_hu=3000, gaussian_sigma_px=0.0, outer_ring_thickness_px=6, min_plaque_size_px=1)
    pres = pdd.detect_plaque_3d(ct, lumen, cfg)
    assert pres.mask.sum() > 0
    assert int(((pres.mask > 0) & (lumen > 0)).sum()) == 0  # plakk ∩ lumen = 0
    lbl = pp.build_labelmap(lumen[0:1], np.zeros_like(lumen), pres.mask)
    assert 3 in np.unique(lbl)


def test_lumen_fallback_recorded():
    # túl szűk fix küszöb → region grow üres/kicsi → fallback a morfológiai maszkra
    ct, raw = _synthetic_volume()
    cfg = {
        **LUMEN_CFG,
        "threshold_mode": "fixed",
        "fixed_lower_hu": 900,
        "fixed_upper_hu": 1000,
        "fallback_min_ratio": 0.5,
    }
    res = lr.refine_lumen_3d(ct, raw, SPACING, cfg)
    assert len(res.fallback_slices) > 0
    assert res.mask[3].sum() > 0  # a fallback nem hagyta üresen


def test_quality_flags_lumen_collapse():
    lumen = np.zeros((7, 48, 48), np.uint8)
    for z in range(1, 6):
        lumen[z][_disk_mask((48, 48), 24, 24, 10)] = 1
    lumen[3] = 0
    lumen[3][_disk_mask((48, 48), 24, 24, 2)] = 1  # összeesett szelet
    wall = np.zeros_like(lumen)
    q = pp.slice_quality_flags(lumen, wall, None, SPACING, {"lumen_collapse_ratio": 0.5})
    assert 3 in q["flagged"]


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"OK: {fn.__name__}")
    print(f"\n{len(fns)} teszt zöld.")
