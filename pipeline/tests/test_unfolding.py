"""Unfolding (centerline + straightening) tesztek szintetikus csövön."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src import unfolding as U  # noqa: E402

CFG = dict(
    arc_step_mm=1.0,
    roi_mm=24.0,
    res_mm=0.6,
    min_component_area_px=10,
    bifurcation_min_run=6,
    proximal_margin_slices=2,
    distal_margin_slices=2,
    spline_smoothing=0,
    end_trim_mm=0.0,
    tangent_smooth_sigma=1.0,
)


def _disk(shape, cy, cx, r):
    yy, xx = np.ogrid[: shape[0], : shape[1]]
    return ((yy - cy) ** 2 + (xx - cx) ** 2) <= r * r


def _tube_with_bifurcation(nz=60, size=48):
    """Függőleges aorta-cső (z), a magas-z végen iliac bifurcatio (két cső)."""
    lumen = np.zeros((nz, size, size), np.uint8)
    ct = np.full((nz, size, size), -50.0, np.float32)
    for z in range(nz):
        if z < 46:
            m = _disk((size, size), 24, 24, 5)
        else:
            m = _disk((size, size), 24, 18, 3) | _disk((size, size), 24, 30, 3)
        lumen[z][m] = 1
        ct[z][m] = 300.0
    ct += np.random.default_rng(0).normal(0, 5, ct.shape).astype(np.float32)
    img = sitk.GetImageFromArray(ct)
    img.SetSpacing((0.6, 0.6, 0.6))
    img.SetOrigin((5.0, 7.0, 9.0))
    return img, ct, lumen


def test_derive_masks_outer_contains_lumen():
    _, _, lumen = _tube_with_bifurcation()
    wall = np.zeros_like(lumen)
    outer, thr = U.derive_masks(lumen, wall, None)
    assert np.all(outer[lumen > 0] > 0)


def test_trunk_isolation_excludes_bifurcation():
    img, ct, lumen = _tube_with_bifurcation()
    tr = U.isolate_main_trunk(lumen, img, CFG)
    assert not tr.uncertain
    # a disztális vég a bifurcatio (z~46) ALATT legyen, a proximális a z=0 közelében
    assert tr.z_distal < 46 and tr.z_proximal < tr.z_distal
    assert np.isfinite(tr.start_phys).all() and np.isfinite(tr.end_phys).all()


def test_centerline_and_frames_orthonormal():
    img, ct, lumen = _tube_with_bifurcation()
    tr = U.isolate_main_trunk(lumen, img, CFG)
    pts, tang, length = U.extract_centerline(tr, img, CFG)
    assert length > 10 and len(pts) >= 8
    N, B = U.parallel_transport_frames(tang)
    dots_t = np.abs((N * tang).sum(1))
    assert np.all(dots_t < 1e-3)  # N ⟂ T
    assert np.allclose(np.linalg.norm(N, axis=1), 1, atol=1e-3)
    assert np.all(np.abs((N * B).sum(1)) < 1e-3)  # N ⟂ B


def test_straighten_roundtrip_dice_high():
    img, ct, lumen = _tube_with_bifurcation()
    tr = U.isolate_main_trunk(lumen, img, CFG)
    pts, tang, _ = U.extract_centerline(tr, img, CFG)
    N, B = U.parallel_transport_frames(tang)
    coords, H, W = U.build_sample_coords(pts, N, B, CFG["roi_mm"], CFG["res_mm"])
    lm_img = sitk.GetImageFromArray(lumen)
    lm_img.CopyInformation(img)
    sm = U.sample_volume(coords, lm_img, order=0).astype(np.uint8)
    assert sm.sum() > 0
    back = U.backproject_mask(sm, coords, img)
    m = U.roundtrip_metrics(lumen, back, (0.6, 0.6, 0.6))
    assert m["dice"] > 0.6  # round-trip értelmes egyezés


def test_touches_border_flag():
    img, ct, lumen = _tube_with_bifurcation()
    tr = U.isolate_main_trunk(lumen, img, CFG)
    pts, tang, _ = U.extract_centerline(tr, img, CFG)
    N, B = U.parallel_transport_frames(tang)
    lm_img = sitk.GetImageFromArray(lumen)
    lm_img.CopyInformation(img)
    # nagyon kicsi ROI → a cső eléri a szélt
    coords_s, _, _ = U.build_sample_coords(pts, N, B, 4.0, CFG["res_mm"])
    sm_s = U.sample_volume(coords_s, lm_img, order=0).astype(np.uint8)
    assert U.touches_border(sm_s)


def test_phys_index_roundtrip():
    img, _, _ = _tube_with_bifurcation()
    pts = np.array([[5.3, 7.9, 12.4], [10.0, 12.0, 30.0]])
    idx = U.phys_to_index_zyx(pts, img)  # (3,N) z,y,x
    idx_xyz = np.stack([idx[2], idx[1], idx[0]], axis=1)
    back = U.index_xyz_to_phys(idx_xyz, img)
    assert np.allclose(back, pts, atol=1e-4)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("OK:", fn.__name__)
    print(f"\n{len(fns)} teszt zöld.")
