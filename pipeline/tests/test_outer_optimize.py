"""Outer-optimalizáló modul (multi-window poláris) alap-tesztek."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src import outer_optimize as OO  # noqa: E402


def _disk(shape, cy, cx, r):
    yy, xx = np.ogrid[: shape[0], : shape[1]]
    return ((yy - cy) ** 2 + (xx - cx) ** 2) <= r * r


def _slice(S=90):
    cy = cx = S // 2
    ct = np.full((S, S), -100.0, np.float32)
    vessel = _disk((S, S), cy, cx, 24)
    lum = _disk((S, S), cy, cx, 12)
    ct[vessel] = 40.0
    ct[lum] = 300.0
    ct += np.random.default_rng(0).normal(0, 4, ct.shape).astype(np.float32)
    lumen = np.zeros((S, S), np.uint8)
    lumen[lum] = 1
    prior = np.zeros((S, S), np.uint8)
    prior[_disk((S, S), cy, cx, 26)] = 1
    return ct, lumen, prior, vessel


CFG = dict(
    n_angles=120,
    maxstep_px=3,
    wall_min_mm=1.0,
    edge_delta_px=2,
    trans_k_px=3,
    edge_smooth_sigma=1.0,
    fat_threshold_hu=-30.0,
    w_far=0.1,
    max_expand_mm=5.0,
    windows=[(None, None, 0.7), (0.0, 120.0, 0.6)],
)


def test_refine_2d_contains_lumen_and_filled():
    ct, lumen, prior, vessel = _slice()
    mask, R, angles, radii = OO.refine_2d(ct, lumen, prior, 0.5, CFG)
    assert int(((lumen > 0) & (mask == 0)).sum()) == 0
    import scipy.ndimage as nd

    assert np.array_equal(nd.binary_fill_holes(mask > 0), mask > 0)
    # az outer nagyjából az érszövet külső határáig ér (nem rogyik a lumenre)
    assert mask.sum() > 2 * lumen.sum()


def test_windows_feature_channel_runs():
    ct, lumen, prior, vessel = _slice()
    cfg2 = {**CFG, "windows": [(None, None, 1.0)]}  # csak nyers HU
    m1, *_ = OO.refine_2d(ct, lumen, prior, 0.5, cfg2)
    m2, *_ = OO.refine_2d(ct, lumen, prior, 0.5, CFG)  # nyers + keskeny ablak
    assert m1.sum() > 0 and m2.sum() > 0


def test_radial_error_zero_for_identical():
    ct, lumen, prior, vessel = _slice()
    mask, R, angles, radii = OO.refine_2d(ct, lumen, prior, 0.5, CFG)
    cy, cx, ang, rad = OO._geom(*ct.shape, CFG)
    err = OO.radial_error(mask, mask, cy, cx, ang, rad, 0.5)
    assert np.allclose(err, 0.0)


def test_refine_3d_shape_and_lumen():
    ct = np.stack([_slice()[0] for _ in range(6)])
    lumen = np.stack([_slice()[1] for _ in range(6)])
    prior = np.stack([_slice()[2] for _ in range(6)])
    outer, R, angles = OO.refine_3d(
        ct, lumen, prior, 0.5, {**CFG, "iterations": 2, "longitudinal_sigma": 1.0, "longitudinal_weight": 0.4}
    )
    assert outer.shape == ct.shape
    assert int(((lumen > 0) & (outer == 0)).sum()) == 0


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("OK:", fn.__name__)
    print(f"\n{len(fns)} teszt zöld.")
