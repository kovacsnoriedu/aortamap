"""Straightened maszk-szétválasztás tesztek szintetikus keresztmetszet-stacken."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src import mask_refine_straight as MR  # noqa: E402


def _disk(shape, cy, cx, r):
    yy, xx = np.ogrid[: shape[0], : shape[1]]
    return ((yy - cy) ** 2 + (xx - cx) ** 2) <= r * r


def _synthetic(L=12, S=80):
    """Kiegyenesített stack: központi lumen (300HU) + thrombus félhold (40HU) + meszes folt (700HU)
    + zsír kívül (-100HU); plusz egy levált lumen-zaj folt a periférián."""
    cy = cx = S // 2
    ct = np.full((L, S, S), -100.0, np.float32)
    lumen = np.zeros((L, S, S), np.uint8)
    outer = np.zeros((L, S, S), np.uint8)
    plaque = np.zeros((L, S, S), np.uint8)
    for l in range(L):
        vessel = _disk((S, S), cy, cx, 22)
        lum = _disk((S, S), cy, cx, 12)
        thromb = vessel & ~lum & (np.arange(S)[None, :] > cx)  # jobb féloldali félhold
        ct[l][vessel] = 40.0
        ct[l][thromb] = 45.0
        ct[l][lum] = 300.0
        calc = _disk((S, S), cy - 10, cx, 3)
        ct[l][calc] = 700.0
        lumen[l][lum] = 1
        outer[l][vessel] = 1
        plaque[l][calc] = 1
        # levált lumen-zaj a periférián (nem központi)
        if l % 2 == 0:
            noise = _disk((S, S), 8, 8, 2)
            lumen[l][noise] = 1
    ct += np.random.default_rng(0).normal(0, 4, ct.shape).astype(np.float32)
    return ct, lumen, outer, plaque


CFG = dict(
    lumen_open_px=1,
    n_angles=120,
    outer_fat_threshold_hu=-30,
    outer_fat_run=3,
    outer_max_expand_mm=4.0,
    outer_smooth_theta=3.0,
    outer_smooth_l=1.0,
    plaque_offset_hu=100,
    plaque_abs_floor_hu=320,
    plaque_border_px=4,
    plaque_min_size_px=2,
    wall_rim_thickness_mm=1.5,
    thrombus_contrast_margin_hu=80,
    thrombus_lower_hu=0,
    thrombus_max_local_std=80,
    thrombus_lumen_link_px=3,
    thrombus_open_px=1,
    thrombus_min_size_px=6,
    thrombus_min_slices=2,
)


def test_lumen_single_central_component():
    ct, lumen, outer, plaque = _synthetic()
    r = MR.separate_masks(ct, lumen, outer, plaque, 0.5, CFG)
    # a levált periférikus zaj eltűnik: minden szeleten legfeljebb 1 komponens
    import scipy.ndimage as nd

    for l in range(r.lumen.shape[0]):
        if r.lumen[l].any():
            _, n = nd.label(r.lumen[l])
            assert n == 1


def test_final_labels_disjoint():
    ct, lumen, outer, plaque = _synthetic()
    r = MR.separate_masks(ct, lumen, outer, plaque, 0.5, CFG)
    assert int(((r.lumen > 0) & (r.thrombus_candidate > 0)).sum()) == 0
    assert int(((r.lumen > 0) & (r.calcified_plaque > 0)).sum()) == 0
    assert int(((r.thrombus_candidate > 0) & (r.calcified_plaque > 0)).sum()) == 0


def test_hierarchy_subset_of_outer():
    ct, lumen, outer, plaque = _synthetic()
    r = MR.separate_masks(ct, lumen, outer, plaque, 0.5, CFG)
    for nm in ("lumen", "thrombus_candidate", "calcified_plaque"):
        m = getattr(r, nm)
        assert int(((m > 0) & (r.outer_vessel == 0)).sum()) == 0


def test_plaque_adaptive_threshold_above_lumen():
    ct, lumen, outer, plaque = _synthetic()
    r = MR.separate_masks(ct, lumen, outer, plaque, 0.5, CFG)
    assert r.plaque_threshold_hu > r.stats["lumen_mean_hu"]  # kalcium a kontraszt fölött
    assert r.calcified_plaque.sum() > 0  # a meszes foltot megtalálja


def test_thrombus_eccentric_and_present():
    ct, lumen, outer, plaque = _synthetic()
    r = MR.separate_masks(ct, lumen, outer, plaque, 0.5, CFG)
    assert r.thrombus_candidate.sum() > 0
    # a thrombus a lumen és outer között van (nem fedi a lument)
    assert int(((r.thrombus_candidate > 0) & (r.lumen > 0)).sum()) == 0


def test_outer_contains_lumen_and_filled():
    ct, lumen, outer, plaque = _synthetic()
    r = MR.separate_masks(ct, lumen, outer, plaque, 0.5, CFG)
    assert int(((r.lumen > 0) & (r.outer_vessel == 0)).sum()) == 0
    import scipy.ndimage as nd

    for l in range(r.outer_vessel.shape[0]):  # lyukmentes (kitöltött)
        o = r.outer_vessel[l] > 0
        if o.any():
            assert np.array_equal(nd.binary_fill_holes(o), o)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("OK:", fn.__name__)
    print(f"\n{len(fns)} teszt zöld.")
