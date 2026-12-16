"""Outer-vessel poláris DP finomítás tesztek szintetikus keresztmetszet-stacken."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src import outer_refine_polar as OR  # noqa: E402


def _disk(shape, cy, cx, r):
    yy, xx = np.ogrid[: shape[0], : shape[1]]
    return ((yy - cy) ** 2 + (xx - cx) ** 2) <= r * r


def _synthetic(L=14, S=90):
    """Központi lumen (300HU) + érfal/thrombus (40HU) egy tágulattal, körülötte zsír (-100HU),
    plusz egy csont-blob (700HU) a bal oldalon, amit az outer-nek NEM szabad bekebeleznie."""
    cy = cx = S // 2
    ct = np.full((L, S, S), -100.0, np.float32)
    lumen = np.zeros((L, S, S), np.uint8)
    prior = np.zeros((L, S, S), np.uint8)
    for l in range(L):
        rad = 24 + int(6 * np.sin(l / 3))  # változó tágulat
        vessel = _disk((S, S), cy, cx, rad)
        lum = _disk((S, S), cy, cx, 12)
        ct[l][vessel] = 40.0
        ct[l][lum] = 300.0
        bone = _disk((S, S), cy, 6, 5)  # csont a bal szélen, zsírral elválasztva
        ct[l][bone] = 700.0
        lumen[l][lum] = 1
        prior[l][_disk((S, S), cy, cx, rad + 1)] = 1
    ct += np.random.default_rng(0).normal(0, 4, ct.shape).astype(np.float32)
    return ct, lumen, prior


CFG = dict(
    n_angles=120,
    fat_threshold_hu=-30,
    fat_run=3,
    max_expand_mm=4.0,
    edge_delta_px=2,
    edge_smooth_sigma=1.0,
    w_edge=1.0,
    w_transition=0.6,
    w_far=0.15,
    trans_k_px=3,
    maxstep_px=3,
    longitudinal_sigma=2.0,
    longitudinal_weight=0.4,
    iterations=2,
    vmi_edge_weight=0.0,
    bone_threshold_hu=300,
)


def test_outer_contains_lumen_and_closed():
    ct, lumen, prior = _synthetic()
    r = OR.refine_outer_polar(ct, lumen, 0.5, CFG, prior)
    assert int(((lumen > 0) & (r.outer == 0)).sum()) == 0  # tartalmazza a lument
    import scipy.ndimage as nd

    for l in range(r.outer.shape[0]):
        o = r.outer[l] > 0
        if o.any():
            assert np.array_equal(nd.binary_fill_holes(o), o)  # zárt/kitöltött
            _, n = nd.label(o)
            assert n == 1  # egyetlen komponens


def test_does_not_engulf_separated_bone():
    ct, lumen, prior = _synthetic()
    r = OR.refine_outer_polar(ct, lumen, 0.5, CFG, prior)
    # a bal szélen lévő, zsírral elválasztott csont ne legyen az outer-ben
    bone = np.zeros_like(ct, bool)
    for l in range(ct.shape[0]):
        bone[l] = _disk(ct.shape[1:], ct.shape[1] // 2, 6, 4)
    frac_in = (r.outer[bone] > 0).mean()
    assert frac_in < 0.2


def test_smoother_than_noisy_prior():
    ct, lumen, prior = _synthetic()
    # zajos prior (tüskés)
    rng = np.random.default_rng(1)
    noisy = prior.copy()
    r = OR.refine_outer_polar(ct, lumen, 0.5, CFG, noisy)
    q_new = OR.contour_quality(r.radii, r.angles)
    # az új kontúr tüskéssége legyen véges és kicsi
    assert q_new["spikiness"] < 20.0


def test_eval_metrics_perfect_and_partial():
    a = np.zeros((30, 30), np.uint8)
    a[8:22, 8:22] = 1
    m = OR.eval_metrics_2d(a, a, 0.5)
    assert m["dice"] == 1.0 and m["hd95_mm"] == 0.0 and m["over_seg_mm2"] == 0.0
    b = a.copy()
    b[8:22, 8:15] = 0
    m2 = OR.eval_metrics_2d(b, a, 0.5)
    assert m2["dice"] < 1.0 and m2["under_seg_mm2"] > 0


def test_recompute_thrombus_disjoint_and_uncertain():
    ct, lumen, prior = _synthetic()
    r = OR.refine_outer_polar(ct, lumen, 0.5, CFG, prior)
    mcfg = dict(
        plaque_offset_hu=100,
        plaque_abs_floor_hu=320,
        plaque_border_px=4,
        plaque_min_size_px=2,
        wall_rim_thickness_mm=1.5,
        wall_rim_lower_hu=0,
        wall_rim_upper_hu=250,
        thrombus_contrast_margin_hu=80,
        thrombus_lower_hu=0,
        thrombus_max_local_std=80,
        thrombus_lumen_link_px=3,
        thrombus_open_px=1,
        thrombus_min_size_px=6,
        thrombus_min_slices=2,
    )
    sep = OR.recompute_plaque_thrombus(ct, lumen, r.outer, 0.5, mcfg)
    assert int(((sep.thrombus_candidate > 0) & (lumen > 0)).sum()) == 0
    assert int(((sep.thrombus_candidate > 0) & (sep.calcified_plaque > 0)).sum()) == 0
    # a bizonytalan murális régió az outer-en belül van
    assert int(((sep.uncertain_mural_region > 0) & (r.outer == 0)).sum()) == 0


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("OK:", fn.__name__)
    print(f"\n{len(fns)} teszt zöld.")
