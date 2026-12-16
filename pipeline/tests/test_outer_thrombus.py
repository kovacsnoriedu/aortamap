"""Az outer_thrombus_refine (kétrezsimes outer + thrombus-kiterjesztés) egységtesztjei."""

import numpy as np
import pytest

from src import outer_thrombus_refine as OT


def _synthetic(L=24, H=64, W=64, ecc=True):
    """Kiegyenesített fantom: kontrasztos lumen + EXCENTRIKUS murális thrombus-zsák egy oldalon,
    a többi oldalon vékony fal (a thrombus így valóban aszimmetrikus)."""
    cy, cx = H // 2, W // 2
    yy, xx = np.mgrid[0:H, 0:W]
    ct = np.full((L, H, W), -80.0, np.float32)  # zsír a fal körül
    lumen = np.zeros((L, H, W), np.uint8)
    ts = np.zeros((L, H, W), np.uint8)
    for l in range(L):
        lum = (yy - cy) ** 2 + (xx - cx) ** 2 <= 8**2
        lumen[l][lum] = 1
        ct[l][lum] = 420
        thin = ((yy - cy) ** 2 + (xx - cx) ** 2 <= 10**2) & ~lum  # vékony fal körben
        ct[l][thin] = 50
        vessel = thin | lum
        if ecc:  # nagy thrombus-zsák CSAK az egyik oldalon
            sac = ((yy - (cy + 9)) ** 2 + (xx - cx) ** 2 <= 9**2) & ~lum
            ct[l][sac] = 45
            vessel = vessel | sac
        ts[l][vessel] = 1
    return ct, lumen, ts


def test_outer_contains_lumen_and_expands():
    ct, lumen, ts = _synthetic()
    res = OT.refine_outer_two_regime(ct, lumen, ts, None, 0.5, {})
    assert (res.outer[lumen > 0] > 0).all()  # az outer tartalmazza a lument
    assert res.outer.sum() > lumen.sum() * 1.3  # murális rezsimben tágul


def test_outer_normal_regime_conservative():
    """Murális réteg NÉLKÜL (vékony fal) az outer közel marad a lumenhez."""
    cy, cx = 32, 32
    yy, xx = np.mgrid[0:64, 0:64]
    L = 16
    ct = np.full((L, 64, 64), -80.0, np.float32)
    lumen = np.zeros((L, 64, 64), np.uint8)
    for l in range(L):
        lum = (yy - cy) ** 2 + (xx - cx) ** 2 <= 8**2
        lumen[l][lum] = 1
        ct[l][lum] = 420  # közvetlenül zsír veszi körül (nincs murális)
    res = OT.refine_outer_two_regime(ct, lumen, None, None, 0.5, {"normal_wall_mm": 1.0})
    # a fal vékony marad: outer/lumen arány kicsi
    assert res.outer.sum() < lumen.sum() * 2.0
    assert res.stats["frac_rays_thrombotic"] < 0.2


def test_thrombus_subset_and_eccentric():
    ct, lumen, ts = _synthetic(ecc=True)
    res = OT.refine_outer_two_regime(ct, lumen, ts, None, 0.5, {})
    thr, stats = OT.refine_thrombus(ct, lumen, res.outer, None, {})
    assert thr.sum() > 0
    # thrombus ⊂ outer − lumen
    assert np.all((thr > 0) <= ((res.outer > 0) & (lumen == 0)))
    # excentrikus: a thrombus tömegközéppontja NE essen egybe a lumen közepével
    zc = thr.shape[0] // 2
    ys, xs = np.where(thr[zc])
    if len(ys):
        assert abs(ys.mean() - 32) > 2  # nem szimmetrizált gyűrű


def test_thrombus_connected_and_lumen_linked():
    """A thrombus összefüggő (kevés 3D komponens) és substantív a seedhez képest."""
    ct, lumen, ts = _synthetic()
    res = OT.refine_outer_joint(ct, lumen, ts, None, 0.5, {})
    thr, stats = OT.refine_thrombus(
        ct, lumen, res.outer, None, {"thrombus_min_slices": 2, "expand_iters": 8, "thrombus_min_comp3d_px": 100}
    )
    assert stats["thrombus_final_px"] > 0.5 * stats["thrombus_seed_px"]  # substantív marad
    assert stats["n_components_3d"] <= 2  # összefüggő (nem töredezett)


def test_joint_outer_contains_lumen_and_expands():
    ct, lumen, ts = _synthetic()
    res = OT.refine_outer_joint(ct, lumen, ts, None, 0.5, {})
    assert (res.outer[lumen > 0] > 0).all()
    assert res.outer.sum() > lumen.sum() * 1.3  # murális szakaszon tágul
    assert "most_stable_window" in res.stats


def test_joint_outer_two_evidence_gate_conservative():
    """Murális réteg nélkül (lumen közvetlenül zsírban) az outer vékony marad (nincs túltágulás)."""
    cy, cx = 32, 32
    yy, xx = np.mgrid[0:64, 0:64]
    L = 16
    ct = np.full((L, 64, 64), -80.0, np.float32)
    lumen = np.zeros((L, 64, 64), np.uint8)
    for l in range(L):
        m = (yy - cy) ** 2 + (xx - cx) ** 2 <= 8**2
        lumen[l][m] = 1
        ct[l][m] = 420
    res = OT.refine_outer_joint(ct, lumen, None, None, 0.5, {})
    assert res.outer.sum() < lumen.sum() * 2.0  # konzervatív (a cap a zsírnál tart)


def test_joint_outer_respects_bone_cap():
    """Csont a lumen mellett: az outer NEM folyik bele (anatómiai korlát)."""
    cy, cx = 32, 32
    yy, xx = np.mgrid[0:64, 0:64]
    L = 12
    ct = np.full((L, 64, 64), 50.0, np.float32)  # murális lágyszövet mindenütt
    lumen = np.zeros((L, 64, 64), np.uint8)
    for l in range(L):
        m = (yy - cy) ** 2 + (xx - cx) ** 2 <= 8**2
        lumen[l][m] = 1
        ct[l][m] = 420
        ct[l][xx > 45] = 800  # csont a jobb oldalon (x>45)
    res = OT.refine_outer_joint(ct, lumen, None, None, 0.5, {})
    # az outer jobb széle ne érje el a csontot (x=46)
    assert res.outer[:, :, 46:].sum() == 0


def test_no_tiny_fragments_after_cleanup():
    ct, lumen, ts = _synthetic()
    res = OT.refine_outer_two_regime(ct, lumen, ts, None, 0.5, {})
    thr, _ = OT.refine_thrombus(ct, lumen, res.outer, None, {"thrombus_min_slices": 2})
    import scipy.ndimage as nd

    lab, n = nd.label(thr, structure=np.ones((3, 3, 3)))
    if n:
        sizes = np.bincount(lab.ravel())[1:]
        assert sizes.min() >= 8  # nincs apró levált töredék
