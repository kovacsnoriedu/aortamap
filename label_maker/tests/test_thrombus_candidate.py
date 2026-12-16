"""thrombus_candidate.py egysegtesztek (szintetikus; Qt nelkul). Futtatas: py -3.13 tests_label_maker/test_thrombus_candidate.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import thrombus_candidate as TC  # noqa: E402

PX = 0.5   # mm/px a tesztekhez


def _vol(z=6, n=96):
    labels = np.zeros((z, n, n), np.uint8)
    yy, xx = np.mgrid[:n, :n]
    r = np.hypot(yy - n / 2, xx - n / 2)
    return labels, r


def case_ring_only():
    """AAE-regio = lumen + 1.5 px gyuru (a hatar ~ a lumen hatara): NINCS thrombus (kapu), de a gyuru benne van a falban."""
    labels, r = _vol()
    labels[:, r <= 10] = 1
    labels[:, (r > 10) & (r <= 14)] = 2          # vekony fal (4 px = 2 mm)
    aae = np.zeros(labels.shape, bool)
    aae[:, r <= 11.5] = True
    return labels, aae


def case_crescent():
    """Valodi thrombus-felhold: a lumen mellett nagy, falon belüli AAE-regio."""
    labels, r = _vol()
    yy, xx = np.mgrid[:96, :96]
    labels[:, r <= 40] = 2                       # nagy fal-regio (zsak)
    lum = np.hypot(yy - 40, xx - 40) <= 12
    labels[:, lum] = 1
    aae = np.zeros(labels.shape, bool)
    aae[:, r <= 38] = True                       # az AAE a zsak nagy reszet noncalcified-nek jeloli (a lument is)
    return labels, aae


def test_invariant_never_outside_wall():
    labels, aae = case_crescent()
    aae[:, :, :] = True                          # az AAE mindenhol 'noncalcified' (a falon kivul is)
    P = TC.ThrombusParams(refine=False, pixel_mm=PX, min_abs_area_mm2=0, min_rel_area=0, min_component_area_mm2=0, min_thickness_mm=0)
    cand, rep = TC.compute_candidate(aae, labels, P)
    assert cand.any()
    assert not ((cand > 0) & (labels != 2)).any(), "thrombus kilog a falbol / lumenben van"
    assert rep["n_slices_kept"] == labels.shape[0]


def test_ring_gets_no_thrombus_with_thickness_or_area_gate():
    labels, aae = case_ring_only()
    # a nyers falon-belüli AAE-terulet kicsi (1.5 px gyuru): terulet-kapu kiszuri
    P = TC.ThrombusParams(refine=False, pixel_mm=PX, min_abs_area_mm2=40, min_rel_area=0.15, min_component_area_mm2=0, min_thickness_mm=0)
    cand, rep = TC.compute_candidate(aae, labels, P)
    assert not cand.any(), "a lumen-hatarhoz simulo AAE-regioban nem lehet thrombus"
    assert set(rep["reason"].tolist()) <= {"below_min_abs_area", "below_min_rel_area", "aae_edge_matches_lumen"}


def test_thickness_opening_removes_thin_ring_even_with_loose_area_gates():
    labels, r = _vol()
    labels[:, r <= 20] = 1
    labels[:, (r > 20) & (r <= 30)] = 2
    aae = np.zeros(labels.shape, bool)
    aae[:, r <= 23.0] = True                     # 3 px (1.5 mm) vekony gyuru a falon belul: nagy a hatar menti terulet
    loose = TC.ThrombusParams(refine=False, pixel_mm=PX, min_abs_area_mm2=10, min_rel_area=0.01, min_component_area_mm2=0, min_thickness_mm=0)
    assert TC.compute_candidate(aae, labels, loose)[0].any()               # vastagsag-szuro nelkul atmegy
    thick = TC.ThrombusParams(refine=False, pixel_mm=PX, min_abs_area_mm2=10, min_rel_area=0.01, min_component_area_mm2=0, min_thickness_mm=3.0)
    assert not TC.compute_candidate(aae, labels, thick)[0].any()           # vastagsag-szuro kiszedi


def test_crescent_kept_and_thresholds_configurable():
    labels, aae = case_crescent()
    base = TC.ThrombusParams(refine=False, pixel_mm=PX, min_abs_area_mm2=40, min_rel_area=0.15, min_component_area_mm2=20, min_thickness_mm=2.0)
    cand, rep = TC.compute_candidate(aae, labels, base)
    assert cand.any() and rep["n_slices_kept"] == labels.shape[0]
    assert not (cand & (labels == 1)).any()
    huge_abs = TC.ThrombusParams(**{**base.to_dict(), "min_abs_area_mm2": 1e6})
    assert not TC.compute_candidate(aae, labels, huge_abs)[0].any()
    huge_rel = TC.ThrombusParams(**{**base.to_dict(), "min_rel_area": 100.0})
    assert not TC.compute_candidate(aae, labels, huge_rel)[0].any()
    huge_comp = TC.ThrombusParams(**{**base.to_dict(), "min_component_area_mm2": 1e6})
    assert not TC.compute_candidate(aae, labels, huge_comp)[0].any()
    huge_3d = TC.ThrombusParams(**{**base.to_dict(), "min_component_voxels_3d": 10 ** 9})
    assert not TC.compute_candidate(aae, labels, huge_3d)[0].any()


def test_slice_gate_only_keeps_slices_with_real_difference():
    labels, aae = case_crescent()
    labels2 = labels.copy()
    labels2[2:4] = 0
    labels2[2:4][:, np.hypot(*np.mgrid[:96, :96] - 48) <= 12] = 1       # a 2-3. szeleten NINCS fal (csak lumen)
    P = TC.ThrombusParams(refine=False, pixel_mm=PX)
    cand, rep = TC.compute_candidate(aae, labels2, P)
    assert not cand[2].any() and not cand[3].any() and cand[0].any() and cand[5].any()


def test_invariant_check_raises():
    labels, aae = case_crescent()
    bad = np.zeros(labels.shape, np.uint8)
    bad[0, 48, 48] = 1                           # lumen voxel -> serti az invarianst
    try:
        TC.enforce_invariant(bad, labels)
    except AssertionError:
        return
    raise AssertionError("az invarians-ellenorzes nem dobott hibat")


def test_clip_to_wall_follows_wall_edits():
    labels, aae = case_crescent()
    P = TC.ThrombusParams(refine=False, pixel_mm=PX)
    cand, _ = TC.compute_candidate(aae, labels, P)
    labels2 = labels.copy()
    labels2[:, :, :30] = 0                       # a fal egy resze torolve
    eff = TC.clip_to_wall(cand, labels2)
    assert not ((eff > 0) & (labels2 != 2)).any() and eff.sum() < cand.sum()


def test_params_json_roundtrip(tmp_path=None):
    import tempfile
    P = TC.ThrombusParams(min_abs_area_mm2=12.5, min_rel_area=0.2, min_thickness_mm=1.5)
    with tempfile.TemporaryDirectory() as d:
        P.save_json(Path(d) / "p.json")
        Q = TC.ThrombusParams.from_json(Path(d) / "p.json")
    assert Q == P


# ---------------- finomito (refine) szabalyok ----------------
def _sac(z=40, n=96, wall_r=40, lum_off=0, lum_r=10):
    """Zsak: kerek fal-regio (r<=wall_r), lumen a kozepen (vagy eltolva), AAE = a zsak belseje (r<=wall_r-1)."""
    labels = np.zeros((z, n, n), np.uint8)
    yy, xx = np.mgrid[:n, :n]
    r = np.hypot(yy - n / 2, xx - n / 2)
    labels[:, r <= wall_r] = 2
    labels[:, np.hypot(yy - n / 2, xx - n / 2 - lum_off) <= lum_r] = 1
    aae = np.zeros(labels.shape, bool)
    aae[:, r <= wall_r - 1] = True
    return labels, aae, r


def _refine_params(**kw):
    base = dict(pixel_mm=PX, slice_step_mm=0.5, min_abs_area_mm2=0, min_rel_area=0, min_component_area_mm2=0, min_thickness_mm=0,
                min_component_volume_ml=0, min_z_extent_mm=0, keep_fraction_of_largest=0, z_gap_mm=0, max_hole_area_mm2=0, close_mm=0, outer_shell_mm=0)
    base.update(kw)
    return TC.ThrombusParams(**base)


def test_refine_outer_shell_kept_as_wall():
    labels, aae, r = _sac()
    P = _refine_params(outer_shell_mm=3.0)                 # 3 mm = 6 px
    cand, rep = TC.compute_candidate(aae, labels, P)
    assert cand.any()
    assert r[cand[0] > 0].max() <= 40 - 6 + 1.0, "a thrombus belelog a kulso savba"
    assert not ((cand > 0) & (labels != 2)).any()
    raw, _ = TC.compute_candidate(aae, labels, _refine_params(outer_shell_mm=0))
    assert raw.sum() > cand.sum()


def test_refine_fills_small_holes_but_never_lumen():
    labels, aae, r = _sac(lum_off=0)
    # AAE-lyuk a falban (kis, a thrombus-gyuruben) + a lumen koruli gyuru
    yy, xx = np.mgrid[:96, :96]
    hole = np.hypot(yy - 48, xx - 48 - 25) <= 3
    aae[:, hole] = False
    nofill = TC.compute_candidate(aae, labels, _refine_params(max_hole_area_mm2=0))[0]
    assert not nofill[0][hole].any()
    P = _refine_params(max_hole_area_mm2=100)
    cand, _ = TC.compute_candidate(aae, labels, P)
    assert cand[0][hole].all(), "a kis lyuk nem toltodott ki"
    assert not (cand[labels == 1] > 0).any(), "a lumen nem toltheto ki"
    # nagy lyuk (a lumen kore + nagy fal-darab) nem toltodik ki 100 mm2 alatti limittel
    big = np.hypot(yy - 48, xx - 48 - 25) <= 9
    aae2 = aae.copy(); aae2[:, big] = False
    assert not TC.compute_candidate(aae2, labels, _refine_params(max_hole_area_mm2=10))[0][0][big].all()


def test_refine_removes_isolated_slice_and_bridges_small_gap():
    labels, aae, r = _sac(z=40)
    aae[:] = False
    aae[5:25, r <= 30] = True                               # 20 szeletes tomb
    aae[34, r <= 30] = True                                 # elszigetelt 1 szelet (a z-athidalasi tavolsagon tul)
    aae[12:14] = False                                      # 2 szeletes belso hezag -> athidalando
    P = _refine_params(z_gap_mm=2.0, min_z_extent_mm=3.0)
    cand, rep = TC.compute_candidate(aae, labels, P)
    present = cand.reshape(40, -1).any(1)
    assert present[12] and present[13], "a rovid hezag nem lett athidalva"
    assert present[5:25].all()
    assert not present[34], "az elszigetelt szelet megmaradt"
    assert not ((cand > 0) & (labels != 2)).any()


def test_refine_removes_small_islands_keeps_main():
    labels, aae, r = _sac(z=40)
    aae[:] = False
    aae[5:35, r <= 30] = True
    yy, xx = np.mgrid[:96, :96]
    isl = np.hypot(yy - 48, xx - 48 + 36) <= 2.5            # kis kulon sziget a falban, lumenen kivul
    aae[10:30, isl] = True
    P = _refine_params(min_component_volume_ml=0.1, min_z_extent_mm=3.0)
    raw = TC.compute_candidate(aae, labels, _refine_params())[0]
    cand, rep = TC.compute_candidate(aae, labels, P)
    assert raw[15][isl].any() and not cand[15][isl].any(), "a kis sziget megmaradt"
    assert cand[15][np.hypot(yy - 48, xx - 48) > 12].any() and rep["refine_stats"]["components_removed"]


def test_refine_never_changes_labels_and_lumen_stays_connected():
    import hashlib
    labels, aae, r = _sac()
    h0 = hashlib.md5(labels.tobytes()).hexdigest()
    rep0 = TC.lumen_report(labels)
    cand, _ = TC.compute_candidate(aae, labels, TC.ThrombusParams(pixel_mm=PX))
    assert hashlib.md5(labels.tobytes()).hexdigest() == h0
    assert TC.lumen_report(labels) == rep0 and rep0["n_components"] == 1
    assert not (cand[labels == 1] > 0).any()


def test_refine_subset_slices_only_writes_requested():
    labels, aae, r = _sac(z=40)
    P = _refine_params(z_gap_mm=2.0, min_z_extent_mm=3.0)
    full = TC.compute_candidate(aae, labels, P)[0]
    part = TC.compute_candidate(aae, labels, P, slices=range(10, 20))[0]
    assert not part[:10].any() and not part[20:].any() and (part[10:20] == full[10:20]).all()


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("OK  ", t.__name__)
    print(f"\n{len(tests)}/{len(tests)} teszt OK")
