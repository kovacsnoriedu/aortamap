"""label_ops egysegtesztek (Qt nelkul): a harom cimke rajzolas / torles / beillesztes szabalyai. Futtatas: py -3.13 tests_label_maker/test_label_ops.py"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import label_ops as LO


def scene():
    m = np.zeros((20, 20), np.uint8); t = np.zeros((20, 20), np.uint8)
    m[2:8, 2:8] = 1            # lumen
    m[8:18, 2:18] = 2          # fal-regio
    t[10:15, 5:12] = 1         # thrombus a fal-regioban
    return m, t


def reg(y0, y1, x0, x1):
    r = np.zeros((20, 20), bool); r[y0:y1, x0:x1] = True; return r


def test_draw_thrombus_over_lumen_and_wall_over_thrombus():
    m, t = scene()
    LO.paint(m, t, reg(3, 5, 3, 5), 4, True)
    assert (m[3:5, 3:5] == 2).all() and (t[3:5, 3:5] == 1).all()          # thrombus a lumen folott: fal-regio + thrombus
    LO.paint(m, t, reg(3, 5, 3, 5), 2, True)
    assert (m[3:5, 3:5] == 2).all() and (t[3:5, 3:5] == 0).all()          # wall a thrombus folott: tiszta fal
    LO.paint(m, t, reg(11, 13, 6, 8), 1, True)
    assert (m[11:13, 6:8] == 1).all() and (t[11:13, 6:8] == 0).all()      # lumen a thrombus folott


def test_erase_only_active_label():
    m, t = scene()
    LO.paint(m, t, reg(0, 20, 0, 20), 2, False)                           # wall torles: tiszta fal torlodik, a thrombus (es a fal-regioja) marad
    assert (m[t > 0] == 2).all() and (t == scene()[1]).all() and (m[2:8, 2:8] == 1).all() and (m[16:18, 3:16] == 0).all()
    m, t = scene()
    LO.paint(m, t, reg(0, 20, 0, 20), 4, False)                           # thrombus torles: a fal-regio marad
    assert t.sum() == 0 and (m == scene()[0]).all()
    m, t = scene()
    LO.paint(m, t, reg(0, 20, 0, 20), 1, False)                           # lumen torles: csak a lumen
    assert (m[2:8, 2:8] == 0).all() and (m[8:18, 2:18] == 2).all() and (t == scene()[1]).all()


def test_nesting_invariant_always_holds():
    rng = np.random.default_rng(0)
    m, t = scene()
    for _ in range(300):
        y, x = rng.integers(0, 16, 2)
        LO.paint(m, t, reg(y, y + 4, x, x + 4), int(rng.choice([1, 2, 4])), bool(rng.integers(0, 2)))
        assert not ((t > 0) & (m != 2)).any()


def test_paste_replaces_label_and_keeps_others():
    sm, st = scene()
    dm = np.zeros((20, 20), np.uint8); dt = np.zeros((20, 20), np.uint8)
    dm[8:18, 2:18] = 2; dm[3:6, 12:16] = 1                                # a cel: fal-regio + mas lumen
    for lab in (1, 2, 4):
        d_m, d_t = dm.copy(), dt.copy()
        LO.paste_label(sm, st, d_m, d_t, lab)
        assert (LO.label_set(d_m, d_t, lab) == LO.label_set(sm, st, lab)).all()
        assert not ((d_t > 0) & (d_m != 2)).any()
    d_m, d_t = dm.copy(), dt.copy()
    LO.paste_label(sm, st, d_m, d_t, 4)                                   # thrombus beillesztes: a cel lumenje megmarad, ahol nem fedi
    assert (d_m[3:6, 12:16] == 1).all()


def test_combined_map_priority():
    m, t = scene()
    c = LO.combined_map(m, t)
    assert (c[t > 0] == 4).all() and (c[m == 1] == 1).all() and set(np.unique(c).tolist()) <= {0, 1, 2, 4}
    t_bad = t.copy(); t_bad[3, 3] = 1                                     # serult bemenet (lumenen levo thrombus): a lumen nyer
    assert LO.combined_map(m, t_bad)[3, 3] == 1 and LO.enforce_nesting(m, t_bad) == 1


def scene5():
    m, t = scene(); p = np.zeros((20, 20), np.uint8)
    p[0:2, 14:19] = 1; p[9:11, 3:7] = 1        # periaortic a hatterben ES a fal-regio folott (atfedes)
    return m, t, p


def test_periaortic_is_independent_layer():
    m, t, p = scene5()
    assert (LO.LUMEN, LO.WALL, LO.PLAQUE, LO.THROMBUS, LO.PERIAORTIC) == (1, 2, 3, 4, 5) and LO.NAMES[5] == "periaortic"
    m0, t0, p0 = m.copy(), t.copy(), p.copy()
    for lab in (1, 2, 4):                                                 # lumen / wall / thrombus rajzolas + torles: a periaortic valtozatlan
        for draw in (True, False):
            LO.paint(m, t, reg(0, 20, 0, 20), lab, draw, peri=p)
            assert np.array_equal(p, p0)
        m, t = m0.copy(), t0.copy()
    LO.paint(m, t, reg(0, 20, 0, 20), 5, False, peri=p)                   # periaortic torles: a maszk es a thrombus valtozatlan
    assert not p.any() and np.array_equal(m, m0) and np.array_equal(t, t0)
    LO.paint(m, t, reg(8, 14, 2, 18), 5, True, peri=p)                    # periaortic rajzolas a fal+thrombus folott: atfed, semmi nem torlodik
    assert (p[8:14, 2:18] == 1).all() and np.array_equal(m, m0) and np.array_equal(t, t0)


def test_periaortic_paste_keeps_all_other_layers():
    sm, st, sp = scene5()
    dm = np.zeros((20, 20), np.uint8); dt = np.zeros((20, 20), np.uint8); dp = np.zeros((20, 20), np.uint8)
    dm[8:18, 2:18] = 2; dm[3:6, 15:18] = 1; dt[10:12, 4:6] = 1; dp[5:7, 5:7] = 1
    for lab in (5, 1, 2, 4):
        d_m, d_t, d_p = dm.copy(), dt.copy(), dp.copy()
        n = LO.paste_label(sm, st, d_m, d_t, lab, src_peri=sp, dst_peri=d_p)
        assert (LO.label_set(d_m, d_t, lab, d_p) == LO.label_set(sm, st, lab, sp)).all() and n == int(LO.label_set(sm, st, lab, sp).sum())
        if lab == 5:
            assert np.array_equal(d_m, dm) and np.array_equal(d_t, dt)       # a periaortic masolasa a lumen / fal / thrombus reteget nem erinti
        else:
            assert np.array_equal(d_p, dp)                                    # lumen / fal / thrombus masolasa a periaorticot nem erinti
        assert not ((d_t > 0) & (d_m != 2)).any()


def test_old_three_label_data_unchanged_by_new_layer():
    m, t = scene()
    assert not LO.label_set(m, t, 5).any() and (LO.combined_map(m, t) == LO.combined_map(m.copy(), t.copy())).all()
    assert set(np.unique(LO.combined_map(m, t)).tolist()) <= {0, 1, 2, 4}   # a kombinalt terkep nem tartalmaz 5-os kodot


def test_nesting_invariant_with_periaortic_ops():
    rng = np.random.default_rng(1)
    m, t, p = scene5()
    for _ in range(300):
        y, x = rng.integers(0, 16, 2)
        LO.paint(m, t, reg(y, y + 4, x, x + 4), int(rng.choice([1, 2, 4, 5])), bool(rng.integers(0, 2)), peri=p)
        assert not ((t > 0) & (m != 2)).any()


if __name__ == "__main__":
    ts = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in ts:
        t(); print("OK  ", t.__name__)
    print(f"\n{len(ts)}/{len(ts)} teszt OK")
