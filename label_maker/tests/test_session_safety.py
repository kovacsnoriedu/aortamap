"""Munkamenet-biztonsag egysegtesztek (Qt nelkul): tranzakcios mentes (reteg-crc a statusban), megszakadt mentes felismerese, biztonsagi mentes + visszaallitas,
regi (layers nelkuli) munkamenet kompatibilitas, periaortic-reteg mentese / visszatoltese. Futtatas: py -3.13 tests_label_maker/test_session_safety.py"""

import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import label_maker_review as LMR

SHAPE = (6, 16, 16)


def make_state(tmp):
    img = np.arange(np.prod(SHAPE), dtype=np.float32).reshape(SHAPE)
    fp = LMR.volume_fingerprint(img)
    st = LMR.ReviewState(SHAPE[0], "case", "image.npy", SHAPE, fp)
    mask = np.zeros(SHAPE, np.uint8)
    thr = np.zeros(SHAPE, np.uint8)
    peri = np.zeros(SHAPE, np.uint8)
    mask[2, 4:10, 4:10] = 2
    mask[2, 6:8, 6:8] = 1
    thr[2, 4:6, 4:10] = 1
    peri[2, 0:3, 0:3] = 1
    peri[2, 5:7, 5:7] = 1  # a periaortic atfed a fallal / lumennel
    mask[3] = mask[2]
    st.register_edit(2, mask[2] + 4 * thr[2] + 16 * peri[2])
    st.register_edit(3, mask[3])
    return img, fp, st, mask, thr, peri


def test_roundtrip_with_periaortic_and_layers_crc():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        img, fp, st, mask, thr, peri = make_state(tmp)
        sess = tmp / LMR.SESSION_DIRNAME
        st.save_session(sess, mask, thrombus=thr, periaortic=peri)
        data = json.loads((sess / LMR.STATUS_NAME).read_text(encoding="utf-8"))
        assert set(data["layers"]) == {"manual_mask", "thrombus", "periaortic"} and not LMR.verify_layers(sess, data)
        order, st2, m2, msg, layers = LMR.find_session_ex(tmp / "image.npy", SHAPE, fp)
        assert (
            st2 is not None and np.array_equal(m2[[2, 3]], mask[[2, 3]]) and np.array_equal(layers["periaortic"], peri)
        )
        assert np.array_equal(np.load(sess / LMR.THROMBUS_NAME), thr) and st2.reviewed_indices() == [2, 3]
        assert not list(sess.glob("*.tmp"))


def test_old_session_without_layers_and_periaortic_loads_unchanged():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        img, fp, st, mask, thr, peri = make_state(tmp)
        sess = tmp / LMR.SESSION_DIRNAME
        st.save_session(sess, mask, thrombus=thr, periaortic=None, backup=False)
        data = json.loads((sess / LMR.STATUS_NAME).read_text(encoding="utf-8"))
        data.pop("layers")  # regi (v1-session) status: nincs layers
        (sess / LMR.STATUS_NAME).write_text(json.dumps(data), encoding="utf-8")
        assert not (sess / LMR.PERIAORTIC_NAME).exists() and not LMR.verify_layers(sess, data)
        order, st2, m2, msg, layers = LMR.find_session_ex(tmp / "image.npy", SHAPE, fp)
        assert (
            st2 is not None and np.array_equal(m2[[2, 3]], mask[[2, 3]]) and layers["periaortic"] is None
        )  # hianyzo reteg = ures (a hivo hozza letre)
        assert st2.reviewed_indices() == st.reviewed_indices()


def test_interrupted_save_detected_and_backup_used():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        img, fp, st, mask, thr, peri = make_state(tmp)
        sess = tmp / LMR.SESSION_DIRNAME
        st.save_session(sess, mask, thrombus=thr, periaortic=peri)
        bk = LMR.backup_session(sess, force=True)
        assert bk is not None and LMR.latest_valid_backup(sess) == bk
        bad = peri.copy()
        bad[2, 0, 0] = 0  # megszakadt mentes: a periaortic fajl uj, a status regi
        np.save(sess / LMR.PERIAORTIC_NAME, bad)
        data = json.loads((sess / LMR.STATUS_NAME).read_text(encoding="utf-8"))
        assert LMR.verify_layers(sess, data)
        order, st2, m2, msg, layers = LMR.find_session_ex(tmp / "image.npy", SHAPE, fp)
        assert (
            "inkonzisztens" in msg
            and np.array_equal(layers["periaortic"], peri)
            and np.array_equal(np.load(sess / LMR.PERIAORTIC_NAME), bad)
        )  # fo fajl erintetlen
        LMR.restore_backup(sess)
        assert not LMR.verify_layers(
            sess, json.loads((sess / LMR.STATUS_NAME).read_text(encoding="utf-8"))
        ) and np.array_equal(np.load(sess / LMR.PERIAORTIC_NAME), peri)
        assert any("_unverified" in p.name for p in LMR.list_backups(sess))  # a serult allapot is megmaradt


def test_backup_rotation_and_throttle():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        img, fp, st, mask, thr, peri = make_state(tmp)
        sess = tmp / LMR.SESSION_DIRNAME
        st.save_session(sess, mask, thrombus=thr, periaortic=peri, backup=False)
        for _ in range(LMR.BACKUP_KEEP + 4):
            LMR.backup_session(sess, force=True)
        assert len(LMR.list_backups(sess)) == LMR.BACKUP_KEEP
        n = len(LMR.list_backups(sess))
        LMR._LAST_BACKUP[str(sess.resolve())] = 1e18
        assert LMR.backup_session(sess) is None and len(LMR.list_backups(sess)) == n  # ritkitva: nem keszul uj


def test_export_has_periaortic_layer_and_overlap_stat():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        img, fp, st, mask, thr, peri = make_state(tmp)
        s = LMR.export_reviewed_only(st, mask, tmp, "case", thrombus=thr, periaortic=peri)
        d = Path(s["out_dir"])
        pa = np.load(next(d.glob("*_periaortic.npy")))
        assert (
            np.array_equal(pa[[2, 3]], peri[[2, 3]])
            and not pa[[0, 1, 4, 5]].any()
            and s["periaortic_exported"]
            and s["periaortic_overlap_with_labels_voxels"] > 0
        )
        lab = np.load(next(d.glob("*_reviewed_labels.npy")))
        assert set(np.unique(lab).tolist()) <= {0, 1, 2, 3}  # a cimketerkep valtozatlan azonositokkal
        s2 = LMR.export_reviewed_only(st, mask, tmp, "case")  # periaortic nelkul (regi hivas): nincs periaortic fajl
        assert not s2["periaortic_exported"] and not list(Path(s2["out_dir"]).glob("*_periaortic.npy"))


if __name__ == "__main__":
    ts = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in ts:
        t()
        print("OK  ", t.__name__)
    print(f"\n{len(ts)}/{len(ts)} teszt OK")
