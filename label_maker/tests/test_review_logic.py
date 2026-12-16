"""Label Maker review-logika regresszios tesztek (Qt-mentes; futtathato `python test_review_logic.py` vagy pytesttel)."""

import json, sys, tempfile, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import label_maker_review as LMR

D, H, W = 12, 16, 16


def _img(seed=0):
    return np.random.default_rng(seed).random((D, H, W)).astype(np.float16)


def _state(img):
    return LMR.ReviewState(D, "CASE_X", "image.npy", img.shape, LMR.volume_fingerprint(img))


def test_edit_never_unapproves():
    img = _img()
    st = _state(img)
    m = np.zeros((D, H, W), np.uint8)
    m[3, 2:5, 2:5] = 1
    st.mark_edited(3)
    st.approve(3, m[3])
    assert st.is_reviewed(3) and not st.modified_since_approval(3, m[3])
    m[3, 8, 8] = 3
    st.note_edit(3, m[3])  # szerkesztes a jovahagyas utan
    assert st.is_reviewed(3) and st.modified_since_approval(3, m[3])
    assert [e["action"] for e in st.events].count("edit_after_review") == 1
    m[3, 9, 9] = 3
    st.note_edit(3, m[3])  # ujabb szerkesztes: nem naploz ujra (nem zajos)
    assert [e["action"] for e in st.events].count("edit_after_review") == 1
    m[3, 8, 8] = 0
    m[3, 9, 9] = 0
    st.note_edit(3, m[3])  # visszaallitott tartalom: nincs 'modified' jelzes
    assert st.is_reviewed(3) and not st.modified_since_approval(3, m[3])


def test_only_explicit_unapprove():
    img = _img()
    st = _state(img)
    m = np.ones((D, H, W), np.uint8)
    st.approve(4, m[4])
    assert st.is_reviewed(4)
    assert not st.unapprove(5)  # nem jovahagyott szelet: nincs hatas
    assert st.unapprove(4) and not st.is_reviewed(4) and st.is_edited(4)  # a szerkesztett allapot marad
    ev = [e["action"] for e in st.events]
    assert ev == ["approve", "unapprove"]
    assert all("t" in e for e in st.events)


def test_roundtrip_persistence_and_slice_binding():
    img = _img(1)
    st = _state(img)
    m = np.zeros((D, H, W), np.uint8)
    m[2, :4, :4] = 1
    m[7, 5:9, 5:9] = 2
    m[7, 1, 1] = 3
    for z in (2, 7):
        st.mark_edited(z)
    st.mark_edited(9)
    m[9, 0, 0] = 1
    st.approve(2, m[2])
    st.approve(7, m[7])
    with tempfile.TemporaryDirectory() as t:
        d = Path(t) / "case" / LMR.SESSION_DIRNAME
        st.save_session(d, m)
        order, st2, mask, msg = LMR.find_session(Path(t) / "case" / "image.npy", img.shape, st.image_fp)
        assert st2 is not None and "visszatoltve" in msg
        assert st2.reviewed_indices() == [2, 7] and st2.edited_indices() == [2, 7, 9]
        assert np.array_equal(mask[7], m[7]) and np.array_equal(mask[2], m[2]) and mask[9, 0, 0] == 1
        assert st2.case_id == "CASE_X" and st2._meta[2]["approved_at"]
        assert "2, 3" in (d / LMR.TXT_NAME).read_text(encoding="utf-8")


def test_foreign_image_session_not_loaded_nor_overwritten():
    a, b = _img(2), _img(3)
    with tempfile.TemporaryDirectory() as t:
        img_path = Path(t) / "case" / "image.npy"
        st = _state(a)
        m = np.zeros((D, H, W), np.uint8)
        m[1] = 1
        st.approve(1, m[1])
        d = img_path.parent / LMR.SESSION_DIRNAME
        st.save_session(d, m)
        before = (d / LMR.STATUS_NAME).read_bytes()
        order, st2, mask, msg = LMR.find_session(img_path, b.shape, LMR.volume_fingerprint(b))
        assert st2 is None and "MAS kephez" in msg and order[0] != d  # nem toltjuk be es uj mappat javasol
        assert (d / LMR.STATUS_NAME).read_bytes() == before


def test_corrupt_status_not_overwritten():
    img = _img(4)
    with tempfile.TemporaryDirectory() as t:
        img_path = Path(t) / "c" / "image.npy"
        d = img_path.parent / LMR.SESSION_DIRNAME
        d.mkdir(parents=True)
        (d / LMR.STATUS_NAME).write_text("{ ez nem json", encoding="utf-8")
        order, st, mask, msg = LMR.find_session(img_path, img.shape, LMR.volume_fingerprint(img))
        assert st is None and order[0] != d and "nem olvashato" in msg


def test_legacy_import_is_reviewed():
    """v1-ben a modositott szelet = reviewed -> a regi maszk szeletei reviewed-kent jonnek be."""
    m = np.zeros((D, H, W), np.uint8)
    m[3, 1, 1] = 1
    m[6, 2, 2] = 2
    st = LMR.import_legacy_mask(m, None, D)
    assert st.edited_indices() == [3, 6] and st.reviewed_indices() == [3, 6]
    with tempfile.TemporaryDirectory() as t:
        txt = Path(t) / "x_reviewed_slices.txt"
        txt.write_text("# fejlec\n# darab\n3, 4\n", encoding="utf-8")
        st = LMR.import_legacy_mask(m, txt, D)
        assert st.edited_indices() == [3] and st.reviewed_indices() == [3]


def test_edit_auto_approves_and_persists():
    img = _img(7)
    st = _state(img)
    m = np.zeros((D, H, W), np.uint8)
    m[4, 2:4, 2:4] = 1
    assert st.register_edit(4, m[4]) is True and st.is_reviewed(4)  # szerkesztes = automatikus reviewed
    m[4, 6, 6] = 2
    assert st.register_edit(4, m[4]) is False and st.is_reviewed(4)  # ujabb szerkesztes: marad, nincs uj naplo
    assert not st.modified_since_approval(4, m[4])
    assert [e["action"] for e in st.events] == ["approve"]
    assert st.unapprove_auto(4) and not st.is_reviewed(4)  # az edit Undo-ja visszaallitja az automatikus jovahagyast
    # kifejezett jovahagyast az Undo NEM vonhatja vissza
    st.approve(5, m[5])
    assert not st.unapprove_auto(5) and st.is_reviewed(5)
    # kifejezett jovahagyas + kesobbi szerkesztes + Undo: marad
    m[5, 1, 1] = 1
    st.register_edit(5, m[5])
    assert not st.unapprove_auto(5) and st.is_reviewed(5)


def test_reviewed_only_export_semantics():
    img = _img(5)
    st = _state(img)
    m = np.zeros((D, H, W), np.uint8)
    m[1, :3, :3] = 1
    m[5, :3, :3] = 2
    m[5, 8, 8] = 3
    m[8, :2, :2] = 1  # 8: szerkesztett, NEM jovahagyott
    for z in (1, 5, 8):
        st.mark_edited(z)
    st.approve(1, m[1])
    st.approve(5, m[5])
    with tempfile.TemporaryDirectory() as t:
        s1 = LMR.export_reviewed_only(st, m, Path(t), "CASE_X")
        s2 = LMR.export_reviewed_only(st, m, Path(t), "CASE_X")
        assert s1["out_dir"] != s2["out_dir"]  # nem ir felul
        full = np.load(Path(s1["out_dir"]) / "CASE_X_reviewed_labels.npy")
        assert np.array_equal(full[1], m[1]) and np.array_equal(full[5], m[5])
        assert not full[8].any() and full.shape == m.shape  # nem jovahagyott: nincs tartalom
        assert 3 in np.unique(full[5]) and set(np.unique(full)) <= {0, 1, 2, 3}  # plaque azonosito megmarad
        assert s1["reviewed_slices_0based"] == [1, 5] and s1["unreviewed_edited_slices_not_exported"] == [8]
        with np.load(Path(s1["out_dir"]) / "CASE_X_reviewed_labels_compact.npz") as comp:
            assert comp["slice_indices"].tolist() == [1, 5]
        try:
            LMR.export_reviewed_only(_state(img), m, Path(t), "CASE_X")
            assert False
        except ValueError:
            pass


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for f in fns:
        f()
        print("OK  ", f.__name__)
    print(f"\n{len(fns)}/{len(fns)} teszt OK")
