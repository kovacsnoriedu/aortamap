"""Egyetlen kepbetoltesi ut: image_hu.npy (elsodleges) <-> image.npy. Qt nelkul, szintetikus terfogatokon. Futtatas: py -3.13 tests_label_maker/test_unify_images.py"""

import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import label_maker_review as LMR
import label_maker_unify as UNI

SHAPE = (12, 64, 64)


def make_pair(d: Path, seed=0, pad=True):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:64, 0:64]
    hu = np.zeros(SHAPE, np.float32)
    for z in range(SHAPE[0]):
        r = np.hypot(xx - 32 - z, yy - 30)  # szeletenkent mas (eltolodo) mintazat -> a szeletsorrend is ellenorizheto
        hu[z] = (
            -900
            + 1400 * np.exp(-((r / 14) ** 2))
            + 250 * (np.hypot(xx - 20, yy - 45 + z) < 6)
            + rng.normal(0, 6, (64, 64))
        )
    if pad:
        hu[:, :, :6] = -8192  # FOV-n kivuli jelzoertek
    hu16 = hu.astype(np.float16)
    norm = ((np.clip(hu16.astype(np.float32), -160, 440) + 160) / 600).astype(np.float16)
    np.save(d / "image_hu.npy", hu16)
    np.save(d / "image.npy", norm)
    (d / "image_hu.meta.json").write_text(
        json.dumps({"image_domain": "hu", "clip_hu": [-160.0, 440.0]}), encoding="utf-8"
    )
    return hu16, norm


def write_session(
    d: Path, image: np.ndarray, name: str, sessdir: str = "label_maker_session", edited=(3, 5), peri=None
):
    fp = LMR.volume_fingerprint(image)
    st = LMR.ReviewState(SHAPE[0], d.name, name, SHAPE, fp)
    mask = np.zeros(SHAPE, np.uint8)
    thr = np.zeros(SHAPE, np.uint8)
    for z in edited:
        mask[z, 10:30, 10:30] = 2
        mask[z, 15:20, 15:20] = 1
        thr[z, 10:14, 10:30] = 1
        st.register_edit(z, mask[z] + 4 * thr[z])
    st.save_session(d / sessdir, mask, thrombus=thr, periaortic=peri, backup=False)
    return fp, mask, thr


def tree_hash(d: Path):
    return {
        str(p.relative_to(d)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(d.rglob("*")) if p.is_file()
    }


def test_check_hu_and_equivalence():
    with tempfile.TemporaryDirectory() as t:
        d = Path(t)
        hu, norm = make_pair(d)
        assert UNI.check_hu(hu, {"image_domain": "hu"})["ok"] and not UNI.check_hu(norm)["ok"]
        assert UNI.check_hu(hu)["padding_fraction"] > 0.05  # a -8192 kitoltes nem rontja el a HU-felismerest
        assert UNI.check_equivalent(hu, norm)["ok"]


def test_equivalence_detects_slice_order_flip_shift_shape():
    with tempfile.TemporaryDirectory() as t:
        d = Path(t)
        hu, norm = make_pair(d)
        assert not UNI.check_equivalent(hu, norm[::-1])["ok"]  # fordított szeletsorrend
        assert not UNI.check_equivalent(hu, np.roll(norm, 1, axis=0))["ok"]  # 1 szelettel eltolt sorrend
        assert not UNI.check_equivalent(hu, norm[:, ::-1, :])["ok"]  # in-plane tukrozes
        assert not UNI.check_equivalent(hu, np.roll(norm, 3, axis=2))["ok"]  # in-plane eltolas
        assert not UNI.check_equivalent(hu, norm[:-1])["ok"]  # tombmeret
        r = UNI.check_equivalent(hu, np.roll(norm, 1, axis=0))
        assert r["reasons"]


def test_migration_is_lossless_and_keeps_old_session():
    with tempfile.TemporaryDirectory() as t:
        d = Path(t)
        hu, norm = make_pair(d)
        peri = np.zeros(SHAPE, np.uint8)
        peri[3, 40:44, 40:44] = 1
        fp_norm, mask, thr = write_session(d, norm, "image.npy", peri=peri)
        legacy_before = tree_hash(d / "label_maker_session")
        rep = UNI.unify_case(d / "image_hu.npy")
        assert rep["action"] == "migrated", rep
        new = d / "label_maker_session"
        fp_hu = LMR.volume_fingerprint(np.load(d / "image_hu.npy"))
        order, st, m, msg, layers = LMR.find_session_ex(d / "image_hu.npy", SHAPE, fp_hu)
        assert (
            st is not None
            and st.reviewed_indices() == [3, 5]
            and np.array_equal(m[[3, 5]], mask[[3, 5]])
            and np.array_equal(layers["thrombus"], thr)
            and np.array_equal(layers["periaortic"], peri)
        )
        status = json.loads((new / LMR.STATUS_NAME).read_text(encoding="utf-8"))
        assert (
            status["image_file"] == "image_hu.npy"
            and status["events"][-1]["action"] == "migrated_session"
            and not LMR.verify_layers(new, status)
        )
        bk = Path(rep["migration"]["backup"])
        moved = [p for p in bk.iterdir() if p.is_dir()]
        assert (
            moved and tree_hash(moved[0]) == legacy_before
        )  # a regi munkamenet bajtra valtozatlanul megmaradt a mentesben
        assert len(list(d.glob("label_maker_session*"))) == 2 and not list(
            d.glob("*migrating*")
        )  # fo mappa + a legacy mentes; nincs ketto aktiv
        assert UNI.unify_case(d / "image_hu.npy")["action"] == "none"  # ujra futtatva nem tortenik semmi


def test_conflict_changes_nothing():
    with tempfile.TemporaryDirectory() as t:
        d = Path(t)
        hu, norm = make_pair(d)
        write_session(d, norm, "image.npy", sessdir="label_maker_session_legacyfp", edited=(3,))
        write_session(d, hu, "image_hu.npy", sessdir="label_maker_session", edited=(6, 7))
        before = tree_hash(d)
        rep = UNI.unify_case(d / "image_hu.npy")
        assert rep["action"] == "conflict" and "UTKOZES" in rep["messages"][0] and tree_hash(d) == before


def test_geometry_mismatch_changes_nothing():
    with tempfile.TemporaryDirectory() as t:
        d = Path(t)
        hu, norm = make_pair(d)
        write_session(d, norm, "image.npy")
        np.save(d / "image.npy", np.roll(norm, 1, axis=0))  # a ket kep NEM azonos racs
        # a session az uj image.npy-hez kotott ujjlenyomatot kapja
        write_session(d, np.roll(norm, 1, axis=0), "image.npy")
        before = tree_hash(d)
        rep = UNI.unify_case(d / "image_hu.npy")
        assert rep["action"] == "conflict" and "NEM egyezik" in rep["messages"][0] and tree_hash(d) == before


def test_empty_hu_session_moves_to_backup_after_migration():
    with tempfile.TemporaryDirectory() as t:
        d = Path(t)
        hu, norm = make_pair(d)
        write_session(d, norm, "image.npy")
        fp_hu = LMR.volume_fingerprint(hu)
        st = LMR.ReviewState(
            SHAPE[0], d.name, "image_hu.npy", SHAPE, fp_hu
        )  # szerkesztes nelkuli (automatikus) hu-munkamenet
        st.save_session(d / f"label_maker_session_{fp_hu[:8]}", None, thrombus=np.zeros(SHAPE, np.uint8), backup=False)
        rep = UNI.unify_case(d / "image_hu.npy")
        assert rep["action"] == "migrated" and not (d / f"label_maker_session_{fp_hu[:8]}").exists()
        assert any(
            p.name.startswith(f"label_maker_session_{fp_hu[:8]}") for p in Path(rep["migration"]["backup"]).iterdir()
        )


def test_suffixed_session_is_found_on_reopen():
    with tempfile.TemporaryDirectory() as t:  # korabbi hiba: a szuffixes munkamenet-mappa nem toltodott vissza
        d = Path(t)
        hu, norm = make_pair(d)
        write_session(d, norm, "image.npy")  # a fo mappa az image.npy-e
        fp_hu, mask, thr = write_session(
            d, hu, "image_hu.npy", sessdir=f"label_maker_session_{LMR.volume_fingerprint(hu)[:8]}", edited=(8,)
        )
        order, st, m, msg, layers = LMR.find_session_ex(d / "image_hu.npy", SHAPE, fp_hu)
        assert st is not None and st.reviewed_indices() == [8] and np.array_equal(m[8], mask[8])


def test_multiple_sessions_for_same_image_warn_without_changes():
    with tempfile.TemporaryDirectory() as t:
        d = Path(t)
        hu, norm = make_pair(d)
        (d / "image.npy").unlink()  # nincs masik kepvaltozat
        write_session(d, hu, "image_hu.npy", sessdir="label_maker_session", edited=(2,))
        write_session(d, hu, "image_hu.npy", sessdir="label_maker_session_radiologus", edited=(7, 8))
        before = tree_hash(d)
        rep = UNI.unify_case(d / "image_hu.npy")
        assert rep["action"] == "conflict" and "UTKOZES" in rep["messages"][0] and tree_hash(d) == before


if __name__ == "__main__":
    ts = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in ts:
        t()
        print("OK  ", t.__name__)
    print(f"\n{len(ts)}/{len(ts)} teszt OK")
