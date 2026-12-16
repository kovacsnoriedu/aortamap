"""VALODI eset masolatan: az image.npy-hez kotott, korabban kijavitott munkamenet atallitasa az image_hu.npy egyseges utjara (veszteseg nelkul), mentes, ujranyitas.
A forras CSAK olvasva (a teszt az atmasolt fajlokon dolgozik; a forras hash-e a vegen ellenorizve).
Hasznalat: py -3.13 tests_label_maker/test_real_unify.py --src <eset-mappa image.npy + image_hu.npy + label_maker_session> [--prelabel <mappa>] [--model <best_model.pt>]"""

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", os.path.join(os.environ.get("SystemRoot", "C:/Windows"), "Fonts"))
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def tree(d):
    return {str(p.relative_to(d)): sha(p) for p in sorted(Path(d).rglob("*")) if p.is_file()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--prelabel", default=None)
    ap.add_argument("--model", default=None)
    a = ap.parse_args()
    src = Path(a.src)
    import label_maker as lm
    import label_maker_review as LMR
    import label_maker_unify as UNI
    from PySide6.QtWidgets import QApplication, QMessageBox

    app = QApplication(sys.argv)
    results = []

    def check(name, cond, extra=""):
        results.append(bool(cond))
        print(("OK   " if cond else "FAIL ") + name + (f"  [{extra}]" if extra else ""), flush=True)

    warned = []
    QMessageBox.warning = staticmethod(
        lambda *a_, **k: (warned.append(a_[2] if len(a_) > 2 else ""), QMessageBox.StandardButton.Ok)[1]
    )
    src_tree = {k: v for k, v in tree(src).items() if not k.startswith("label_maker_session") or True}
    work = Path(tempfile.mkdtemp(prefix="real_unify_"))
    case = work / "case"
    case.mkdir()
    for name in ("image.npy", "image_hu.npy", "image_hu.meta.json", "ground_truth.npy", "prediction.npy"):
        if (src / name).exists():
            shutil.copy2(src / name, case / name)
    for d in src.glob("label_maker_session*"):
        shutil.copytree(d, case / d.name)
    pre = Path(a.prelabel) if a.prelabel else src / "prelabel"
    if pre.is_dir():
        shutil.copytree(pre, case / "prelabel")
    sess = case / "label_maker_session"
    leg_mask = np.load(sess / "manual_mask.npy")
    leg_thr = np.load(sess / "thrombus_mask.npy") if (sess / "thrombus_mask.npy").exists() else None
    leg_status = json.loads((sess / "review_status.json").read_text(encoding="utf-8"))
    leg_rev = sorted(int(z) for z in leg_status["reviewed_slices_0based"])
    leg_edit = sorted(int(z) for z in np.where(leg_mask.reshape(leg_mask.shape[0], -1).any(axis=1))[0])
    legacy_tree = tree(sess)
    hu = np.load(case / "image_hu.npy", mmap_mode="r")
    nm = np.load(case / "image.npy", mmap_mode="r")
    hc = UNI.check_hu(hu, {"image_domain": "hu"})
    eq = UNI.check_equivalent(hu, nm)
    check(
        "0a. az image_hu.npy valodi HU-adat (nem normalizalt)",
        hc["ok"],
        f"p1={hc['hu_p1']:.0f} p99={hc['hu_p99']:.0f} kitoltes={hc['padding_fraction']:.3f}",
    )
    check(
        "0b. az image.npy es az image_hu.npy azonos racs: meret, szeletsorrend, terbeli megfeleles, ertek",
        eq["ok"],
        f"median err {eq['err_median']:.4f} p99 {eq['err_p99']:.4f} min corr {eq['min_corr']:.5f} eltolas {eq['inplane_shifts']} szomszed-jobb {eq['neighbor_better_count']}",
    )

    def newwin(path):
        w = lm.LabelMakerWindow()
        if a.model:
            w.prediction_adapter.load(Path(a.model))
            w._set_model_label(Path(a.model))
        w.open_image_path(path)
        return w

    # ---- 1. a regi utat (image.npy) nyitjuk -> az egyseges ut (image_hu.npy), a munkamenet atkerul
    w = newwin(case / "image.npy")
    check(
        "1a. az image.npy megnyitasa az image_hu.npy-t nyitja meg (egyetlen ut)",
        w.volume.image_path.name == "image_hu.npy" and not warned,
    )
    check("1b. reviewed szeletek azonosak a regi mentessel", w.review.reviewed_indices() == leg_rev)
    check(
        "1c. a kezzel javitott lumen/fal maszk BIT-azonos (minden szerkesztett szeleten)",
        all(np.array_equal(w.volume.manual_mask[z], leg_mask[z]) for z in leg_edit),
    )
    if leg_thr is not None:
        check(
            "1d. a thrombus-reteg BIT-azonos (az egesz terfogaton)",
            w.volume.thrombus is not None and np.array_equal(w.volume.thrombus, (leg_thr > 0).astype(np.uint8)),
        )
    check("1e. a periaortic-reteg uj, ures", w.volume.periaortic is None or not w.volume.periaortic.any())
    check(
        "1f. az image_hu.npy (HU) ablakolasa: Vascular / CTA alapertelmezes",
        w.window_preset == "Vascular / CTA" and w._img_is_hu,
    )
    legacy_dirs = sorted(p for p in case.glob("label_maker_session_legacy_*") if p.is_dir())
    kept = [q for p in legacy_dirs for q in p.iterdir() if q.is_dir() and (q / "review_status.json").exists()]
    check(
        "1g. a regi (image.npy-hez kotott) munkamenet BAJTRA azonosan megmaradt az elkulonitett mentesben",
        any(tree(q) == legacy_tree for q in kept),
        f"{len(kept)} mentett mappa",
    )
    active = [
        p
        for p in case.glob("label_maker_session*")
        if p.is_dir() and not p.name.startswith("label_maker_session_legacy_")
    ]
    check(
        "1h. az aktiv munkamenet egyetlen (nincs ketto ugyanahhoz a beteghez)",
        len(active) == 1,
        ", ".join(p.name for p in active),
    )
    status_new = json.loads((active[0] / "review_status.json").read_text(encoding="utf-8"))
    check(
        "1i. a status: approved_at idobelyegek es hash-ek valtozatlanok, a naplo 'migrated_session' esemenyt kapott",
        all(
            status_new["slices"][str(z)]["approved_at"] == leg_status["slices"][str(z)]["approved_at"]
            and status_new["slices"][str(z)]["approved_hash"] == leg_status["slices"][str(z)]["approved_hash"]
            for z in leg_rev
        )
        and status_new["events"][-1]["action"] == "migrated_session",
    )
    if a.model:  # modell-ujrafuttatas: a javitott szeletek valtozatlanok
        snap = {z: (w.volume.manual_mask[z].copy(), w._thrombus_slice_copy(z)) for z in leg_edit}
        w.run_prediction(silent=False)
        w.init_thrombus_candidate(silent=True)
        check(
            "1j. modell-ujrafuttatas utan a javitott szeletek valtozatlanok",
            all(
                np.array_equal(w.volume.manual_mask[z], snap[z][0])
                and np.array_equal(w._thrombus_slice_copy(z), snap[z][1])
                for z in leg_edit
            ),
        )
    # ---- 2. periaortic hozzaadasa, mentes, ujraindulas (a regi es az uj utvonallal is)
    z_rev = leg_rev[len(leg_rev) // 2]
    exp = np.zeros((256, 256), np.uint8)
    w.set_slice(z_rev)
    w._set_brush_radius(5)
    w._set_annotation_class(5)
    w._set_edit_mode("draw")
    w.begin_stroke()
    for x, y in ((70, 70), (78, 74)):
        w.apply_brush(x, y)
        yy, xx = np.ogrid[:256, :256]
        exp[(xx - x) ** 2 + (yy - y) ** 2 <= 25] = 1
    w.end_stroke()
    w.save_session(silent=True)
    thr_keep = None if w.volume.thrombus is None else w.volume.thrombus.copy()
    w.close()
    w.deleteLater()
    for label, path in (("image_hu.npy", case / "image_hu.npy"), ("image.npy (atiranyitva)", case / "image.npy")):
        w2 = newwin(path)
        check(
            f"2a. ujranyitas ({label}): reviewed azonos, a regi harom cimke bit-azonos, a periaortic visszajott",
            w2.volume.image_path.name == "image_hu.npy"
            and w2.review.reviewed_indices() == leg_rev
            and all(np.array_equal(w2.volume.manual_mask[z], leg_mask[z]) for z in leg_edit)
            and (thr_keep is None or np.array_equal(w2.volume.thrombus, thr_keep))
            and np.array_equal(w2.volume.periaortic[z_rev] > 0, exp > 0),
        )
        w2.close()
        w2.deleteLater()
    active = [
        p
        for p in case.glob("label_maker_session*")
        if p.is_dir() and not p.name.startswith("label_maker_session_legacy_")
    ]
    check("2b. a tobbszori megnyitas / mentes utan is egyetlen aktiv munkamenet van", len(active) == 1)
    # ---- 3. modell-bemenet: az image.npy es az image_hu.npy (belso normalizalas) elorejelzesenek egyezese (informacio)
    if a.model:
        ad = lm.PredictionAdapter()
        ad.load(Path(a.model))
        z0 = w.volume.depth // 2 if False else 200
        sub_hu = np.asarray(hu[z0 : z0 + 10])
        sub_nm = np.asarray(nm[z0 : z0 + 10])
        p_hu = ad.predict_volume(sub_hu)
        p_nm = ad.predict_volume(sub_nm)
        agree = float((p_hu == p_nm).mean())
        fg = (p_hu > 0) | (p_nm > 0)
        dice = lambda c: (
            2 * float(((p_hu == c) & (p_nm == c)).sum()) / max(1, float((p_hu == c).sum() + (p_nm == c).sum()))
        )
        print(
            f"INFO modell-bemenet: pixel-egyezes {agree:.5f} | lumen Dice {dice(1):.4f} | fal Dice {dice(2):.4f} (image.npy vs image_hu.npy, belso normalizalas)"
        )
    # ---- 4. forras valtozatlan
    check("4. a forrasmappa fajljai BIT-azonosak (a teszt csak a masolaton dolgozott)", tree(src) == src_tree)
    shutil.rmtree(work, ignore_errors=True)
    ok = all(results)
    print(f"\nVALODI-EGYSEGESITES TESZT {'PASS' if ok else 'FAIL'}: {sum(results)}/{len(results)}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
