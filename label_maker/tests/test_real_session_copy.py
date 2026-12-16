"""VALODI, korabban kijavitott mentes MASOLATAN: betoltes -> periaortic jeloles hozzaadasa -> mentes -> ujraindulas es visszatoltes -> export. Pixelre pontos osszehasonlitas.
Az eredeti forrasmappa csak OLVASVA (a teszt az atmasolt fajlokon dolgozik; a forras hash-e a vegen ellenorizve).
Hasznalat: py -3.13 tests_label_maker/test_real_session_copy.py --src <eset-mappa> [--prelabel <prelabel-mappa>] [--model <best_model.pt>] [--image image_hu.npy]
Az eset-mappa: image_hu.npy (+meta) es a label_maker_session\\ (regi mentes; thrombus_mask.npy-val) es/vagy a regi Save-As fajlok (manual_mask.npy, _thrombus.npy, _review_status.json)."""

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--prelabel", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--image", default="image_hu.npy")
    a = ap.parse_args()
    src = Path(a.src)
    import label_maker as lm
    import label_maker_review as LMR
    import label_ops as LO
    from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

    app = QApplication(sys.argv)
    results = []

    def check(name, cond, extra=""):
        results.append(bool(cond))
        print(("OK   " if cond else "FAIL ") + name + (f"  [{extra}]" if extra else ""), flush=True)

    src_files = [p for p in src.rglob("*") if p.is_file() and "_backup" not in p.parts]
    src_hash = {str(p.relative_to(src)): sha(p) for p in src_files}
    work = Path(tempfile.mkdtemp(prefix="real_copy_"))
    case = work / "case"
    case.mkdir()
    for name in (a.image, "image_hu.meta.json", "ground_truth.npy", "prediction.npy"):
        if (src / name).exists():
            shutil.copy2(src / name, case / name)
    if (src / "label_maker_session").is_dir():
        shutil.copytree(src / "label_maker_session", case / "label_maker_session")
    pre = Path(a.prelabel) if a.prelabel else (src / "prelabel")
    if pre.is_dir():
        shutil.copytree(pre, case / "prelabel")
    img = case / a.image
    gt = case / "ground_truth.npy"
    sess = case / "label_maker_session"
    orig_mask = np.load(sess / "manual_mask.npy")
    orig_thr = np.load(sess / "thrombus_mask.npy") if (sess / "thrombus_mask.npy").exists() else None
    orig_status = json.loads((sess / "review_status.json").read_text(encoding="utf-8"))
    orig_rev = sorted(int(z) for z in orig_status["reviewed_slices_0based"])
    orig_edit = sorted(int(z) for z in np.where(orig_mask.reshape(orig_mask.shape[0], -1).any(axis=1))[0])
    print(
        f"forras: {src.name}  eredeti mentes: {len(orig_edit)} szerkesztett, {len(orig_rev)} reviewed szelet, thrombus-reteg: {orig_thr is not None}"
    )

    def newwin():
        w = lm.LabelMakerWindow()
        if a.model:
            w.prediction_adapter.load(Path(a.model))
            w._set_model_label(Path(a.model))
        w.open_image_path(img, gt if gt.exists() else None)
        return w

    # ---- 1. betoltes: a regi mentes valtozatlanul jon be
    w = newwin()
    check(
        "1a. a regi mentes betoltodott (nem 'mas kephez tartozo')",
        w.review is not None and w.review.source == "session",
        w.review.source if w.review else "-",
    )
    check("1b. a reviewed szeletek azonosak a regi mentessel", w.review.reviewed_indices() == orig_rev)
    check(
        "1c. a kezzel javitott lumen/fal maszk BIT-azonos (minden szerkesztett szeleten)",
        all(np.array_equal(w.volume.manual_mask[z], orig_mask[z]) for z in orig_edit),
    )
    if orig_thr is not None:
        check(
            "1d. a thrombus-reteg BIT-azonos (az egesz terfogaton, a pre-label nem irta felul)",
            w.volume.thrombus is not None and np.array_equal(w.volume.thrombus, (orig_thr > 0).astype(np.uint8)),
        )
    check(
        "1e. a periaortic-reteg uj es UARES (a regi mentesben nincs)",
        w.volume.periaortic is None or not w.volume.periaortic.any(),
    )
    snap = {z: (w.volume.manual_mask[z].copy(), w._thrombus_slice_copy(z)) for z in orig_edit}
    if a.model:
        w.run_prediction(silent=False)
        w.init_thrombus_candidate(silent=True)
        check(
            "1f. modell-ujrafuttatas + thrombus pre-label utan a javitott szeletek valtozatlanok",
            all(
                np.array_equal(w.volume.manual_mask[z], snap[z][0])
                and np.array_equal(w._thrombus_slice_copy(z), snap[z][1])
                for z in orig_edit
            )
            and w.review.reviewed_indices() == orig_rev,
        )

    # ---- 2. periaortic jeloles: egy reviewed szeleten es egy eddig nem szerkesztett szeleten
    z_rev = orig_rev[len(orig_rev) // 2]
    z_new = next(z for z in range(w.volume.depth // 3, w.volume.depth) if z not in orig_edit)
    expected = np.zeros(w.volume.image.shape, np.uint8)

    def peri_stroke(z, pts, r):
        w.set_slice(z)
        w._set_brush_radius(r)
        w._set_annotation_class(5)
        w._set_edit_mode("draw")
        w.begin_stroke()
        for x, y in pts:
            w.apply_brush(x, y)
            yy, xx = np.ogrid[:256, :256]
            expected[z][(xx - x) ** 2 + (yy - y) ** 2 <= r * r] = 1
        w.end_stroke()

    base_new = lm._safe_slice(w._edit_base_volume(), z_new).copy()
    peri_stroke(z_rev, [(60, 60), (66, 63), (72, 66)], 5)
    peri_stroke(z_new, [(50, 200), (56, 202)], 4)
    w.set_slice(z_rev)
    w._set_annotation_class(1)
    check(
        "2a. a periaortic-jeloles a reviewed szeleten: reviewed marad, a lumen/fal/thrombus valtozatlan",
        w.review.reviewed[z_rev]
        and np.array_equal(w.volume.manual_mask[z_rev], orig_mask[z_rev])
        and (orig_thr is None or np.array_equal(w._thrombus_slice_copy(z_rev), (orig_thr[z_rev] > 0).astype(np.uint8))),
    )
    check(
        "2b. a periaortic-jeloles a korabban nem szerkesztett szeleten: a megjelenitett (alap) maszk befagy, reviewed lesz",
        np.array_equal(w.volume.manual_mask[z_new], base_new) and w.review.reviewed[z_new],
    )
    reviewed_expected = sorted(set(orig_rev) | {z_new})
    check("2c. a reviewed-halmaz = regi + az uj szelet", w.review.reviewed_indices() == reviewed_expected)

    # ---- 3. mentes (autosave/flush), bezaras, ujraindulas
    w.save_session(silent=True)
    s_after = json.loads((sess / "review_status.json").read_text(encoding="utf-8"))
    bks = LMR.list_backups(sess)
    check(
        "3a. az eredeti (regi) mentes a mentes elott elkulonitett biztonsagi mentesbe kerult, es BIT-azonos",
        len(bks) >= 1
        and LMR._backup_is_valid(bks[0])
        and np.array_equal(np.load(bks[0] / "layers.npz")["manual_mask"], orig_mask)
        and (orig_thr is None or np.array_equal(np.load(bks[0] / "layers.npz")["thrombus"], orig_thr)),
    )
    w.close()
    w.deleteLater()
    w2 = newwin()
    check(
        "3b. ujraindulas: a reviewed szeletek megmaradtak (regi + uj)",
        w2.review.reviewed_indices() == reviewed_expected,
    )
    thr_edit_ok = orig_thr is None or all(
        np.array_equal(w2.volume.thrombus[z], (orig_thr[z] > 0).astype(np.uint8)) for z in orig_edit
    )
    unedited = [z for z in range(w2.volume.depth) if z not in set(reviewed_expected)]
    auto_changed = (
        0
        if orig_thr is None
        else sum(1 for z in unedited if not np.array_equal(w2.volume.thrombus[z], (orig_thr[z] > 0).astype(np.uint8)))
    )
    check(
        "3c. ujraindulas: a REGI harom cimke pixelrol pixelre valtozatlan a 20 eredeti (kezzel javitott) szeleten: lumen/fal maszk + thrombus",
        all(np.array_equal(w2.volume.manual_mask[z], orig_mask[z]) for z in orig_edit) and thr_edit_ok,
        f"informacio: {auto_changed} NEM javitott szeleten az AUTOMATIKUS thrombus pre-label {'ujraszamolodott a modell-ujrafuttatas miatt' if a.model else 'valtozatlan'}",
    )
    check(
        "3d. ujraindulas: az uj periaortic-jeloles pixelre pontosan visszajott",
        w2.volume.periaortic is not None and np.array_equal(w2.volume.periaortic, expected),
        f"{int(expected.sum())} px",
    )
    check(
        "3e. az approved_at idobelyegek a regi szeleteken valtozatlanok",
        all(s_after["slices"][str(z)]["approved_at"] == orig_status["slices"][str(z)]["approved_at"] for z in orig_rev),
    )
    # ---- 4. export
    out = work / "export"
    out.mkdir()
    sm = w2.export_reviewed_to(out)
    d = Path(sm["out_dir"])
    lab = np.load(next(d.glob("*_reviewed_labels.npy")))
    pa = np.load(next(q for q in d.glob("*_periaortic.npy")))
    check(
        "4a. export: a regi cimkek (lumen/fal) azonosak a reviewed szeleteken, a periaortic KULON fajlban hianytalan",
        all(np.array_equal(lab[z], orig_mask[z]) for z in orig_rev)
        and all(np.array_equal(pa[z], expected[z]) for z in reviewed_expected)
        and set(np.unique(lab).tolist()) <= {0, 1, 2, 3},
    )
    if orig_thr is not None:
        th_ex = np.load(next(q for q in d.glob("*_thrombus.npy") if "with_thrombus" not in q.name))
        th_exp = np.zeros_like(th_ex)
        for z in orig_rev:
            th_exp[z] = (orig_thr[z] > 0) & (orig_mask[z] == 2)
        check(
            "4b. export: a thrombus a regi szeleteken azonos",
            all(np.array_equal(th_ex[z], th_exp[z]) for z in orig_rev),
        )
    w2.close()

    # ---- 5. a regi Save-As (v1) fajlok: manual_mask.npy (+ _thrombus.npy, _review_status.json) betoltese
    if (src / "manual_mask.npy").exists():
        case2 = work / "case_saveas"
        case2.mkdir()
        for name in (a.image, "image_hu.meta.json", "ground_truth.npy"):
            if (src / name).exists():
                shutil.copy2(src / name, case2 / name)
        for f in src.glob("manual_mask*"):
            shutil.copy2(f, case2 / f.name)
        if pre.is_dir():
            shutil.copytree(pre, case2 / "prelabel")
        w3 = lm.LabelMakerWindow()
        if a.model:
            w3.prediction_adapter.load(Path(a.model))
            w3._set_model_label(Path(a.model))
        w3.open_image_path(
            case2 / a.image, case2 / "ground_truth.npy" if (case2 / "ground_truth.npy").exists() else None
        )
        w3.import_annotation(case2 / "manual_mask.npy")
        mm = np.load(case2 / "manual_mask.npy")
        tm = np.load(case2 / "manual_mask_thrombus.npy") if (case2 / "manual_mask_thrombus.npy").exists() else None
        zi = [z for z in range(mm.shape[0]) if w3.review.edited[z]]
        check(
            "5a. regi Save-As (manual_mask.npy) betoltese: a maszk pixelre azonos, a periaortic ures",
            all(np.array_equal(w3.volume.manual_mask[z], mm[z]) for z in zi)
            and len(zi) > 0
            and (w3.volume.periaortic is None or not w3.volume.periaortic.any()),
            f"{len(zi)} szerkesztett szelet",
        )
        if tm is not None:
            check(
                "5b. regi Save-As: a thrombus a szerkesztett szeleteken azonos",
                all(np.array_equal(w3.volume.thrombus[z], (tm[z] > 0).astype(np.uint8)) for z in zi),
            )
        w3.close()
    # ---- 6. az eredeti forras valtozatlan
    now_hash = {str(p.relative_to(src)): sha(p) for p in src.rglob("*") if p.is_file() and "_backup" not in p.parts}
    check("6. az eredeti forrasmappa fajljai BIT-azonosak (a teszt csak a masolaton dolgozott)", now_hash == src_hash)
    shutil.rmtree(work, ignore_errors=True)
    ok = all(results)
    print(f"\nVALODI-MENTES TESZT {'PASS' if ok else 'FAIL'}: {sum(results)}/{len(results)}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
