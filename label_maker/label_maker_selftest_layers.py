"""Label Maker onteszt, 13. szakasz: negy cimke (lumen / wall / thrombus + KULON retegu Periaortic), masolas / visszavonas, mentes / visszatoltes / export,
regi (haromcimkes) mentesek, ismetelt reviewed, mentesi vedelem + biztonsagi mentes, ablakolas, ecsetkurzor, also sav. Fej nelkul (offscreen).
A label_maker_selftest.run() hivja; a ctx a 12. szakasz allapota (new_win, img, gt, work, ...)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def run(lm, ctx: dict, check) -> None:
    import label_ops as LO
    import label_maker_review as LMR
    from PySide6.QtCore import QPoint, QRect
    from PySide6.QtGui import QShortcut
    from PySide6.QtWidgets import QFileDialog, QMessageBox, QPushButton
    from scipy import ndimage as ndi

    new_win, work, depth, zS = ctx["new_win"], ctx["work"], ctx["depth"], ctx["zS"]
    sm3, rev_now, save_target3, dialogs = ctx["sm3"], ctx["rev_now"], ctx["save_target3"], ctx["dialogs"]
    app = lm.QApplication.instance()
    real_save = QFileDialog.getSaveFileName

    def pump(n=4):
        for _ in range(n):
            app.processEvents()

    def sc(win, key):
        return [s for s in win.findChildren(QShortcut) if s.key().toString() == key][0]

    def stroke(win, cls, mode, x, y, z=None, radius=2):
        z = zS if z is None else z
        win.set_slice(z)
        win._set_brush_radius(radius)
        win._set_annotation_class(cls)
        win._set_edit_mode(mode)
        win.begin_stroke()
        win.apply_brush(x, y)
        win.end_stroke()

    def triple(win, y, x, z=None):
        z = zS if z is None else z
        th = int(win.volume.thrombus[z][y, x]) if win.volume.thrombus is not None else 0
        pa = int(win.volume.periaortic[z][y, x]) if win.volume.periaortic is not None else 0
        return int(win.volume.manual_mask[z][y, x]), th, pa

    def state(win, z):
        return (win.volume.manual_mask[z].copy(), win._thrombus_slice_copy(z), win._periaortic_slice_copy(z))

    def same(a, b):
        return all(np.array_equal(p, q) for p, q in zip(a, b))

    # ================================================================== 13A. cimkek: UI, rajzolas / torles, retegek fuggetlensege
    w = new_win()
    check(
        "13a. Periaortic gomb (id 5), P gyorsbillentyu, atlatszosagi csuszkak (L W T P); a meglevo azonositok valtozatlanok (1,2,3,4), uj: 5",
        w.class_five_button.text() == "Periaortic"
        and w.class_group.id(w.class_five_button) == 5
        and (LO.LUMEN, LO.WALL, LO.PLAQUE, LO.THROMBUS, LO.PERIAORTIC) == (1, 2, 3, 4, 5)
        and any(s.key().toString() == "P" for s in w.findChildren(QShortcut))
        and hasattr(w, "periaortic_overlay_slider"),
    )
    labels = [l.text() for l in w.findChildren(lm.QLabel)]
    check("13b. az Opacity-sor rovidítései: L, W, T, P", all(t in labels for t in ("L", "W", "T", "P")))
    pred_before = None if w.volume.prediction is None else w.volume.prediction.copy()
    cur = w._current_label_slice(zS).copy()
    bg = np.argwhere(ndi.binary_erosion(cur == 0, iterations=10))
    lum = np.argwhere(ndi.binary_erosion(cur == 1, iterations=5))
    wal = np.argwhere(ndi.binary_erosion(cur == 2, iterations=3))
    check(
        "13c. a teszt-szeleten van hatter, lumen es fal", len(bg) > 30 and len(lum) > 0 and len(wal) > 0, f"szelet {zS}"
    )
    yb, xb = (int(v) for v in bg[len(bg) // 2])
    yl, xl = (int(v) for v in lum[len(lum) // 2])
    yw, xw = (int(v) for v in wal[len(wal) // 2])
    assert w.volume.periaortic is None or not w.volume.periaortic.any()
    check(
        "13d. a periaortic-reteg alapbol ures (a regi mentesekben nincs)",
        w.volume.periaortic is None or not w.volume.periaortic.any(),
    )

    stroke(w, 5, "draw", xb, yb)
    check(
        "13e. periaortic RAJZOLAS a hatterre: peri=1, a maszk / thrombus valtozatlan",
        triple(w, yb, xb) == (0, 0, 1),
        str(triple(w, yb, xb)),
    )
    stroke(w, 4, "draw", xw, yw)
    t0 = triple(w, yw, xw)
    stroke(w, 5, "draw", xw, yw)
    check(
        "13f. periaortic RAJZOLAS thrombusos falra: atfed, a fal-regio + thrombus valtozatlan (nem torlodik semmi)",
        t0 == (2, 1, 0) and triple(w, yw, xw) == (2, 1, 1),
        f"{t0} -> {triple(w, yw, xw)}",
    )
    stroke(w, 2, "draw", xw, yw)
    check(
        "13g. WALL rajzolas a periaorticra: tiszta fal lesz, a periaortic MEGMARAD",
        triple(w, yw, xw) == (2, 0, 1),
        str(triple(w, yw, xw)),
    )
    stroke(w, 1, "draw", xw, yw)
    check(
        "13h. LUMEN rajzolas a periaorticra: lumen lesz, a periaortic MEGMARAD",
        triple(w, yw, xw) == (1, 0, 1),
        str(triple(w, yw, xw)),
    )
    stroke(w, 1, "erase", xw, yw)
    check("13i. LUMEN torles a periaorticot nem torli", triple(w, yw, xw) == (0, 0, 1), str(triple(w, yw, xw)))
    stroke(w, 5, "erase", xw, yw)
    check("13j. periaortic TORLES csak a periaorticot torli", triple(w, yw, xw) == (0, 0, 0), str(triple(w, yw, xw)))
    stroke(w, 2, "draw", xw, yw)
    stroke(w, 4, "draw", xw, yw)
    stroke(w, 5, "draw", xw, yw)
    full_before = (triple(w, yw, xw),)
    stroke(w, 5, "erase", xw, yw)
    check("13k. periaortic torles a fal+thrombust nem erinti", triple(w, yw, xw) == (2, 1, 0), str(triple(w, yw, xw)))
    stroke(w, 4, "erase", xw, yw)
    stroke(w, 5, "draw", xw, yw)
    stroke(w, 2, "erase", xw, yw)
    check("13l. thrombus / wall torles a periaorticot nem erinti", triple(w, yw, xw)[2] == 1, str(triple(w, yw, xw)))
    stroke(w, 5, "erase", xw, yw)
    y2, x2 = (int(v) for v in bg[len(bg) // 3])
    stroke(w, 5, "draw", x2, y2)
    ok_d = triple(w, y2, x2) == (0, 0, 1)
    w.undo()
    ok_u = triple(w, y2, x2) == (0, 0, 0)
    w.redo()
    ok_r = triple(w, y2, x2) == (0, 0, 1)
    check("13m. periaortic: rajzolas -> Undo -> Redo", ok_d and ok_u and ok_r, f"{ok_d} {ok_u} {ok_r}")
    stroke(w, 2, "draw", xl, yl)
    wall_state = state(w, zS)
    w.undo()
    check(
        "13n. egy WALL-vonas Undo-ja a periaorticot nem erinti", np.array_equal(w.volume.periaortic[zS], wall_state[2])
    )
    w.redo()
    check(
        "13o. invarians: thrombus ⊂ fal-regio a szerkesztesek utan",
        not ((w.volume.thrombus[zS] > 0) & (w.volume.manual_mask[zS] != 2)).any(),
    )

    # ================================================================== 13B. masolas: a nem erintett cimkek valtozatlansaga
    big = 6
    stroke(w, 5, "draw", x2, y2, radius=big)
    for direction, key, dz in ((+1, "Ctrl+V", zS + 1), (-1, "Ctrl+Shift+V", zS - 1)):
        for label, nm in ((5, "periaortic"), (1, "lumen"), (2, "wall"), (4, "thrombus")):
            w.set_slice(zS)
            w._set_annotation_class(label)
            src_snap = state(w, zS)
            dst_snap = (w._current_label_slice(dz).copy(), w._thrombus_slice_copy(dz), w._periaortic_slice_copy(dz))
            sc(w, key).activated.emit()
            after = state(w, dz)
            src_set = LO.label_set(src_snap[0], src_snap[1], label, src_snap[2])
            ok_set = np.array_equal(LO.label_set(after[0], after[1], label, after[2]), src_set)
            if label == 5:
                untouched = np.array_equal(after[0], dst_snap[0]) and np.array_equal(
                    after[1], dst_snap[1]
                )  # mask + thrombus valtozatlan
            else:
                untouched = np.array_equal(after[2], dst_snap[2])  # periaortic valtozatlan
            inv = not ((after[1] > 0) & (after[0] != 2)).any()
            src_same = same(state(w, zS), src_snap)
            check(
                f"13p. Ctrl+{'Shift+' if direction < 0 else ''}V {nm}: azonos pixelhalmaz a {'kovetkezo' if direction > 0 else 'elozo'} szeleten, a nem erintett retegek valtozatlanok, a forras valtozatlan",
                ok_set
                and untouched
                and inv
                and src_same
                and bool(w.review.edited[dz])
                and (int(src_set.sum()) > 0 or label in (1, 2, 4)),
                f"{int(src_set.sum())} px",
            )
            w.undo()
            back = (w.volume.manual_mask[dz], w._thrombus_slice_copy(dz), w._periaortic_slice_copy(dz))
            check(
                f"13q. {nm} beillesztes Undo-ja: mind a harom reteg a beillesztes elotti allapot",
                same(back, dst_snap)
                if bool(w.review.edited[dz])
                else (np.array_equal(back[1], dst_snap[1]) and np.array_equal(back[2], dst_snap[2])),
            )

    # --- THROMBUS masolas (vizsgalat): nem szerkesztett, pre-label jeloltet tartalmazo forrasszelet; kikapcsolt thrombus; gombnyomas-uton (QTest)
    zc = next(
        (
            z
            for z in range(1, depth - 1)
            if not w._is_edited(z)
            and not w._is_edited(z + 1)
            and w.volume.thrombus is not None
            and w.volume.thrombus[z].any()
        ),
        None,
    )
    if zc is not None:
        w.set_slice(zc)
        w._set_annotation_class(4)
        src_set = LO.label_set(w._current_label_slice(zc), w.volume.thrombus[zc], 4).copy()
        other = w._periaortic_slice_copy(zc + 1)
        sc(w, "Ctrl+V").activated.emit()
        check(
            "13r. THROMBUS masolas nem szerkesztett (pre-label) forrasszeletrol: azonos pixelhalmaz, a periaortic valtozatlan",
            np.array_equal(LO.label_set(w.volume.manual_mask[zc + 1], w.volume.thrombus[zc + 1], 4), src_set)
            and int(src_set.sum()) > 0
            and np.array_equal(w._periaortic_slice_copy(zc + 1), other),
            f"{int(src_set.sum())} px",
        )
        w.undo()
    else:
        check("13r. THROMBUS masolas nem szerkesztett forrasszeletrol (nincs ilyen szelet - kihagyva)", True)
    # --- Thrombus OFF: CSAK az automatikus pre-label kapcsol ki; a kezi thrombus-kezeles fuggetlen (rajzolas / masolas / torles / mentes / visszatoltes)
    w.set_thrombus_enabled(False)
    w._set_annotation_class(4)
    check(
        "13s. Thrombus OFF: a Thrombus osztaly valaszthato, a gomb latszik",
        w.annotation_class == 4 and w.class_four_button.isVisibleTo(w) and w.class_four_button.isEnabled(),
    )
    yo, xo = (int(v) for v in bg[len(bg) // 2 + 3])
    z_free = next(
        z for z in range(1, depth - 2) if not w._is_edited(z) and not w._is_edited(z + 1) and z not in (zS, zS + 1)
    )
    w.set_slice(z_free)
    w._set_annotation_class(4)
    w._set_edit_mode("draw")
    thr_hidden_before = w.volume.thrombus[z_free].copy() if w.volume.thrombus is not None else None
    cur_f = w._current_label_slice(z_free).copy()
    wal_f = np.argwhere(ndi.binary_erosion(cur_f == 2, iterations=3))
    if len(wal_f):
        yf, xf = (int(v) for v in wal_f[len(wal_f) // 2])
        stroke(w, 4, "draw", xf, yf, z=z_free, radius=3)
        check(
            "13s2. OFF: kezi thrombus-RAJZOLAS mukodik; a rejtett automatikus jelolt NEM szivarog a kezi szeletbe (csak a rajzolt pixelek)",
            triple(w, yf, xf, z_free)[1] == 1 and int((w.volume.thrombus[z_free] > 0).sum()) <= 3 * 3 * 4 + 20,
            f"{int((w.volume.thrombus[z_free] > 0).sum())} px",
        )
        sc(w, "Ctrl+V").activated.emit()
        okc = np.array_equal(
            LO.label_set(w.volume.manual_mask[z_free + 1], w.volume.thrombus[z_free + 1], 4),
            LO.label_set(w.volume.manual_mask[z_free], w.volume.thrombus[z_free], 4),
        ) and bool(w.review.edited[z_free + 1])
        check("13s3. OFF: a kezi thrombus MASOLASA (Ctrl+V) mukodik", okc)
        man_th = {z: w.volume.thrombus[z].copy() for z in (z_free, z_free + 1)}
        stroke(w, 4, "erase", xf, yf, z=z_free, radius=60)  # a szelet thrombusat kezzel URESRE toroljuk
        check(
            "13s4. OFF: kezi thrombus-TORLES mukodik (a szelet kezzel uresre torolve)",
            w._effective_thrombus_slice(z_free) is None and not (w.volume.thrombus[z_free] > 0).any(),
        )
        erased_ok = not (w.volume.thrombus[z_free] > 0).any()
        copied_th = w.volume.thrombus[z_free + 1].copy()
        w.set_thrombus_enabled(True)
        w.run_prediction(silent=False)
        w.set_thrombus_enabled(False)
        w.set_thrombus_enabled(True)
        check(
            "13s5. kapcsolo ki-/bekapcsolasa + modell-ujrafuttatas: a kezzel uresre torolt szelet UGYANAZ marad, a masolt thrombus valtozatlan (a pre-label nem irja felul)",
            erased_ok
            and not (w.volume.thrombus[z_free] > 0).any()
            and np.array_equal(w.volume.thrombus[z_free + 1], copied_th),
        )
        w.set_thrombus_enabled(False)
        w.set_slice(z_free + 1)
        w.save_session(silent=True)
        sess_d = Path(w.session_dir_used)
        th_file = np.load(sess_d / LMR.THROMBUS_NAME)
        check(
            "13s6. OFF: a mentett thrombus-reteg a kezi szeleteket tartalmazza (a masolt szelet thrombusa megvan, az automatikus jelolt nincs mentve)",
            np.array_equal(th_file[z_free + 1], copied_th)
            and not any(th_file[z].any() for z in range(depth) if not (w._is_edited(z) or w._is_approved(z))),
        )
        pending = np.array(w.volume.thrombus[z_free + 1])
        out_o = work / "export_off13"
        out_o.mkdir()
        so = w.export_reviewed_to(out_o)
        th_o = np.load(next(q for q in Path(so["out_dir"]).glob("*_thrombus.npy") if "with_thrombus" not in q.name))
        check(
            "13s7. OFF: az export tartalmazza a kezi thrombust (a masolt szelet pixelre azonos)",
            so["thrombus_exported"]
            and np.array_equal(
                th_o[z_free + 1], (pending > 0).astype(np.uint8) & (w.volume.manual_mask[z_free + 1] == 2)
            ),
        )
        QFileDialog.getSaveFileName = staticmethod(
            lambda *a, **k: (dialogs.append("save_as"), (str(work / "off13.npy"), "NumPy files (*.npy)"))[1]
        )
        w.save_as()
        QFileDialog.getSaveFileName = real_save
        check(
            "13s8. OFF: a Save Mask _thrombus.npy fajlt is ir",
            (work / "off13_thrombus.npy").exists() and np.load(work / "off13_thrombus.npy")[z_free + 1].any(),
        )
        w.close()
        w.deleteLater()
        wo = new_win()
        check(
            "13s9. OFF mellett mentett allapot ujranyitasa: OFF marad, a kezi thrombus visszajon es lathato (szerkesztheto)",
            (not wo.thrombus_enabled)
            and np.array_equal(wo.volume.thrombus[z_free + 1], copied_th)
            and wo._effective_thrombus_slice(z_free + 1) is not None,
        )
        w = wo
        w.set_thrombus_enabled(True)
    else:
        check("13s2. OFF kezi thrombus (nincs fal a teszt-szeleten - kihagyva)", True)
        w.set_thrombus_enabled(True)
    w._set_annotation_class(1)
    from PySide6.QtTest import QTest
    from PySide6.QtCore import Qt

    w.show()
    w.activateWindow()
    pump()
    w.set_slice(zS)
    w._set_annotation_class(4)
    t_dst = w._thrombus_slice_copy(zS + 1)
    QTest.keyClick(w, Qt.Key.Key_V, Qt.KeyboardModifier.ControlModifier)
    pump()
    key_ok = (
        not np.array_equal(w._thrombus_slice_copy(zS + 1), t_dst)
        or int(LO.label_set(w.volume.manual_mask[zS], w.volume.thrombus[zS], 4).sum()) == 0
    )
    check("13t. Ctrl+V BILLENTYULENYOMASSAL (QTest) thrombusra: a masolas lefut", key_ok)
    w.undo() if not np.array_equal(w._thrombus_slice_copy(zS + 1), t_dst) else None
    # a szelet-szam / Brush doboz fokuszaban is mukodnie kell (a szoveges szerkeszto korabban elnyelte a Ctrl+V-t -> nem futott a masolas)
    for box, nm in ((w.slice_spin, "szelet-szam doboz"), (w.brush_spin, "Brush doboz")):
        for lab, lname in ((4, "thrombus"), (1, "lumen"), (2, "wall")):
            w.set_slice(zS)
            w._set_annotation_class(lab)
            box.setFocus()
            pump(2)
            before = state(w, zS + 1)
            QTest.keyClick(box, Qt.Key.Key_V, Qt.KeyboardModifier.ControlModifier)
            pump(2)
            ok_box = (not same(state(w, zS + 1), before)) or "másolva" in w.statusBar().currentMessage()
            check(
                f"13t2. Ctrl+V a(z) {nm} fokuszaban is lemasolja a {lname} cimket",
                ok_box,
                w.statusBar().currentMessage()[:60],
            )
            if "másolva" in w.statusBar().currentMessage():
                w.undo()
    w.setFocus()
    pump(2)

    # ================================================================== 13C. mentes / visszatoltes / export (negy cimke), minden retegre
    w.set_slice(zS)
    w._set_annotation_class(1)
    zs = np.where(w.review.edited)[0].tolist()
    keep = {z: state(w, z) for z in zs}
    rev = w.review.reviewed_indices()
    check("13u. a munka-allapotban van periaortic", any(keep[z][2].any() for z in zs))
    w.save_session(silent=True)
    target = work / "negy_cimke.npy"
    real_save = QFileDialog.getSaveFileName
    QFileDialog.getSaveFileName = staticmethod(
        lambda *a, **k: (dialogs.append("save_as"), (str(target), "NumPy files (*.npy)"))[1]
    )
    w.save_as()
    QFileDialog.getSaveFileName = real_save
    sm = np.load(target)
    pa_file = np.load(target.with_name(target.stem + "_periaortic.npy"))
    th_file = np.load(target.with_name(target.stem + "_thrombus.npy"))
    check(
        "13v. Save Mask: maszk + KULON thrombus + KULON periaortic fajl, a reviewed szeleteken azonos a munka-allapottal",
        all(np.array_equal(sm[z], keep[z][0]) and np.array_equal(pa_file[z], keep[z][2]) for z in rev)
        and th_file.shape == sm.shape,
    )
    out = work / "export13"
    out.mkdir()
    s = w.export_reviewed_to(out)
    d = Path(s["out_dir"])
    lab = np.load(next(d.glob("*_reviewed_labels.npy")))
    pa_ex = np.load(next(q for q in d.glob("*_periaortic.npy")))
    th_ex = np.load(next(q for q in d.glob("*_thrombus.npy") if "with_thrombus" not in q.name))
    wt = np.load(next(d.glob("*_labels_with_thrombus.npy")))
    csv_text = next(d.glob("*_slices.csv")).read_text(encoding="utf-8-sig")
    js = json.loads(next(d.glob("*_export.json")).read_text(encoding="utf-8"))
    check(
        "13w. export: a periaortic KULON fajlban, hianytalanul (reviewed szeleteken azonos), a cimketerkep (0..4) es a thrombus valtozatlan",
        all(np.array_equal(pa_ex[z], keep[z][2]) for z in rev)
        and set(np.unique(lab).tolist()) <= {0, 1, 2, 3}
        and set(np.unique(wt).tolist()) <= {0, 1, 2, 3, 4}
        and all(np.array_equal(lab[z], keep[z][0]) for z in rev)
        and np.array_equal(wt, LO.combined_map(lab, th_ex).astype(wt.dtype)),
    )
    check(
        "13x. export: CSV-oszlopok (n_periaortic_layer), JSON: periaortic_exported + atfedes-statisztika",
        "n_periaortic_layer" in csv_text
        and js["periaortic_exported"]
        and js["periaortic_overlap_with_labels_voxels"] is not None,
    )
    w.close()
    w.deleteLater()

    w2 = new_win()
    check(
        "13y. ujranyitas (munkamenet): reviewed szeletek azonosak; maszk + thrombus + periaortic BIT-azonos",
        w2.review.reviewed_indices() == rev and all(same(state(w2, z), keep[z]) for z in zs),
    )
    w3 = new_win()
    w3.import_annotation(target)
    check(
        "13z. Load Mask: a periaortic is visszajon (reviewed szeleteken)",
        all(
            np.array_equal(w3.volume.manual_mask[z], sm[z]) and np.array_equal(w3.volume.periaortic[z], pa_file[z])
            for z in rev
        ),
    )
    # regi HAROMCIMKES mentes: ugyanaz a maszk + thrombus, ures periaortic, semmi nem valtozik
    w4 = new_win()
    w4.import_annotation(save_target3)
    check(
        "13aa. regi (haromcimkes) mentes betoltese: maszk + thrombus azonos, a periaortic UJ, UARES reteg",
        all(np.array_equal(w4.volume.manual_mask[z], sm3[z]) for z in rev_now)
        and (w4.volume.periaortic is None or not w4.volume.periaortic.any()),
    )
    out4 = work / "export4"
    out4.mkdir()
    d4 = Path(w4.export_reviewed_to(out4)["out_dir"])
    lab4 = np.load(next(d4.glob("*_reviewed_labels.npy")))
    check("13ab. regi mentes exportja: a regi azonositok valtozatlanok", set(np.unique(lab4).tolist()) <= {0, 1, 2, 3})
    legacy = sm3.copy()
    zl = rev_now[0]
    pl = np.argwhere(legacy[zl] == 2)[:6]
    legacy[zl][pl[:, 0], pl[:, 1]] = 3
    lp = work / "regi_v1.npy"
    np.save(lp, legacy)
    w5 = new_win()
    w5.import_annotation(lp)
    zl_all = [z for z in range(depth) if legacy[z].any()]
    check(
        "13ac. regi v1 maszk (review-status nelkul, plaque=3): azonos cimkek, reviewed, nincs periaortic",
        all(np.array_equal(w5.volume.manual_mask[z], legacy[z]) for z in zl_all)
        and set(w5.review.reviewed_indices()) >= set(zl_all)
        and (w5.volume.manual_mask[zl] == 3).any()
        and (w5.volume.periaortic is None or not w5.volume.periaortic.any()),
    )
    w3.close()
    w4.close()
    w5.close()

    # ================================================================== 13D. modell-ujrafuttatas nem ir felul semmit; ismetelt reviewed
    snap = {z: state(w2, z) for z in zs}
    w2.run_prediction(silent=False)
    w2.init_thrombus_candidate(silent=True)
    check(
        "13ad. modell-ujrafuttatas + thrombus pre-label utan a kezzel javitott szeletek (mind a harom reteg) valtozatlanok",
        all(same(state(w2, z), snap[z]) for z in zs) and w2.review.reviewed_indices() == rev,
    )
    if pred_before is not None and w2.volume.prediction is not None:
        check(
            "13ae. a modell-predikcio csak 0/1/2 cimkekbol all (a periaortic nem predikalt)",
            set(np.unique(w2.volume.prediction).tolist()) <= {0, 1, 2},
        )
    z_r = rev[0]
    w2.set_slice(z_r)
    lt = np.argwhere(ndi.binary_erosion(w2._current_label_slice(z_r) == 2, iterations=3))
    yy, xx = (int(v) for v in lt[len(lt) // 3])
    stroke(w2, 5, "draw", xx, yy, z=z_r, radius=3)
    stroke(w2, 1, "draw", xx, yy, z=z_r, radius=2)
    latest = state(w2, z_r)
    check(
        "13af. reviewed szelet ujraszerkesztese: reviewed marad, a legfrissebb javitas a munka-allapotban",
        w2.review.reviewed[z_r] and triple(w2, yy, xx, z_r)[0] == 1 and triple(w2, yy, xx, z_r)[2] == 1,
    )
    real_q = QMessageBox.question
    QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.StandardButton.Yes)
    w2.set_slice(z_r)
    w2.toggle_reviewed()  # kifejezett visszavonas (a Reviewed gomb egy reviewed szeleten VISSZAVON)
    un = not w2.review.reviewed[z_r] and same(state(w2, z_r), latest)  # a maszk tartalma megmarad
    w2.toggle_reviewed()  # ismet reviewed (valtoztatas nelkul)
    again = bool(w2.review.reviewed[z_r]) and same(state(w2, z_r), latest)
    w2.toggle_reviewed()  # ujra visszavonas, majd SZERKESZTES: az ujra-szerkesztes automatikusan ujra-jovahagy
    stroke(w2, 2, "draw", xx + 3, yy, z=z_r, radius=2)
    latest = state(w2, z_r)
    auto = bool(w2.review.reviewed[z_r])
    QMessageBox.question = real_q
    check(
        "13ag. visszavonas -> ismet reviewed: a tartalom valtozatlan; visszavonas -> ujra-szerkesztes: automatikusan ujra reviewed, a legfrissebb javitassal",
        un and again and auto and same(state(w2, z_r), latest),
    )
    out5 = work / "export5"
    out5.mkdir()
    d5 = Path(w2.export_reviewed_to(out5)["out_dir"])
    lab5 = np.load(next(d5.glob("*_reviewed_labels.npy")))
    pa5 = np.load(next(q for q in d5.glob("*_periaortic.npy")))
    check(
        "13ah. az export a LEGFRISSEBB javitast tartalmazza (maszk + periaortic) az ujra-reviewed szeleten",
        np.array_equal(lab5[z_r], latest[0]) and np.array_equal(pa5[z_r], latest[2]),
    )
    sess_dir = w2.session_dir_used
    w2.close()
    w2.deleteLater()
    w6 = new_win()
    check(
        "13ai. bezaras + ujraindulas utan a legfrissebb allapot visszajon (reviewed szeletek, mind a harom reteg)",
        w6.review.reviewed_indices() == w2.review.reviewed_indices() and same(state(w6, z_r), latest),
    )
    leftovers = [p.name for p in Path(sess_dir).glob("*.tmp")]
    check("13aj. a mentes nem hagy ideiglenes (.tmp) fajlt", not leftovers, str(leftovers))
    bks = LMR.list_backups(sess_dir)
    check(
        "13ak. az elso mentes elkulonitett, tomoritett biztonsagi mentest keszitett (_backup) - ervenyes",
        len(bks) >= 1 and LMR.latest_valid_backup(sess_dir) is not None,
    )

    # ================================================================== 13E. mentesi vedelem: sikertelen mentes jelzese + celzott megerosites; megszakadt mentes -> biztonsagi mentes
    stroke(w6, 5, "draw", xb, yb, z=zS)
    pump()
    real_atomic = LMR._atomic_write_bytes

    def boom(path, writer):
        raise OSError("szimulalt irasi hiba")

    LMR._atomic_write_bytes = boom
    ok_save = w6.save_session(silent=True)
    check(
        "13al. sikertelen mentes: False, a hiba az allapotsoron latszik, ujraprobalas utemezve",
        (not ok_save)
        and w6._save_failed
        and w6._save_state_label.text().startswith("⚠")
        and w6._retry_timer.isActive(),
    )
    asked = []
    QMessageBox.question = staticmethod(lambda *a, **k: (asked.append(1), QMessageBox.StandardButton.No)[1])
    closed = w6.close()
    check(
        "13am. sikertelen mentes + kilepes: EGY megerosites, 'Nem' eseten a bezaras megszakad (a modositas nem vesz el)",
        len(asked) == 1 and closed is False,
    )
    QMessageBox.question = real_q
    LMR._atomic_write_bytes = real_atomic
    ok2 = w6.save_session(silent=True)
    check(
        "13an. a hiba elharitasa utan a mentes sikerul, az allapotsor 'Mentve'",
        ok2 and not w6._save_failed and w6._save_state_label.text().startswith("Mentve"),
    )
    asked2 = []
    QMessageBox.question = staticmethod(lambda *a, **k: (asked2.append(1), QMessageBox.StandardButton.Yes)[1])
    w6.close()
    QMessageBox.question = real_q
    check("13ao. sikeres mentes utan kilepeskor NINCS felesleges megerosito ablak", len(asked2) == 0)
    # megszakadt (inkonzisztens) mentes szimulacioja: a periaortic fajl a status utan megsérül -> biztonsagi mentesbol toltodik
    pf = Path(sess_dir) / LMR.PERIAORTIC_NAME
    LMR.backup_session(sess_dir, force=True)
    good_bk = LMR.latest_valid_backup(sess_dir)
    arr = np.load(pf)
    arr[zS, 0, 0] ^= 1
    np.save(pf, arr)
    fp = w6.review.image_fp
    order, st, mask, msg, layers = LMR.find_session_ex(w6.volume.image_path, w6.volume.image.shape, fp)
    check(
        "13ap. inkonzisztens munkamenet felismerese + visszaallitas az utolso ervenyes biztonsagi mentesbol (a fo fajlok erintetlenek)",
        good_bk is not None and "inkonzisztens" in msg and st is not None and np.array_equal(np.load(pf), arr),
    )
    LMR.restore_backup(sess_dir)
    check(
        "13aq. restore_backup: a munkamenet ujra konzisztens",
        not LMR.verify_layers(sess_dir, json.loads((Path(sess_dir) / LMR.STATUS_NAME).read_text(encoding="utf-8"))),
    )

    # ================================================================== 13F. ablakolas (csak megjelenites)
    w7 = new_win()
    w7.show()
    pump()
    check(
        "13ar. alapertelmezett ablak: Vascular / CTA (WL 200 / WW 600), indulaskor es az elso kepnel is ervenyes",
        w7.window_preset == "Vascular / CTA"
        and w7.window_combo.currentText() == "Vascular / CTA"
        and w7.wl_spin.value() == 200
        and w7.ww_spin.value() == 600
        and w7._native_window() == (-100.0, 500.0),
    )
    z0 = w7.slice_index
    hu = w7.volume.image[z0].astype(np.float32)
    img0 = np.asarray(
        lm._gray_rgba(w7.volume.image[z0], brightness=w7.brightness, contrast=w7.contrast, window=w7._native_window())
    )[..., 0]
    q = w7.panels[1]._qimage
    qarr = np.frombuffer(q.constBits(), np.uint8).reshape(q.height(), q.width(), 4)[..., 0] if q is not None else None
    exp = (np.clip(hu, -100.0, 500.0) + 100.0) / 600.0
    exp = (np.clip((exp - 0.5) * 1.0 + 0.5, 0, 1) * 255).astype(np.uint8)
    check(
        "13as. az elso kep a Vascular/CTA ablakkal jelenik meg: a megjelenitett szurkeertek a kepletet kovetik (nem Auto)",
        qarr is not None and int(np.abs(qarr.astype(int) - exp.astype(int)).max()) <= 1,
    )
    arrays_before = (
        w7.volume.image.copy(),
        w7.volume.manual_mask.copy() if w7.volume.manual_mask is not None else None,
        None if w7.volume.prediction is None else w7.volume.prediction.copy(),
    )
    w7._apply_window_preset("Soft tissue")
    w7.set_slice(z0 + 2)
    w7.set_slice(z0 + 1)
    check(
        "13at. a felhasznalo altal valasztott ablak szeletvaltaskor NEM all vissza",
        w7.window_preset == "Soft tissue" and w7.window_combo.currentText() == "Soft tissue",
    )
    res = {}
    for name, (c, wd) in (("Soft tissue", (40, 400)), ("Vascular / CTA", (200, 600)), ("Calcium", (300, 1500))):
        w7._apply_window_preset(name)
        pump(2)
        q = w7.panels[1]._qimage
        a = np.frombuffer(q.constBits(), np.uint8).reshape(q.height(), q.width(), 4)[..., 0]
        lo, hi = c - wd / 2, c + wd / 2
        e = (
            np.clip((np.clip(w7.volume.image[w7.slice_index].astype(np.float32), lo, hi) - lo) / (hi - lo), 0, 1) * 255
        ).astype(np.uint8)
        res[name] = int(np.abs(a.astype(int) - e.astype(int)).max())
    check(
        "13au. a presetek (Soft tissue / Vascular / Calcium) a WL/WW kepletet kovetik HU kepen",
        all(v <= 1 for v in res.values()),
        str(res),
    )
    w7._apply_window_preset("Auto")
    check(
        "13av. Auto: a WL/WW mezok letiltva (nem mutatnak felrevezeto erteket), mas presetnel engedelyezve",
        (not w7.wl_spin.isEnabled()) and (not w7.ww_spin.isEnabled()),
    )
    w7._apply_window_preset("Manual")
    w7._set_win_center(150)
    w7._set_win_width(300)
    check(
        "13aw. kezi WL/WW (Manual) ervenyesul",
        w7._native_window() == (0.0, 300.0) and w7.window_preset == "Manual" and w7.wl_spin.isEnabled(),
    )
    check(
        "13ax. az ablakolas a kepadatot, a maszkot es a predikciot nem modositja",
        np.array_equal(arrays_before[0], w7.volume.image)
        and (arrays_before[1] is None or np.array_equal(arrays_before[1], w7.volume.manual_mask))
        and (arrays_before[2] is None or np.array_equal(arrays_before[2], w7.volume.prediction)),
    )
    w7._apply_window_preset("Vascular / CTA")

    # ================================================================== 13G. ecsetkurzor (csak megjelenites)
    from PySide6.QtGui import QColor

    pnl = lm.SlicePanel("cursor-teszt")  # onallo panel (nem az elrendezes resze), igy a meret rogzitheto
    gray = np.full((256, 256, 4), 128, np.uint8)
    gray[..., 3] = 255
    pnl.resize(512, 512)
    pnl.set_array(gray)
    pnl.show_brush = True
    pnl._brush_pos = (128, 128)
    pnl.set_brush_radius(10)
    pnl.set_brush_style(QColor(30, 220, 120), False)
    pump(2)
    px_draw = pnl.pixmap().toImage()
    pnl.set_brush_style(QColor(30, 220, 120), True)
    pump(2)
    px_erase = pnl.pixmap().toImage()

    def diam(img):
        a = np.frombuffer(img.constBits(), np.uint8).reshape(img.height(), img.width(), 4)[..., :3].astype(int)
        base = a[2, 2]
        diff = np.abs(a - base).sum(axis=2) > 12
        ys, xs = np.where(diff)
        return (xs.max() - xs.min() + 1) if len(xs) else 0, a, base

    d_dr, a_dr, base = diam(px_draw)
    d_er, a_er, _ = diam(px_erase)
    cy, cx = a_dr.shape[0] // 2, a_dr.shape[1] // 2
    inside_draw = a_dr[cy + 6, cx + 6]
    inside_erase = a_er[cy + 6, cx + 6]
    check(
        "13ay. ecsetkurzor DRAW: halvany kitoltes az aktiv cimke szinevel (a kep alatta latszik); ERASE: kitoltes nelkul",
        int(np.abs(inside_draw - base).sum()) > 12
        and int(np.abs(inside_draw - base).sum()) < 200
        and int(np.abs(inside_erase - base).sum()) <= 12,
        f"draw {inside_draw} erase {inside_erase} base {base}",
    )
    minus = a_er[cy, cx - 4 : cx + 5]
    none = a_er[cy + 6, cx - 4 : cx + 5]
    check(
        "13az. ecsetkurzor ERASE: minuszjel a kozeppontban + eltero (szaggatott) korvonal - nem csak szin kulonbozteti meg",
        int(np.abs(minus.astype(int) - base).sum()) > 100 and d_er > 0,
    )
    pnl.set_brush_style(QColor(30, 220, 120), False)
    pnl.set_zoom(1.0)
    pump(2)
    d1, _, _ = diam(pnl.pixmap().toImage())
    pnl.set_zoom(2.0, (0.5, 0.5))
    pump(2)
    d2, _, _ = diam(pnl.pixmap().toImage())
    check(
        "13ba. a karika a tenyleges ecsetmeretet mutatja, nagyitassal egyutt (2x zoom -> kb. 2x atmero)",
        1.8 <= d2 / max(d1, 1) <= 2.2,
        f"{d1} -> {d2}",
    )
    pnl.set_zoom(1.0)
    q0 = pnl._qimage.copy()
    mm = w7.volume.manual_mask.copy() if w7.volume.manual_mask is not None else None
    pnl._brush_pos = (60, 60)
    pnl._update_pixmap()
    check(
        "13bb. a kurzor-elonezet a kepet es az annotaciot nem modositja",
        pnl._qimage == q0 and (mm is None or np.array_equal(mm, w7.volume.manual_mask)),
    )

    # ================================================================== 13H. also sav: nincs levagott / egymasra csuszo vezerlo (1536x864 es 1280x720 = 125% / 150% Windows-skalazas logikai merete)
    prev_b = next(b for b in w7.findChildren(QPushButton) if b.text() == "Prev")
    next_b = next(b for b in w7.findChildren(QPushButton) if b.text() == "Next")
    nav = [w7.slice_label, prev_b, w7.slice_slider, next_b, w7.slice_spin]
    row1 = nav + [
        w7.draw_button,
        w7.erase_button,
        w7.class_one_button,
        w7.class_two_button,
        w7.class_four_button,
        w7.class_five_button,
        w7.brush_spin,
        w7.save_unreviewed_gt_checkbox,
    ]
    row2 = [
        w7.global_overlay_slider,
        w7.lumen_overlay_slider,
        w7.wall_overlay_slider,
        w7.thrombus_overlay_slider,
        w7.periaortic_overlay_slider,
    ]
    scroll = w7.centralWidget()
    for W, H, tag in ((1536, 864, "125%"), (1280, 720, "150%")):
        w7.resize(W, H)
        pump(6)
        root = scroll.widget()

        def rect(wd):
            return QRect(wd.mapTo(root, QPoint(0, 0)), wd.size())

        def clipped(wds):
            return [
                f"{wd.__class__.__name__}:{getattr(wd, 'text', lambda: '')()}:{wd.width()}x{wd.height()}<{wd.minimumSizeHint().width()}x{wd.minimumSizeHint().height()}"
                for wd in wds
                if wd.width() < wd.minimumSizeHint().width() or wd.height() < wd.minimumSizeHint().height()
            ]

        def overlaps(wds):
            rs = [rect(wd) for wd in wds]
            return [(i, j) for i in range(len(rs)) for j in range(i + 1, len(rs)) if rs[i].intersects(rs[j])]

        check(
            f"13bc. {W}x{H} ({tag}): az also sav vezerlői nem levagottak / nem csuszhatnak egymasra, nincs vizszintes gorgetes",
            not clipped(row1 + row2)
            and not overlaps(row1)
            and not overlaps(row2)
            and scroll.horizontalScrollBar().maximum() == 0,
            f"clipped={clipped(row1 + row2)} overlap={overlaps(row1)} hscroll={scroll.horizontalScrollBar().maximum()} rootmin={root.minimumSizeHint().width()} viewport={scroll.viewport().width()} win={w7.width()}",
        )
    check(
        "13bd. a Draw/Erase gombok elvalasztva a cimkevalaszto gomboktol (>= 12 px)",
        rect(w7.class_one_button).left() - rect(w7.erase_button).right() >= 12,
    )
    check(
        "13be. a szeletvaltas sora a helyen: cimke, Prev, csuszka, Next, szelet-szam balrol jobbra, es az Opacity-sor alatta",
        all(rect(a).right() <= rect(b).left() + 1 for a, b in zip(nav, nav[1:]))
        and rect(w7.global_overlay_slider).top() > rect(w7.slice_slider).bottom(),
    )
    w7.close()

    # ================================================================== 13U. EGYETLEN kepbetoltesi ut (image_hu.npy), a regi image.npy-hez kotott munkamenet veszteseg nelkuli atvetele
    import hashlib
    import shutil
    import label_maker_unify as UNI

    def thash(d):
        return {
            str(p.relative_to(d)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(d).rglob("*"))
            if p.is_file()
        }

    hu = np.load(ctx["img"]).astype(np.float32)
    hu[:, :40, :40] = -1000.0
    hu[:, :, :6] = -8192.0  # levego + FOV-n kivuli kitoltes (valodi CT-szeru HU)
    hu16 = hu.astype(np.float16)
    norm = ((np.clip(hu16.astype(np.float32), -160, 440) + 160) / 600).astype(np.float16)

    def make_case(name):
        c = work / name
        c.mkdir()
        np.save(c / "image_hu.npy", hu16)
        np.save(c / "image.npy", norm)
        (c / "image_hu.meta.json").write_text(
            json.dumps({"image_domain": "hu", "clip_hu": [-160.0, 440.0]}), encoding="utf-8"
        )
        return c

    def legacy_session(c, image, name, sessdir="label_maker_session"):
        st = LMR.ReviewState(depth, c.name, name, image.shape, LMR.volume_fingerprint(image))
        mk = np.zeros(image.shape, np.uint8)
        th = np.zeros(image.shape, np.uint8)
        for z in (zS - 1, zS):
            mk[z, 90:170, 90:170] = 2
            mk[z, 115:140, 115:140] = 1
            th[z, 90:100, 90:170] = 1
            st.register_edit(z, mk[z] + 4 * th[z])
        st.save_session(c / sessdir, mk, thrombus=th, backup=False)
        return mk, th, st

    real_w = QMessageBox.warning
    warned = []
    QMessageBox.warning = staticmethod(
        lambda *a, **k: (warned.append(a[2] if len(a) > 2 else ""), QMessageBox.StandardButton.Ok)[1]
    )
    c1 = make_case("uni1")
    mk1, th1, st1 = legacy_session(c1, norm, "image.npy")
    legacy_tree = thash(c1 / "label_maker_session")
    wu = lm.LabelMakerWindow()
    if ctx.get("model_path") is not None:
        wu.prediction_adapter.load(ctx["model_path"])
        wu._set_model_label(ctx["model_path"])
    wu.open_image_path(c1 / "image.npy")  # a regi utat hasznaljuk: image.npy
    check(
        "13u1. az image.npy megnyitasa az image_hu.npy-t nyitja meg (egyseges ut), nincs ketto munkamenet",
        wu.volume.image_path.name == "image_hu.npy" and not warned,
    )
    check(
        "13u2. a regi munkamenet atkerult: reviewed szeletek, maszk, thrombus BIT-azonos",
        wu.review.reviewed_indices() == [zS - 1, zS]
        and all(
            np.array_equal(wu.volume.manual_mask[z], mk1[z]) and np.array_equal(wu.volume.thrombus[z], th1[z])
            for z in (zS - 1, zS)
        ),
    )
    legacy_dirs = [p for p in c1.rglob("label_maker_session_legacy_*") if p.is_dir()]
    moved = [p for p in legacy_dirs[0].iterdir() if p.is_dir()] if legacy_dirs else []
    check(
        "13u3. a regi munkamenet BAJTRA azonosan megmaradt az elkulonitett mentesben; az aktiv munkamenet egyetlen",
        bool(moved)
        and thash(moved[0]) == legacy_tree
        and len([p for p in c1.glob("label_maker_session*") if not p.name.startswith("label_maker_session_legacy_")])
        == 1,
    )
    yy2, xx2 = 30, 200
    wu.set_slice(zS)
    wu._set_annotation_class(5)
    wu._set_brush_radius(4)
    wu._set_edit_mode("draw")
    wu.begin_stroke()
    wu.apply_brush(xx2, yy2)
    wu.end_stroke()
    wu.save_session(silent=True)
    peri_keep = wu.volume.periaortic.copy()
    mk_keep = {z: wu.volume.manual_mask[z].copy() for z in (zS - 1, zS)}
    thr_keep = wu.volume.thrombus.copy()
    wu.close()
    wu.deleteLater()
    wv = lm.LabelMakerWindow()
    wv.open_image_path(c1 / "image_hu.npy")
    check(
        "13u4. ujranyitas az image_hu.npy-vel: reviewed + a regi harom cimke + az uj periaortic BIT-azonos",
        wv.review.reviewed_indices() == [zS - 1, zS]
        and all(np.array_equal(wv.volume.manual_mask[z], mk_keep[z]) for z in (zS - 1, zS))
        and np.array_equal(wv.volume.thrombus, thr_keep)
        and np.array_equal(wv.volume.periaortic, peri_keep),
    )
    wv.close()
    wv.deleteLater()
    ws = lm.LabelMakerWindow()
    ws.open_image_path(c1 / "image.npy")
    check(
        "13u5. az image.npy ujra megnyitva ugyanarra a munkamenetre iranyit (nem keletkezik masodik)",
        ws.volume.image_path.name == "image_hu.npy"
        and ws.review.reviewed_indices() == [zS - 1, zS]
        and len([p for p in c1.glob("label_maker_session*") if not p.name.startswith("label_maker_session_legacy_")])
        == 1,
    )
    ws.close()
    ws.deleteLater()
    # UTKOZES: mindket kepvaltozathoz szerkesztett mentes -> semmit nem irunk felul, jelezzuk
    c2 = make_case("uni2")
    legacy_session(c2, norm, "image.npy", sessdir="label_maker_session_aaaa1111")
    legacy_session(c2, hu16, "image_hu.npy")
    before = thash(c2)
    warned.clear()
    wc = lm.LabelMakerWindow()
    wc.open_image_path(c2 / "image_hu.npy")
    check(
        "13u6. UTKOZES (mindket kepvaltozathoz szerkesztett mentes): figyelmeztet, semmit nem egyesit / ir felul",
        bool(warned) and thash(c2) == before and wc.review.reviewed_indices() == [zS - 1, zS],
        (warned or [""])[0][:80],
    )
    wc.close()
    wc.deleteLater()
    # GEOMETRIAI ELTERES: eltolt szeletsorrendu image.npy -> nincs atiranyitas / atallitas
    c3 = make_case("uni3")
    np.save(c3 / "image.npy", np.roll(norm, 1, axis=0))
    legacy_session(c3, np.roll(norm, 1, axis=0), "image.npy")
    before3 = thash(c3)
    warned.clear()
    wg = lm.LabelMakerWindow()
    wg.open_image_path(c3 / "image.npy")
    check(
        "13u7. GEOMETRIAI ELTERES: figyelmeztet, a kert fajl nyilik meg, semmi nem allitodik at",
        bool(warned) and wg.volume.image_path.name == "image.npy" and thash(c3) == before3,
    )
    wg.close()
    wg.deleteLater()
    QMessageBox.warning = real_w
