"""Label Maker fejnelkuli onteszt: a teljes review-perzisztencia / export folyamat egy VALOS eseten.
Hasznalat (forrasbol vagy a lefagyasztott exe-bol):  LabelMaker.exe --selftest --image <image.npy> [--model <best_model.pt>]
A tesztet az eset EGY MASOLATAN futtatja (temp mappa) - az eredeti adatot nem irja. Exit code 0 = minden OK.

Szemantika (v1-kompatibilis): a KEZZEL SZERKESZTETT szelet automatikusan reviewed; a valtoztatas nelkul atnezett szelet
kezzel (gomb / Ctrl+R) jelolheto reviewed-nek; a reviewed tartos, csak kifejezett visszavonassal valtozik."""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np


def _md5(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run(lm, image_path: Path, model_path: Path | None = None, verbose: bool = True) -> bool:
    """lm: a label_maker modul (vagy __main__), ami LabelMakerWindow-t es QMessageBox/QFileDialog hasznalatot szolgaltat."""
    from PySide6.QtWidgets import QFileDialog, QMessageBox

    for stream in (sys.stdout, sys.stderr):  # cp1250/cp852 konzol: ne dolgozzon el kivetellel nem-kodolhato karaktert
        try:
            stream.reconfigure(errors="replace")
        except Exception:
            pass
    results: list[tuple[bool, str]] = []

    def check(name: str, cond: bool, extra: str = "") -> None:
        results.append((bool(cond), name))
        if verbose:
            print(("OK   " if cond else "FAIL ") + name + (f"  [{extra}]" if extra else ""), flush=True)

    src_dir = Path(image_path).parent
    work = Path(tempfile.mkdtemp(prefix="labelmaker_selftest_"))
    case_dir = work / src_dir.name
    case_dir.mkdir()
    # a teszt-masolat: a megnyitott kep + a mellette levo, a labeler altal hasznalt fajlok (GT, HU-meta, AAE pre-label); sessiont NEM masol
    for f in dict.fromkeys(
        [
            Path(image_path).name,
            "image.npy",
            "image_hu.meta.json",
            "ground_truth.npy",
            "prediction.npy",
            "aae_labels.npy",
            "aae_meta.json",
        ]
    ):
        if (src_dir / f).exists():
            shutil.copy2(src_dir / f, case_dir / f)
    if (src_dir / "prelabel").is_dir():  # AAE pre-label (kiadas: <beteg>/prelabel/)
        shutil.copytree(src_dir / "prelabel", case_dir / "prelabel")
    img = case_dir / Path(image_path).name
    gt = case_dir / "ground_truth.npy"
    orig_hash = {p.name: _md5(p) for p in case_dir.glob("*.npy")}
    session = case_dir / "label_maker_session"
    save_target = work / "mentett_cimkek.npy"  # a Save As ablakban "kivalasztott" fajl

    # nem-interaktiv dialogusok (a teszt a felhasznalo valaszait szimulalja)
    dialogs: list[str] = []
    real_q, real_i, real_save = QMessageBox.question, QMessageBox.information, QFileDialog.getSaveFileName
    QMessageBox.question = staticmethod(lambda *a, **k: (dialogs.append("question"), QMessageBox.StandardButton.Yes)[1])
    QMessageBox.information = staticmethod(lambda *a, **k: QMessageBox.StandardButton.Ok)
    QFileDialog.getSaveFileName = staticmethod(
        lambda *a, **k: (dialogs.append("save_as"), (str(save_target), "NumPy files (*.npy)"))[1]
    )
    try:
        # 0. fuggosegek a (lefagyasztott) csomagban
        try:
            import scipy.ndimage  # noqa: F401

            have_scipy = True
        except Exception:
            have_scipy = False
        check("0a. scipy elerheto", have_scipy)
        try:
            import torch

            check(
                "0b. torch betoltheto (modell-predikcio)",
                True,
                f"torch {torch.__version__}, cuda={torch.cuda.is_available()}",
            )
        except Exception as exc:
            check("0b. torch betoltheto (modell-predikcio)", False, str(exc))

        # 1-2. inditas + valos eset
        w = lm.LabelMakerWindow()
        w.open_image_path(img, gt if gt.exists() else None)
        depth = w.volume.depth
        check("1-2. eset betoltve", w.volume is not None and depth > 20, f"{depth} szelet {w.volume.image.shape}")

        # UI: nincs plaque-vezerlo, a modell neve lathato
        from PySide6.QtWidgets import QAbstractButton, QLabel

        texts = (
            [b.text() for b in w.findChildren(QAbstractButton)]
            + [l.text() for l in w.findChildren(QLabel)]
            + [a.text() for a in w.findChildren(type(w.actions()[0]) if w.actions() else QLabel) if hasattr(a, "text")]
        )
        from PySide6.QtGui import QAction

        texts += [a.text() for a in w.findChildren(QAction)]
        check("UI: nincs plaque-vezerlo / felirat", not any("plaque" in (t or "").lower() for t in texts))
        check(
            "UI: osztalyok Lumen + Wall + Thrombus (kulon reteg) + Periaortic (kulon reteg, manualis)",
            [b.text() for b in w.class_group.buttons()] == ["Lumen", "Wall", "Thrombus", "Periaortic"],
        )
        check(
            "UI: modell-nev mezo lathato (nincs modell: 'No model loaded')",
            w.model_path_text.text() == "No model loaded",
        )
        if model_path is not None:
            w.prediction_adapter.load(model_path)
            w._set_model_label(model_path)
            w.run_prediction()
            check(
                "3. modell-predikcio fut (nem ures)",
                w.volume.prediction is not None and int(w.volume.prediction.sum()) > 0,
            )
            check("3b. a modell neve megjelenik", Path(model_path).name in w.model_path_text.text())
        else:
            check(
                "3. predikcio nem elerheto (nincs --model), GT jelenik meg",
                w.volume.gt is not None or w.volume.prediction is not None,
            )
        check(
            "0. betoltes utan semmi sem reviewed, nincs session",
            int(w.review.reviewed.sum()) == 0 and not session.exists(),
        )

        zA, zB, zC, zV, zE = depth // 2, depth // 2 + 3, depth // 2 + 6, depth // 2 + 9, depth // 2 + 12

        def paint(win, z, cls, x=128, y=128):
            win.set_slice(z)
            win._set_annotation_class(cls)
            win._set_edit_mode("draw")
            win.begin_stroke()
            win.apply_brush(x, y)
            win.apply_brush(x + 3, y + 2)
            win.end_stroke()

        # 4. szerkesztes = automatikus reviewed (v1 viselkedes). Meglevo plaque-cimke (3) megmarad a maszkban
        paint(w, zA, 1)
        paint(w, zA, 3, 100, 100)
        check("4. szerkesztett szelet automatikusan reviewed", bool(w.review.reviewed[zA]))
        check(
            "4b. az uj pixelek a maszkban (lumen=1, plaque=3 megmarad)",
            (w.volume.manual_mask[zA] == 1).any() and (w.volume.manual_mask[zA] == 3).any(),
        )
        w.set_slice(zV)
        w.refresh()
        check("4c. csak megnezett (nem szerkesztett) szelet NEM reviewed", not w.review.reviewed[zV])
        w.set_slice(zA)
        w.refresh()
        check(
            "4d. az X fejlec mellett megjelenik a Reviewed jelolo + gomb be van nyomva",
            "Reviewed" in w.column_headers[1].text() and w.review_button.isChecked(),
        )

        # 4e. belerajzolas, de a maszk NEM valtozik (pl. lumen a mar lumen pixelre) -> akkor is reviewed
        zU = depth // 2 + 15
        w.set_slice(zU)
        base_u = lm._safe_slice(w._edit_base_volume(), zU)
        from scipy.ndimage import binary_erosion

        pts = (
            np.argwhere(binary_erosion(base_u == 1, iterations=2)) if base_u is not None else np.empty((0, 2))
        )  # a lumen BELSEJE
        if len(pts):
            cy, cx = (int(v) for v in pts[len(pts) // 2])
            w._set_brush_radius(1)
            w._set_annotation_class(1)
            w._set_edit_mode("draw")
            w.begin_stroke()
            w.apply_brush(cx, cy)
            w.end_stroke()
            w._set_brush_radius(5)
            check(
                "4e. belerajzolas valtozatlan maszkkal is reviewed-et ad",
                bool(w.review.reviewed[zU]) and np.array_equal(w.volume.manual_mask[zU], base_u),
            )
            w.undo()
            check(
                "4f. ennek a (valtozatlan) szerkesztesnek az Undo-ja visszaallitja az automatikus jovahagyast",
                not w.review.reviewed[zU],
            )
        else:
            check("4e. (nincs lumen-pixel a teszt-szeleten, kihagyva)", True)

        # 5. valtoztatas nelkul atnezett szelet kezi jovahagyasa (valodi gombnyomas)
        w.set_slice(zC)
        before_c = lm._safe_slice(w._edit_base_volume(), zC)
        before_c = None if before_c is None else before_c.copy()
        w.review_button.click()
        check(
            "5. kezi jovahagyas (zC), a tartalom befagyasztva",
            w.review.reviewed[zC] and (before_c is None or np.array_equal(w.volume.manual_mask[zC], before_c)),
        )
        paint(w, zB, 2)
        w.set_slice(zB)
        w.review_button.click()  # zB: szerkesztve (auto), majd kifejezetten visszavonva
        check(
            "5b. kifejezett visszavonas (zB): reviewed=False, a naplo rogzitette",
            (not w.review.reviewed[zB])
            and any(e["action"] == "unapprove" and e["slice"] == zB for e in w.review.events),
        )
        saved_masks = {z: w.volume.manual_mask[z].copy() for z in (zA, zC)}

        # 6. Ctrl+S = Save As ablak (fajlnev + hely) + hatter munkamenet
        from PySide6.QtGui import QShortcut

        n0 = dialogs.count("save_as")
        ctrl_s = [sc for sc in w.findChildren(QShortcut) if sc.key().toString() == "Ctrl+S"]
        for sc in ctrl_s:
            sc.activated.emit()  # a Ctrl+S gyorsbillentyu bekotese (a megnyomas az emit-tel ekvivalens)
        check(
            "6a. Ctrl+S gyorsbillentyu bekotve es megnyitja a Save As ablakot",
            len(ctrl_s) == 1 and dialogs.count("save_as") == n0 + 1,
            f"{len(ctrl_s)} shortcut",
        )
        saved = np.load(save_target)
        nz = sorted(int(z) for z in np.where(saved.reshape(saved.shape[0], -1).any(axis=1))[0])
        check(
            "6b. a Save As fajl letrejott es csak a reviewed szeleteket tartalmazza",
            set(nz) <= {zA, zC} and zA in nz,
            f"nem ures: {nz}",
        )
        txt_p = save_target.with_name(save_target.stem + "_reviewed_slices.txt")
        st_p = save_target.with_name(save_target.stem + "_review_status.json")
        check(
            "6c. szeletlista txt + review-status json a mentett maszk mellett",
            txt_p.exists() and st_p.exists() and f"{zA}, {zA + 1}" in txt_p.read_text(encoding="utf-8"),
        )
        check(
            "6d. hatter-munkamenet is mentodott",
            all((session / n).exists() for n in ("manual_mask.npy", "review_status.json", "reviewed_slices.txt")),
        )
        status = json.loads((session / "review_status.json").read_text(encoding="utf-8"))
        check(
            "6e. status: eset + szeletazonosito + idobelyeg",
            status["case_id"] == src_dir.name
            and status["slices"][str(zA)]["approved_at"]
            and status["slices"][str(zA)]["reviewed"]
            and not status["slices"][str(zB)]["reviewed"],
        )
        w.close()
        w.deleteLater()

        # 7. ujraindulas / visszatoltes
        w2 = lm.LabelMakerWindow()
        w2.open_image_path(img, gt if gt.exists() else None)
        check(
            "7. reviewed visszajott (zA, zC); zB, zV nem",
            w2.review.reviewed[zA]
            and w2.review.reviewed[zC]
            and not w2.review.reviewed[zB]
            and not w2.review.reviewed[zV],
            str(w2.review.reviewed_indices()),
        )
        check(
            "7b. a maszkok bit-azonosan visszajottek",
            all(np.array_equal(w2.volume.manual_mask[z], m) for z, m in saved_masks.items()),
        )
        if model_path is not None:
            w2.prediction_adapter.load(model_path)
            w2._set_model_label(model_path)
            w2.run_prediction()
            check(
                "7c. ujra-predikcio nem irja at a reviewed szeleteket",
                all(np.array_equal(w2.volume.manual_mask[z], m) for z, m in saved_masks.items())
                and w2.review.reviewed[zA]
                and w2.review.reviewed[zC],
            )

        # 8. reviewed szelet ujabb szerkesztese: reviewed marad; Undo sem vonja vissza (nem ez a stroke jovahagyta)
        paint(w2, zA, 3, 150, 150)
        check("8. reviewed szelet ujabb szerkesztese utan is reviewed", w2.review.reviewed[zA])
        w2.undo()
        check("8b. Undo a mar jovahagyott szeleten nem vonja vissza a jovahagyast", w2.review.reviewed[zA])
        # uj szerkesztes + Undo: az automatikus jovahagyas visszaall (a stroke jovahagyta)
        paint(w2, zE, 1, 90, 90)
        check("8c. uj szerkesztes -> reviewed", w2.review.reviewed[zE])
        w2.undo()
        check(
            "8d. ugyanannak a szerkesztesnek az Undo-ja visszaallitja az automatikus jovahagyast",
            not w2.review.reviewed[zE],
        )
        w2.redo()
        check("8e. Redo ujra reviewed", w2.review.reviewed[zE])
        # kifejezett visszavonas (Ctrl+R / gomb), majd ujra
        w2.set_slice(zC)
        w2.review_button.click()
        check("8f. kifejezett visszavonas (zC)", not w2.review.reviewed[zC] and w2.review.edited[zC])
        w2.review_button.click()
        check("8g. ujra-jovahagyas (zC)", w2.review.reviewed[zC])

        # 9. reviewed-only export
        out_root = work / "export"
        out_root.mkdir()
        summary = w2.export_reviewed_to(out_root)
        d = Path(summary["out_dir"])
        lab = np.load(next(d.glob("*_labels.npy")))
        nz2 = sorted(int(z) for z in np.where(lab.reshape(lab.shape[0], -1).any(axis=1))[0])
        rev = w2.review.reviewed_indices()
        check(
            "9. export: nem-ures szeletek a reviewed szeletek reszhalmaza",
            set(nz2) <= set(rev),
            f"nem ures: {nz2}, reviewed: {rev}",
        )
        check("9b. export: nem jovahagyott (zB, zV) NINCS benne", all(np.count_nonzero(lab[z]) == 0 for z in (zB, zV)))
        check(
            "9c. export: a jovahagyott szeletek egyeznek a munka-maszkkal",
            all(np.array_equal(lab[z], w2.volume.manual_mask[z]) for z in rev),
        )
        check(
            "9d. export: eredeti cimkeazonositok (plaque=3 is) megmaradtak",
            3 in set(np.unique(lab[zA]).tolist()) and set(np.unique(lab).tolist()) <= {0, 1, 2, 3},
        )
        with np.load(next(d.glob("*_labels_compact.npz"))) as comp:
            check(
                "9e. kompakt export: szeletazonositok + cimkek",
                comp["slice_indices"].tolist() == rev and comp["labels"].shape[0] == len(rev),
            )
        csv_text = next(d.glob("*_slices.csv")).read_text(encoding="utf-8-sig")
        check(
            "9f. CSV: szeletazonositok + review-statusz",
            all(f",{z}," in csv_text for z in rev) and "approved_at" in csv_text,
        )
        check("9g. az exportalas nem erintette a munkamenetet", w2.review.reviewed_indices() == rev)

        def new_win():
            ww = lm.LabelMakerWindow()
            if model_path is not None:
                ww.prediction_adapter.load(model_path)
                ww._set_model_label(model_path)
            ww.open_image_path(img, gt if gt.exists() else None)
            return ww

        # ===== 11. THROMBUS: ON/OFF kapcsolo + pre-label (NEM ground truth); csak a kapcsolo, reszletes parameterpanel nincs =====
        import label_ops as _LO
        import thrombus_candidate as _TC
        from PySide6.QtWidgets import QDockWidget
        from scipy import ndimage as _ndi

        w3 = lm.LabelMakerWindow()
        w3.open_image_path(img, gt if gt.exists() else None)
        if model_path is not None:  # ugyanaz az alap-fal, amin a mentett pre-label szamolodott (modell-predikcio)
            w3.prediction_adapter.load(model_path)
            w3._set_model_label(model_path)
            w3.run_prediction()
        have_aae = w3.volume.aae is not None
        check(
            "11a. 'Thrombus prediction: ON/OFF' kapcsolo van, reszletes thrombus-parameterpanel / dock nincs",
            w3.thrombus_action.isCheckable()
            and w3.thrombus_action.text().startswith("Thrombus prediction: ")
            and not w3.findChildren(QDockWidget)
            and not any("Min abs" in (l.text() or "") for l in w3.findChildren(QLabel)),
        )
        check(
            "11b. AAE pre-label bemenet automatikusan betoltodott",
            have_aae,
            str(w3.volume.aae_dir)
            if have_aae
            else "nincs aae_labels.npy ehhez az esethez - az AAE-fuggo tesztek kimaradnak (a kezi cimke-tesztek lefutnak)",
        )
        if have_aae:
            check(
                "11c. ON + AAE: a thrombus pre-label automatikusan lefutott (nem ures)",
                w3.thrombus_enabled and w3.volume.thrombus is not None and bool(w3.volume.thrombus.any()),
            )
            th = w3.volume.thrombus
            base_lab = w3._current_labels_volume().copy()
            check(
                "11d. INVARIANS: a thrombus a fal-regio resze (nem lóg ki, nem fed lument)",
                not ((th > 0) & (base_lab != 2)).any(),
            )
            _inner = _TC.inner_region(base_lab, w3.thrombus_params)
            check(
                "11e. a thrombus nem er ki a kulso fal-savig (a kulso hatar menten fal marad)",
                not ((th > 0) & ~_inner).any(),
            )
            rev_before = w3.review.reviewed_indices()
            ed_before = np.where(w3.review.edited)[0].tolist()
            prot = sorted(set(rev_before) | set(ed_before))
            snap_th = {z: w3.volume.thrombus[z].copy() for z in prot}
            snap_mk = {z: w3.volume.manual_mask[z].copy() for z in prot}
            w3.init_thrombus_candidate(silent=True)  # a pre-label ujrafuttatasa
            check(
                "11f. a pre-label NEM irja felul a jovahagyott / kezzel szerkesztett szeletek thrombusat es maszkjat",
                all(
                    np.array_equal(w3.volume.thrombus[z], snap_th[z])
                    and np.array_equal(w3.volume.manual_mask[z], snap_mk[z])
                    for z in prot
                )
                and len(prot) > 0,
                f"{len(prot)} vedett szelet",
            )
            check("11g. a pre-label nem jovahagyott semmit", w3.review.reviewed_indices() == rev_before)
        # --- OFF: CSAK az automatikus pre-label kapcsol ki; a kezi thrombus-kezeles (rajzolas / torles / masolas / megjelenites / mentes / export) fuggetlen
        man_z = sorted(set(w3.review.reviewed_indices()) | set(np.where(w3.review.edited)[0].tolist()))
        eff_on = {z: w3._effective_thrombus_slice(z) for z in man_z}
        w3.thrombus_action.setChecked(False)
        check(
            "11h. OFF: a kapcsolo felirata OFF, a Thrombus gomb LATSZIK es hasznalhato (a kezi thrombus a kapcsolotol fuggetlen)",
            (not w3.thrombus_enabled)
            and w3.thrombus_action.text().endswith("OFF")
            and w3.class_four_button.isVisibleTo(w3)
            and w3.class_four_button.isEnabled(),
        )
        w3._set_annotation_class(4)
        check("11i. OFF: a 'T' / thrombus-osztaly valasztas MUKODIK", w3.annotation_class == 4)
        auto_z = [z for z in range(depth) if z not in set(man_z)]
        check(
            "11j. OFF: az automatikus jelolt (nem szerkesztett szeletek) nem latszik / nem mentheto; a kezi szeletek thrombusa valtozatlan",
            all(w3._effective_thrombus_slice(z) is None for z in auto_z)
            and all(
                (w3._effective_thrombus_slice(z) is None) == (eff_on[z] is None)
                and (eff_on[z] is None or np.array_equal(w3._effective_thrombus_slice(z), eff_on[z]))
                for z in man_z
            ),
        )
        rgba0 = np.zeros((w3.volume.image.shape[1], w3.volume.image.shape[2], 4), np.uint8)
        rgba0[..., :3] = 100
        z_auto = next((z for z in auto_z if w3.volume.thrombus is not None and w3.volume.thrombus[z].any()), None)
        check(
            "11k. OFF: az automatikus jelolt nem rajzolodik a kepre",
            z_auto is None or np.array_equal(w3._with_thrombus(rgba0.copy(), z_auto), rgba0),
        )
        w3.save_session(silent=True)
        tm = json.loads((session / "thrombus_meta.json").read_text(encoding="utf-8"))
        check("11l. OFF: a munkamenet rogziti az OFF allapotot", tm.get("enabled") is False)
        save_target2 = work / "off_mentes.npy"
        QFileDialog.getSaveFileName = staticmethod(
            lambda *a, **k: (dialogs.append("save_as"), (str(save_target2), "NumPy files (*.npy)"))[1]
        )
        w3.save_as()
        th2 = save_target2.with_name(save_target2.stem + "_thrombus.npy")
        check(
            "11m. OFF: a Save Mask thrombus-fajlja csak a kezi (reviewed) szeletek thrombusat tartalmazza (ha van)",
            save_target2.exists()
            and (th2.exists() == w3._thrombus_any())
            and (
                not th2.exists()
                or all(
                    np.array_equal(
                        np.load(th2)[z],
                        (eff_on[z] if eff_on[z] is not None else np.zeros_like(np.load(th2)[z])).astype(np.uint8),
                    )
                    for z in w3.review.reviewed_indices()
                )
            ),
        )
        out_off = work / "export_off"
        out_off.mkdir()
        sm_off = w3.export_reviewed_to(out_off)
        check(
            "11n. OFF: az export thrombus-fajlja a kezi szeletek thrombusat tartalmazza (ha van)",
            bool(sm_off["thrombus_exported"]) == w3._thrombus_any(),
        )
        w3.close()
        w3.deleteLater()
        w4 = new_win()
        check(
            "11o. OFF allapot ujranyitaskor: OFF marad, a mentett thrombus-reteg betoltodik, a kezi szeletek thrombusa valtozatlan",
            (not w4.thrombus_enabled)
            and w4.thrombus_action.text().endswith("OFF")
            and (w4.volume.thrombus is not None or not any(eff_on[z] is not None for z in man_z))
            and all(
                (w4._effective_thrombus_slice(z) is None) == (eff_on[z] is None)
                and (eff_on[z] is None or np.array_equal(w4._effective_thrombus_slice(z), eff_on[z]))
                for z in man_z
            ),
        )
        w4.thrombus_action.setChecked(True)
        check(
            "11p. ON ujra: a kapcsolo ON, a thrombus szerkesztheto",
            w4.thrombus_enabled and w4.class_four_button.isVisibleTo(w4),
        )
        if have_aae:
            check(
                "11q. ON ujra: a pre-label lefutott / a mentett reteg visszajott",
                w4.volume.thrombus is not None and bool(w4.volume.thrombus.any()),
            )
            check(
                "11r. ON ujra: a jovahagyott szeletek thrombusa es maszkja valtozatlan",
                all(
                    np.array_equal(w4.volume.thrombus[z], snap_th[z])
                    and np.array_equal(w4.volume.manual_mask[z], snap_mk[z])
                    for z in prot
                ),
            )

        # ===== 12. HAROM CIMKE: rajzolas / torles / ketto-fedes (az aktiv cimke felul van) / Ctrl+V / mentes / ujranyitas =====
        zS = depth // 2 + 20
        for cand_z in range(depth // 2 + 20, depth - 3):
            cur_c = w4._current_label_slice(cand_z)
            if cur_c is not None and (cur_c == 1).sum() > 300 and (cur_c == 2).sum() > 300:
                zS = cand_z
                break
        w4.set_slice(zS)
        w4._set_edit_mode("draw")
        w4._set_brush_radius(2)
        cur = w4._current_label_slice(zS).copy()
        lum_in = np.argwhere(_ndi.binary_erosion(cur == 1, iterations=5))
        wall_in = np.argwhere(_ndi.binary_erosion(cur == 2, iterations=3))
        check("12a. a teszt-szeleten van lumen is, fal is", len(lum_in) > 0 and len(wall_in) > 0, f"szelet {zS}")
        yl, xl = (int(v) for v in lum_in[len(lum_in) // 2])
        yw, xw = (int(v) for v in wall_in[len(wall_in) // 2])

        def stroke(cls, mode, x, y):
            w4.set_slice(zS)
            w4._set_annotation_class(cls)
            w4._set_edit_mode(mode)
            w4.begin_stroke()
            w4.apply_brush(x, y)
            w4.end_stroke()

        def px(yy, xx):
            th = w4.volume.thrombus[zS][yy, xx] if w4.volume.thrombus is not None else 0
            return int(w4.volume.manual_mask[zS][yy, xx]), int(th)

        stroke(4, "draw", xl, yl)
        check(
            "12b. thrombus RAJZOLAS a lumenre: az aktiv cimke (thrombus) felul van (lumen helyett fal-regio + thrombus)",
            px(yl, xl) == (2, 1),
            str(px(yl, xl)),
        )
        stroke(2, "draw", xl, yl)
        check(
            "12c. WALL rajzolas a thrombusra: tiszta fal lesz (thrombus nincs)", px(yl, xl) == (2, 0), str(px(yl, xl))
        )
        stroke(4, "draw", xl, yl)
        stroke(1, "draw", xl, yl)
        check("12d. LUMEN rajzolas a thrombusra: lumen lesz (thrombus nincs)", px(yl, xl) == (1, 0), str(px(yl, xl)))
        stroke(4, "draw", xw, yw)
        stroke(2, "erase", xw, yw)
        check(
            "12e. wall TORLES a thrombust nem erinti (csak a tiszta fal torlodik)",
            px(yw, xw) == (2, 1),
            str(px(yw, xw)),
        )
        stroke(4, "erase", xw, yw)
        check("12f. thrombus TORLES: thrombus nincs, a fal-regio megmarad", px(yw, xw) == (2, 0), str(px(yw, xw)))
        stroke(1, "erase", xw, yw)
        check("12g. lumen TORLES a nem-lumen pixelt nem torli", px(yw, xw) == (2, 0), str(px(yw, xw)))
        stroke(1, "erase", xl, yl)
        check("12h. lumen TORLES a lumen pixelt torli", px(yl, xl)[0] == 0, str(px(yl, xl)))
        w4.undo()
        check("12i. Undo visszaallitja a torolt lument", px(yl, xl) == (1, 0), str(px(yl, xl)))
        mk_all = w4.volume.manual_mask[zS]
        th_all = w4.volume.thrombus[zS]
        check("12j. invarians a szerkesztesek utan: thrombus ⊂ fal-regio", not ((th_all > 0) & (mk_all != 2)).any())
        check(
            "12k. a szerkesztett szeletek szerkesztettek / reviewed (ecset = automatikus jovahagyas)",
            bool(w4.review.edited[zS]) and bool(w4.review.reviewed[zS]),
        )

        # --- Ctrl+V: az AKTIV cimke maszkja a kovetkezo / elozo szeletre (mindhárom cimkere)
        from PySide6.QtGui import QShortcut as _QS

        sc_next = [s for s in w4.findChildren(_QS) if s.key().toString() == "Ctrl+V"]
        sc_prev = [s for s in w4.findChildren(_QS) if s.key().toString() == "Ctrl+Shift+V"]
        check("12l. Ctrl+V es Ctrl+Shift+V gyorsbillentyu bekotve", len(sc_next) == 1 and len(sc_prev) == 1)
        stroke(4, "draw", xw + 4, yw)  # legyen thrombus a forras-szeleten is
        stroke(1, "draw", xl, yl)
        for label, nm in ((1, "lumen"), (2, "wall"), (4, "thrombus")):
            for direction, sc, dz in ((+1, sc_next, zS + 1), (-1, sc_prev, zS - 1)):
                w4.set_slice(zS)
                w4._set_annotation_class(label)
                src_set = _LO.label_set(w4._current_label_slice(zS), w4.volume.thrombus[zS], label).copy()
                dst_before = (
                    None if w4._current_label_slice(dz) is None else w4._current_label_slice(dz).copy(),
                    w4.volume.thrombus[dz].copy(),
                )
                other_before = {k: _LO.label_set(dst_before[0], dst_before[1], k) for k in (1, 2, 4) if k != label}
                sc[0].activated.emit()
                dst_mask = w4.volume.manual_mask[dz]
                dst_thr = w4.volume.thrombus[dz]
                ok_set = np.array_equal(_LO.label_set(dst_mask, dst_thr, label), src_set)
                inv = not ((dst_thr > 0) & (dst_mask != 2)).any()
                others_ok = all(
                    not (other_before[k] & ~src_set & ~_LO.label_set(dst_mask, dst_thr, k)).any() for k in other_before
                )  # a tobbi cimke csak ott tunhet el, ahol az uj cimke rakerult
                check(
                    f"12m. Ctrl+{'Shift+' if direction < 0 else ''}V: a {nm} maszkja a {'kovetkezo' if direction > 0 else 'elozo'} szeletre masolva (azonos pixelhalmaz), invarians, a tobbi cimke megmaradt",
                    ok_set and inv and others_ok and w4.review.edited[dz],
                    f"{int(src_set.sum())} px",
                )
                w4.undo()
                back_ok = (
                    np.array_equal(w4.volume.manual_mask[dz], dst_before[0]) if bool(w4.review.edited[dz]) else True
                ) and np.array_equal(w4.volume.thrombus[dz], dst_before[1])
                check(f"12n. a(z) {nm} beillesztes Undo-ja visszaallitja a celszeletet", back_ok)
        w4._set_annotation_class(1)
        w4.set_slice(zS)

        # --- mentes (munkamenet + Save Mask + export) es ujranyitas: mindharom cimke azonos allapotban
        zs_edit = np.where(w4.review.edited)[0].tolist()
        keep_mk = {z: w4.volume.manual_mask[z].copy() for z in zs_edit}
        keep_th = {z: w4.volume.thrombus[z].copy() for z in zs_edit}
        keep_rev = w4.review.reviewed_indices()
        w4.save_session(silent=True)
        save_target3 = work / "harom_cimke.npy"
        QFileDialog.getSaveFileName = staticmethod(
            lambda *a, **k: (dialogs.append("save_as"), (str(save_target3), "NumPy files (*.npy)"))[1]
        )
        w4.save_as()
        sm3 = np.load(save_target3)
        th3_p = save_target3.with_name(save_target3.stem + "_thrombus.npy")
        rev_now = w4.review.reviewed_indices()
        check(
            "12o. Save Mask: lumen/wall maszk + KULON thrombus-fajl is mentodott (csak a reviewed szeleteken)",
            th3_p.exists()
            and all(np.array_equal(sm3[z], w4.volume.manual_mask[z]) for z in rev_now)
            and set(int(z) for z in np.where(np.load(th3_p).reshape(sm3.shape[0], -1).any(axis=1))[0]) <= set(rev_now),
        )
        w4.close()
        w4.deleteLater()
        w5 = new_win()
        check(
            "12p. ujranyitas: a reviewed szeletek azonosak, ON allapot megmaradt",
            w5.review.reviewed_indices() == keep_rev and w5.thrombus_enabled,
        )
        check(
            "12q. ujranyitas: a lumen/wall maszk a szerkesztett szeleteken BIT-azonos",
            all(np.array_equal(w5.volume.manual_mask[z], keep_mk[z]) for z in zs_edit),
        )
        check(
            "12r. ujranyitas: a thrombus a szerkesztett szeleteken BIT-azonos",
            all(np.array_equal(w5.volume.thrombus[z], keep_th[z]) for z in zs_edit),
        )
        # 'Load Mask…' ugyanabbol a fajlbol (a thrombus-fajl is visszajon)
        w6 = new_win()
        w6.import_annotation(save_target3)
        rv = [z for z in rev_now]
        check(
            "12s. Load Mask: a lumen/wall ES a thrombus is visszajon a mentett fajlbol (reviewed szeleteken)",
            all(np.array_equal(w6.volume.manual_mask[z], sm3[z]) for z in rv)
            and all(np.array_equal(w6.volume.thrombus[z], (np.load(th3_p)[z] > 0).astype(np.uint8)) for z in rv),
        )
        # export: kombinalt terkep prioritasa lumen > plaque > thrombus > wall
        out3 = work / "export3"
        out3.mkdir()
        sm_e = w5.export_reviewed_to(out3)
        d3 = Path(sm_e["out_dir"])
        wt3 = np.load(next(d3.glob("*_labels_with_thrombus.npy")))
        lb3 = np.load(next(d3.glob("*_reviewed_labels.npy")))
        th3 = np.load(next(q for q in d3.glob("*_thrombus.npy") if "with_thrombus" not in q.name))
        check(
            "12t. export: kombinalt terkep = lumen 1 / wall 2 / thrombus 4; a thrombus csak a fal-regio helyen (4), a lumen sosem 4",
            set(np.unique(wt3).tolist()) <= {0, 1, 2, 3, 4}
            and np.array_equal(wt3, _LO.combined_map(lb3, th3).astype(wt3.dtype))
            and not (wt3[lb3 == 1] != 1).any(),
        )
        # --- kezzel javitott szeletek megorzese: ON/OFF valtogatas + uj predikcio + pre-label ujrafuttatasa nem irja felul oket
        w5.set_thrombus_enabled(False)
        w5.set_thrombus_enabled(True)
        w5.run_prediction(silent=False)
        w5.init_thrombus_candidate(silent=True)
        manual_ok = all(
            np.array_equal(w5.volume.manual_mask[z], keep_mk[z]) and np.array_equal(w5.volume.thrombus[z], keep_th[z])
            for z in zs_edit
        )
        check(
            "12u. kezzel javitott (reviewed / szerkesztett) szeletek ON-OFF-ON, uj predikcio es pre-label utan is valtozatlanok",
            manual_ok and w5.review.reviewed_indices() == keep_rev,
        )
        w5.close()
        w6.close()
        w5.deleteLater()
        w6.deleteLater()
        # ===== 13. negy cimke (periaortic = kulon reteg), masolas / visszavonas, mentes / export, regi mentesek, ismetelt reviewed, mentesi vedelem, ablakolas, kurzor, also sav =====
        import label_maker_selftest_layers as _L13

        _L13.run(
            lm,
            dict(
                new_win=new_win,
                work=work,
                depth=depth,
                zS=zS,
                sm3=sm3,
                rev_now=rev_now,
                save_target3=save_target3,
                dialogs=dialogs,
                img=img,
                model_path=model_path,
            ),
            check,
        )
        w4 = None
        now_hash = {p.name: _md5(p) for p in case_dir.glob("*.npy")}
        check(
            "10. eredeti image/GT/prediction fajlok bit-azonosak",
            all(now_hash.get(k) == v for k, v in orig_hash.items()),
        )
        w2.close()
    finally:
        QMessageBox.question, QMessageBox.information, QFileDialog.getSaveFileName = real_q, real_i, real_save
        shutil.rmtree(work, ignore_errors=True)
    ok_all = all(r[0] for r in results)
    print(
        f"\nSELFTEST {'PASS' if ok_all else 'FAIL'}: {sum(r[0] for r in results)}/{len(results)} ellenorzes OK",
        flush=True,
    )
    return ok_all
