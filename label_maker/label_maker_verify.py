"""Label Maker: fej nelkuli ATADAS-ELLENORZES egy esetmappara (a csomagolt exe-bol is: LabelMaker.exe --verify-case <eset-mappa> --model <best_model.pt>).
A valodi esetmappat CSAK OLVASSA: egy ideiglenes masolaton dolgozik. Ellenorzi: valodi HU kep, a mentett munkamenet betoltese (reviewed / maszk / thrombus / periaortic),
a modell betoltese + predikcio, majd mentes -> bezaras -> visszatoltes korkoros ellenorzes (periaortic jeloles hozzaadasaval), pixelre pontos osszehasonlitassal.
Kimenet: egy 'VERIFY_JSON {...}' sor (a hivo ezt hasonlitja az elvarthoz)."""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np


def _h(a: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def run(lm, case_dir: Path, model_path: Path | None, roundtrip: bool = True, predict_slices: int = 6) -> dict:
    import label_maker_unify as UNI

    case_dir = Path(case_dir)
    res: dict = {"case_dir": str(case_dir), "case": case_dir.name, "ok": False, "checks": {}}
    img_p = case_dir / UNI.HU_NAME
    res["checks"]["image_hu_present"] = img_p.exists()
    res["checks"]["image_npy_absent_or_unified"] = not (case_dir / UNI.NORM_NAME).exists()
    if not img_p.exists():
        return res
    work = Path(tempfile.mkdtemp(prefix="lm_verify_"))
    try:
        cp = work / case_dir.name
        cp.mkdir()
        for name in (UNI.HU_NAME, "image_hu.meta.json", "ground_truth.npy"):
            if (case_dir / name).exists():
                shutil.copy2(case_dir / name, cp / name)
        for sub in ("prelabel", "label_maker_session"):
            if (case_dir / sub).is_dir():
                shutil.copytree(case_dir / sub, cp / sub)
        hu = np.load(cp / UNI.HU_NAME, mmap_mode="r")
        meta = (
            json.loads((cp / "image_hu.meta.json").read_text(encoding="utf-8"))
            if (cp / "image_hu.meta.json").exists()
            else {}
        )
        hc = UNI.check_hu(hu, meta)
        res["image"] = {
            "shape": list(hu.shape),
            "dtype": str(hu.dtype),
            "real_hu": hc["ok"],
            "hu_p1": hc.get("hu_p1"),
            "hu_p99": hc.get("hu_p99"),
            "padding_fraction": hc.get("padding_fraction"),
        }
        res["checks"]["real_hu"] = bool(hc["ok"])

        def newwin():
            w = lm.LabelMakerWindow()
            if model_path is not None:
                w.prediction_adapter.load(Path(model_path))
                w._set_model_label(Path(model_path))
            w.open_image_path(cp / UNI.HU_NAME)
            return w

        w = newwin()
        sess = cp / "label_maker_session"
        res["session"] = {
            "present": sess.is_dir(),
            "reviewed": w.review.reviewed_indices(),
            "edited": w.review.edited_indices(),
            "source": w.review.source,
            "thrombus_px_in_edited": int(sum(int((w.volume.thrombus[z] > 0).sum()) for z in w.review.edited_indices()))
            if w.volume.thrombus is not None
            else 0,
            "periaortic_px": int((w.volume.periaortic > 0).sum()) if w.volume.periaortic is not None else 0,
            "mask_hash_edited": _h(np.stack([w.volume.manual_mask[z] for z in w.review.edited_indices()]))
            if w.review.edited_indices()
            else None,
            "thrombus_hash_all": _h(w.volume.thrombus) if w.volume.thrombus is not None else None,
            "aae_prelabel": w.volume.aae is not None,
            "thrombus_enabled": bool(w.thrombus_enabled),
            "window_preset": w.window_preset,
        }
        res["checks"]["session_loaded_if_present"] = (not sess.is_dir()) or w.review.source == "session"
        # modell: tenyleges betoltes + predikcio nehany szeleten
        if model_path is not None:
            z0 = max(0, w.volume.depth // 2 - predict_slices // 2)
            sub = np.asarray(w.volume.image[z0 : z0 + predict_slices])
            pred = w.prediction_adapter.predict_volume(sub)
            res["model"] = {
                "path": str(model_path),
                "pred_shape": list(pred.shape),
                "classes": sorted(int(v) for v in np.unique(pred)),
            }
            res["checks"]["model_predicts"] = tuple(pred.shape) == tuple(sub.shape) and set(
                res["model"]["classes"]
            ) <= {0, 1, 2}
        if roundtrip:
            ed = w.review.edited_indices()
            before = {
                z: (w.volume.manual_mask[z].copy(), w._thrombus_slice_copy(z), w._periaortic_slice_copy(z)) for z in ed
            }
            thr_all = None if w.volume.thrombus is None else w.volume.thrombus.copy()
            z_t = ed[len(ed) // 2] if ed else w.volume.depth // 2
            w.set_slice(z_t)
            w._set_annotation_class(5)
            w._set_edit_mode("draw")
            w._set_brush_radius(4)
            exp = np.zeros(w.volume.image.shape[1:], np.uint8)
            w.begin_stroke()
            for x, y in ((100, 60), (106, 64)):
                w.apply_brush(x, y)
                yy, xx = np.ogrid[: exp.shape[0], : exp.shape[1]]
                exp[(xx - x) ** 2 + (yy - y) ** 2 <= 16] = 1
            w.end_stroke()
            rev_expected = sorted(set(w.review.reviewed_indices()))
            w.save_session(silent=True)
            old_peri = None if w.volume.periaortic is None else w.volume.periaortic.copy()
            w.close()
            w.deleteLater()
            w2 = newwin()
            ok_old = all(
                np.array_equal(w2.volume.manual_mask[z], before[z][0])
                and np.array_equal(w2._thrombus_slice_copy(z), before[z][1])
                for z in ed
                if z != z_t
            ) and (thr_all is None or np.array_equal(w2.volume.thrombus, thr_all))
            expected_peri = (exp > 0) | ((before[z_t][2] > 0) if z_t in before else False)
            peri_ok = w2.volume.periaortic is not None and np.array_equal(w2.volume.periaortic[z_t] > 0, expected_peri)
            res["roundtrip"] = {
                "slice": z_t,
                "reviewed_after": w2.review.reviewed_indices(),
                "reviewed_expected": rev_expected,
            }
            res["checks"]["roundtrip_old_labels_identical"] = bool(ok_old)
            res["checks"]["roundtrip_periaortic_saved_and_reloaded"] = bool(peri_ok)
            res["checks"]["roundtrip_reviewed_kept"] = w2.review.reviewed_indices() == rev_expected
            w2.close()
            w2.deleteLater()
        res["ok"] = all(res["checks"].values())
    except Exception as exc:  # a hiba is az eredmenybe kerul
        import traceback

        res["error"] = f"{type(exc).__name__}: {exc}"
        res["trace"] = traceback.format_exc()[-1200:]
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return res
