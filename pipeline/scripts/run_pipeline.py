"""PCCT aorta / érfal pipeline — teljes, moduláris, újrafuttatható orchestrátor.

Lépések (stage-ek), ebben a sorrendben:
    ct_export -> totalseg -> lumen -> wall -> labelmap -> qc -> slicer_export

Egy paranccsal végigfut, de köztes lépéstől folytatható és részlegesen futtatható:
    --resume-from STAGE   adott lépéstől indul (a korábbiak kimenetét a run-dirből olvassa)
    --stop-after STAGE    adott lépés után megáll
    --lumen-only / --wall-only / --qc-only   csak az adott lépés (meglévő run-dir kell)
    --run-dir DIR         meglévő run-könyvtár folytatása (különben új timestampes készül)

Példák:
    python scripts/run_pipeline.py --config config/default.yaml
    python scripts/run_pipeline.py --config ... --run-dir outputs/.../<ts> --qc-only
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import yaml

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src import (  # noqa: E402
    dicom_io,
    lumen_refinement,
    postprocessing,
    quality_control,
    slicer_export,
    totalsegmentator_runner as tsr,
    utils,
)

STAGES = ["ct_export", "totalseg", "lumen", "plaque", "wall", "labelmap", "qc", "slicer_export"]

FILES = {
    "ct": "ct_original.nii.gz",
    "raw": "aorta_totalsegmentator_raw.nii.gz",
    "lumen": "aorta_lumen_refined_auto.nii.gz",
    "plaque": "aorta_plaque_auto.nii.gz",
    "wall": "aortic_wall_auto.nii.gz",
    "labels": "aorta_labels_auto.nii.gz",
    "labels_nrrd": "aorta_labels_auto.nrrd",
    "seg_nrrd": "aorta_segmentation.seg.nrrd",
}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="PCCT aorta / érfal pipeline (teljes)")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--list-series", action="store_true")
    p.add_argument("--series-uid", type=str, default=None)
    p.add_argument("--dicom-root", type=Path, default=None)
    p.add_argument("--run-dir", type=Path, default=None, help="Meglévő run-könyvtár folytatása")
    p.add_argument("--resume-from", choices=STAGES, default=None)
    p.add_argument("--stop-after", choices=STAGES, default=None)
    p.add_argument("--lumen-only", action="store_true")
    p.add_argument("--wall-only", action="store_true")
    p.add_argument("--qc-only", action="store_true")
    p.add_argument(
        "--lumen-mask", type=Path, default=None, help="Meglévő nyers aorta-/lumenmaszk (kihagyja a TotalSegmentatort)"
    )
    p.add_argument("--skip-totalsegmentator", action="store_true")
    p.add_argument("--start-slice", type=int, default=None)
    p.add_argument("--end-slice", type=int, default=None)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args(argv)


def load_config(path: Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _load(run_dir: Path, key: str):
    path = run_dir / FILES[key]
    if not path.exists():
        raise FileNotFoundError(f"Hiányzó köztes kimenet ({key}): {path}. Futtasd előbb a korábbi lépést.")
    img = sitk.ReadImage(str(path))
    return img, sitk.GetArrayFromImage(img)


def _resolve_stage_window(args) -> tuple[str, str]:
    if args.lumen_only:
        return "lumen", "lumen"
    if args.wall_only:
        return "wall", "wall"
    if args.qc_only:
        return "qc", "qc"
    start = args.resume_from or STAGES[0]
    stop = args.stop_after or STAGES[-1]
    return start, stop


def main(argv=None) -> int:
    try:
        return _run(argv)
    except (FileNotFoundError, FileExistsError, RuntimeError, ValueError, tsr.TotalSegmentatorNotInstalled) as exc:
        print(f"\n[HIBA] {exc}", file=sys.stderr)
        return 1


def _run(argv=None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    dicom_root = args.dicom_root or Path(cfg.get("dicom_root", ""))

    if args.list_series:
        for s in dicom_io.list_series(dicom_root):
            print(s.summary(), "\n")
        return 0

    overwrite = args.overwrite or bool(cfg.get("overwrite", False))
    start_stage, stop_stage = _resolve_stage_window(args)
    start_i, stop_i = STAGES.index(start_stage), STAGES.index(stop_stage)

    # Run-könyvtár
    if args.run_dir:
        run_dir = Path(args.run_dir)
        if not run_dir.exists():
            raise FileNotFoundError(f"A megadott run-könyvtár nem létezik: {run_dir}")
    elif start_i > 0 or args.lumen_only or args.wall_only or args.qc_only:
        raise ValueError("Folytatáshoz/rész-futtatáshoz add meg a --run-dir értékét.")
    else:
        run_dir = utils.make_run_dir(Path(cfg.get("output_dir", "outputs")), cfg.get("patient_id", "patient"))

    logger = utils.setup_logging(run_dir / "pipeline.log")
    logger.info("Run-könyvtár: %s", run_dir)
    logger.info("Lépés-ablak: %s .. %s", start_stage, stop_stage)
    utils.write_json(run_dir / "config_used.json", cfg)
    utils.write_json(run_dir / "environment.json", utils.collect_environment())

    z_range = (
        args.start_slice if args.start_slice is not None else cfg.get("z_range", {}).get("start"),
        args.end_slice if args.end_slice is not None else cfg.get("z_range", {}).get("end"),
    )
    timings: dict[str, float] = {}

    def active(stage: str) -> bool:
        return start_i <= STAGES.index(stage) <= stop_i

    if args.dry_run:
        logger.info("[dry-run] Futtatandó lépések: %s", [s for s in STAGES if active(s)])
        return 0

    ct_img = ct_np = None
    spacing = None

    # ---- 1. ct_export ----
    if active("ct_export"):
        t = time.time()
        series_uid = args.series_uid or cfg.get("series_uid")
        if not series_uid:
            raise ValueError("Nincs series_uid. Használd a --list-series-t, majd add meg a UID-t.")
        series = dicom_io.select_series(dicom_io.list_series(dicom_root, only_uid=series_uid), series_uid)
        logger.info("Kiválasztott sorozat: %s", series.summary())
        ct_img = dicom_io.read_series(series)
        dicom_io.save_nifti(ct_img, run_dir / FILES["ct"], overwrite=overwrite)
        utils.write_json(
            run_dir / "series_info.json",
            {
                "series_uid": series.series_uid,
                "description": series.description,
                "num_slices": series.num_slices,
                "geometry": utils.Geometry.from_image(ct_img).to_dict(),
            },
        )
        ct_np = sitk.GetArrayFromImage(ct_img)
        spacing = ct_img.GetSpacing()
        timings["ct_export"] = round(time.time() - t, 1)

    def ensure_ct():
        nonlocal ct_img, ct_np, spacing
        if ct_np is None:
            ct_img, ct_np = _load(run_dir, "ct")
            spacing = ct_img.GetSpacing()
        return ct_img, ct_np, spacing

    # ---- 2. totalseg ----
    raw_np = None
    if active("totalseg"):
        t = time.time()
        ct_img, ct_np, spacing = ensure_ct()
        raw_path = run_dir / FILES["raw"]
        if args.lumen_mask:
            logger.info("Külső maszk használata (TotalSegmentator kihagyva): %s", args.lumen_mask)
            ext = sitk.ReadImage(str(args.lumen_mask))
            utils.assert_geometry_matches(ct_img, ext, "külső maszk")
            sitk.WriteImage(ext, str(raw_path), useCompression=True)
        elif args.skip_totalsegmentator:
            logger.warning("TotalSegmentator kihagyva (--skip). A lumen-lépéshez adj meg --lumen-mask-ot.")
        else:
            try:
                tsr.run_totalsegmentator(
                    run_dir / FILES["ct"], raw_path, cfg.get("totalsegmentator", {}), overwrite=overwrite
                )
            except tsr.TotalSegmentatorNotInstalled as exc:
                logger.error("TotalSegmentator nem elérhető.\n%s", exc)
                raise
        timings["totalseg"] = round(time.time() - t, 1)

    # ---- 3. lumen ----
    if active("lumen"):
        t = time.time()
        ct_img, ct_np, spacing = ensure_ct()
        _, raw_np = _load(run_dir, "raw")
        raw_bin = (raw_np > 0).astype(np.uint8)
        res = lumen_refinement.refine_lumen_3d(
            ct_np,
            raw_bin,
            (spacing[0], spacing[1]),
            cfg.get("lumen_refinement", {}),
            aorta_label_value=1,
            z_range=z_range,
        )
        for w in res.warnings:
            logger.warning("[lumen] %s", w)
        lumen_img = sitk.GetImageFromArray(res.mask)
        lumen_img.CopyInformation(ct_img)
        dicom_io.save_nifti(lumen_img, run_dir / FILES["lumen"], overwrite=overwrite)
        utils.write_json(run_dir / "lumen_fallback_slices.json", {"fallback_slices": res.fallback_slices})
        logger.info(
            "Lumen kész: %d szeleten volt nyers maszk, %d fallback.", res.n_slices_with_mask, len(res.fallback_slices)
        )
        timings["lumen"] = round(time.time() - t, 1)

    # ---- 4. plaque ----
    plaque_cfg = cfg.get("plaque", {})
    if active("plaque"):
        t = time.time()
        if plaque_cfg.get("enabled", False):
            from src import plaque_detection

            ct_img, ct_np, spacing = ensure_ct()
            _, lumen_np = _load(run_dir, "lumen")
            pres = plaque_detection.detect_plaque_3d(ct_np, lumen_np, plaque_cfg, z_range=z_range)
            pl_img = sitk.GetImageFromArray(pres.mask)
            pl_img.CopyInformation(ct_img)
            dicom_io.save_nifti(pl_img, run_dir / FILES["plaque"], overwrite=overwrite)
            logger.info("Plakk kész: %d szeleten.", pres.n_slices_with_plaque)
        else:
            logger.info("Plakkdetektálás kikapcsolva (plaque.enabled=false).")
        timings["plaque"] = round(time.time() - t, 1)

    def _load_plaque():
        p = run_dir / FILES["plaque"]
        if p.exists():
            return sitk.GetArrayFromImage(sitk.ReadImage(str(p)))
        return None

    # ---- 5. wall (belső maszk = lumen ∪ plakk) ----
    if active("wall"):
        t = time.time()
        from src import wall_segmentation

        ct_img, ct_np, spacing = ensure_ct()
        _, lumen_np = _load(run_dir, "lumen")
        plaque_np = _load_plaque()
        inner = lumen_np > 0
        if plaque_np is not None:
            inner = inner | (plaque_np > 0)
        wres = wall_segmentation.segment_wall_3d(
            ct_np, inner.astype(np.uint8), (spacing[0], spacing[1]), cfg.get("wall_segmentation", {}), z_range=z_range
        )
        for w in wres.warnings[:20]:
            logger.warning("[wall] %s", w)
        wall_img = sitk.GetImageFromArray(wres.mask)
        wall_img.CopyInformation(ct_img)
        dicom_io.save_nifti(wall_img, run_dir / FILES["wall"], overwrite=overwrite)
        utils.write_json(run_dir / "wall_suspicious_slices.json", {"suspicious_slices": wres.suspicious_slices})
        timings["wall"] = round(time.time() - t, 1)

    # ---- 6. labelmap (lumen / fal / plakk) ----
    if active("labelmap"):
        t = time.time()
        ct_img, ct_np, spacing = ensure_ct()
        _, lumen_np = _load(run_dir, "lumen")
        _, wall_np = _load(run_dir, "wall")
        plaque_np = _load_plaque()
        labels = postprocessing.build_labelmap(lumen_np, wall_np, plaque_np, cfg.get("labels"))
        lbl_img = sitk.GetImageFromArray(labels)
        lbl_img.CopyInformation(ct_img)
        dicom_io.save_nifti(lbl_img, run_dir / FILES["labels"], overwrite=overwrite)
        timings["labelmap"] = round(time.time() - t, 1)

    # ---- 7. qc ----
    if active("qc"):
        import json as _json

        t = time.time()
        ct_img, ct_np, spacing = ensure_ct()
        _, lumen_np = _load(run_dir, "lumen")
        _, wall_np = _load(run_dir, "wall")
        plaque_np = _load_plaque()
        raw_for_qc = None
        if (run_dir / FILES["raw"]).exists():
            _, raw_for_qc = _load(run_dir, "raw")
            raw_for_qc = (raw_for_qc > 0).astype(np.uint8)
        sxy = (spacing[0], spacing[1])
        cons = postprocessing.check_consistency_3d(lumen_np, sxy, cfg.get("consistency_check", {}))
        cons_dict = {"suspicious_slices": cons.suspicious_slices, "reasons": cons.reasons}
        qflags = postprocessing.slice_quality_flags(lumen_np, wall_np, plaque_np, sxy, cfg.get("qc", {}))

        def _read_slices(fname, key):
            fp = run_dir / fname
            return _json.loads(fp.read_text(encoding="utf-8")).get(key, []) if fp.exists() else []

        wall_susp = _read_slices("wall_suspicious_slices.json", "suspicious_slices")
        lumen_fb = _read_slices("lumen_fallback_slices.json", "fallback_slices")
        quality_control.write_qc_reports(
            run_dir,
            ct_np,
            lumen_np,
            wall_np,
            raw_for_qc,
            (spacing[0], spacing[1], spacing[2]),
            cfg.get("qc", {}),
            cons_dict,
            wall_susp,
            timings,
            plaque=plaque_np,
            lumen_fallback=lumen_fb,
            quality_flags=qflags,
        )
        timings["qc"] = round(time.time() - t, 1)

    # ---- 8. slicer_export ----
    if active("slicer_export"):
        t = time.time()
        lbl_img, lbl_np = _load(run_dir, "labels")
        present = set(int(v) for v in np.unique(lbl_np) if v != 0)
        slicer_export.export_labelmap_nrrd(lbl_img, run_dir / FILES["labels_nrrd"])
        slicer_export.export_seg_nrrd(lbl_img, run_dir / FILES["seg_nrrd"], present)
        slicer_export.generate_slicer_script(run_dir)
        timings["slicer_export"] = round(time.time() - t, 1)

    utils.write_json(run_dir / "timings.json", timings)
    logger.info("Futásidők (mp): %s", timings)
    logger.info("KÉSZ. Kimenetek: %s", run_dir)
    print(f"\nKÉSZ. Run-könyvtár: {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
