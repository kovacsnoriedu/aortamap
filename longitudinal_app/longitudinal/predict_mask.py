"""GUI-bol hivhato INFERENCE CLI (torch, 3.13): egy kivalasztott straightened CT-n + modell-checkpointon lefuttatja
a MAR VALIDALT inference pipeline-t (azonos preprocessing, csak inference — nincs tovabbtanitas), majd RENDEZETTEN
elmenti a nyers valoszinuseget, a thresholdolt es a postprocessed vegleges maszkot + JSON metadatat.

POSTPROCESSING (a threshold utan) — a meglevo postproc.py fuggvenyeivel, VALTOZATLAN logikaval:
  1) threshold (pp_threshold): az argmax-fal (osztaly=2) pixeleket hatterre veszi ott, ahol a fal-valoszinuseg wprob < t.
     Csak FALAT vesz el (a lumen erintetlen). -> 'thresholded' mask.
  2) kis komponensek eltavolitasa (pp_small_cc): szeletenkent a <20 px kulonallo FAL- es LUMEN-komponenseket torli
     (a nem osszefuggo / szorvanyos regiok levagasa). -> 'final' (postprocessed) mask. Nincs simitas/kitoltes.

Kimenet (results/cases/<case>/):
  probabilities/prob__<run>__wall.npy, prob__<run>__lumen.npy    (float16)
  masks/prediction__<run>__thr_<t>__thresholded.npy             (uint8, csak threshold)
  masks/prediction__<run>__thr_<t>.npy                          (uint8, VEGLEGES = threshold + small-cc)
  masks/manual_gt.npy                                           (referencia-masolat, ha van; NEM modositva)
  metadata/prediction__<run>__thr_<t>.json                      (case, ct, model, threshold, postprocessing, spacing, ...)
  case_manifest.json                                            (mi tartozik ehhez a CT-hez, egy helyen)
A vegen a keszult utakat JSON-kent a stdout-ra irja (a GUI ezt olvassa).

Hasznalat:
  python longitudinal/predict_mask.py --straightened-ct <..nii.gz> --model-run <models/run_..> --threshold 0.84 --case <nev>
"""

from __future__ import annotations
import argparse, json, shutil, sys, time, hashlib
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # appenv (a csomag gyokerben)
import appenv
import inference as INF
import region_stats as RS

sys.path.insert(0, str(HERE.parent / "eval"))
import postproc as PP

CASE_STORE = appenv.RESULTS / "cases"
POSTPROC_DOC = (
    "1) threshold (pp_threshold): wall(argmax==2) -> background where wall_prob < t (only removes wall; lumen untouched). "
    "2) small-component removal (pp_small_cc): per-slice, delete separate wall/lumen components < 20 px. No smoothing/filling."
)


def _sha(path, n=1 << 20):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        while b := f.read(n):
            h.update(b)
    return h.hexdigest()[:12]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--straightened-ct", required=True)
    ap.add_argument("--model-run", default=None, help="mappa: config.json + best_model.pt")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--threshold", type=float, default=0.84)
    ap.add_argument("--case", required=True)
    ap.add_argument("--min-cc", type=int, default=20)
    args = ap.parse_args()

    ct_path = Path(args.straightened_ct)
    if not ct_path.exists():
        print(json.dumps({"error": f"straightened CT nem letezik: {ct_path}"}))
        sys.exit(2)
    # modell + config forras
    if args.model_run:
        rd = Path(args.model_run)
        cfgp = rd / "config.json"
        ckpt = rd / "best_model.pt"
        run_name = rd.name
        if not cfgp.exists() or not ckpt.exists():
            print(json.dumps({"error": f"hianyzik config.json/best_model.pt: {rd}"}))
            sys.exit(2)
    else:
        if not args.checkpoint or not args.config:
            print(json.dumps({"error": "add meg --model-run VAGY --checkpoint es --config"}))
            sys.exit(2)
        ckpt = Path(args.checkpoint)
        cfgp = Path(args.config)
        rd = None
        run_name = ckpt.stem

    # --- KOMPATIBILITAS-ELLENORZES ---
    import SimpleITK as sitk

    cfg = json.loads(cfgp.read_text(encoding="utf-8"))
    im = sitk.ReadImage(str(ct_path))
    size = im.GetSize()
    sp = im.GetSpacing()
    fov = float(cfg.get("crop_fov_mm", 120.0))
    S = int(cfg.get("img_size", 256))
    checks = {"ct_size_xyz": list(size), "ct_spacing_mm": [round(x, 4) for x in sp], "img_size": S, "crop_fov_mm": fov}
    if size[0] * sp[0] < fov or size[1] * sp[1] < fov:
        print(
            json.dumps(
                {
                    "error": f"a CT in-plane FOV ({size[0] * sp[0]:.0f}×{size[1] * sp[1]:.0f} mm) kisebb, mint crop_fov {fov} mm — nem kompatibilis",
                    "checks": checks,
                }
            )
        )
        sys.exit(3)

    # --- INFERENCE (validalt pipeline; azonos preprocessing; csak inference) ---
    import torch

    res = INF.run_inference(str(ct_path), args.model_run or rd, threshold=args.threshold)  # base + cal_<t> + raw prob
    in_ch = res["in_ch"]
    spacing = res["spacing"]
    z = res["labels"]
    thr_key = f"cal_{args.threshold:.2f}"
    thresholded = z[thr_key]
    final = PP.pp_small_cc(thresholded, min_wall=args.min_cc, min_lumen=args.min_cc)  # VEGLEGES postproc

    # --- RENDEZETT MENTES ---
    cd = CASE_STORE / args.case
    (cd / "masks").mkdir(parents=True, exist_ok=True)
    (cd / "probabilities").mkdir(exist_ok=True)
    (cd / "metadata").mkdir(exist_ok=True)
    tag = f"{run_name}__thr_{args.threshold:.2f}"
    p_prob_w = cd / "probabilities" / f"prob__{run_name}__wall.npy"
    p_prob_l = cd / "probabilities" / f"prob__{run_name}__lumen.npy"
    p_thr = cd / "masks" / f"prediction__{tag}__thresholded.npy"
    p_final = cd / "masks" / f"prediction__{tag}.npy"
    p_meta = cd / "metadata" / f"prediction__{tag}.json"
    np.save(p_prob_w, res["wprob"].astype(np.float16))
    np.save(p_prob_l, res["lprob"].astype(np.float16))
    np.save(p_thr, thresholded.astype(np.uint8))
    np.save(p_final, final.astype(np.uint8))

    # manual GT referencia-masolat (NEM modositva) a kozos mappaba
    manual_copied = None
    md = RS.manual_gt_dir(args.case)
    if md and not (cd / "masks" / "manual_gt.npy").exists():
        shutil.copy2(Path(md) / "manual_mask.npy", cd / "masks" / "manual_gt.npy")
        manual_copied = str(cd / "masks" / "manual_gt.npy")

    meta = {
        "case": args.case,
        "ct_source": str(ct_path),
        "ct_size_xyz": list(size),
        "ct_spacing_mm": [float(x) for x in sp],
        "model_name": run_name,
        "model_checkpoint": str(ckpt),
        "model_sha1": _sha(ckpt),
        "model_in_ch": in_ch,
        "threshold": args.threshold,
        "postprocessing": POSTPROC_DOC,
        "min_cc_px": args.min_cc,
        "preprocessing": {
            "img_size": S,
            "crop_fov_mm": fov,
            "in_plane_mm_per_px": spacing["in_plane_mm_per_px"],
            "z_spacing_mm": spacing["z_spacing_mm"],
            "clip_hu": cfg.get("clip_hu", [-160.0, 440.0]),
            "note": "azonos a training reviewed-cache preprocessinggel (evallib.load_from_nifti)",
        },
        "labels": {"0": "background", "1": "lumen", "2": "wall_thrombus"},
        "outputs": {
            "probability_wall": str(p_prob_w),
            "probability_lumen": str(p_prob_l),
            "mask_thresholded": str(p_thr),
            "mask_final": str(p_final),
        },
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "checks": checks,
    }
    p_meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    # case manifest (mi tartozik ehhez a CT-hez, egy helyen)
    manifest = {
        "case": args.case,
        "ct_source": str(ct_path),
        "store_dir": str(cd),
        "masks": sorted(str(p) for p in (cd / "masks").glob("*.npy")),
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (cd / "case_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        json.dumps(
            {
                "ok": True,
                "case_dir": str(cd),
                "mask_final": str(p_final),
                "mask_thresholded": str(p_thr),
                "prob_wall": str(p_prob_w),
                "prob_lumen": str(p_prob_l),
                "metadata": str(p_meta),
                "manual_gt_copied": manual_copied,
                "selector_label": f"{run_name} | thr {args.threshold:.2f}",
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
