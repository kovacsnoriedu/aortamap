"""Model Evaluator CLI (torch, 3.13): egy modell-checkpointot + thresholdot kiertekel MINDEN olyan betegen, amelyhez
hiteles MANUALIS GT van (reviewed cache). Ugyanaz a training preprocessing (evallib.load_from_nifti/load_case), es a
KOZOS measure_core a terulet/falvastagsag meresre — nincs uj meresi logika. Kimenet: rendezett JSON + CSV metadataval.

Per-beteg: n szelet, lumen Dice, wall Dice, lumen area error, wall area error, mean wall thickness GT/pred, thickness MAE.
A GUI Model Evaluator fule ezt hivja alfolyamatkent es a JSON-t tolti be.

Hasznalat: python longitudinal/model_eval_cli.py --model-run <models/run_..> --threshold 0.84 [--data <reviewed_root>]
"""

from __future__ import annotations
import argparse, csv, json, sys, time, hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # appenv (a csomag gyokerben)
import appenv

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "eval"))
import evallib as E
import manual_set as MS
import postproc as PP
from measure_core import measure_slice

import os

DEF_DATA = os.environ.get(
    "AORTA_GT_CACHE", str(appenv.DATA_ROOT / "gt_cache")
)  # a fejlesztoi kezi GT reviewed-cache (betegadat) nincs a csomagban
OUT = appenv.RESULTS / "model_eval"


def _sha(p, n=1 << 20):
    h = hashlib.sha1()
    with open(p, "rb") as f:
        while b := f.read(n):
            h.update(b)
    return h.hexdigest()[:12]


def load_patient(cds):
    zmap = {}
    sp = 0.4688
    for cd in cds:
        img, lab, vsi, meta = E.load_case(cd)
        sp = float(meta.get("new_spacing_mm_per_px", sp))
        for i, z in enumerate(vsi):
            zmap.setdefault(int(z), (img[i], lab[i]))
    zs = sorted(zmap)
    return (
        np.stack([zmap[z][0] for z in zs], 0),
        np.stack([zmap[z][1] for z in zs], 0).astype(np.uint8),
        np.array(zs),
        sp,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-run", required=True)
    ap.add_argument("--threshold", type=float, default=0.84)
    ap.add_argument("--data", default=DEF_DATA)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    rd = Path(args.model_run)
    cfg = json.loads((rd / "config.json").read_text(encoding="utf-8"))
    model, in_ch, _ = E.load_model(rd / "best_model.pt", cfg, device)
    try:
        train_pats = set(E.run_train_patients(rd))
    except Exception:
        train_pats = set()
    px = float(cfg.get("crop_fov_mm", 120.0)) / float(cfg.get("img_size", 256))

    if not Path(args.data).is_dir():
        print(
            json.dumps(
                {
                    "ok": False,
                    "error": f"A kiertekeleshez a fejlesztoi kezi GT reviewed-cache szukseges (betegadat, nincs a csomagban): {args.data}. "
                    "Megadhato az AORTA_GT_CACHE kornyezeti valtozoval.",
                },
                ensure_ascii=False,
            )
        )
        sys.exit(2)
    cases = E.find_case_dirs(args.data)
    by_pat = defaultdict(list)
    for (split, cname), cd in cases.items():
        by_pat[E.patient_of(cname)].append(cd)

    rows = []
    for pat, cds in sorted(by_pat.items()):
        img, lab, vsi, sp = load_patient(cds)
        mmask = MS.manual_mask_for(pat, vsi)
        idx = np.where(mmask)[0]
        if len(idx) == 0:
            continue
        pred, wprob = E.predict_volume(model, img, vsi, in_ch, device, batch=args.batch)
        pred = PP.pp_threshold(pred, wprob, args.threshold)  # thresholdolt predikcio
        P2 = pred[idx] == 2
        G2 = lab[idx] == 2
        P1 = pred[idx] == 1
        G1 = lab[idx] == 1
        # terulet + falvastagsag a KOZOS measure_core-ral (GT vs pred), per manualis szelet
        la_err, wa_err, th_gt, th_pr, th_ae = [], [], [], [], []
        for i in idx:
            g = measure_slice(lab[i], px)
            p = measure_slice(pred[i], px)
            la_err.append(p["lumen_mm2"] - g["lumen_mm2"])
            wa_err.append(p["wall_mm2"] - g["wall_mm2"])
            if (
                g["wall_thick_mean_mm"] == g["wall_thick_mean_mm"]
                and p["wall_thick_mean_mm"] == p["wall_thick_mean_mm"]
            ):
                th_gt.append(g["wall_thick_mean_mm"])
                th_pr.append(p["wall_thick_mean_mm"])
                th_ae.append(abs(p["wall_thick_mean_mm"] - g["wall_thick_mean_mm"]))
        mean = lambda v: float(np.mean(v)) if len(v) else float("nan")
        rows.append(
            dict(
                patient=pat,
                seen=int(pat in train_pats),
                n_slices=int(len(idx)),
                lumen_dice=round(E._dice(P1, G1), 4),
                wall_dice=round(E._dice(P2, G2), 4),
                lumen_area_err_mm2=round(mean(la_err), 2),
                wall_area_err_mm2=round(mean(wa_err), 2),
                mean_thick_gt_mm=round(mean(th_gt), 3),
                mean_thick_pred_mm=round(mean(th_pr), 3),
                thick_mae_mm=round(mean(th_ae), 3),
                thick_bias_mm=round(mean([p - g for p, g in zip(th_pr, th_gt)]), 3),
            )
        )
    del model
    torch.cuda.empty_cache()

    # osszesites (patient-szint + micro)
    def agg(sel):
        r = [x for x in rows if sel(x)]
        if not r:
            return None

        def st(k):
            v = np.array([x[k] for x in r], float)
            return dict(
                mean=round(float(v.mean()), 4),
                sd=round(float(v.std()), 4),
                median=round(float(np.median(v)), 4),
                min=round(float(v.min()), 4),
                max=round(float(v.max()), 4),
            )

        # micro (osszes szelet sulyozva) — a per-beteg Dice-t szeletszammal sulyozva kozelitjuk
        w = np.array([x["n_slices"] for x in r], float)
        micro = lambda k: round(float(np.average([x[k] for x in r], weights=w)), 4)
        return {
            "n_patients": len(r),
            "lumen_dice": st("lumen_dice"),
            "wall_dice": st("wall_dice"),
            "lumen_dice_micro": micro("lumen_dice"),
            "wall_dice_micro": micro("wall_dice"),
            "thick_mae_mm": st("thick_mae_mm"),
            "thick_bias_mm": st("thick_bias_mm"),
        }

    summary = {"all": agg(lambda x: True), "unseen": agg(lambda x: not x["seen"]), "seen": agg(lambda x: x["seen"])}

    ts = time.strftime("%Y%m%d_%H%M%S")
    od = OUT / f"{rd.name}__thr_{args.threshold:.2f}_{ts}"
    od.mkdir(parents=True, exist_ok=True)
    meta = {
        "model_name": rd.name,
        "model_checkpoint": str(rd / "best_model.pt"),
        "model_sha1": _sha(rd / "best_model.pt"),
        "in_ch": in_ch,
        "threshold": args.threshold,
        "data": args.data,
        "preprocessing": {
            "img_size": cfg.get("img_size"),
            "crop_fov_mm": cfg.get("crop_fov_mm"),
            "in_plane_mm_per_px": round(px, 5),
            "note": "azonos a training reviewed-cache preprocessinggel (evallib.load_case)",
        },
        "postprocessing": "pp_threshold (wall_prob<t -> bg)",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "per_patient": rows,
        "summary": summary,
    }
    (od / "evaluation.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(od / "per_patient.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        [w.writerow(r) for r in rows]
    print(
        json.dumps(
            {
                "ok": True,
                "eval_dir": str(od),
                "json": str(od / "evaluation.json"),
                "model": rd.name,
                "threshold": args.threshold,
                "n_patients": len(rows),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
