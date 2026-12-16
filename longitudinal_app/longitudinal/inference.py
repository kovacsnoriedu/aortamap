"""Stage 2 / inference: a LEGJOBB szegmentacios modell (valtoztatas nelkul) a TELJES straightened CT-n.
A modellt a sajat config.json-jabol epiti, a training-gel AZONOS preprocessinggel (evallib.load_from_nifti).
Menti: raw wall/lumen probability + ALAP (argmax) + KALIBRALT (threshold) cimkekotet + spacing.

A predikcio a MODELL-racson (256, FOV120, 0.46875 mm/px) all; a z = straightened szeletek (ivhossz-lepes a header-bol).
"""

from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "eval"))
import evallib as E
import postproc as PP


def run_inference(straightened_ct, model_run, threshold=0.84, batch=16, device=None):
    """Vissza: dict(vol, pred, wprob, lprob, labels{base,cal}, spacing, cfg, in_ch, model_run)."""
    device = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    rd = Path(model_run)
    cfg = json.loads((rd / "config.json").read_text(encoding="utf-8"))
    model, in_ch, _ = E.load_model(rd / "best_model.pt", cfg, device)
    vol, vsi, spacing = E.load_from_nifti(straightened_ct, cfg)  # [Z,256,256], spacing (in-plane + z ivhossz mm)
    pred, wprob = E.predict_volume(model, vol, vsi, in_ch, device, batch=batch)
    lprob = _lumen_prob(model, vol, vsi, in_ch, device, batch)
    labels = {"base": pred.copy()}
    if threshold:
        labels[f"cal_{threshold:.2f}"] = PP.pp_threshold(pred, wprob, threshold)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return dict(
        vol=vol,
        pred=pred,
        wprob=wprob,
        lprob=lprob,
        labels=labels,
        spacing=spacing,
        cfg=cfg,
        in_ch=in_ch,
        model_run=rd.name,
        threshold=threshold,
    )


@torch.no_grad()
def _lumen_prob(model, img, vsi, in_ch, device, batch):
    import torch.nn.functional as F

    offs = E.T._slice_offsets(in_ch)
    runs = E.T._runs(vsi)
    Z = img.shape[0]
    lp = np.zeros((Z, img.shape[1], img.shape[2]), np.float32)
    pos = [(p, rs, re) for (rs, re) in runs for p in range(rs, re + 1)]
    for k in range(0, len(pos), batch):
        ch = pos[k : k + batch]
        xb = np.stack([np.stack([img[min(max(p + dz, rs), re)] for dz in offs], 0) for (p, rs, re) in ch], 0)
        prob = F.softmax(model(torch.from_numpy(xb).to(device)).float(), 1).cpu().numpy()
        for j, (p, _, _) in enumerate(ch):
            lp[p] = prob[j, 1]
    return lp


def save_inference(res, od):
    od = Path(od)
    od.mkdir(parents=True, exist_ok=True)
    np.save(
        od / "ct.npy", res["vol"].astype(np.float16)
    )  # modell-racs straightened CT (a GUI onallo megjeleniteshez, torch nelkul)
    np.save(od / "wall_prob.npy", res["wprob"].astype(np.float16))
    np.save(od / "lumen_prob.npy", res["lprob"].astype(np.float16))
    for v, lab in res["labels"].items():
        np.save(od / f"labels_{v}.npy", lab.astype(np.uint8))
    (od / "spacing.json").write_text(
        json.dumps(
            {**res["spacing"], "model_run": res["model_run"], "in_ch": res["in_ch"], "threshold": res["threshold"]},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
