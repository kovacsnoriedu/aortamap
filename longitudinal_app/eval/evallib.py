"""Kozos kiertekelo konyvtar: reviewed-cache betoltes (train/val layout), 2.5D input (in_ch, run-szeleken clamp),
robusztus checkpoint-betoltes (a run sajat arch/config alapjan), es metrikak (Dice/prec/rec/HD95/ASSD/surfaceDice@1mm)
mm-ben a metadata spacing alapjan. A halozat (FlexUNet) a mentett konfiguraciobol epul fel."""

from __future__ import annotations
import sys, json, types
from pathlib import Path
import numpy as np
import torch, torch.nn.functional as F

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
import slice_utils as T  # _slice_offsets, _runs
import torch.nn as nn


# --- rugalmas-normalizacios U-Net: a CHECKPOINThoz illesztve (BatchNorm VAGY GroupNorm) ---
class _DConv(nn.Module):
    def __init__(self, ci, co, norm="bn"):
        super().__init__()

        def N(c):
            return nn.BatchNorm2d(c) if norm == "bn" else nn.GroupNorm(min(8, c), c)

        self.net = nn.Sequential(
            nn.Conv2d(ci, co, 3, padding=1, bias=False),
            N(co),
            nn.ReLU(True),
            nn.Conv2d(co, co, 3, padding=1, bias=False),
            N(co),
            nn.ReLU(True),
        )

    def forward(self, x):
        return self.net(x)


class FlexUNet(nn.Module):
    def __init__(self, in_ch, out_ch, base, depth, skip_connections=None, norm="bn"):
        super().__init__()
        self.skips = [True] * (depth - 1) if skip_connections is None else [bool(s) for s in skip_connections]
        chs = [base * (2**i) for i in range(depth)]
        self.inc = _DConv(in_ch, chs[0], norm)
        self.downs = nn.ModuleList(
            [nn.Sequential(nn.MaxPool2d(2), _DConv(chs[i], chs[i + 1], norm)) for i in range(depth - 1)]
        )
        self.upconvs = nn.ModuleList(
            [nn.ConvTranspose2d(chs[i], chs[i - 1], 2, stride=2) for i in range(depth - 1, 0, -1)]
        )
        self.ups = nn.ModuleList(
            [_DConv(chs[i - 1] * (2 if self.skips[i - 1] else 1), chs[i - 1], norm) for i in range(depth - 1, 0, -1)]
        )
        self.head = nn.Conv2d(chs[0], out_ch, 1)

    def forward(self, x):
        s = [self.inc(x)]
        for d in self.downs:
            s.append(d(s[-1]))
        f = s[-1]
        for j, (uc, up) in enumerate(zip(self.upconvs, self.ups)):
            f = uc(f)
            sk = s[-2 - j]
            if f.shape[-2:] != sk.shape[-2:]:
                f = F.interpolate(f, size=sk.shape[-2:], mode="nearest")
            level = len(s) - 2 - j
            f = up(torch.cat([sk, f], 1) if self.skips[level] else f)
        return self.head(f)


# ----------------------------- cache betoltes -----------------------------
def find_case_dirs(reviewed_dir):
    """{ (split, patient): case_dir }  a train/ es validation/ almappakbol (img_uj layout)."""
    reviewed_dir = Path(reviewed_dir)
    out = {}
    for split in ("train", "validation", "val"):
        d = reviewed_dir / split
        if d.is_dir():
            for cd in sorted(d.iterdir()):
                if (cd / "image.npy").exists():
                    out[(split, cd.name)] = cd
    if not out:  # lapos layout (cache_dir/<case>)
        for cd in sorted(reviewed_dir.iterdir()):
            if cd.is_dir() and (cd / "image.npy").exists():
                out[("all", cd.name)] = cd
    return out


def patient_of(case_name):
    b = case_name.split("__", 1)[1] if "__" in case_name else case_name
    for suf in ("_kezeles_elott", "_kezeles_utan"):
        if b.endswith(suf):
            return b[: -len(suf)]
    return b


def load_case(case_dir):
    cd = Path(case_dir)
    img = np.load(cd / "image.npy").astype(np.float32)
    lab = np.load(cd / "segmentation_labels.npy").astype(np.uint8)
    vsi = np.load(cd / "valid_slice_indices.npy")
    meta = json.loads((cd / "metadata.json").read_text(encoding="utf-8")) if (cd / "metadata.json").exists() else {}
    return img, lab, vsi, meta


# ----------------------------- modell betoltes -----------------------------
def robust_load(path, device):
    for _ in range(15):
        try:
            return torch.load(str(path), map_location=device, weights_only=False)
        except ModuleNotFoundError as e:
            name = getattr(e, "name", None)
            if not name or name in sys.modules:
                raise
            stub = types.ModuleType(name)

            class _D:
                def __init__(self, *a, **k):
                    pass

                def __setstate__(self, s):
                    try:
                        self.__dict__.update(s)
                    except Exception:
                        pass

                def __getattr__(self, n):
                    return None

            stub.__getattr__ = lambda n: _D
            sys.modules[name] = stub
    return torch.load(str(path), map_location=device, weights_only=False)


def load_model(ckpt_path, run_cfg, device):
    ck = robust_load(ckpt_path, device)
    state = ck.get("model_state", ck)
    state = {(k[7:] if k.startswith("module.") else k): v for k, v in state.items()}
    arch = ck.get("arch", {})
    in_ch = (
        int(state["inc.net.0.weight"].shape[1])
        if "inc.net.0.weight" in state
        else int(arch.get("in_ch", run_cfg.get("in_ch", 3)))
    )
    out_ch = int(state["head.weight"].shape[0]) if "head.weight" in state else int(arch.get("out_ch", 3))
    base = int(arch.get("base", run_cfg.get("base", 32)))
    depth = int(arch.get("depth", run_cfg.get("depth", 5)))
    skips = arch.get("skip_connections", run_cfg.get("skip_connections"))
    norm = "bn" if any("running_mean" in k for k in state) else "gn"  # a checkpointbol: BatchNorm vagy GroupNorm
    model = FlexUNet(in_ch, out_ch, base, depth, skips, norm=norm).to(device)
    res = model.load_state_dict(state, strict=False)
    model.eval()
    if len(res.missing_keys) or len(res.unexpected_keys):
        print(
            f"    [figyelem] {Path(ckpt_path).parent.name}/{Path(ckpt_path).name}: missing={len(res.missing_keys)} unexpected={len(res.unexpected_keys)} norm={norm}"
        )
    return model, in_ch, out_ch


# ----------------------------- inference (2.5D, run-clamp) -----------------------------
@torch.no_grad()
def predict_volume(model, img, vsi, in_ch, device, amp_dtype=torch.float32, batch=16):
    """Teljes kotet argmax-predikcioja + wall-valoszinuseg (batchelve). A 2.5D szomszedok a SAJAT folytonos run-jan belul, szeleken clamp."""
    offs = T._slice_offsets(in_ch)
    runs = T._runs(vsi)
    Z, H, Wd = img.shape
    pred = np.zeros((Z, H, Wd), np.uint8)
    wprob = np.zeros((Z, H, Wd), np.float32)
    positions = [(pos, rs, re) for (rs, re) in runs for pos in range(rs, re + 1)]
    use_amp = device.type == "cuda" and amp_dtype != torch.float32
    for k in range(0, len(positions), batch):
        chunk = positions[k : k + batch]
        xb = np.stack([np.stack([img[min(max(p + dz, rs), re)] for dz in offs], 0) for (p, rs, re) in chunk], 0)
        with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            logits = model(torch.from_numpy(xb).to(device))
        prob = F.softmax(logits.float(), 1).cpu().numpy()
        for j, (p, _, _) in enumerate(chunk):
            pred[p] = prob[j].argmax(0).astype(np.uint8)
            wprob[p] = prob[j, 2]
    return pred, wprob


# ----------------------------- metrikak -----------------------------
def _dice(a, b):
    return 2.0 * np.logical_and(a, b).sum() / max(1, a.sum() + b.sum())


def _prec(p, g):
    return np.logical_and(p, g).sum() / max(1, p.sum())


def _rec(p, g):
    return np.logical_and(p, g).sum() / max(1, g.sum())


def _surface(pred, gt, spacing_mm, tol_mm=1.0):
    """(hd95, assd, surface_dice@tol) mm-ben egy 2D szeletre. None ha barmelyik ures."""
    from scipy.ndimage import binary_erosion as ero, distance_transform_edt as edt

    if pred.sum() == 0 or gt.sum() == 0:
        return None
    pb = pred & ~ero(pred)
    gb = gt & ~ero(gt)
    if pb.sum() == 0 or gb.sum() == 0:
        return None
    dg = edt(~gb) * spacing_mm
    dp = edt(~pb) * spacing_mm
    dpg = dg[pb]
    dgp = dp[gb]
    both = np.concatenate([dpg, dgp])
    hd95 = float(np.percentile(both, 95))
    assd = float((dpg.mean() + dgp.mean()) / 2)
    sd = float(((dpg <= tol_mm).sum() + (dgp <= tol_mm).sum()) / (pb.sum() + gb.sum()))
    return hd95, assd, sd


def eval_case(pred, lab, vsi, spacing_mm, tol_mm=1.0):
    """Per-eset (volumetrikus Dice/prec/rec) + per-szelet metrikak listaja. Csak a reviewed (valid) szeleteken."""
    zs = list(vsi)  # a tarolt pozicioik = reviewed szeletek
    # volumetrikus (osszes reviewed szeleten)
    P2 = pred == 2
    G2 = lab == 2
    P1 = pred == 1
    G1 = lab == 1
    agg = {
        "wall_dice": _dice(P2, G2),
        "lumen_dice": _dice(P1, G1),
        "wall_prec": _prec(P2, G2),
        "wall_rec": _rec(P2, G2),
        "lumen_prec": _prec(P1, G1),
        "lumen_rec": _rec(P1, G1),
        "n_slices": len(zs),
        "gt_wall_px": int(G2.sum()),
        "gt_lumen_px": int(G1.sum()),
    }
    # felszini (per-szelet, atlagolva ahol ertelmezheto)
    hd95s, assds, sds, per_slice = [], [], [], []
    for i in range(len(zs)):
        wd = _dice(P2[i], G2[i])
        ld = _dice(P1[i], G1[i])
        s = _surface(P2[i], G2[i], spacing_mm, tol_mm)
        row = {
            "z": int(vsi[i]),
            "wall_dice": round(float(wd), 4),
            "lumen_dice": round(float(ld), 4),
            "wall_rec": round(float(_rec(P2[i], G2[i])), 4),
            "wall_prec": round(float(_prec(P2[i], G2[i])), 4),
            "gt_wall_px": int(G2[i].sum()),
            "pred_wall_px": int(P2[i].sum()),
        }
        if s:
            row["wall_hd95_mm"], row["wall_assd_mm"], row["wall_sdice1mm"] = (
                round(s[0], 3),
                round(s[1], 3),
                round(s[2], 4),
            )
            hd95s.append(s[0])
            assds.append(s[1])
            sds.append(s[2])
        else:
            row["wall_hd95_mm"] = row["wall_assd_mm"] = row["wall_sdice1mm"] = ""
        per_slice.append(row)
    agg["wall_hd95_mm"] = float(np.mean(hd95s)) if hd95s else float("nan")
    agg["wall_assd_mm"] = float(np.mean(assds)) if assds else float("nan")
    agg["wall_sdice1mm"] = float(np.mean(sds)) if sds else float("nan")
    return agg, per_slice


def run_train_patients(run_dir):
    """Mely BETEGEK voltak a run TRAIN-jeben (a run reviewed_cache_config snapshotjabol)."""
    import yaml

    rc = yaml.safe_load((Path(run_dir) / "reviewed_cache_config.yaml").read_text(encoding="utf-8"))
    return sorted({patient_of(Path(e["source_dir"]).name) for e in rc.get("splits", {}).get("train", [])})


def load_from_nifti(path, cfg):
    """Nyers straightened CT NIfTI -> [Z,S,S] [0,1] a run configja szerinti crop/normalizalassal, + spacing megorzese.
    UGYANAZ a preprocessing, mint a training reviewed-cache (FOV-crop kozeprol + S-re resample + HU-clip [lo,hi]->[0,1])."""
    import SimpleITK as sitk
    from skimage.transform import resize

    img = sitk.ReadImage(str(path))
    arr = sitk.GetArrayFromImage(img).astype(np.float32)
    if np.percentile(arr, 1.0) > -200.0:
        arr = arr - 1024.0
    sx, sy, sz = img.GetSpacing()
    lo, hi = cfg.get("clip_hu", [-160.0, 440.0])
    S = int(cfg["img_size"])
    fov = float(cfg["crop_fov_mm"])
    out = []
    for z in range(arr.shape[0]):
        sl = arr[z]
        H, W = sl.shape
        cy, cx = H // 2, W // 2
        rh = int(round(fov / sy / 2))
        rw = int(round(fov / sx / 2))
        crop = np.pad(sl, [(max(0, rh - cy), max(0, cy + rh - H)), (max(0, rw - cx), max(0, cx + rw - W))], mode="edge")
        crop = crop[max(0, cy - rh) : cy + rh, max(0, cx - rw) : cx + rw]
        crop = np.clip(crop, lo, hi)
        crop = (crop - lo) / (hi - lo)
        out.append(resize(crop, (S, S), order=1, mode="edge", anti_aliasing=True, preserve_range=True))
    vol = np.stack(out, 0).astype(np.float32)
    spacing = {
        "in_plane_mm_per_px": round(fov / S, 5),
        "orig_spacing_xy_mm": [sx, sy],
        "z_spacing_mm": sz,
        "source": "nifti",
        "img_size": S,
        "crop_fov_mm": fov,
    }
    return vol, np.arange(vol.shape[0]), spacing
