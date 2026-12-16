"""Szintetikus demoadat az alkalmazasok kiprobalasahoz (NEM betegadat).

Futtatas a repository gyokerebol:   python demo/make_demo.py
Kimenet: demo/data/
  label_maker/image_hu.npy, ground_truth.npy          -> Label Maker
  straightening/phantom_ct.nii.gz, ..._mask.nii.gz    -> "Kiegyenesites" ful
  runs/demo_pre/..., runs/demo_post/...               -> "Single scan" es "Longitudinal comparison" ful
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "longitudinal_app" / "longitudinal"))
from measure_core import measure_slice  # noqa: E402

OUT = Path(__file__).resolve().parent / "data"
PX, DZ = 0.46875, 0.5          # mm: sikbeli pixelmeret, hosszirany


def straightened(n=240, bulge=9.0, seed=0):
    """Egyenes 'er' 256x256-os keresztmetszetekkel: CT (HU) es cimke {0 hatter, 1 lumen, 2 fal}."""
    rng = np.random.default_rng(seed)
    yy, xx = (np.mgrid[:256, :256] - 127.5) * PX
    ct = np.full((n, 256, 256), -80.0, np.float32)
    lab = np.zeros((n, 256, 256), np.uint8)
    for z in range(n):
        g = np.exp(-((z - n / 2) / (n / 6)) ** 2)          # aneurizma-szeru tagulat
        r_lumen = 11.0 + 0.35 * bulge * g
        r_outer = 13.0 + bulge * g
        outer = np.hypot(xx, yy - 2.5 * g) <= r_outer      # excentrikus fal / trombus
        lumen = np.hypot(xx, yy) <= r_lumen
        ct[z][outer] = 55.0
        ct[z][lumen] = 320.0
        lab[z][outer] = 2
        lab[z][lumen] = 1
    ct += rng.normal(0, 8, ct.shape).astype(np.float32)
    return ct, lab


def write_run(name, ct, lab):
    """A longitudinalis alkalmazas altal olvasott run-mappa."""
    run = OUT / "runs" / name / "run_demo"
    (run / "inference").mkdir(parents=True, exist_ok=True)
    (run / "wall_thickness").mkdir(exist_ok=True)
    np.save(run / "inference" / "ct.npy", ct)
    np.save(run / "inference" / "labels_cal_0.84.npy", lab)
    (run / "inference" / "spacing.json").write_text(json.dumps(
        {"z_spacing_mm": DZ, "in_plane_mm_per_px": PX, "img_size": 256, "source": "synthetic"}), encoding="utf-8")
    (run / "summary.json").write_text(json.dumps({"case": name, "variant": "cal_0.84"}), encoding="utf-8")
    cols = ["lumen_mm2", "outer_mm2", "lumen_diam_mm", "outer_diam_mm", "wall_thick_mean_mm"]
    with open(run / "wall_thickness" / "swise_metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["s_idx", "s_mm", *cols])
        for z in range(len(lab)):
            m = measure_slice(lab[z], PX)
            w.writerow([z, round(z * DZ, 3), *[m[c] for c in cols]])


def curved_phantom(dst):
    """Gorbult 'er' CT + aorta-maszk NIfTI a kiegyenesiteshez."""
    sx, sy, sz = 0.8, 0.8, 1.0
    nx, ny, nz = 150, 150, 230
    zz = np.arange(nz) * sz
    cx = 60 + 22 * np.sin(zz / 70.0 * np.pi)
    cy = 60 + 14 * (1 - np.cos(zz / 110.0 * np.pi))
    rad = 10 + 5 * np.exp(-((zz - 120) / 35.0) ** 2)
    Y, X = np.meshgrid(np.arange(ny) * sy, np.arange(nx) * sx, indexing="ij")
    ct = np.full((nz, ny, nx), -60.0, np.float32)
    mask = np.zeros((nz, ny, nx), np.uint8)
    for k in range(nz):
        d = np.hypot(X - cx[k], Y - cy[k])
        ct[k][d <= rad[k] + 2.5] = 45.0
        ct[k][d <= rad[k] - 0.5] = 330.0
        mask[k][d <= rad[k] + 2.5] = 1
    ct += np.random.default_rng(0).normal(0, 6, ct.shape).astype(np.float32)
    for arr, fname in ((ct, "phantom_ct.nii.gz"), (mask, "phantom_aorta_mask.nii.gz")):
        im = sitk.GetImageFromArray(arr)
        im.SetSpacing((sx, sy, sz))
        im.SetOrigin((-60.0, -60.0, 0.0))
        sitk.WriteImage(im, str(dst / fname))


def main():
    for sub in ("label_maker", "straightening"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    ct, lab = straightened()
    np.save(OUT / "label_maker" / "image_hu.npy", ct[90:150])
    np.save(OUT / "label_maker" / "ground_truth.npy", lab[90:150])
    write_run("demo_pre", ct, lab)
    write_run("demo_post", *straightened(bulge=6.0, seed=1))
    curved_phantom(OUT / "straightening")
    print("Demoadat elkeszult:", OUT)


if __name__ == "__main__":
    main()
