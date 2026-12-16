"""Stage 2 / QC: automatikus ellenorzesek a straightened szegmentacion. FLAG-eket ad, NEM javit agresszivan
(az eredeti modellpredikcio megmarad). Ellenorzesek:
  - disconnected: tobb kulonallo lumen/fal komponens egy szeleten
  - area_jump: hirtelen keresztmetszet-valtozas (|d outer_area / ds| kiugras)
  - area_outlier: irrealis outer-terulet kiugras (robusztus z-score)
  - missing: az eres szakaszon belul hianyzo lumen/outer
  - geom: lumen nem reszhalmaza az outer-nek / nyitott fal (lumen kiER az outer szelig fal nelkul)
"""

from __future__ import annotations
import csv
from pathlib import Path
import numpy as np


def _ncomp(mask, min_area=15):
    from scipy.ndimage import label

    lab, n = label(mask)
    if n == 0:
        return 0
    return int((np.bincount(lab.ravel())[1:] >= min_area).sum())


def qc_flags(label_vol, px_mm, z_mm):
    from scipy.ndimage import binary_dilation

    L = label_vol.shape[0]
    px2 = px_mm * px_mm
    outer_area = np.array([(label_vol[z] > 0).sum() * px2 for z in range(L)])
    lumen_area = np.array([(label_vol[z] == 1).sum() * px2 for z in range(L)])
    present = outer_area > 0
    span = np.where(present)[0]
    lo, hi = (span[0], span[-1]) if span.size else (0, -1)
    # robusztus area-kiugras
    med = np.median(outer_area[present]) if present.any() else 0
    mad = np.median(np.abs(outer_area[present] - med)) + 1e-6 if present.any() else 1
    rows = []
    for z in range(L):
        lab = label_vol[z]
        lum = lab == 1
        outer = lab > 0
        flags = []
        if lo <= z <= hi and not outer.any():
            flags.append("missing")
        if outer.any():
            if _ncomp(lum) > 1:
                flags.append("lumen_disconnected")
            if _ncomp((lab == 2)) > 2:
                flags.append("wall_disconnected")
            if (lum & ~outer).sum() > 0:
                flags.append("lumen_not_in_outer")
            # nyitott fal: a lumen pereme kozvetlenul az ER KULSO (exterior) hatterehez er, fal nelkul
            if lum.any():
                from scipy.ndimage import label as _lab

                bg = lab == 0
                lb, nb = _lab(bg)
                bids = set(lb[0, :]) | set(lb[-1, :]) | set(lb[:, 0]) | set(lb[:, -1])
                exterior = np.isin(lb, [i for i in bids if i > 0])
                peri = binary_dilation(lum, iterations=1) & ~lum
                if (peri & exterior).sum() > 0.15 * max(peri.sum(), 1):
                    flags.append("open_wall")
            za = outer_area[z]
            if present.any() and abs(za - med) > 6 * 1.4826 * mad:
                flags.append("area_outlier")
        # hirtelen valtozas a szomszedhoz kepest
        if 0 < z < L - 1 and outer_area[z - 1] > 0 and outer_area[z + 1] > 0 and outer_area[z] > 0:
            d = abs(outer_area[z] - 0.5 * (outer_area[z - 1] + outer_area[z + 1]))
            if d > 0.4 * (0.5 * (outer_area[z - 1] + outer_area[z + 1])):
                flags.append("area_jump")
        if flags:
            rows.append(
                dict(
                    s_idx=z,
                    s_mm=round(z * z_mm, 2),
                    outer_mm2=round(float(outer_area[z]), 1),
                    lumen_mm2=round(float(lumen_area[z]), 1),
                    flags="|".join(flags),
                )
            )
    summary = {}
    for r in rows:
        for fl in r["flags"].split("|"):
            summary[fl] = summary.get(fl, 0) + 1
    return rows, summary, outer_area


def save_qc(od, rows, summary, outer_area, z_mm):
    od = Path(od)
    od.mkdir(parents=True, exist_ok=True)
    with open(od / "qc_flags.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["s_idx", "s_mm", "outer_mm2", "lumen_mm2", "flags"])
        w.writeheader()
        [w.writerow(r) for r in rows]
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    s = np.arange(len(outer_area)) * z_mm
    fig, ax = plt.subplots(figsize=(14, 3.5))
    ax.plot(s, outer_area, lw=1, label="outer area (mm2)")
    for r in rows:
        ax.axvline(r["s_mm"], color="r", alpha=0.25, lw=0.8)
    ax.set_xlabel("s (mm)")
    ax.set_ylabel("outer area (mm2)")
    ax.set_title(f"QC — outer terulet s menten (piros = flag-elt szelet, n={len(rows)})")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(od / "qc_area.png", dpi=110)
    plt.close(fig)
    return summary
