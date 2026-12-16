"""Per-szelet mm/mm2 meres — EGYETLEN FORRAS (torch-mentes). A measure.py (Stage 2) ES a GUI (region_stats) is EZT hasznalja,
igy nincs ket kulonbozo meresi modszer. Bemenet: szelet-cimke {0=hatter,1=lumen,2=fal}; kimenet mm/mm2 dict (NaN ahol ures).

wall thickness = a KULSO (total vessel) kontur pixeleibol a legkozelebbi lumen-pixelig mert euklideszi tavolsag atlaga (mm).
"""

from __future__ import annotations
import numpy as np


def measure_slice(label, px_mm):
    """Egy szelet meresei mm/mm2-ben. Visszaad dict-et (NaN ahol nem ertelmezheto)."""
    from scipy.ndimage import binary_erosion, distance_transform_edt

    px2 = px_mm * px_mm
    lumen = label == 1
    wall = label == 2
    outer = label > 0
    la, oa, wa = lumen.sum(), outer.sum(), wall.sum()
    d = lambda a: 2.0 * np.sqrt((a * px2) / np.pi) if a > 0 else np.nan  # ekvivalens atmero area-bol
    r = dict(
        lumen_mm2=la * px2,
        outer_mm2=oa * px2,
        wall_mm2=wa * px2,
        lumen_diam_mm=d(la),
        outer_diam_mm=d(oa),
        wall_thick_mean_mm=np.nan,
        wall_thick_med_mm=np.nan,
        wall_thick_min_mm=np.nan,
        wall_thick_max_mm=np.nan,
    )
    # falvastagsag: a KULSO hatar pontjaibol a legkozelebbi LUMEN-pixelig mert tavolsag (a falon at) -> eloszlas
    if la > 0 and wa > 0 and outer.any():
        dist_to_lumen = distance_transform_edt(~lumen) * px_mm  # minden pixel tavolsaga a lumenig
        ob = outer & ~binary_erosion(outer)  # kulso hatar
        th = dist_to_lumen[ob]
        th = th[th > 0]
        if th.size:
            r.update(
                wall_thick_mean_mm=float(th.mean()),
                wall_thick_med_mm=float(np.median(th)),
                wall_thick_min_mm=float(th.min()),
                wall_thick_max_mm=float(th.max()),
            )
    return r
