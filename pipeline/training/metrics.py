"""Kiértékelés a dolgozat 4.5.1 alfejezete szerint.

* Dice: betegenként az összes keresztmetszet együttes átfedéséből, majd a betegek egyenlő súlyú átlaga.
* ASSD és HD95: keresztmetszetenként, két dimenzióban, képpontban; az átlag a kiértékelhető
  keresztmetszetek fölött. Az üres maszkú keresztmetszetek kimaradnak.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt

CLASSES = {"lumen": 1, "wall": 2}


def surface_distances(prediction: np.ndarray, target: np.ndarray) -> np.ndarray | None:
    """A két kontúr pontjainak kölcsönös legkisebb távolságai; None, ha valamelyik maszk üres."""
    if not prediction.any() or not target.any():
        return None
    edge_pred = prediction & ~binary_erosion(prediction)
    edge_true = target & ~binary_erosion(target)
    to_true = distance_transform_edt(~edge_true)[edge_pred]
    to_pred = distance_transform_edt(~edge_pred)[edge_true]
    return np.concatenate([to_true, to_pred])


class SegmentationMeter:
    """Gyűjti a keresztmetszetenkénti eredményeket, és betegenként összesít."""

    def __init__(self):
        self.counts: dict[tuple[int, str], np.ndarray] = {}  # [metszet, predikció, referencia]
        self.assd = {name: [] for name in CLASSES}
        self.hd95 = {name: [] for name in CLASSES}

    def add(self, prediction: np.ndarray, target: np.ndarray, patient: int) -> None:
        for name, value in CLASSES.items():
            p, t = prediction == value, target == value
            counts = self.counts.setdefault((patient, name), np.zeros(3))
            counts += (np.sum(p & t), p.sum(), t.sum())
            distances = surface_distances(p, t)
            if distances is not None:
                self.assd[name].append(distances.mean())
                self.hd95[name].append(np.percentile(distances, 95))

    def report(self) -> dict[str, float]:
        result = {}
        for name in CLASSES:
            dice = [2 * c[0] / (c[1] + c[2]) for (_, n), c in self.counts.items() if n == name and c[1] + c[2] > 0]
            result[f"{name}_dice"] = float(np.mean(dice)) if dice else float("nan")
            result[f"{name}_assd_px"] = float(np.mean(self.assd[name])) if self.assd[name] else float("nan")
            result[f"{name}_hd95_px"] = float(np.mean(self.hd95[name])) if self.hd95[name] else float("nan")
        return result
