"""Középvonalak összehasonlítása kézzel ellenőrzött referenciagörbével (a dolgozat 5.1 alfejezete).

Referencia: a kontrollpontokon átmenő centripetális Catmull-Rom görbe, 0,5 mm-es mintavétellel.
Mérőszámok:
  * ASSD és HD95 a két görbe mintapontjai között, mindkét irányban; a módszer görbéjét előbb a
    referencia két vége közötti szakaszra vágjuk;
  * lefedettség: a referenciapontok hány százalékától halad a módszer görbéje legfeljebb 5 mm-re.

Az ``--exclude-mm`` kapcsoló az ASSD/HD95 számításából kihagyja a bemeneti kontrollpontok (1., 5.,
10., 15., 20.) környezetét, hogy a kontrollpontos módszerek ne kapjanak előnyt.

Használat::

    python centerline_evaluate.py --control-points cps.npy eikonal.npy vmtk.npy minimal_path.npy
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.unfolding import resample_edit_centerline  # noqa: E402

COVERAGE_MM = 5.0
INPUT_CONTROL_POINTS = [0, 4, 9, 14, 19]


def resample(curve: np.ndarray, step: float) -> np.ndarray:
    """Törtvonal egyenletes, ívhossz szerinti újramintavételezése."""
    lengths = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))])
    samples = np.arange(0.0, lengths[-1] + 1e-9, step)
    return np.stack([np.interp(samples, lengths, curve[:, k]) for k in range(3)], axis=1)


def distance_to_curve(points: np.ndarray, curve: np.ndarray) -> np.ndarray:
    """A pontok legkisebb távolsága a sűrűn (0,25 mm) mintavételezett görbétől."""
    return cKDTree(resample(curve, 0.25)).query(points)[0]


def evaluate(method: np.ndarray, control_points: np.ndarray, exclude_mm: float = 10.0) -> dict:
    reference, _ = resample_edit_centerline(control_points, 0.5)
    method = resample(method, 0.5)

    # A módszer görbéjének a referencia két vége közé eső szakasza.
    first = int(np.argmin(np.linalg.norm(method - control_points[0], axis=1)))
    last = int(np.argmin(np.linalg.norm(method - control_points[-1], axis=1)))
    common = method[min(first, last) : max(first, last) + 1]

    ref_to_method = distance_to_curve(reference, method)
    method_to_ref = distance_to_curve(common, reference)
    coverage = float((ref_to_method <= COVERAGE_MM).mean())

    if exclude_mm > 0 and len(control_points) > max(INPUT_CONTROL_POINTS):
        inputs = cKDTree(control_points[INPUT_CONTROL_POINTS])
        ref_to_method = ref_to_method[inputs.query(reference)[0] >= exclude_mm]
        method_to_ref = method_to_ref[inputs.query(common)[0] >= exclude_mm]

    both = np.concatenate([ref_to_method, method_to_ref])
    if both.size == 0:  # túl rövid szakasz: a kihagyás után nem marad értékelhető pont
        return {"assd_mm": np.nan, "hd95_mm": np.nan, "coverage_5mm": coverage}
    return {"assd_mm": float(both.mean()), "hd95_mm": float(np.percentile(both, 95)), "coverage_5mm": coverage}


def main() -> None:
    parser = argparse.ArgumentParser(description="Középvonal-módszerek értékelése.")
    parser.add_argument("--control-points", type=Path, required=True, help="referencia-kontrollpontok, LPS mm (.npy)")
    parser.add_argument("--exclude-mm", type=float, default=10.0, help="0: a teljes görbe értékelése")
    parser.add_argument("curves", type=Path, nargs="+", help="értékelendő középvonalak (.npy)")
    args = parser.parse_args()

    control_points = np.load(args.control_points)
    for path in args.curves:
        r = evaluate(np.load(path), control_points, args.exclude_mm)
        print(
            f"{path.stem:20s} ASSD {r['assd_mm']:.2f} mm  HD95 {r['hd95_mm']:.2f} mm  "
            f"lefedettség {100 * r['coverage_5mm']:.0f}%"
        )


if __name__ == "__main__":
    main()
