"""VMTK-középvonal a lumenmaszkból, összehasonlító módszerként (a dolgozat 4.3.1 alfejezete).

Lépések: 1 mm-es izotróp rács -> lyukkitöltés és enyhe Gauss-simítás -> marching cubes felszín ->
ablakolt sinc simítás -> legnagyobb felszínkomponens -> ``vmtkCenterlines`` (Voronoi-diagram,
fast marching) a megadott két végpont között.

A VMTK nem a projekt része; külön környezetben telepíthető (vmtk 1.5, vtk 9).

Használat (a végpontok LPS mm-ben, például az Eikonal-középvonal két vége)::

    python centerline_vmtk.py --ct ct.nii.gz --mask lumen.nii.gz --endpoints eikonal.npy --out vmtk.npy
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi
from skimage.measure import marching_cubes

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "longitudinal_app"))
import clx  # noqa: E402

PADDING = 2  # üres keret a zárt felszínhez (voxel)


def lumen_surface(mask: np.ndarray, image: sitk.Image):
    """Zárt, simított felszínmodell (vtkPolyData) a bináris maszkból, fizikai koordinátákban."""
    import vtk
    from vtk.util import numpy_support

    filled = ndi.binary_fill_holes(clx.largest_cc(mask, conn=1))
    volume = np.pad(ndi.gaussian_filter(filled.astype(np.float32), 0.7), PADDING)
    vertices, faces, _, _ = marching_cubes(volume, level=0.5)

    index_xyz = vertices[:, ::-1] - PADDING
    origin = np.array(image.GetOrigin())
    spacing = np.array(image.GetSpacing())
    direction = np.array(image.GetDirection()).reshape(3, 3)
    physical = origin + (direction @ (index_xyz * spacing).T).T

    points = vtk.vtkPoints()
    points.SetData(numpy_support.numpy_to_vtk(physical, deep=True))
    cells = vtk.vtkCellArray()
    for face in faces:
        cells.InsertNextCell(3, [int(i) for i in face])
    surface = vtk.vtkPolyData()
    surface.SetPoints(points)
    surface.SetPolys(cells)

    smoother = vtk.vtkWindowedSincPolyDataFilter()
    smoother.SetInputData(surface)
    smoother.SetNumberOfIterations(20)
    smoother.SetPassBand(0.1)
    smoother.NormalizeCoordinatesOn()

    largest = vtk.vtkPolyDataConnectivityFilter()
    largest.SetInputConnection(smoother.GetOutputPort())
    largest.SetExtractionModeToLargestRegion()

    cleaner = vtk.vtkCleanPolyData()
    cleaner.SetInputConnection(largest.GetOutputPort())
    cleaner.Update()
    return cleaner.GetOutput()


def vmtk_centerline(surface, start, end) -> np.ndarray:
    """``vmtkCenterlines`` a két végpont között, 1 mm-es újramintavételezéssel."""
    from vmtk import vmtkscripts
    from vtk.util import numpy_support

    vmtk = vmtkscripts.vmtkCenterlines()
    vmtk.Surface = surface
    vmtk.SeedSelectorName = "pointlist"
    vmtk.SourcePoints = [float(v) for v in start]
    vmtk.TargetPoints = [float(v) for v in end]
    vmtk.AppendEndPoints = 0
    vmtk.Resampling = 1
    vmtk.ResamplingStepLength = 1.0
    vmtk.Execute()

    lines = vmtk.Centerlines
    if lines is None or lines.GetNumberOfPoints() < 3:
        raise RuntimeError("A VMTK üres középvonalat adott.")
    cell = lines.GetCell(0)
    ids = [cell.GetPointId(i) for i in range(cell.GetNumberOfPoints())]
    return numpy_support.vtk_to_numpy(lines.GetPoints().GetData())[ids].astype(float)


def main() -> None:
    parser = argparse.ArgumentParser(description="VMTK-középvonal lumenmaszkból.")
    parser.add_argument("--ct", type=Path, required=True)
    parser.add_argument("--mask", type=Path, required=True)
    parser.add_argument("--endpoints", type=Path, required=True, help=".npy középvonal, amelynek két vége a végpont")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    ct = sitk.ReadImage(str(args.ct))
    mask = sitk.GetArrayFromImage(sitk.ReadImage(str(args.mask))) > 0
    ct_iso, mask_iso = clx.to_iso(ct, mask, 25.0, 1.0)
    reference = np.load(args.endpoints)

    centerline = vmtk_centerline(lumen_surface(mask_iso, ct_iso), reference[0], reference[-1])
    np.save(args.out, centerline)
    print(f"Kész: {args.out} ({len(centerline)} pont)")


if __name__ == "__main__":
    main()
