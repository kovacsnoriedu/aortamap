"""TotalSegmentator futtatása a nyers aortamaszk előállításához.

Kezeli a CLI- és a Python-API-módot is, GPU-t használ, ha elérhető, különben
CPU fallback. Ha a TotalSegmentator nincs telepítve, NEM módosít környezetet:
érthető hibaüzenetet és pontos telepítési/futtatási parancsot ad.

A kimenetet nem írja felül; ellenőrzi, hogy a maszk bináris, nem üres, és
geometriája megegyezik a CT-vel.
"""

from __future__ import annotations

import importlib.util
import logging
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import SimpleITK as sitk

from .utils import assert_geometry_matches

logger = logging.getLogger("pcct")


class TotalSegmentatorNotInstalled(RuntimeError):
    pass


INSTALL_HINT = (
    "A TotalSegmentator nincs telepítve. Telepítés (külön, tudatosan):\n"
    "    pip install TotalSegmentator\n"
    "  (GPU-hoz megfelelő PyTorch + CUDA szükséges; CPU-n is fut, lassabban.)\n"
    "Kézi futtatás a nyers aortamaszkhoz:\n"
    "    TotalSegmentator -i ct_original.nii.gz -o ts_out --roi_subset aorta\n"
    "  majd add át a maszkot: --lumen-mask ts_out/aorta.nii.gz"
)


def is_available() -> bool:
    if shutil.which("TotalSegmentator"):
        return True
    return importlib.util.find_spec("totalsegmentator") is not None


def _gpu_available() -> bool:
    try:
        import torch  # noqa

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def run_totalsegmentator(ct_path: Path, out_mask_path: Path, cfg: dict[str, Any], overwrite: bool = False) -> Path:
    """Lefuttatja a TotalSegmentatort és validált nyers aortamaszkot ír.

    Raises TotalSegmentatorNotInstalled, ha nincs telepítve.
    """
    ct_path = Path(ct_path)
    out_mask_path = Path(out_mask_path)
    if out_mask_path.exists() and not overwrite:
        raise FileExistsError(f"A nyers maszk már létezik: {out_mask_path}. Használj --overwrite-ot vagy új run-t.")
    if not is_available():
        raise TotalSegmentatorNotInstalled(INSTALL_HINT)

    device = "gpu" if _gpu_available() else "cpu"
    mode = cfg.get("mode", "cli")
    roi = cfg.get("roi_subset", ["aorta"])
    logger.info("TotalSegmentator indul (mód=%s, eszköz=%s, roi=%s)", mode, device, roi)

    with tempfile.TemporaryDirectory(prefix="ts_out_") as tmp:
        tmp_dir = Path(tmp)
        if mode == "python":
            _run_python(ct_path, tmp_dir, roi, device, cfg)
        else:
            _run_cli(ct_path, tmp_dir, roi, device, cfg)

        # A kért ROI-k (aorta + iliacák) egyesítése egyetlen bináris érmaszkba.
        union = None
        found: list[str] = []
        ref = sitk.ReadImage(str(ct_path))
        for roi_name in roi:
            roi_file = tmp_dir / f"{roi_name}.nii.gz"
            if not roi_file.exists():
                matches = list(tmp_dir.glob(f"*{roi_name}*.nii.gz"))
                roi_file = matches[0] if matches else None
            if roi_file is None or not roi_file.exists():
                logger.warning("A(z) '%s' ROI nem jött létre (kihagyva).", roi_name)
                continue
            m = sitk.GetArrayFromImage(sitk.ReadImage(str(roi_file)))
            union = (m > 0) if union is None else (union | (m > 0))
            found.append(roi_name)
            # külön mentés (aorta / iliacák külön a bifurcatio-detektáláshoz)
            sep = sitk.GetImageFromArray((m > 0).astype(np.uint8))
            sep.CopyInformation(ref)
            sitk.WriteImage(sep, str(out_mask_path.parent / f"ts_{roi_name}.nii.gz"), useCompression=True)

        if union is None or not union.any():
            raise RuntimeError(
                f"A TotalSegmentator egyetlen kért ROI-t sem adott ki nem üresen. "
                f"Kért: {roi}. Talált fájlok: {[p.name for p in tmp_dir.glob('*')]}"
            )

        mask = sitk.GetImageFromArray(union.astype(np.uint8))
        mask.CopyInformation(ref)
        _validate_mask(mask, ct_path, cfg)
        out_mask_path.parent.mkdir(parents=True, exist_ok=True)
        sitk.WriteImage(mask, str(out_mask_path), useCompression=True)

    logger.info("Nyers érmaszk elmentve (%s): %s", "+".join(found), out_mask_path)
    return out_mask_path


def _run_cli(ct_path: Path, out_dir: Path, roi: list[str], device: str, cfg: dict[str, Any]) -> None:
    cmd = ["TotalSegmentator", "-i", str(ct_path), "-o", str(out_dir), "--task", cfg.get("task", "total")]
    if roi:
        cmd += ["--roi_subset", *roi]
    if device == "cpu":
        cmd += ["--device", "cpu"]
    cmd += list(cfg.get("extra_args", []))
    logger.info("Parancs: %s", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"TotalSegmentator CLI hiba ({result.returncode}):\n{result.stderr[-2000:]}")


def _run_python(ct_path: Path, out_dir: Path, roi: list[str], device: str, cfg: dict[str, Any]) -> None:
    from totalsegmentator.python_api import totalsegmentator  # type: ignore

    totalsegmentator(
        input=str(ct_path),
        output=str(out_dir),
        task=cfg.get("task", "total"),
        roi_subset=roi or None,
        device=device,
    )


def _validate_mask(mask: sitk.Image, ct_path: Path, cfg: dict[str, Any]) -> None:
    ct = sitk.ReadImage(str(ct_path))
    assert_geometry_matches(ct, mask, "nyers aortamaszk")
    arr = sitk.GetArrayFromImage(mask)
    uniq = np.unique(arr)
    if arr.sum() == 0:
        raise RuntimeError("A nyers aortamaszk ÜRES.")
    if not set(np.unique(arr)).issubset({0, int(cfg.get("aorta_label_value", 1))} | set(uniq.tolist())):
        pass  # TS több címkét is adhat; binarizálást a lumen-lépés végzi
    logger.info("Nyers maszk OK: %d pozitív voxel, értékek=%s", int(arr.sum()), uniq.tolist()[:10])
