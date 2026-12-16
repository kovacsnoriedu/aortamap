"""DICOM-vizsgálat kezelése: sorozatok listázása, kiválasztása, NIfTI-export.

EREDET: a két notebook egyike sem tartalmazott DICOM-beolvasást — mindkettő
egy már kész `kep.nii.gz`-ből indult. Ez a modul TELJESEN ÚJ (spec 1. pont).
Az egyetlen kapcsolódó notebook-kód a W/L clip (ERFAL notebook 1–3. cella),
amit itt a `clamp_hu_window()` opcionális, HU-ban maradó segédfüggvényként
őrzünk meg — az eredeti HU-értékeket alapból NEM módosítjuk.

Csak SimpleITK-ra + GDCM-re támaszkodik (pydicom nem szükséges), így a
jelenlegi környezetben is fut.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import SimpleITK as sitk

from .utils import Geometry

logger = logging.getLogger("pcct")

# DICOM tag azonosítók (GDCM a SimpleITK metaadat-szótárban ezeket használja)
_TAGS = {
    "SeriesInstanceUID": "0020|000e",
    "SeriesDescription": "0008|103e",
    "SeriesNumber": "0020|0011",
    "Modality": "0008|0060",
    "SliceThickness": "0018|0050",
    "PixelSpacing": "0028|0030",
    "AcquisitionNumber": "0020|0012",
    "ProtocolName": "0018|1030",
    "ConvolutionKernel": "0018|1210",
    "PatientID": "0010|0020",
    "StudyInstanceUID": "0020|000d",
}


@dataclass
class SeriesInfo:
    """Egy DICOM-sorozat összegzett metaadatai."""

    series_uid: str
    description: str
    series_number: str
    modality: str
    num_slices: int
    pixel_spacing: tuple[float, float] | None
    slice_thickness: float | None
    kernel: str
    file_paths: list[str] = field(default_factory=list)

    def summary(self) -> str:
        sp = f"{self.pixel_spacing[0]:.3f}x{self.pixel_spacing[1]:.3f}" if self.pixel_spacing else "?"
        th = f"{self.slice_thickness:.3f}" if self.slice_thickness is not None else "?"
        return (
            f"#{self.series_number:>3} | {self.modality:<4} | "
            f"szeletek: {self.num_slices:>4} | spacing: {sp} mm | "
            f"vastagság: {th} mm | kernel: {self.kernel or '-'} | "
            f"{self.description}\n        UID: {self.series_uid}"
        )


def _read_first_tag(reader: sitk.ImageFileReader, tag: str) -> str:
    try:
        if reader.HasMetaDataKey(tag):
            return reader.GetMetaData(tag).strip()
    except Exception:
        pass
    return ""


def _scan_series_files(dicom_root: Path, only_uid: str | None = None) -> dict[str, list[str]]:
    """A könyvtárfát EGYSZER járja be, és UID → (rendezett) fájllista térképet ad.

    Hatékony: könyvtáranként egy GetGDCMSeriesIDs + GetGDCMSeriesFileNames hívás,
    nem sorozatonként újraglob-ol. `only_uid` esetén csak azt gyűjti.
    """
    reader = sitk.ImageSeriesReader()
    directories = [dicom_root, *[p for p in dicom_root.rglob("*") if p.is_dir()]]
    uid_files: dict[str, list[str]] = {}
    for directory in directories:
        try:
            uids = reader.GetGDCMSeriesIDs(str(directory))
        except Exception:
            continue
        for uid in uids:
            if only_uid is not None and uid != only_uid:
                continue
            try:
                files = reader.GetGDCMSeriesFileNames(str(directory), uid)
            except Exception:
                files = ()
            if not files:
                continue
            uid_files.setdefault(uid, []).extend(files)  # szórt sorozat: több mappa
    return uid_files


def list_series(dicom_root: Path, only_uid: str | None = None) -> list[SeriesInfo]:
    """A vizsgálat gyökeréből DICOM-sorozatok metaadatait adja vissza.

    Nem próbál heurisztikával fázist választani (spec 1. pont) — csak listáz.
    `only_uid` megadásával csak egy sorozat oldódik fel (gyors út a pipeline-hoz).
    """
    dicom_root = Path(dicom_root)
    if not dicom_root.exists():
        raise FileNotFoundError(f"A DICOM-könyvtár nem létezik: {dicom_root}")

    # A GDCM "No Series" figyelmeztetéseket elnémítjuk a nem-DICOM almappákra.
    prev_warn = sitk.ProcessObject.GetGlobalWarningDisplay()
    sitk.ProcessObject.SetGlobalWarningDisplay(False)
    try:
        uid_files = _scan_series_files(dicom_root, only_uid=only_uid)
    finally:
        sitk.ProcessObject.SetGlobalWarningDisplay(prev_warn)

    if not uid_files:
        raise RuntimeError(
            f"Nem található DICOM-sorozat itt: {dicom_root}"
            + (f" (UID={only_uid})" if only_uid else "")
            + ". Ellenőrizd, hogy a könyvtár DICOM-fájlokat tartalmaz-e."
        )

    infos: list[SeriesInfo] = []
    file_reader = sitk.ImageFileReader()
    file_reader.LoadPrivateTagsOn()

    for uid, files in uid_files.items():
        if not files:
            continue
        file_reader.SetFileName(files[0])
        try:
            file_reader.ReadImageInformation()
        except Exception as exc:
            logger.warning("Nem olvasható sorozat-fejléc (%s): %s", uid, exc)
            continue

        px = _read_first_tag(file_reader, _TAGS["PixelSpacing"])
        pixel_spacing: tuple[float, float] | None = None
        if px:
            try:
                parts = [float(v) for v in px.replace("/", "\\").split("\\")]
                if len(parts) >= 2:
                    pixel_spacing = (parts[0], parts[1])
            except ValueError:
                pixel_spacing = None

        th = _read_first_tag(file_reader, _TAGS["SliceThickness"])
        try:
            slice_thickness = float(th) if th else None
        except ValueError:
            slice_thickness = None

        infos.append(
            SeriesInfo(
                series_uid=uid,
                description=_read_first_tag(file_reader, _TAGS["SeriesDescription"]),
                series_number=_read_first_tag(file_reader, _TAGS["SeriesNumber"]),
                modality=_read_first_tag(file_reader, _TAGS["Modality"]),
                num_slices=len(files),
                pixel_spacing=pixel_spacing,
                slice_thickness=slice_thickness,
                kernel=_read_first_tag(file_reader, _TAGS["ConvolutionKernel"]),
                file_paths=files,
            )
        )

    infos.sort(key=lambda s: (s.series_number or "0", s.series_uid))
    return infos


def read_series(series: SeriesInfo, output_pixel_type: int | None = None) -> sitk.Image:
    """Egy sorozat beolvasása helyes szeletsorrendben, HU-értékek megőrzésével.

    A SimpleITK a DICOM rescale slope/intercept alapján HU-ba konvertál.
    """
    if not series.file_paths:
        raise RuntimeError(f"A sorozathoz nincs fájl: {series.series_uid}")

    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(series.file_paths)
    image = reader.Execute()

    _check_geometry_consistency(image, series)

    if output_pixel_type is not None and image.GetPixelID() != output_pixel_type:
        image = sitk.Cast(image, output_pixel_type)
    return image


def _check_geometry_consistency(image: sitk.Image, series: SeriesInfo) -> None:
    """Alap geometria-konzisztencia ellenőrzés (spec 1. + 12. pont)."""
    z = image.GetSize()[2]
    if z != series.num_slices:
        logger.warning(
            "A beolvasott szeletszám (%d) eltér a fejlécből várt (%d) értéktől — hiányzó/duplikált szeletek lehetnek.",
            z,
            series.num_slices,
        )
    spacing = image.GetSpacing()
    if any(s <= 0 for s in spacing):
        raise RuntimeError(f"Érvénytelen spacing a beolvasott sorozatban: {spacing}")


def save_nifti(image: sitk.Image, out_path: Path, overwrite: bool = False) -> Path:
    """CT/maszk mentése .nii.gz-be a térbeli metaadatok megőrzésével."""
    out_path = Path(out_path)
    if out_path.exists() and not overwrite:
        raise FileExistsError(f"A célfájl már létezik: {out_path}. Használj overwrite=True-t vagy új run-könyvtárat.")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(image, str(out_path), useCompression=True)
    logger.info("Elmentve: %s  (geometria: %s)", out_path.name, Geometry.from_image(image).to_dict())
    return out_path


def clamp_hu_window(image: sitk.Image, window: float, level: float) -> sitk.Image:
    """Opcionális W/L clip — HU-ban marad (ERFAL notebook 1–3. cella logikája).

    FIGYELEM: ez segéd/vizualizációs művelet. Az intenzitás-alapú
    szegmentáció alapból a nyers, nem clippelt HU-térfogaton fusson.
    """
    lower = level - window / 2.0
    upper = level + window / 2.0
    clamped = sitk.Clamp(image, lowerBound=lower, upperBound=upper)
    logger.info("W/L clip alkalmazva (W=%.0f, L=%.0f → [%.0f, %.0f] HU)", window, level, lower, upper)
    return clamped


def select_series(series_list: list[SeriesInfo], series_uid: str) -> SeriesInfo:
    """A megadott UID-hoz tartozó sorozat kiválasztása (explicit, nem heurisztika)."""
    for s in series_list:
        if s.series_uid == series_uid:
            return s
    available = "\n  ".join(f"{s.series_number}: {s.series_uid}" for s in series_list)
    raise ValueError(f"A megadott SeriesInstanceUID nem található: {series_uid}\nElérhető sorozatok:\n  {available}")
