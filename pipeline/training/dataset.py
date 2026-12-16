"""2,5D adatkészlet: szomszédos kiegyenesített keresztmetszetek és a középső címkéje.

Könyvtárszerkezet, betegenként egy mappa::

    <data_dir>/<beteg>/image_hu.npy        [Z, 256, 256], HU
    <data_dir>/<beteg>/labels.npy          [Z, 256, 256], 0 = háttér, 1 = lumen, 2 = falrégió
    <data_dir>/<beteg>/slice_indices.npy   opcionális: a keresztmetszetek eredeti sorszáma

Ha a sorszámok között hézag van, a szomszédság nem lép át rajta; a szakasz szélén a
szélső keresztmetszet ismétlődik.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def contiguous_runs(indices: np.ndarray) -> list[tuple[int, int]]:
    """Az egymást követő sorszámú szakaszok (első, utolsó pozíció)."""
    breaks = np.flatnonzero(np.diff(indices) != 1) + 1
    starts = np.concatenate([[0], breaks])
    ends = np.concatenate([breaks - 1, [len(indices) - 1]])
    return [(int(a), int(b)) for a, b in zip(starts, ends)]


def normalize_hu(image: np.ndarray, window: tuple[float, float]) -> np.ndarray:
    """HU-vágás, majd lineáris normalizálás a [0, 1] tartományba."""
    low, high = window
    return ((np.clip(image, low, high) - low) / (high - low)).astype(np.float32)


class CrossSectionDataset(Dataset):
    """Egy minta: ``in_channels`` szomszédos keresztmetszet és a középső címkéje."""

    def __init__(self, data_dir: Path, patients: list[str], in_channels: int, hu_window: tuple[float, float]):
        if in_channels % 2 == 0:
            raise ValueError("A bemeneti keresztmetszetek száma páratlan kell legyen.")
        self.patients = list(patients)
        self.half = in_channels // 2
        self.hu_window = hu_window
        self.images: list[np.ndarray] = []
        self.labels: list[np.ndarray] = []
        self.samples: list[tuple[int, int, int, int]] = []  # (beteg, pozíció, szakasz eleje, vége)

        for number, patient in enumerate(self.patients):
            folder = Path(data_dir) / patient
            image = np.load(folder / "image_hu.npy", mmap_mode="r")
            label = np.load(folder / "labels.npy", mmap_mode="r")
            if image.shape != label.shape:
                raise ValueError(f"{patient}: a kép {image.shape} és a címke {label.shape} mérete eltér.")
            index_file = folder / "slice_indices.npy"
            indices = np.load(index_file) if index_file.exists() else np.arange(len(image))
            self.images.append(image)
            self.labels.append(label)
            for first, last in contiguous_runs(indices):
                self.samples.extend((number, position, first, last) for position in range(first, last + 1))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, item: int):
        number, position, first, last = self.samples[item]
        neighbours = [min(max(position + d, first), last) for d in range(-self.half, self.half + 1)]
        image = normalize_hu(np.asarray(self.images[number][neighbours]), self.hu_window)
        label = np.minimum(np.asarray(self.labels[number][position]), 2).astype(np.int64)
        return torch.from_numpy(image), torch.from_numpy(label), number
