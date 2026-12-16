"""Spektralis rekonstrukcio-megjelenites segedfuggvenyei (Qt-mentes, tesztelheto).

Elv: MINDEN csatorna (anatomiai CT + VMI-k + jod/VNC/MAT_REMOVED) UGYANAZON az app-racson van (a Stage 2 inference/ct.npy racs),
ahol az azonos [z,y,x] index azonos fizikai (LPS) pozicio — a spektralis csatornakat a pipeline EGYETLEN trilinearis mintavetelezessel
(a native sorozatbol, ugyanazokkal a fizikai koordinatakkal; padding-szomszed -> ervenytelen) hozta erre a racsra. Itt NINCS ujabb
resampling vagy illesztes: a nezet csak ugyanazt az indexet olvassa minden csatornan. A keresztszal-pozicio fizikai (LPS mm) erteke
az `app_grid_coords_lps.npy`-bol kiolvashato (ellenorzes).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

import spectral_roi as SR

INVALID_RGB = (0.18, 0.18, 0.30)
INVALID_HATCH_RGB = (0.34, 0.34, 0.50)
ANAT_KEY = "__ANAT__"
ANAT_LO, ANAT_SPAN = (
    -160.0,
    600.0,
)  # az app anatomiai CT-je [0,1]-re normalizalt: 0 -> -160 HU, 1 -> 440 HU (a tartomanyon kivul vagott)

KIND_TITLE = {"hu": "MonoE", "iodine": "Iodine map", "vnc": "VNC", "matrem": "Material removed"}

GEOMETRY_NOTE = (
    "All panels share ONE grid: the same [z,y,x] index is the same physical (LPS) position. Each channel was sampled once from its native "
    "series (trilinear interpolation; padding in any neighbour -> voxel invalid) at the straightened-grid physical coordinates "
    "(app_grid_coords_lps.npy). No additional resampling or registration is applied here."
)


def window_to_unit(raw: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Ablakolas [lo,hi] -> [0,1] (ugyanaz, mint spectral.normalize)."""
    if hi <= lo:
        hi = lo + 1e-6
    return np.clip((np.asarray(raw, dtype=np.float32) - lo) / (hi - lo), 0.0, 1.0)


def paint_invalid(rgb: np.ndarray, inv: np.ndarray) -> np.ndarray:
    out = rgb.copy()
    out[inv] = INVALID_RGB
    yy, xx = np.indices(inv.shape)
    out[(((yy + xx) // 4) % 2 == 0) & inv] = INVALID_HATCH_RGB
    return out


def render_gray(raw: np.ndarray, inv: np.ndarray | None, lo: float, hi: float) -> np.ndarray:
    """[H,W,3] float RGB szuerkearnyalat + ervenytelen pixelek jelolve (semmilyen intenzitas nem latszik rajtuk)."""
    g = window_to_unit(np.nan_to_num(raw, nan=lo), lo, hi)
    rgb = np.repeat(g[..., None], 3, axis=2)
    if inv is not None and inv.any():
        rgb = paint_invalid(rgb, inv)
    return rgb


def channel_list(spec, anat_available: bool = True) -> list[dict]:
    """A TENYLEGESEN elerheto csatornak megjelenitesi sorrendben: [Anatomical CT] + VMI (keV novekvo) + jod + VNC + MAT_REMOVED.
    Nem feltetelezi, hogy minden betegnel ugyanazok vannak."""
    out: list[dict] = []
    if anat_available:
        out.append(
            dict(
                key=ANAT_KEY,
                label="Anatomical CT",
                kind="anat",
                unit="",
                energy=None,
                window=(-160.0, 440.0),
                warn=False,
                note="",
            )
        )
    if spec is not None:
        for key, ch in spec.channels.items():  # a SpectralSet mar rendezett (KIND_ORDER, keV)
            out.append(
                dict(
                    key=key,
                    label=ch.label,
                    kind=ch.kind,
                    unit=ch.unit_suffix.strip(),
                    energy=ch.energy_keV,
                    window=tuple(ch.default_window),
                    warn=ch.warn,
                    note=ch.unit_note,
                )
            )
    return out


def get_slice(spec, anat: np.ndarray | None, key: str, z: int):
    """(raw [H,W] float32, inv [H,W] bool|None) — a csatorna nyers erteke es az ervenytelen maszk."""
    if key == ANAT_KEY:
        return np.asarray(
            anat[z], dtype=np.float32
        ) * ANAT_SPAN + ANAT_LO, None  # [0,1] -> HU (a -160..440 HU-re vagott kep)
    raw, inv = spec.raw_slice(key, z)
    return raw, inv


def value_at(spec, anat, key: str, z: int, y: int, x: int):
    """(ertek, ervenyes) egy voxelnel — a keresztszal-kiolvasashoz es a teszthez."""
    if key == ANAT_KEY:
        return float(anat[z, y, x]) * ANAT_SPAN + ANAT_LO, True
    c = spec.channels[key]
    v = float(c.vol[z, y, x])
    ok = bool(c.valid[z, y, x]) and np.isfinite(v)
    return v, ok


def lps_at(spec, z: int, y: int, x: int):
    """A racs-voxel fizikai LPS koordinataja (mm) az app_grid_coords_lps.npy-bol, vagy None."""
    try:
        name = (spec.manifest.get("app_grid") or {}).get("physical_coordinate_array", "app_grid_coords_lps.npy")
        arr = np.load(Path(spec.root) / name, mmap_mode="r")
        return tuple(float(v) for v in arr[z, y, x])
    except Exception:
        return None


def pixel_size_mm(spec) -> float:
    try:
        return float((spec.manifest.get("app_grid") or {}).get("in_plane_mm_per_px", 0.46875))
    except Exception:
        return 0.46875


def z_step_mm(spec) -> float:
    try:
        return float((spec.manifest.get("app_grid") or {}).get("z_step_mm", 0.5))
    except Exception:
        return 0.5


def contour_masks(label: np.ndarray, z: int) -> dict[str, np.ndarray]:
    sl = label[z]
    return {"lumen": sl == 1, "total": sl > 0}


def build_publication_figure(
    items: list[dict],
    *,
    case_id: str,
    z: int,
    z_mm: float,
    px_mm: float,
    contours: dict | None,
    crosshair: tuple[int, int] | None,
    xlim,
    ylim,
    ncols: int = 4,
    note: str = "",
    dpi_hint: int = 300,
):
    """Publikacios minosegu osszehasonlito panel (matplotlib Figure, dpi a savefig-nel). items: [{title, rgb, unit, lo, hi, kind}].
    Minden panel: cim (csatorna + ablak), szurke-skala colorbar mertekegyseggel, 10 mm lepteku scale bar, kozos zoom."""
    from matplotlib.figure import Figure
    from matplotlib.colors import Normalize
    from matplotlib import cm

    n = len(items)
    ncols = max(1, min(ncols, n))
    nrows = int(np.ceil(n / ncols))
    fig = Figure(figsize=(3.2 * ncols + 0.6, 3.5 * nrows + 0.9), dpi=100)
    axes = fig.subplots(nrows, ncols, squeeze=False)
    for ax in axes.ravel():
        ax.set_axis_off()
    for i, it in enumerate(items):
        ax = axes[i // ncols][i % ncols]
        ax.set_axis_on()
        ax.imshow(it["rgb"], interpolation="nearest")
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(it["title"], fontsize=8)
        if contours:
            for name, col in (("lumen", "#ff4040"), ("total", "#40c0ff")):
                m = contours.get(name)
                if m is not None and m.any():
                    ax.contour(m.astype(float), levels=[0.5], colors=[col], linewidths=0.8)
        if crosshair is not None:
            ax.axvline(crosshair[0], color="#ffd84f", lw=0.6, alpha=0.8)
            ax.axhline(crosshair[1], color="#ffd84f", lw=0.6, alpha=0.8)
        if it.get("lo") is not None:
            sm = cm.ScalarMappable(norm=Normalize(it["lo"], it["hi"]), cmap=it.get("cmap", "gray"))
            cb = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.02, orientation="horizontal")
            cb.ax.tick_params(labelsize=6)
            cb.set_label(it.get("unit", ""), fontsize=6)
        # 10 mm scale bar (alul-bal)
        x0, x1 = sorted(xlim)
        y0, y1 = ylim
        bar_px = 10.0 / px_mm
        bx = x0 + 0.06 * (x1 - x0)
        by = max(y0, y1) - 0.06 * abs(y1 - y0)
        ax.plot([bx, bx + bar_px], [by, by], color="white", lw=2)
        ax.text(bx + bar_px / 2, by - 0.025 * abs(y1 - y0), "10 mm", color="white", fontsize=6, ha="center")
    fig.suptitle(
        f"{case_id} | slice {z} (z = {z_mm:.1f} mm along the centerline)   -   research use, not clinically validated",
        fontsize=9,
    )
    if note:
        fig.text(0.01, 0.005, note, fontsize=5.5, va="bottom", wrap=True)
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    return fig
