"""Automatikus QC: preview-k, overlay-ek, montázsok, terület-riportok.

A window/level KIZÁRÓLAG a vizualizáció része — a feldolgozott adatokat nem
módosítja (a szegmentálás a nyers HU-n futott). QC-ábrák CT-window-ban jelennek meg.

EREDET (QC_ONLY): ERFAL 25/27 (területmérés), 28/30 (overlay-export), FINOMITAS 12–14 (overlay).
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

logger = logging.getLogger("pcct")

# CT-ablakok a QC-hez (csak megjelenítés)
WINDOWS = {
    "soft_tissue": (-160, 240),  # (vmin, vmax) HU
    "aorta_contrast": (-150, 350),
    "wide": (-500, 1000),
}
_LUMEN_CMAP = ListedColormap(["deepskyblue"])
_WALL_CMAP = ListedColormap(["red"])
_RAW_CMAP = ListedColormap(["yellow"])
_PLAQUE_CMAP = ListedColormap(["gold"])


def _nonempty_z(mask: np.ndarray) -> list[int]:
    return [int(z) for z in np.where(mask.reshape(mask.shape[0], -1).sum(axis=1) > 0)[0]]


def select_representative_slices(
    mask: np.ndarray, percentiles=(0, 25, 50, 75, 100), extra: list[int] | None = None
) -> list[int]:
    """Első/utolsó nem üres + percentilis pozíciók a maszk z-tartományán belül."""
    nz = _nonempty_z(mask)
    if not nz:
        return []
    lo, hi = nz[0], nz[-1]
    chosen = set()
    for p in percentiles:
        chosen.add(int(round(lo + (hi - lo) * p / 100.0)))
    if extra:
        chosen.update(z for z in extra if lo <= z <= hi)
    return sorted(chosen)


def _overlay(ax, ct_slice, masks, window="aorta_contrast", title=""):
    vmin, vmax = WINDOWS[window]
    ax.imshow(ct_slice, cmap="gray", vmin=vmin, vmax=vmax)
    for m, cmap, alpha in masks:
        if m is not None and np.any(m):
            ax.imshow(np.ma.masked_where(~m.astype(bool), m), cmap=cmap, alpha=alpha)
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def save_overlay_montage(
    ct_np, lumen, wall, out_path: Path, slices: list[int], raw_mask=None, plaque=None, flagged: set[int] | None = None
) -> None:
    """Reprezentatív szeletek: nyers vs finomított lumen + lumen/plakk/érfal overlay.

    A megjelölt (gyanús) szeletek címét pirosra színezzük.
    """
    if not slices:
        return
    flagged = flagged or set()
    n = len(slices)
    fig, axes = plt.subplots(2, n, figsize=(3.2 * n, 6.4), squeeze=False)
    for i, z in enumerate(slices):
        tcol = "red" if z in flagged else "black"
        _overlay(
            axes[0][i],
            ct_np[z],
            [(raw_mask[z] if raw_mask is not None else None, _RAW_CMAP, 0.5), (lumen[z], _LUMEN_CMAP, 0.55)],
            title=f"z={z}  nyers(sárga) vs lumen(kék)",
        )
        axes[0][i].title.set_color(tcol)
        masks = [(lumen[z], _LUMEN_CMAP, 0.55), (wall[z], _WALL_CMAP, 0.55)]
        if plaque is not None:
            masks.append((plaque[z], _PLAQUE_CMAP, 0.9))
        _overlay(
            axes[1][i],
            ct_np[z],
            masks,
            title=f"z={z}  lumen(kék)+fal(piros)+plakk(arany)" + ("  [GYANÚS]" if z in flagged else ""),
        )
        axes[1][i].title.set_color(tcol)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def save_multiwindow_preview(ct_np, z: int, out_path: Path) -> None:
    fig, axes = plt.subplots(1, len(WINDOWS), figsize=(4 * len(WINDOWS), 4))
    for ax, (name, (vmin, vmax)) in zip(axes, WINDOWS.items()):
        ax.imshow(ct_np[z], cmap="gray", vmin=vmin, vmax=vmax)
        ax.set_title(f"{name} [{vmin},{vmax}] HU  z={z}", fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def save_ortho_views(ct_np, lumen, wall, spacing_zyx, out_path: Path) -> None:
    """Sagittalis és coronalis nézet a lumen+fal maszkkal (a lumen tömegközéppontján át)."""
    nz = _nonempty_z(lumen)
    if not nz:
        return
    ys, xs = np.where(lumen.sum(axis=0) > 0)
    cy, cx = (int(ys.mean()), int(xs.mean())) if len(ys) else (ct_np.shape[1] // 2, ct_np.shape[2] // 2)
    sz, sy, sx = spacing_zyx
    aspect_cor = sz / sy
    aspect_sag = sz / sx
    vmin, vmax = WINDOWS["aorta_contrast"]

    fig, axes = plt.subplots(1, 2, figsize=(10, 8))
    # Coronal (y = cy): [z, x]
    axes[0].imshow(ct_np[:, cy, :], cmap="gray", vmin=vmin, vmax=vmax, aspect=aspect_cor, origin="lower")
    axes[0].imshow(
        np.ma.masked_where(~(lumen[:, cy, :] > 0), lumen[:, cy, :]),
        cmap=_LUMEN_CMAP,
        alpha=0.6,
        aspect=aspect_cor,
        origin="lower",
    )
    axes[0].imshow(
        np.ma.masked_where(~(wall[:, cy, :] > 0), wall[:, cy, :]),
        cmap=_WALL_CMAP,
        alpha=0.6,
        aspect=aspect_cor,
        origin="lower",
    )
    axes[0].set_title(f"Coronal (y={cy})", fontsize=10)
    axes[0].axis("off")
    # Sagittal (x = cx): [z, y]
    axes[1].imshow(ct_np[:, :, cx], cmap="gray", vmin=vmin, vmax=vmax, aspect=aspect_sag, origin="lower")
    axes[1].imshow(
        np.ma.masked_where(~(lumen[:, :, cx] > 0), lumen[:, :, cx]),
        cmap=_LUMEN_CMAP,
        alpha=0.6,
        aspect=aspect_sag,
        origin="lower",
    )
    axes[1].imshow(
        np.ma.masked_where(~(wall[:, :, cx] > 0), wall[:, :, cx]),
        cmap=_WALL_CMAP,
        alpha=0.6,
        aspect=aspect_sag,
        origin="lower",
    )
    axes[1].set_title(f"Sagittal (x={cx})", fontsize=10)
    axes[1].axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def compute_area_table(lumen, wall, spacing_xy, plaque=None) -> list[dict[str, Any]]:
    """Szeletszintű lumen-, érfal- és plakkterület (px és mm²)."""
    px_area = float(spacing_xy[0]) * float(spacing_xy[1])
    rows = []
    for z in range(lumen.shape[0]):
        lp = int((lumen[z] > 0).sum())
        wp = int((wall[z] > 0).sum())
        pp = int((plaque[z] > 0).sum()) if plaque is not None else 0
        if lp == 0 and wp == 0 and pp == 0:
            continue
        rows.append(
            {
                "z": z,
                "lumen_px": lp,
                "wall_px": wp,
                "plaque_px": pp,
                "lumen_area_mm2": round(lp * px_area, 3),
                "wall_area_mm2": round(wp * px_area, 3),
                "plaque_area_mm2": round(pp * px_area, 3),
            }
        )
    return rows


def write_qc_reports(
    run_dir: Path,
    ct_np,
    lumen,
    wall,
    raw_mask,
    spacing_xyz,
    cfg: dict[str, Any],
    consistency: dict[str, Any] | None,
    wall_suspicious: list[int] | None,
    timings: dict[str, float],
    plaque=None,
    lumen_fallback: list[int] | None = None,
    quality_flags: dict[str, Any] | None = None,
) -> list[Path]:
    """Az összes QC-kimenet legenerálása és mentése."""
    qc_dir = run_dir / "qc"
    qc_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    spacing_xy = (spacing_xyz[0], spacing_xyz[1])
    spacing_zyx = (spacing_xyz[2], spacing_xyz[1], spacing_xyz[0])

    qflags = quality_flags or {"reasons": {}, "flagged": [], "per_slice": []}
    all_flagged = sorted(
        set((consistency or {}).get("suspicious_slices", []))
        | set(wall_suspicious or [])
        | set(lumen_fallback or [])
        | set(int(z) for z in qflags.get("flagged", []))
    )
    reps = select_representative_slices(
        lumen,
        tuple(cfg.get("representative_percentiles", [0, 25, 50, 75, 100])),
        extra=all_flagged[:6],
    )
    logger.info("QC reprezentatív szeletek: %s | összes jelölt szelet: %d", reps, len(all_flagged))

    if cfg.get("overlays", True) and reps:
        p = qc_dir / "overlay_montage.png"
        save_overlay_montage(ct_np, lumen, wall, p, reps, raw_mask=raw_mask, plaque=plaque, flagged=set(all_flagged))
        written.append(p)
        # külön montázs a legsúlyosabb jelölt szeletekről
        if all_flagged:
            fl = _pick_spread(all_flagged, 5)
            pf = qc_dir / "flagged_slices.png"
            save_overlay_montage(ct_np, lumen, wall, pf, fl, raw_mask=raw_mask, plaque=plaque, flagged=set(all_flagged))
            written.append(pf)
    if cfg.get("contact_sheet", True) and reps:
        p = qc_dir / "multiwindow_preview.png"
        save_multiwindow_preview(ct_np, reps[len(reps) // 2], p)
        written.append(p)
        p2 = qc_dir / "ortho_views.png"
        save_ortho_views(ct_np, lumen, wall, spacing_zyx, p2)
        written.append(p2)

    # Területek CSV
    if cfg.get("save_areas_csv", True):
        areas = compute_area_table(lumen, wall, spacing_xy, plaque)
        csv_path = qc_dir / "slice_areas.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(
                fh,
                fieldnames=[
                    "z",
                    "lumen_px",
                    "wall_px",
                    "plaque_px",
                    "lumen_area_mm2",
                    "wall_area_mm2",
                    "plaque_area_mm2",
                ],
            )
            w.writeheader()
            w.writerows(areas)
        written.append(csv_path)

    # Szeletszintű jelölések CSV
    if qflags.get("per_slice"):
        fpath = qc_dir / "slice_flags.csv"
        with fpath.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(
                fh, fieldnames=["z", "lumen_area_mm2", "wall_area_mm2", "plaque_area_mm2", "outer_area_mm2", "flags"]
            )
            w.writeheader()
            for row in qflags["per_slice"]:
                if row.get("flags"):
                    w.writerow(row)
        written.append(fpath)

    # Összefoglaló JSON
    if cfg.get("save_report_json", True):
        px_area = spacing_xy[0] * spacing_xy[1]
        voxel_vol = px_area * spacing_xyz[2]
        report = {
            "lumen_voxels": int((lumen > 0).sum()),
            "wall_voxels": int((wall > 0).sum()),
            "plaque_voxels": int((plaque > 0).sum()) if plaque is not None else 0,
            "lumen_volume_mm3": round(float((lumen > 0).sum()) * voxel_vol, 1),
            "wall_volume_mm3": round(float((wall > 0).sum()) * voxel_vol, 1),
            "plaque_volume_mm3": round(float((plaque > 0).sum()) * voxel_vol, 1) if plaque is not None else 0.0,
            "n_slices_lumen": len(_nonempty_z(lumen)),
            "n_slices_wall": len(_nonempty_z(wall)),
            "lumen_fallback_slices": list(lumen_fallback or []),
            "wall_suspicious_slices": list(wall_suspicious or []),
            "quality_flag_reasons": qflags.get("reasons", {}),
            "n_flagged_slices": len(all_flagged),
            "consistency_reasons": (consistency or {}).get("reasons", {}),
            "timings_sec": timings,
        }
        jpath = qc_dir / "qc_report.json"
        with jpath.open("w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, ensure_ascii=False, default=str)
        written.append(jpath)

    logger.info("QC kimenetek: %s", ", ".join(p.name for p in written))
    return written


def _pick_spread(items: list[int], k: int) -> list[int]:
    if len(items) <= k:
        return list(items)
    idx = np.linspace(0, len(items) - 1, k).round().astype(int)
    return [items[i] for i in idx]
