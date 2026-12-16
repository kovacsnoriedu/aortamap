"""Centerline-alapú kiegyenesítő (unfolding) ág — KÜLÖN, OPCIONÁLIS szkript.

A meglévő axiális pipeline-t nem érinti; egy kész run-könyvtár kimeneteiből dolgozik
(ct_original + aorta_lumen_refined_auto + aortic_wall_auto + aorta_plaque_auto).

Használat:
    python scripts/unfold_pipeline.py --config config/default.yaml \
        --run-dir outputs/<patient_id>/<timestamp>

Visszavetítés (straightened térben javított maszk → eredeti CT tér):
    python scripts/unfold_pipeline.py --run-dir outputs/<patient_id>/<timestamp> \
        --backproject unfolded/straightened_lumen.nii.gz --backproject-out lumen_back.nii.gz
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import SimpleITK as sitk  # noqa: E402
import yaml  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src import eikonal_centerline as EC  # noqa: E402
from src import unfolding as U  # noqa: E402
from src import utils  # noqa: E402

W_AORTA = (-150, 350)
_L = ListedColormap(["deepskyblue"])
_O = ListedColormap(["red"])
_T = ListedColormap(["magenta"])
_P = ListedColormap(["gold"])


def _load(run_dir: Path, name: str):
    p = run_dir / name
    if not p.exists():
        raise FileNotFoundError(f"Hiányzik: {p}")
    img = sitk.ReadImage(str(p))
    return img, sitk.GetArrayFromImage(img)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Centerline-alapú kiegyenesítő ág")
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument(
        "--out-subdir",
        type=str,
        default="unfolded",
        help="Kimeneti almappa a run-dir alatt (a meglévő 'unfolded' felülírása nélkül)",
    )
    ap.add_argument(
        "--lumen-name",
        type=str,
        default="aorta_lumen_refined_auto.nii.gz",
        help="A használandó lumen-maszk fájlneve a run-dirben",
    )
    ap.add_argument(
        "--backproject",
        type=Path,
        default=None,
        help="Straightened maszk (run-dirhez relatív) visszavetítése eredeti térbe",
    )
    ap.add_argument("--backproject-out", type=str, default="backprojected.nii.gz")
    ap.add_argument(
        "--centerline-edit",
        type=Path,
        default=None,
        help="KÉZZEL JAVÍTOTT centerline (.mrk.json). Ha megadva, ezt használja az automatikus "
        "centerline-generálás HELYETT (a pontokon átmenő Catmull-Rom, csak ívhossz-újramintázás; "
        "nincs recenter/pálya-simítás; a sorrend/irány a fájlé marad).",
    )
    args = ap.parse_args(argv)

    run_dir = Path(args.run_dir)
    out_dir = run_dir / args.out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = utils.setup_logging(out_dir / "unfold.log")

    if args.backproject is not None:
        return _do_backproject(run_dir, out_dir, args, logger)

    cfg_all = yaml.safe_load(open(args.config, encoding="utf-8")) if args.config else {}
    cfg = cfg_all.get("unfolding", {}) if cfg_all else {}
    cfg.setdefault("arc_step_mm", 1.0)
    cfg.setdefault("roi_mm", 70.0)
    cfg.setdefault("res_mm", 0.5)

    ct_img, ct = _load(run_dir, "ct_original.nii.gz")
    _, lumen = _load(run_dir, args.lumen_name)
    _, wall = _load(run_dir, "aortic_wall_auto.nii.gz")
    plaque = None
    if (run_dir / "aorta_plaque_auto.nii.gz").exists():
        _, plaque = _load(run_dir, "aorta_plaque_auto.nii.gz")
    spacing = ct_img.GetSpacing()
    spacing_zyx = (spacing[2], spacing[1], spacing[0])

    qc: dict = {"config": cfg}

    # 1) Származtatott maszkok
    outer, thrombus = U.derive_masks(lumen, wall, plaque)
    for nm, arr in [("outer_vessel", outer), ("thrombus_candidate", thrombus)]:
        im = sitk.GetImageFromArray(arr)
        im.CopyInformation(ct_img)
        sitk.WriteImage(im, str(out_dir / f"{nm}_auto.nii.gz"), useCompression=True)

    # 2-3) Fő aortatörzs (iliaca-alapú bifurcatio, aorta-only) + centerline kemény-hibával.
    #     Ha rendelkezésre állnak a szeparált TS-maszkok, azokat használjuk (iliacák KIZÁRVA
    #     az unfoldingból, csak a bifurcatio detektálására). Különben a régi lumen-alapú út.
    ao_p = run_dir / "ts_aorta.nii.gz"
    if args.centerline_edit is not None:
        # KÉZZEL JAVÍTOTT centerline: a pontokon ÁTMENŐ görbe, csak ívhossz-újramintázással.
        # NEM generálunk automatikus centerline-t, NEM recenterezünk, NEM simítjuk a pályát.
        cps = U.load_markup_points_lps(args.centerline_edit)
        step = float(cfg["arc_step_mm"])
        points, length = U.resample_edit_centerline(cps, step)
        der = np.gradient(points, axis=0)
        tang = der / (np.linalg.norm(der, axis=1, keepdims=True) + 1e-9)
        # trunk-stub a QC-blokkhoz (végpontok a szerkesztett görbe végei)
        trunk = U.TrunkResult(
            z_proximal=-1,
            z_distal=-1,
            centers_idx={},
            start_phys=points[0].copy(),
            end_phys=points[-1].copy(),
            uncertain=False,
            reasons=[],
        )
        qc["centerline_method"] = "manual-edit-catmull-rom"
        qc["centerline_edit_source"] = str(args.centerline_edit)
        qc["centerline_edit_n_control"] = int(len(cps))
        # a szerkesztett centerline hány %-a esik az aortán belülre (soft QC), ha van ts_aorta
        if ao_p.exists():
            aorta = sitk.GetArrayFromImage(sitk.ReadImage(str(ao_p)))
            idx = U.phys_to_index_zyx(points, ct_img).astype(int)
            inb = (
                (idx[0] >= 0)
                & (idx[0] < aorta.shape[0])
                & (idx[1] >= 0)
                & (idx[1] < aorta.shape[1])
                & (idx[2] >= 0)
                & (idx[2] < aorta.shape[2])
            )
            inside = int(aorta[idx[0][inb], idx[1][inb], idx[2][inb]].astype(bool).sum()) if inb.any() else 0
            qc["centerline_inside_aorta_frac"] = round(inside / max(len(points), 1), 3)
        logger.info(
            "KÉZI centerline_edit: %d kontrollpont → %d minta, hossz %.0fmm (Catmull-Rom, ívhossz-újramintázás)",
            len(cps),
            len(points),
            length,
        )
    elif cfg.get("centerline_method", "eikonal") == "eikonal":
        # Alapértelmezés: saját Eikonal-módszer a finomított lumenmaszkon.
        points, tang, length = EC.extract_from_lumen(lumen, ct_img, float(cfg["arc_step_mm"]))
        trunk = U.TrunkResult(
            z_proximal=-1,
            z_distal=-1,
            centers_idx={},
            start_phys=points[0].copy(),
            end_phys=points[-1].copy(),
            uncertain=False,
            reasons=[],
        )
        qc["centerline_method"] = "eikonal"
        logger.info("Eikonal középvonal: %d pont, hossz %.0f mm", len(points), length)
    elif ao_p.exists() and cfg.get("centerline_method") == "minimal_path":
        # VALÓDI 3D centerline az aortaíven át (a per-szeletes trunkot megkerüli)
        aorta = sitk.GetArrayFromImage(sitk.ReadImage(str(ao_p)))
        points, tang, length, cl3d_meta, trunk = U.extract_centerline_3d_phys(aorta, ct_img, cfg)
        # SOFT QC: a centerline hány %-a esik az aortán belülre (nem kemény hiba)
        idx = U.phys_to_index_zyx(points, ct_img).astype(int)
        inb = (
            (idx[0] >= 0)
            & (idx[0] < aorta.shape[0])
            & (idx[1] >= 0)
            & (idx[1] < aorta.shape[1])
            & (idx[2] >= 0)
            & (idx[2] < aorta.shape[2])
        )
        inside = 0
        if inb.any():
            inside = int(aorta[idx[0][inb], idx[1][inb], idx[2][inb]].astype(bool).sum())
        qc["centerline_method"] = "3D-MCP-geodesic"
        qc["centerline_3d"] = cl3d_meta
        qc["centerline_inside_aorta_frac"] = round(inside / max(len(points), 1), 3)
        qc["centerline_z_range_vox"] = [int(cl3d_meta["src_vox_zyx"][0]), int(cl3d_meta["tgt_vox_zyx"][0])]
        logger.info(
            "3D centerline: %d pont, hossz %.0fmm, aortán belül %.1f%%",
            len(points),
            length,
            100 * qc["centerline_inside_aorta_frac"],
        )
    else:
        trunk = U.isolate_main_trunk(lumen, ct_img, cfg)
        points, tang, length = U.extract_centerline(trunk, ct_img, cfg)
    qc["endpoints"] = {
        "start_lps": trunk.start_phys.tolist(),
        "end_lps": trunk.end_phys.tolist(),
        "z_proximal": trunk.z_proximal,
        "z_distal": trunk.z_distal,
    }
    qc["uncertain"] = bool(trunk.uncertain)
    qc["uncertain_reasons"] = trunk.reasons
    if trunk.uncertain:
        logger.warning("QC-HIBA: bizonytalan törzs/végpont — pontok mentve ellenőrzésre. %s", trunk.reasons)

    # 4-5) Keret
    N, B = U.parallel_transport_frames(tang)
    qc["centerline_length_mm"] = round(length, 1)
    qc["n_samples"] = int(len(points))
    U.write_centerline_vtp(points, out_dir / "aorta_centerline.vtp")

    # 6) Kiegyenesítés
    coords, H, Wd = U.build_sample_coords(points, N, B, float(cfg["roi_mm"]), float(cfg["res_mm"]))
    logger.info(
        "Kiegyenesített térfogat: L=%d, H=%d, W=%d (ROI %.0fmm @ %.2fmm, %d minta)",
        len(points),
        H,
        Wd,
        cfg["roi_mm"],
        cfg["res_mm"],
        len(points),
    )

    straight_ct = U.sample_volume(coords, ct_img, order=1)
    sitk.WriteImage(
        U.straightened_image(straight_ct, cfg["res_mm"], cfg["arc_step_mm"], False),
        str(out_dir / "straightened_ct.nii.gz"),
        useCompression=True,
    )

    mask_sources = {
        "lumen": lumen,
        "outer_vessel": outer,
        "thrombus_candidate": thrombus,
        "calcified_plaque": plaque if plaque is not None else np.zeros_like(lumen),
    }
    # nyers mintavétel (nearest)
    straight_masks = {}
    for nm, arr in mask_sources.items():
        mimg = sitk.GetImageFromArray(arr.astype(np.uint8))
        mimg.CopyInformation(ct_img)
        straight_masks[nm] = U.sample_volume(coords, mimg, order=0).astype(np.uint8)

    # a centerline-hoz tartozó központi komponensre szűkítés → oldalágak/iliacák eltávolítása
    from scipy.ndimage import binary_dilation

    central = U.keep_central_component(straight_masks["outer_vessel"])
    straight_masks["outer_vessel"] = central
    straight_masks["lumen"] = (straight_masks["lumen"] & central).astype(np.uint8)
    straight_masks["thrombus_candidate"] = (straight_masks["thrombus_candidate"] & central).astype(np.uint8)
    near = binary_dilation(central > 0, iterations=3)
    straight_masks["calcified_plaque"] = (straight_masks["calcified_plaque"] & near).astype(np.uint8)

    L = straight_masks["lumen"].shape[0]
    end_margin = max(3, int(round(0.05 * L)))  # a centerline-végek (bizonytalan sík) külön kezelve
    edge_slices = {}
    interior_touch = {}
    for nm, sm in straight_masks.items():
        sitk.WriteImage(
            U.straightened_image(sm, cfg["res_mm"], cfg["arc_step_mm"], True),
            str(out_dir / f"straightened_{nm}.nii.gz"),
            useCompression=True,
        )
        sl = U.border_touch_slices(sm)
        edge_slices[nm] = sl
        interior_touch[nm] = [z for z in sl if end_margin <= z < L - end_margin]
    qc["mask_touches_roi_edge_slices"] = edge_slices
    qc["mask_interior_edge_touch"] = {k: bool(v) for k, v in interior_touch.items()}
    qc["roi_end_margin"] = end_margin
    if any(interior_touch.values()):
        logger.warning(
            "QC-HIBA: érmaszk a BELSŐ tartományban éri el a ROI szélét: %s → növeld a roi_mm-t.",
            {k: (v[0], v[-1]) for k, v in interior_touch.items() if v},
        )
    elif any(edge_slices.values()):
        logger.info(
            "ROI-szél érintés csak a centerline végein (artefaktum, |L|<%d) — a belső tartomány rendben.", end_margin
        )

    # 7) Transzformáció mentése (előre/vissza)
    np.savez_compressed(
        out_dir / "straighten_transform.npz",
        coords_phys_lps=coords.astype(np.float32),
        centerline_lps=points.astype(np.float32),
        tangents=tang.astype(np.float32),
        normal=N.astype(np.float32),
        binormal=B.astype(np.float32),
    )
    tmeta = {
        "convention": "coords_phys_lps: straightened (z=arc,y=N,x=B) voxel -> eredeti LPS fizikai pont",
        "arc_step_mm": cfg["arc_step_mm"],
        "roi_mm": cfg["roi_mm"],
        "res_mm": cfg["res_mm"],
        "straightened_shape_LHW": [int(len(points)), int(H), int(Wd)],
        "original_geometry": utils.Geometry.from_image(ct_img).to_dict(),
        "backproject": "scripts/unfold_pipeline.py --run-dir <ts> --backproject unfolded/<mask> --backproject-out <out>",
    }
    utils.write_json(out_dir / "straighten_transform.json", tmeta)

    # 8) Round-trip QC a KIEGYENESÍTÉS FEDETT tartományán (a törzs, nem a teljes fa)
    footprint = U.backproject_mask(np.ones_like(straight_masks["lumen"]), coords, ct_img)
    qc["roundtrip"] = {"note": "a fedett törzsre szűkítve (footprint); az iliacák/oldalágak kimaradnak"}
    for nm in ("lumen", "outer_vessel"):
        back = U.backproject_mask(straight_masks[nm], coords, ct_img)
        orig = ((lumen if nm == "lumen" else outer) > 0) & (footprint > 0)
        qc["roundtrip"][nm] = U.roundtrip_metrics(orig.astype(np.uint8), back, spacing_zyx)
        bimg = sitk.GetImageFromArray(back.astype(np.uint8))
        bimg.CopyInformation(ct_img)
        sitk.WriteImage(bimg, str(out_dir / f"roundtrip_{nm}_back.nii.gz"), useCompression=True)
    logger.info("Round-trip lumen (fedett): %s", qc["roundtrip"]["lumen"])

    # 9) QC ábrák
    _qc_centerline_on_ct(ct, lumen, points, ct_img, out_dir / "qc_centerline_on_ct.png")
    _qc_cross_sections(straight_ct, straight_masks, out_dir / "qc_cross_sections.png")
    _qc_straightened_long(straight_ct, straight_masks, out_dir / "qc_straightened_longitudinal.png")
    _qc_roundtrip(
        ct,
        ((lumen > 0) & (footprint > 0)).astype(np.uint8),
        U.backproject_mask(straight_masks["lumen"], coords, ct_img),
        out_dir / "qc_roundtrip.png",
    )

    utils.write_json(out_dir / "unfold_qc.json", qc)
    logger.info("KÉSZ. Kiegyenesítő kimenetek: %s", out_dir)
    print(f"\nKÉSZ. Unfolded kimenetek: {out_dir}")
    print(
        f"Bizonytalan törzs: {qc['uncertain']} | belső ROI-szél érintés: "
        f"{any(qc['mask_interior_edge_touch'].values())} | "
        f"round-trip lumen Dice: {qc['roundtrip']['lumen']['dice']}"
    )
    return 0


def _do_backproject(run_dir, out_dir, args, logger) -> int:
    data = np.load(out_dir / "straighten_transform.npz")
    coords = data["coords_phys_lps"]
    ct_img = sitk.ReadImage(str(run_dir / "ct_original.nii.gz"))
    sm = sitk.GetArrayFromImage(sitk.ReadImage(str(run_dir / args.backproject))).astype(np.uint8)
    if sm.shape != coords.shape[:3]:
        raise ValueError(f"A maszk alakja {sm.shape} nem egyezik a straightened térrel {coords.shape[:3]}.")
    back = U.backproject_mask(sm, coords, ct_img)
    bimg = sitk.GetImageFromArray(back.astype(np.uint8))
    bimg.CopyInformation(ct_img)
    outp = run_dir / args.backproject_out
    sitk.WriteImage(bimg, str(outp), useCompression=True)
    logger.info("Visszavetítve az eredeti CT térbe: %s (%d voxel)", outp, int(back.sum()))
    print(f"Visszavetítve: {outp}")
    return 0


# --- QC ábrák ---
def _ov(ax, bg, masks, vmin, vmax, title):
    ax.imshow(bg, cmap="gray", vmin=vmin, vmax=vmax)
    for m, cm, a in masks:
        if m is not None and np.any(m):
            ax.imshow(np.ma.masked_where(~m.astype(bool), m), cmap=cm, alpha=a)
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def _qc_centerline_on_ct(ct, lumen, points, ct_img, out):
    idx = U.phys_to_index_zyx(points, ct_img)  # (3,N) z,y,x
    zc, yc, xc = idx[0], idx[1], idx[2]
    my = int(np.clip(np.median(yc), 0, ct.shape[1] - 1))
    mx = int(np.clip(np.median(xc), 0, ct.shape[2] - 1))
    fig, ax = plt.subplots(1, 2, figsize=(11, 8))
    ax[0].imshow(ct[:, my, :], cmap="gray", vmin=W_AORTA[0], vmax=W_AORTA[1], aspect="auto", origin="lower")
    ax[0].plot(xc, zc, "-", color="cyan", lw=1.2)
    ax[0].set_title("Coronal + centerline")
    ax[0].axis("off")
    ax[1].imshow(ct[:, :, mx], cmap="gray", vmin=W_AORTA[0], vmax=W_AORTA[1], aspect="auto", origin="lower")
    ax[1].plot(yc, zc, "-", color="cyan", lw=1.2)
    ax[1].set_title("Sagittal + centerline")
    ax[1].axis("off")
    fig.tight_layout()
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)


def _qc_cross_sections(sct, masks, out):
    L = sct.shape[0]
    zs = [int(round(f * (L - 1))) for f in (0.05, 0.275, 0.5, 0.725, 0.95)]
    fig, ax = plt.subplots(1, len(zs), figsize=(3.2 * len(zs), 3.4))
    for a, z in zip(ax, zs):
        _ov(
            a,
            sct[z],
            [
                (masks["outer_vessel"][z], _O, 0.35),
                (masks["thrombus_candidate"][z], _T, 0.5),
                (masks["lumen"][z], _L, 0.55),
                (masks["calcified_plaque"][z], _P, 0.95),
            ],
            W_AORTA[0],
            W_AORTA[1],
            f"merőleges metszet L={z}",
        )
    fig.tight_layout()
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)


def _qc_straightened_long(sct, masks, out):
    H = sct.shape[1]
    Wd = sct.shape[2]
    fig, ax = plt.subplots(1, 2, figsize=(10, 8))
    _ov(
        ax[0],
        sct[:, H // 2, :],
        [(masks["outer_vessel"][:, H // 2, :], _O, 0.3), (masks["lumen"][:, H // 2, :], _L, 0.5)],
        W_AORTA[0],
        W_AORTA[1],
        "Straightened hosszmetszet (N=közép)",
    )
    ax[0].set_aspect("auto")
    _ov(
        ax[1],
        sct[:, :, Wd // 2],
        [(masks["outer_vessel"][:, :, Wd // 2], _O, 0.3), (masks["lumen"][:, :, Wd // 2], _L, 0.5)],
        W_AORTA[0],
        W_AORTA[1],
        "Straightened hosszmetszet (B=közép)",
    )
    ax[1].set_aspect("auto")
    fig.tight_layout()
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)


def _qc_roundtrip(ct, orig_lumen, back_lumen, out):
    zs = np.where((orig_lumen > 0).reshape(orig_lumen.shape[0], -1).sum(1) > 0)[0]
    if len(zs) == 0:
        return
    sel = [zs[int(f * (len(zs) - 1))] for f in (0.25, 0.5, 0.75)]
    fig, ax = plt.subplots(1, len(sel), figsize=(4 * len(sel), 4))
    for a, z in zip(ax, sel):
        _ov(
            a,
            ct[z],
            [(orig_lumen[z], _L, 0.5), (back_lumen[z], _O, 0.4)],
            W_AORTA[0],
            W_AORTA[1],
            f"z={z}  eredeti(kék) vs vissza(piros)",
        )
    fig.tight_layout()
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
