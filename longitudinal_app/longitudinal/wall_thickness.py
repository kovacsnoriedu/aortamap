"""Stage 2 / falvastagsag: a straightened aortan LOKALIS falvastagsag az egesz szakaszon (nem globalis atlag).
s = centerline menti tavolsag mm-ben (= szelet-index * z_spacing_mm).

Per-s skalar meresek (measure.measure_slice reuse): lumen/outer/wall area mm2, ekvivalens atmerok, falvastagsag mean/median/min/max.
Circumferentialis terkep  T(s, theta):  a lumen-kozeppontbol sugarazva minden theta-ra r_out - r_lum (mm).
A vegso 2D aortafal-terkep: x=s (mm), y=theta (0..360 fok), ertek=falvastagsag mm. NUMERIKUSAN is mentve (.npy), nem csak PNG.
Ahol a keresztmetszet nem star-convex a lumen-kozeppontbol / hianyzik a lumen -> validitas-flag.
"""

from __future__ import annotations
import sys, csv, json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from measure import measure_slice  # kozos per-szelet mm/mm2 meres


def swise_metrics(label_vol, px_mm, z_mm):
    """Per-szelet (s) skalar meresek listaja."""
    rows = []
    for z in range(label_vol.shape[0]):
        m = measure_slice(label_vol[z], px_mm)
        rows.append(
            dict(s_idx=z, s_mm=round(z * z_mm, 3), **{k: (round(v, 4) if v == v else "") for k, v in m.items()})
        )
    return rows


def circumferential_map(label_vol, px_mm, n_theta=180, r_max_px=None):
    """T(s,theta) [L, n_theta] falvastagsag mm + valid[L,n_theta] bool. Sugarkovetes a lumen-kozeppontbol.
    r_lum = a folytonos lumen kulso sugara az adott iranyban; r_out = a folytonos outer(>0) kulso sugara; T=(r_out-r_lum)*px_mm.
    valid=False, ha nincs lumen a kozeppontban, vagy az outer szakadt a sugar menten (nem star-convex)."""
    L, H, W = label_vol.shape
    if r_max_px is None:
        r_max_px = int(np.hypot(H, W) / 2)
    thetas = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
    rr = np.arange(0.0, r_max_px, 0.5)
    T = np.full((L, n_theta), np.nan, np.float32)
    valid = np.zeros((L, n_theta), bool)
    for l in range(L):
        lab = label_vol[l]
        lum = lab == 1
        outer = lab > 0
        if not lum.any():
            continue
        ys, xs = np.where(lum)
        cy, cx = ys.mean(), xs.mean()
        if not lum[int(round(cy)), int(round(cx))]:
            # kozeppont nincs a lumenben (holdsarlo/nem star-convex) -> DT-max kozep
            from scipy.ndimage import distance_transform_edt

            dt = distance_transform_edt(lum)
            cy, cx = np.unravel_index(int(dt.argmax()), dt.shape)
        for ti, th in enumerate(thetas):
            dy, dx = np.sin(th), np.cos(th)
            yy = (cy + rr * dy).astype(int)
            xx = (cx + rr * dx).astype(int)
            inb = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
            if not inb.any():
                continue
            yy, xx, rv = yy[inb], xx[inb], rr[inb]
            lv = lum[yy, xx]
            ov = outer[yy, xx]
            io = np.where(ov)[0]
            il = np.where(lv)[0]
            if io.size == 0:
                continue
            rout = rv[io[-1]]  # legkulso outer pixel (kis belso reseket tur)
            rlum = rv[il[-1]] if il.size else 0.0  # legkulso lumen pixel
            seg = ov[(rv >= rlum) & (rv <= rout)]  # a fal-szakasz folytonossaga lumen..outer kozott
            cont = float(seg.mean()) if seg.size else 0.0
            T[l, ti] = (rout - rlum) * px_mm
            valid[l, ti] = (rout > rlum) and (cont > 0.85)  # star-convex + folytonos fal
    return T, valid, thetas


def save_wall_thickness(od, sw_rows, T, valid, thetas, z_mm):
    od = Path(od)
    od.mkdir(parents=True, exist_ok=True)
    with open(od / "swise_metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sw_rows[0].keys()))
        w.writeheader()
        [w.writerow(r) for r in sw_rows]
    np.save(od / "wall_map_T.npy", T.astype(np.float32))
    np.save(od / "wall_map_valid.npy", valid)
    (od / "wall_map_axes.json").write_text(
        json.dumps(
            {
                "s_mm": [round(i * z_mm, 3) for i in range(T.shape[0])],
                "theta_deg": [round(float(np.degrees(t)), 2) for t in thetas],
                "value": "wall thickness (mm)",
                "z_spacing_mm": z_mm,
            },
            indent=1,
        ),
        encoding="utf-8",
    )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 1, figsize=(14, 8), gridspec_kw={"height_ratios": [2, 1]})
    Tm = np.ma.masked_invalid(np.where(valid, T, np.nan)).T  # [theta, s]
    ext = [0, T.shape[0] * z_mm, 0, 360]
    im = ax[0].imshow(
        Tm,
        aspect="auto",
        origin="lower",
        extent=ext,
        cmap="viridis",
        vmin=0,
        vmax=float(np.nanpercentile(np.where(valid, T, np.nan), 98)),
    )
    ax[0].set_xlabel("s — centerline pozicio (mm)")
    ax[0].set_ylabel("theta (fok)")
    ax[0].set_title("Aortafal-terkep  T(s, theta)  [mm]")
    fig.colorbar(im, ax=ax[0], label="falvastagsag (mm)")
    s = [r["s_mm"] for r in sw_rows]
    for k, st in [("wall_thick_mean_mm", "-"), ("wall_thick_med_mm", ":"), ("wall_thick_max_mm", "--")]:
        ax[1].plot(s, [r[k] if r[k] != "" else np.nan for r in sw_rows], st, lw=1, label=k)
    ax[1].set_xlabel("s (mm)")
    ax[1].set_ylabel("falvastagsag (mm)")
    ax[1].grid(alpha=0.3)
    ax[1].legend(fontsize=8)
    ax[1].set_title("Falvastagsag s menten (mean/median/max)")
    fig.tight_layout()
    fig.savefig(od / "wall_map.png", dpi=110)
    plt.close(fig)
