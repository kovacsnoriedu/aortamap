"""Spektralis mennyiseg-mutatok (meredekseg, energia-arany, AUC, regio-osszehasonlitas) ROI-voxelertekekbol.

Torch- es Qt-mentes, szintetikus adatokkal tesztelheto modul. A bemenet `RoiVoxels` (spectral_roi.collect_voxels):
csatornankent a ROI voxelek ertekei (NaN = az adott csatornan ervenytelen). Minden mutato egy MEGHATAROZOTT voxelhalmazon
szamolodik: azokon a voxeleken, amelyek MINDEN, a mutatohoz felhasznalt csatornan ervenyesek ("kozos-ervenyes" a felhasznalt
csatornakra), igy a ket oldal ugyanazt a szovetet merik.

MODSZER-JELOLES (minden sorban kiirva):
* `ROI-mean based`: a mutato a ROI-atlagokbol szamolodik (pl. (mean_40 - mean_100)/60, mean_40/mean_100). NEM a voxelenkenti mutato atlaga.
  Linearis mutatoknal (meredekseg, kulonbseg, AUC) a ket modszer ugyanazon a voxelhalmazon MATEMATIKAILAG azonos; nemlinearisnal
  (arany) kulonbozik (Jensen) — az aranyok voxelenkenti eloszlasa a parametrikus terkepek / hisztogram resze.
* A HU-arany instabil, ha a nevezo ~0 (|nevezo| < UNSTABLE_DEN_HU): az ertek NEM tekintheto megbizhatonak (jelolve).
  Fizikailag stabilabb: a vizre normalizalt csillapitasi arany (HU+1000)/(HU'+1000) — kulon, egyertelmuen jelolt mutato.
* AUC: trapezoidalis integral az ELERHETO energiapontokon (nincs interpolacio/extrapolacio); egyseg HU*keV, a tartomany kiirva.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

UNSTABLE_DEN_HU = 20.0  # |nevezo| e ala (HU) az arany "instabil" (nem megbizhato)
MIN_VOXELS = 100  # e ala a mutato "kevés voxel" jelolest kap
PARTIAL_FRACTION = 0.95  # a ROI ennyi alatti hanyada ervenyes a felhasznalt csatornakon -> reszleges
HU_UNIT = "HU"
SLOPE_UNIT = "HU/keV"
AUC_UNIT = "HU*keV"


@dataclass
class Metric:
    region: str  # regio-kulcs (vagy 'A - B' regio-osszehasonlitasnal)
    region_title: str
    name: str  # rovid azonosito, pl. 'slope_40_100'
    label: str  # emberi felirat
    formula: str  # pl. '(HU40 - HU100) / 60'
    energies: str  # pl. '40, 100'
    value: float
    unit: str
    n_voxels: int  # a mutatohoz felhasznalt kozos-ervenyes voxelek szama (regionkent)
    n_roi: int
    method: str = "ROI-mean based"
    flags: list[str] = field(default_factory=list)
    reliable: bool = True
    inputs: dict = field(default_factory=dict)  # pl. a felhasznalt ROI-atlagok (nyomonkovethetoseg)


def _pair_mean(vals: dict[str, np.ndarray], keys: list[str]):
    """A `keys` csatornak KOZOS-ervenyes voxelhalmazan az atlagok. -> (means list, n_common)"""
    stack = np.stack([np.asarray(vals[k], dtype=np.float64) for k in keys], axis=0)
    ok = np.isfinite(stack).all(axis=0)
    n = int(ok.sum())
    if n == 0:
        return [float("nan")] * len(keys), 0
    return [float(stack[i][ok].mean()) for i in range(len(keys))], n


def _base_flags(n: int, n_roi: int, extra: list[str] | None = None) -> list[str]:
    fl = list(extra or [])
    if n == 0:
        fl.append("NO_COMMON_VALID_VOXELS")
    else:
        if n < MIN_VOXELS:
            fl.append(f"FEW_VOXELS(n={n}<{MIN_VOXELS})")
        if n_roi and n / n_roi < PARTIAL_FRACTION:
            fl.append(f"PARTIAL_COVERAGE({100 * n / n_roi:.0f}% of ROI valid on the used channels)")
    return fl


def slope(h1: float, e1: float, h2: float, e2: float) -> float:
    """Spektralis meredekseg lambda = (HU(e1) - HU(e2)) / (e2 - e1), e1 < e2 [HU/keV]. Pozitiv, ha az alacsony energian nagyobb a HU
    (a jodos/nagy-Z szoveteknel a csillapitas az energiaval csokken)."""
    return (h1 - h2) / (e2 - e1)


def ratio(a: float, b: float, min_den: float = UNSTABLE_DEN_HU) -> tuple[float, bool]:
    """a/b; a masodik elem True, ha a nevezo instabil (|b| < min_den) vagy nem veges. Az ertek instabilnal is visszaadott (nem eldobva),
    de a hivo 'nem megbizhato'-nak jelolni koteles."""
    if not (np.isfinite(a) and np.isfinite(b)):
        return float("nan"), True
    if b == 0.0:
        return float("nan"), True
    return float(a / b), abs(b) < min_den


def auc_trapezoid(energies: list[float], values: list[float]) -> float:
    """Trapezoidalis integral az adott (rendezett, nem interpolalt) pontokon; egyseg: ertek*keV."""
    e = np.asarray(energies, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    if e.size < 2:
        return float("nan")
    order = np.argsort(e)
    e, v = e[order], v[order]
    return float(np.sum((e[1:] - e[:-1]) * (v[1:] + v[:-1]) / 2.0))


def roi_means(vox, keys: list[str] | None = None) -> dict:
    """Informacio: a regio kozos-ervenyes (a `keys` osszes csatornajan) atlagai energiankent. -> {key: mean}, n_common"""
    keys = keys or list(vox.keys)
    means, n = _pair_mean(vox.values, keys)
    return dict(zip(keys, means)), n


def pair_metrics(vox, region: str, region_title: str, k1: str, k2: str, e1: float, e2: float) -> list[Metric]:
    """Egy energia-par mutatoi (e1 < e2): meredekseg, HU-arany, relativ kulonbseg, csillapitasi arany, abszolut kulonbseg.
    A voxelhalmaz: a ket csatorna kozos-ervenyes voxelei a regioban."""
    (m1, m2), n = _pair_mean(vox.values, [k1, k2])
    n_roi = int(vox.n_roi)
    base = _base_flags(n, n_roi, vox.channel_flags([k1, k2]))
    E = f"{e1:g}, {e2:g}"
    ins = {f"mean_HU_{e1:g}": m1, f"mean_HU_{e2:g}": m2}
    out: list[Metric] = []

    def add(name, label, formula, value, unit, flags=None, unreliable=False):
        fl = base + list(flags or [])
        rel = (not unreliable) and np.isfinite(value) and n > 0
        out.append(
            Metric(
                region,
                region_title,
                name,
                label,
                formula,
                E,
                float(value),
                unit,
                n,
                n_roi,
                flags=fl,
                reliable=bool(rel),
                inputs=dict(ins),
            )
        )

    lam = slope(m1, e1, m2, e2) if n else float("nan")
    add(
        f"slope_{e1:g}_{e2:g}",
        f"Spectral slope {e1:g}-{e2:g} keV",
        f"(HU{e1:g} - HU{e2:g}) / {e2 - e1:g}",
        lam,
        SLOPE_UNIT,
    )
    add(
        f"diff_{e1:g}_{e2:g}",
        f"HU difference {e1:g}-{e2:g} keV",
        f"HU{e1:g} - HU{e2:g}",
        (m1 - m2) if n else float("nan"),
        HU_UNIT,
    )
    r, unstable = ratio(m1, m2) if n else (float("nan"), True)
    add(
        f"ratio_{e1:g}_{e2:g}",
        f"HU ratio {e1:g}/{e2:g}",
        f"HU{e1:g} / HU{e2:g}",
        r,
        "-",
        flags=[f"UNSTABLE_DENOMINATOR(|HU{e2:g}|={abs(m2):.1f}<{UNSTABLE_DEN_HU:g} HU)"]
        if unstable and np.isfinite(m2)
        else (["NOT_FINITE"] if unstable else []),
        unreliable=unstable,
    )
    rd, unstable2 = ratio(m1 - m2, m2) if n else (float("nan"), True)
    add(
        f"reldiff_{e1:g}_{e2:g}",
        f"Relative HU difference ({e1:g}-{e2:g})/{e2:g}",
        f"(HU{e1:g} - HU{e2:g}) / HU{e2:g}",
        rd,
        "-",
        flags=[f"UNSTABLE_DENOMINATOR(|HU{e2:g}|={abs(m2):.1f}<{UNSTABLE_DEN_HU:g} HU)"]
        if unstable2 and np.isfinite(m2)
        else (["NOT_FINITE"] if unstable2 else []),
        unreliable=unstable2,
    )
    ar, unst3 = ratio(m1 + 1000.0, m2 + 1000.0, 1.0) if n else (float("nan"), True)
    add(
        f"attratio_{e1:g}_{e2:g}",
        f"Attenuation ratio (HU+1000) {e1:g}/{e2:g}",
        f"(HU{e1:g} + 1000) / (HU{e2:g} + 1000)",
        ar,
        "-",
        flags=["water-normalised linear attenuation ratio (mu/mu_water)"],
        unreliable=unst3,
    )
    return out


def auc_metric(vox, region: str, region_title: str, keys: list[str], energies: list[float]) -> list[Metric]:
    """Energia-HU gorbe alatti terulet a felhasznalt (elerheto) energiakon, KOZOS-ervenyes voxelhalmazon."""
    means, n = _pair_mean(vox.values, keys)
    n_roi = int(vox.n_roi)
    fl = _base_flags(n, n_roi, vox.channel_flags(keys))
    if len(keys) < 2:
        fl.append("LESS_THAN_2_ENERGIES")
    order = np.argsort(energies)
    E = [float(energies[i]) for i in order]
    M = [means[i] for i in order]
    area = auc_trapezoid(E, M) if (n and len(keys) >= 2) else float("nan")
    span = E[-1] - E[0] if len(E) >= 2 else float("nan")
    rng = f"{E[0]:g}-{E[-1]:g} keV, {len(E)} points: {', '.join(f'{e:g}' for e in E)} (no interpolation)"
    ins = {f"mean_HU_{e:g}": m for e, m in zip(E, M)}
    out = [
        Metric(
            region,
            region_title,
            "auc",
            f"AUC of energy-HU curve ({E[0]:g}-{E[-1]:g} keV)",
            "trapezoid sum over available energies",
            rng,
            area,
            AUC_UNIT,
            n,
            n_roi,
            flags=fl,
            reliable=bool(np.isfinite(area) and n > 0),
            inputs=ins,
        )
    ]
    mean_h = area / span if (np.isfinite(area) and span and span > 0) else float("nan")
    out.append(
        Metric(
            region,
            region_title,
            "auc_mean",
            f"AUC / energy range = mean HU over {E[0]:g}-{E[-1]:g} keV",
            "AUC / (Emax - Emin)",
            rng,
            mean_h,
            HU_UNIT,
            n,
            n_roi,
            flags=list(fl),
            reliable=bool(np.isfinite(mean_h) and n > 0),
            inputs=dict(ins),
        )
    )
    return out


def region_comparison(
    vox_a,
    vox_b,
    ra: str,
    rb: str,
    ta: str,
    tb: str,
    keys: list[str],
    energies: list[float],
    slope_pairs: list[tuple[str, str, float, float]],
) -> list[Metric]:
    """A regio ( A ) es B osszehasonlitasa. Minden regio a SAJAT kozos-ervenyes halmazan (a felhasznalt csatornakra) -> az ertek
    ket kulonbozo voxelhalmaz atlaga; ez a jelolesben szerepel. Energiankent: kulonbseg A-B, arany A/B (instabil nevezo jelolve);
    meredekseg-kulonbseg lambda_A - lambda_B az adott parokra."""
    out: list[Metric] = []
    region = f"{ra} - {rb}"
    title = f"{ta}  vs  {tb}"
    order = sorted(zip(keys, energies), key=lambda t: t[1])
    ks = [k for k, _ in order]
    # minden regio a SAJAT kozos-ervenyes halmazan (a felhasznalt osszes csatornara) — megegyezik a gorbe-nezet 'common-valid ROI'-javal
    ma_all, na = _pair_mean(vox_a.values, ks)
    mb_all, nb = _pair_mean(vox_b.values, ks)
    nroi = min(int(vox_a.n_roi), int(vox_b.n_roi))
    for i, (k, e) in enumerate(order):
        ma, mb = ma_all[i], mb_all[i]
        fl = _base_flags(min(na, nb), nroi, vox_a.channel_flags(ks))
        fl.append(f"DIFFERENT_VOXEL_SETS(n_A={na}, n_B={nb})")
        ins = {"mean_A": ma, "mean_B": mb}
        d = ma - mb if (na and nb) else float("nan")
        out.append(
            Metric(
                region,
                title,
                f"regdiff_{e:g}",
                f"HU difference A-B at {e:g} keV",
                f"HU_A({e:g}) - HU_B({e:g})",
                f"{e:g}",
                d,
                HU_UNIT,
                min(na, nb),
                nroi,
                flags=fl,
                reliable=bool(np.isfinite(d)),
                inputs=ins,
            )
        )
        r, unst = ratio(ma, mb) if (na and nb) else (float("nan"), True)
        fl2 = list(fl)
        if unst and np.isfinite(mb):
            fl2.append(f"UNSTABLE_DENOMINATOR(|HU_B|={abs(mb):.1f}<{UNSTABLE_DEN_HU:g} HU)")
        out.append(
            Metric(
                region,
                title,
                f"regratio_{e:g}",
                f"HU ratio A/B at {e:g} keV",
                f"HU_A({e:g}) / HU_B({e:g})",
                f"{e:g}",
                r,
                "-",
                min(na, nb),
                nroi,
                flags=fl2,
                reliable=bool(np.isfinite(r) and not unst),
                inputs=ins,
            )
        )
    for k1, k2, e1, e2 in slope_pairs:
        (a1, a2), na = _pair_mean(vox_a.values, [k1, k2])
        (b1, b2), nb = _pair_mean(vox_b.values, [k1, k2])
        la = slope(a1, e1, a2, e2) if na else float("nan")
        lb = slope(b1, e1, b2, e2) if nb else float("nan")
        fl = _base_flags(min(na, nb), min(int(vox_a.n_roi), int(vox_b.n_roi)), vox_a.channel_flags([k1, k2]))
        fl.append(f"DIFFERENT_VOXEL_SETS(n_A={na}, n_B={nb})")
        d = la - lb
        out.append(
            Metric(
                region,
                title,
                f"slopediff_{e1:g}_{e2:g}",
                f"Slope difference A-B ({e1:g}-{e2:g} keV)",
                f"lambda_A - lambda_B, lambda=(HU{e1:g}-HU{e2:g})/{e2 - e1:g}",
                f"{e1:g}, {e2:g}",
                d,
                SLOPE_UNIT,
                min(na, nb),
                min(int(vox_a.n_roi), int(vox_b.n_roi)),
                flags=fl,
                reliable=bool(np.isfinite(d)),
                inputs={"lambda_A": la, "lambda_B": lb},
            )
        )
    return out
