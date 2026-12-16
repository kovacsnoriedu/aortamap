"""Parametrikus spektralis terkepek (jod-overlay, spektralis meredekseg, energia-kulonbseg) + regionkenti statisztika.
Qt-mentes, szintetikus es valos adattal tesztelheto.

Geometria: a bemeneti csatornak MAR ugyanazon az app-racson vannak (azonos [z,y,x] index = azonos fizikai LPS pozicio, lasd
spectral_view.GEOMETRY_NOTE); a terkep voxelenkenti, nincs ujabb resampling. Egy voxel terkepertek-e CSAK akkor ervenyes, ha
MINDEN felhasznalt csatornan ervenyes (valid==1 es veges) — kulonben NaN (nem 0!).

Mertekegysegek:
* slope  : (HU_low - HU_high) / (E_high - E_low)   [HU/keV]
* diff   : HU_a - HU_b                             [HU]
* iodine : a DICOM-ban deklaralt egyseg HU ([hnsf'U], RWVM = Rescale, egyszer alkalmazva), de JODNAK TULAJDONITHATO HU-EGYENERTEK
           ("iHU"): NEM szoveti HU es NEM jodkoncentracio (mg/mL). A skala csatornaspecifikus.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

import spectral_roi as SR

PERCENTILES = (5, 25, 50, 75, 95)
IODINE_UNIT = "iHU"
IODINE_UNIT_LONG = "iodine-attributable HU-equivalent (DICOM unit: HU; NOT tissue HU, NOT mg/mL)"


@dataclass
class MapSpec:
    kind: str  # 'iodine' | 'slope' | 'diff'
    keys: tuple[str, ...]  # felhasznalt csatornak
    energies: tuple[float, ...]
    unit: str
    title: str
    formula: str
    note: str = ""

    @property
    def id(self) -> str:
        if self.kind == "iodine":
            return "iodine"
        e = "_".join(f"{x:g}" for x in self.energies)
        return f"{self.kind}_{e}"


def iodine_key(spec) -> str | None:
    for k, c in spec.channels.items():
        if c.kind == "iodine":
            return k
    return None


def make_slope_spec(spec, e_low: float, e_high: float) -> MapSpec:
    key_of = {e: k for e, k in SR.mono_channels(spec)}
    if e_low >= e_high or e_low not in key_of or e_high not in key_of:
        raise ValueError(f"nem elerheto energiapar: {e_low}-{e_high}")
    return MapSpec(
        "slope",
        (key_of[e_low], key_of[e_high]),
        (e_low, e_high),
        "HU/keV",
        f"Spectral slope {e_low:g}-{e_high:g} keV",
        f"(HU{e_low:g} - HU{e_high:g}) / {e_high - e_low:g}",
        "voxelwise; valid only where BOTH energies are valid",
    )


def make_diff_spec(spec, e_a: float, e_b: float) -> MapSpec:
    key_of = {e: k for e, k in SR.mono_channels(spec)}
    if e_a == e_b or e_a not in key_of or e_b not in key_of:
        raise ValueError(f"nem elerheto energiapar: {e_a}-{e_b}")
    return MapSpec(
        "diff",
        (key_of[e_a], key_of[e_b]),
        (e_a, e_b),
        "HU",
        f"Energy difference {e_a:g} - {e_b:g} keV",
        f"HU{e_a:g} - HU{e_b:g}",
        "voxelwise; valid only where BOTH energies are valid",
    )


def make_iodine_spec(spec) -> MapSpec | None:
    k = iodine_key(spec)
    if k is None:
        return None
    return MapSpec(
        "iodine", (k,), (), IODINE_UNIT, "Iodine map", "IODINE (DICOM series, RWVM applied once)", IODINE_UNIT_LONG
    )


def _valid_values(spec, key: str, z: int):
    raw, inv = spec.raw_slice(key, z)  # inv: valid==0 VAGY nem veges
    return raw.astype(np.float32), ~inv


def compute_slice(spec, ms: MapSpec, z: int) -> np.ndarray:
    """[H,W] float32 terkep a z. szeleten; NaN ahol bármely felhasznalt csatorna ervenytelen."""
    if ms.kind == "iodine":
        v, ok = _valid_values(spec, ms.keys[0], z)
        return np.where(ok, v, np.nan).astype(np.float32)
    (v1, ok1), (v2, ok2) = _valid_values(spec, ms.keys[0], z), _valid_values(spec, ms.keys[1], z)
    ok = ok1 & ok2
    if ms.kind == "slope":
        e1, e2 = ms.energies
        out = (v1 - v2) / np.float32(e2 - e1)
    elif ms.kind == "diff":
        out = v1 - v2
    else:
        raise ValueError(ms.kind)
    return np.where(ok, out, np.nan).astype(np.float32)


def invalid_union(spec, ms: MapSpec, z: int) -> np.ndarray:
    """Azok a pixelek, ahol a terkep NEM szamolhato (barmely felhasznalt csatorna ervenytelen)."""
    inv = None
    for k in ms.keys:
        _, ok = _valid_values(spec, k, z)
        inv = ~ok if inv is None else (inv | ~ok)
    return inv


def apply_roi(values: np.ndarray, label_slice: np.ndarray, region: str | None) -> np.ndarray:
    """Csak a kivalasztott ROI-n belul marad ertek (kulonben NaN). region None -> valtozatlan."""
    if region is None:
        return values
    m = SR.region_mask(label_slice, region)
    return np.where(m, values, np.nan).astype(np.float32)


def auto_range(
    values: np.ndarray, symmetric: bool = False, lo_p: float = 2.0, hi_p: float = 98.0
) -> tuple[float, float]:
    v = values[np.isfinite(values)]
    if v.size == 0:
        return (0.0, 1.0)
    lo, hi = np.percentile(v, [lo_p, hi_p])
    if symmetric:
        m = max(abs(lo), abs(hi)) or 1.0
        return (-float(m), float(m))
    if hi <= lo:
        hi = lo + 1.0
    return float(lo), float(hi)


def overlay_rgb(
    bg_rgb: np.ndarray,
    values: np.ndarray,
    vmin: float,
    vmax: float,
    cmap: str,
    alpha: float,
    invalid: np.ndarray | None = None,
) -> np.ndarray:
    """Szinezett overlay az anatomiai hatterkepen: ervenyes (veges) pixel: (1-a)*bg + a*cmap((v-vmin)/(vmax-vmin)); NaN pixel: bg;
    `invalid` (a terkep nem szamolhato): jelolt (sraffozott) szinezes — nem lehet osszetevesztani a 0 ertekkel."""
    from matplotlib import colormaps
    from spectral_view import paint_invalid

    cm = colormaps[cmap]
    rng = (vmax - vmin) if vmax > vmin else 1.0
    t = np.clip((np.nan_to_num(values, nan=vmin) - vmin) / rng, 0.0, 1.0)
    col = cm(t)[..., :3].astype(np.float32)
    ok = np.isfinite(values)
    a = float(np.clip(alpha, 0.0, 1.0))
    out = bg_rgb.astype(np.float32).copy()
    out[ok] = (1.0 - a) * out[ok] + a * col[ok]
    if invalid is not None and invalid.any():
        out = paint_invalid(out, invalid & ~ok)
    return out


@dataclass
class MapStat:
    region: str
    region_title: str
    map_id: str
    map_title: str
    unit: str
    n_roi: int = 0
    n_valid: int = 0
    coverage: float = float("nan")
    mean: float = float("nan")
    sd: float = float("nan")
    minimum: float = float("nan")
    maximum: float = float("nan")
    pct: dict = field(default_factory=dict)  # {5:.., 25:.., 50:.., 75:.., 95:..}
    iqr: float = float("nan")
    flags: list[str] = field(default_factory=list)


def summarize(values: np.ndarray) -> dict:
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    out = dict(
        n=int(v.size),
        mean=float("nan"),
        sd=float("nan"),
        minimum=float("nan"),
        maximum=float("nan"),
        pct={},
        iqr=float("nan"),
    )
    if v.size == 0:
        return out
    out["mean"] = float(v.mean())
    out["sd"] = float(v.std(ddof=1)) if v.size > 1 else float("nan")
    out["minimum"], out["maximum"] = float(v.min()), float(v.max())
    ps = np.percentile(v, PERCENTILES)
    out["pct"] = {p: float(x) for p, x in zip(PERCENTILES, ps)}
    out["iqr"] = float(out["pct"][75] - out["pct"][25])
    return out


def region_stats(
    label: np.ndarray,
    spec,
    maps: list[MapSpec],
    regions: list[str],
    scope: str,
    slice_index: int | None = None,
    z_range: tuple[int, int] | None = None,
) -> list[MapStat]:
    """Regionkenti, voxelenkenti terkep-statisztika (mean/SD/median/IQR/p5/p95/min/max). A statisztika a VOXEL-ERTEKEKRE
    vonatkozik (nem ROI-atlagbol szamolt)."""
    Z = label.shape[0]
    zs = (
        [int(slice_index)]
        if scope == "slice"
        else list(range(max(0, int((z_range or (0, Z - 1))[0])), min(Z - 1, int((z_range or (0, Z - 1))[1])) + 1))
    )
    out: list[MapStat] = []
    acc = {(m.id, r): [] for m in maps for r in regions}
    nroi = {r: 0 for r in regions}
    for z in zs:
        lab = label[z]
        masks = {r: SR.region_mask(lab, r) for r in regions}
        if not any(mk.any() for mk in masks.values()):
            continue
        for r in regions:
            nroi[r] += int(masks[r].sum())
        for m in maps:
            vals = compute_slice(spec, m, z)
            for r in regions:
                if masks[r].any():
                    acc[(m.id, r)].append(vals[masks[r]])
    al = SR.alignment_warning(spec)
    for m in maps:
        for r in regions:
            parts = acc[(m.id, r)]
            allv = np.concatenate(parts) if parts else np.empty(0, np.float32)
            s = summarize(allv)
            st = MapStat(
                r,
                SR.REGION_DEFS[r]["title"],
                m.id,
                m.title,
                m.unit,
                n_roi=nroi[r],
                n_valid=s["n"],
                coverage=(s["n"] / nroi[r]) if nroi[r] else float("nan"),
                mean=s["mean"],
                sd=s["sd"],
                minimum=s["minimum"],
                maximum=s["maximum"],
                pct=s["pct"],
                iqr=s["iqr"],
            )
            if nroi[r] and st.coverage < SR.PARTIAL_COVERAGE:
                st.flags.append(f"PARTIAL_COVERAGE({100 * st.coverage:.0f}% of the ROI valid for this map)")
            if s["n"] == 0:
                st.flags.append("NO_VALID_VOXELS")
            if m.kind == "iodine":
                st.flags.append("UNIT: iodine-attributable HU-equivalent (iHU), not tissue HU, not mg/mL")
            if any(k.endswith("_conv") for k in m.keys):
                st.flags.append("SEPARATE_CONVENTIONAL_SERIES_CHANNEL")
            if r in ("wall_thrombus", "total") and al:
                st.flags.append("ALIGNMENT_UNCERTAINTY(case-level)")
            out.append(st)
    return out


def iodine_metadata(spec) -> dict:
    """A jodterkep egysegere/RWVM-je a manifestbol (a DICOM-bol kinyert tenyek) + a kovetkeztetes bizonytalansaga."""
    k = iodine_key(spec)
    if k is None:
        return {}
    ch = (spec.manifest.get("channels") or {}).get(k, {})
    it = ch.get("intensity_transform") or {}
    rw = it.get("RealWorldValueMapping") or {}
    rel = ch.get("iodine_relation") or {}
    explanation = str(rw.get("LUTExplanation", ""))
    out = {
        "channel": k,
        "dicom_unit": rw.get("unit_meaning"),
        "ucum": rw.get("unit_code"),
        "LUTLabel": rw.get("LUTLabel"),
        "LUTExplanation": explanation,
        "rwvm_slope": rw.get("slope"),
        "rwvm_intercept": rw.get("intercept"),
        "rwvm_equals_rescale_applied_once": bool(it.get("rwvm_equals_rescale_not_applied_twice", False)),
        "rescale_type": it.get("RescaleType"),
        "series_type_evidence": ch.get("classification_certainty"),
        "empirical_relation": rel.get("interpretation"),
        "empirical_reference_keV": rel.get("implied_reference_keV_slope1"),
    }
    amb = []
    if explanation and "iodine" not in explanation.lower():
        amb.append(
            f"DICOM RWVM LUTExplanation = '{explanation}' (does not name iodine) while the series is described as an iodine map; "
            "the iodine-attributable interpretation rests on the series description and the empirical relation IODINE ~ a*(VMI(E*) - VNC)"
        )
    out["ambiguities"] = amb
    return out


def export_stats_csv(
    stats: list[MapStat],
    maps: list[MapSpec],
    spec,
    case: str,
    scope: str,
    slice_range: tuple[int, int],
    path,
    extra: dict | None = None,
) -> None:
    """Terkep-statisztika CSV: '#'-metaadat (anonimizalt azonosito, terkep-definiciok, egyseg, ROI-definicio, parameterek) + tablazat."""
    import csv

    ij = iodine_metadata(spec) if any(m.kind == "iodine" for m in maps) else {}
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        meta = [
            ("case_id_anonymized", SR.anon_case_id(case)),
            ("scope", scope),
            ("slice_range", f"{slice_range[0]}-{slice_range[1]}"),
            (
                "method",
                "voxelwise statistics of the map values inside each region (valid voxels only); NOT computed from ROI means",
            ),
            (
                "region_definition",
                "label 1 = lumen; label 2 = wall + thrombus TOGETHER (not pure vessel wall); total = label 1+2",
            ),
            (
                "validity",
                "a map voxel is valid only if ALL used channels are valid (padding/partial coverage excluded); invalid = NaN",
            ),
        ]
        for m in maps:
            meta.append(
                (
                    f"map[{m.id}]",
                    f"{m.title} | formula: {m.formula} | channels: {', '.join(m.keys)} | unit: {m.unit} | {m.note}",
                )
            )
        if ij:
            meta.append(
                (
                    "iodine_unit",
                    f"{IODINE_UNIT_LONG}; DICOM unit {ij.get('dicom_unit')} ({ij.get('ucum')}), RWVM slope {ij.get('rwvm_slope')} "
                    f"intercept {ij.get('rwvm_intercept')}, applied once: {ij.get('rwvm_equals_rescale_applied_once')}",
                )
            )
            for a in ij.get("ambiguities", []):
                meta.append(("iodine_metadata_ambiguity", a))
        al = SR.alignment_warning(spec)
        if al:
            meta.append(("alignment_caveat", al))
        for k, v in (extra or {}).items():
            meta.append((k, v))
        for k, v in meta:
            w.writerow([f"# {k}", v])
        w.writerow(
            [
                "region",
                "region_title",
                "map",
                "map_title",
                "unit",
                "n_roi",
                "n_valid",
                "coverage",
                "mean",
                "sd",
                "median",
                "p5",
                "p25",
                "p75",
                "p95",
                "iqr",
                "min",
                "max",
                "flags",
            ]
        )
        g = lambda x: "" if (x is None or not np.isfinite(x)) else f"{x:.6g}"
        for s_ in stats:
            w.writerow(
                [
                    s_.region,
                    s_.region_title,
                    s_.map_id,
                    s_.map_title,
                    s_.unit,
                    s_.n_roi,
                    s_.n_valid,
                    g(s_.coverage),
                    g(s_.mean),
                    g(s_.sd),
                    g(s_.pct.get(50)),
                    g(s_.pct.get(5)),
                    g(s_.pct.get(25)),
                    g(s_.pct.get(75)),
                    g(s_.pct.get(95)),
                    g(s_.iqr),
                    g(s_.minimum),
                    g(s_.maximum),
                    " | ".join(s_.flags),
                ]
            )
