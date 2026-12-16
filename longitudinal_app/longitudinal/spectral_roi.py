"""Spektralis ROI-elemzes: egy szegmentacios regio atlag-HU-ja a monoenergetikus (VMI) rekonstrukciokon.

Torch- es Qt-mentes szamitasi modul (a GUI csak valaszt es megjelenit). Bemenet: a megjelenitett cimke-terfogat [Z,H,W]
(a ScanPanel.label), a SpectralSet (spectral.py) es a kivalasztott regio/szeletek. NEM modosit semmit, nem interpolal.

Modszertan:
* A spektralis csatornak ugyanazon az app-racson vannak, mint a szegmentacio -> ugyanaz a (voxelenkenti) maszk.
* Egy voxel csak akkor szamit, ha az adott csatornan ervenyes (valid==1 es veges); a padding miatt ervenytelen voxelek kimaradnak.
* "sajat-ervenyes" ROI: csatornankent a ROI ∩ ervenyes. "kozos-ervenyes" ROI: azok a voxelek, amelyek MINDEN osszehasonlitott
  csatornan ervenyesek -> a keV-ek kozotti objektiv osszehasonlitas ezen tortenik (azonos voxelhalmaz).
* Atlag = voxelek aritmetikai atlaga; SD = voxelek kozotti szoras (ddof=1) — a ROI heterogenitasa, NEM a meres bizonytalansaga.
* Csak a ténylegesen letezo VMI-csatornak (kind == 'hu', ismert keV). Jod-terkep, VNC, MAT_REMOVED NEM monoenergetikus -> kimarad.
* Hianyzo energiat nem interpolalunk.
"""

from __future__ import annotations

import csv
import hashlib
import re
from dataclasses import dataclass, field

import numpy as np

PARTIAL_COVERAGE = 0.95  # ROI-lefedettseg e ala -> figyelmeztetes
SD_DDOF = 1

# regio-definiciok: a ScanPanel.label (Stage 2 cimke-konvencio): 0=hatter, 1=lumen, 2=wall+thrombus (NEM kulon annotalt)
REGION_DEFS = {
    "lumen": dict(title="Lumen (label 1)", values=(1,), note="Szegmentalt lumen (kontrasztanyaggal telt ut)."),
    "wall_thrombus": dict(
        title="Wall + thrombus (label 2, egyutt)",
        values=(2,),
        note="A teljes falregio: erfal ES thrombus egyutt (nincsenek kulon annotalva) -> NEM tiszta erfal.",
    ),
    "total": dict(
        title="Total vessel (label 1+2)", values=(1, 2), note="Lumen + wall/thrombus egyutt (kulso kontur belseje)."
    ),
}


def anon_case_id(case: str) -> str:
    """Anonimizalt vizsgalati azonosito exportokhoz: 'P10' -> 'P10' (a nev nem kerul kiirasra);
    ha nincs szamozott prefix: 'CASE_<sha1[:8]>'. Determinisztikus."""
    m = re.match(r"^([A-Za-z]{2,6}_\d+)", case or "")
    if m:
        return m.group(1)
    return "CASE_" + hashlib.sha1((case or "").encode("utf-8")).hexdigest()[:8]


def region_mask(label: np.ndarray, region: str) -> np.ndarray:
    return np.isin(label, REGION_DEFS[region]["values"])


def available_regions(label: np.ndarray) -> list[str]:
    """Csak azok a regiok, amelyek legalabb egy voxelt tartalmaznak az aktualis maszkban."""
    return [k for k in REGION_DEFS if region_mask(label, k).any()]


def mono_channels(spec) -> list[tuple[float, str]]:
    """[(keV, csatornakulcs)] keV szerint novekvo; csak VMI (kind=='hu', ismert energia)."""
    out = [(c.energy_keV, k) for k, c in spec.channels.items() if c.kind == "hu" and c.energy_keV is not None]
    return sorted(out)


def non_mono_channels(spec) -> list[str]:
    return [c.label for k, c in spec.channels.items() if not (c.kind == "hu" and c.energy_keV is not None)]


@dataclass
class ChannelStat:
    key: str
    label: str
    energy_keV: float
    n_roi: int = 0  # ROI voxelek (a teljes kivalasztott szakaszon)
    n_valid: int = 0  # ebbol ervenyes ezen a csatornan
    coverage: float = float("nan")
    mean: float = float("nan")
    sd: float = float("nan")
    n_common: int = 0  # kozos-ervenyes voxelek szama (minden csatornan ervenyes)
    mean_common: float = float("nan")
    sd_common: float = float("nan")
    slices_with_roi: int = 0
    slices_with_data: int = 0
    warn: list[str] = field(default_factory=list)


@dataclass
class RoiResult:
    case: str
    region: str
    region_title: str
    region_note: str
    scope: str  # 'slice' | 'segment'
    slice_range: tuple[int, int]
    mask_name: str
    mask_is_manual: bool
    stats: list[ChannelStat]
    n_roi: int
    n_common: int
    warnings: list[str]
    excluded_channels: list[str]


def _stats(v: np.ndarray) -> tuple[float, float]:
    if v.size == 0:
        return float("nan"), float("nan")
    return float(v.mean(dtype=np.float64)), (
        float(v.std(dtype=np.float64, ddof=SD_DDOF)) if v.size > SD_DDOF else float("nan")
    )


def alignment_warning(spec) -> str | None:
    """A manifest anatomiai illeszkedesi jelzese (pl. P08 ~0.2 mm); None ha nincs flag."""
    a = ((spec.manifest.get("registration_qc") or {}).get("anatomical_alignment")) or {}
    if a.get("flag_anatomical_offset"):
        mm = a.get("max_global_shift_vs_anatomical_mm")
        return (
            f"Illeszkedesi bizonytalansag: a spektralis csatornak ~{mm:.2f} mm-es (~{mm / 0.46875:.1f} app-px) allando eltolast mutatnak az anatomiai CT-hez "
            "(ahol a szegmentacio keszult); NEM korrigalt. A vekony falregio (es a lumen szele) ROI-atlaga ezzel torzulhat; az illeszkedes nem teljesen validalt."
            if mm is not None
            else "Illeszkedesi bizonytalansag jelezve a manifestben (nem korrigalt)."
        )
    return None


def analyze(
    label: np.ndarray,
    spec,
    region: str,
    scope: str,
    slice_index: int | None = None,
    z_range: tuple[int, int] | None = None,
    keys: list[str] | None = None,
    mask_name: str = "",
    mask_is_manual: bool = False,
) -> RoiResult:
    """Szeletenkent (mmap-barat) szamol. scope='slice' -> [slice_index]; 'segment' -> z_range (inkluziv), alap: az osszes szelet."""
    if region not in REGION_DEFS:
        raise ValueError(f"ismeretlen regio: {region}")
    Z = label.shape[0]
    if scope == "slice":
        if slice_index is None:
            raise ValueError("slice_index kell")
        zs = [int(slice_index)]
    elif scope == "segment":
        lo, hi = z_range if z_range is not None else (0, Z - 1)
        zs = list(range(max(0, int(lo)), min(Z - 1, int(hi)) + 1))
    else:
        raise ValueError(f"ismeretlen scope: {scope}")

    chans = [(e, k) for e, k in mono_channels(spec) if keys is None or k in keys]
    excl = non_mono_channels(spec)
    stats = [ChannelStat(k, spec.channels[k].label, e) for e, k in chans]
    own: dict[str, list[np.ndarray]] = {k: [] for _, k in chans}
    com: dict[str, list[np.ndarray]] = {k: [] for _, k in chans}
    n_roi = n_common = 0
    for z in zs:
        roi = region_mask(label[z], region)
        nz = int(roi.sum())
        if nz == 0:
            continue
        n_roi += nz
        vals, oks = {}, {}
        for _, k in chans:
            c = spec.channels[k]
            x = np.asarray(c.vol[z], dtype=np.float32)
            ok = roi & (np.asarray(c.valid[z]) != 0) & np.isfinite(x)
            vals[k], oks[k] = x, ok
        common = roi.copy()
        for _, k in chans:
            common &= oks[k]
        n_common += int(common.sum())
        for st in stats:
            st.n_roi += nz
            st.slices_with_roi += 1
            ok = oks[st.key]
            nv = int(ok.sum())
            st.n_valid += nv
            if nv:
                st.slices_with_data += 1
                own[st.key].append(vals[st.key][ok])
            if common.any():
                com[st.key].append(vals[st.key][common])
    warnings: list[str] = []
    for st in stats:
        a = np.concatenate(own[st.key]) if own[st.key] else np.empty(0, np.float32)
        b = np.concatenate(com[st.key]) if com[st.key] else np.empty(0, np.float32)
        st.mean, st.sd = _stats(a)
        st.mean_common, st.sd_common = _stats(b)
        st.n_common = int(b.size)
        st.coverage = st.n_valid / st.n_roi if st.n_roi else float("nan")
        if st.n_roi and st.n_valid == 0:
            st.warn.append("nincs ervenyes voxel a ROI-ban (a csatorna ezt a teruletet nem fedi)")
        elif st.n_roi and st.coverage < PARTIAL_COVERAGE:
            st.warn.append(
                f"RESZLEGES lefedettseg: a ROI {100 * st.coverage:.0f}%-a ervenyes ({st.slices_with_data}/{st.slices_with_roi} szeleten van adat)"
            )
        if st.n_valid and st.n_common and st.n_common < 0.95 * st.n_valid:
            st.warn.append(
                "az atlag a sajat-ervenyes ROI-n mas voxelhalmazon alapul, mint a kozos ROI -> keV-ek kozott csak a kozos-ervenyes ertek hasonlithato"
            )
    reg = REGION_DEFS[region]
    if n_roi == 0:
        warnings.append("A kivalasztott regio ures a vizsgalt szeleten/szakaszon.")
    elif len(chans) == 0:
        warnings.append("Nincs monoenergetikus (VMI) csatorna ehhez az esethez.")
    elif n_common == 0:
        warnings.append("Nincs olyan voxel, amely MINDEN csatornan ervenyes -> nincs kozos-ervenyes osszehasonlitas.")
    else:
        part = [st for st in stats if st.warn and st.n_roi]
        for st in part:
            if st.coverage < PARTIAL_COVERAGE:
                warnings.append(f"{st.label}: {st.warn[0]}")
        if n_common < 0.95 * n_roi:
            warnings.append(
                f"A kozos-ervenyes ROI a regio {100 * n_common / n_roi:.0f}%-a ({n_common}/{n_roi} voxel): a gorbe nem a teljes regiot jellemzi."
            )
    if region == "wall_thrombus":
        warnings.append(reg["note"])
    al = alignment_warning(spec)
    if al:
        warnings.append(al)
    return RoiResult(
        case=getattr(spec, "case", ""),
        region=region,
        region_title=reg["title"],
        region_note=reg["note"],
        scope=scope,
        slice_range=(zs[0], zs[-1]) if zs else (0, -1),
        mask_name=mask_name,
        mask_is_manual=bool(mask_is_manual),
        stats=stats,
        n_roi=n_roi,
        n_common=n_common,
        warnings=warnings,
        excluded_channels=excl,
    )


@dataclass
class MultiRoiResult:
    """Tobb regio ugyanazon szeleteken/szakaszon. A kozos-ervenyes voxelhalmaz REGIONKENT kepzodik (a csatornak kozott azonos
    voxelek a regionen belul); mivel az ervenyesseg voxelenkenti, a 'total' kozos halmaza = lumen U wall_thrombus kozos halmaza."""

    results: list[RoiResult]
    warnings: list[str]

    @property
    def case(self):
        return self.results[0].case if self.results else ""

    @property
    def scope(self):
        return self.results[0].scope if self.results else ""

    @property
    def slice_range(self):
        return self.results[0].slice_range if self.results else (0, -1)

    @property
    def mask_name(self):
        return self.results[0].mask_name if self.results else ""

    @property
    def mask_is_manual(self):
        return self.results[0].mask_is_manual if self.results else False

    @property
    def excluded_channels(self):
        return self.results[0].excluded_channels if self.results else []


def analyze_multi(
    label: np.ndarray,
    spec,
    regions: list[str],
    scope: str,
    slice_index: int | None = None,
    z_range: tuple[int, int] | None = None,
    keys: list[str] | None = None,
    mask_name: str = "",
    mask_is_manual: bool = False,
) -> MultiRoiResult:
    if not regions:
        raise ValueError("legalabb egy regio kell")
    res = [analyze(label, spec, r, scope, slice_index, z_range, keys, mask_name, mask_is_manual) for r in regions]
    al = alignment_warning(spec)
    warns: list[str] = []
    for r in res:
        for w in r.warnings:
            w2 = w if (w == al or w == r.region_note) else f"[{r.region_title}] {w}"
            if w2 not in warns:
                warns.append(w2)
    return MultiRoiResult(res, warns)


@dataclass
class RoiVoxels:
    """Egy regio ROI-voxelei csatornankent (NaN = ervenytelen az adott csatornan) — a mutatok es eloszlasok nyers bemenete."""

    region: str
    keys: list[str]
    energies: dict[str, float]
    values: dict[str, np.ndarray]
    n_roi: int
    z: np.ndarray
    flags: dict[str, list[str]] = field(default_factory=dict)

    def channel_flags(self, keys: list[str]) -> list[str]:
        out: list[str] = []
        for k in keys:
            for f in self.flags.get(k, []):
                if f not in out:
                    out.append(f)
        return out


def _channel_flags(spec, key: str) -> list[str]:
    ch = spec.channels[key]
    fl: list[str] = []
    if key.endswith("_conv"):
        fl.append(
            f"SEPARATE_CONVENTIONAL_SERIES({ch.label}): reconstruction chain may differ from the other VMI energies"
        )
    if ch.valid_fraction is not None and ch.valid_fraction < PARTIAL_COVERAGE:
        fl.append(f"PARTIAL_CHANNEL_COVERAGE({ch.label}: {100 * ch.valid_fraction:.0f}% of the app grid)")
    return fl


def collect_voxels(
    label: np.ndarray,
    spec,
    region: str,
    scope: str,
    slice_index: int | None = None,
    z_range: tuple[int, int] | None = None,
    keys: list[str] | None = None,
) -> RoiVoxels:
    """A regio ROI-voxeleinek ertekei (float32, NaN=ervenytelen) a kivalasztott VMI-csatornakon. Ugyanaz a szeletvalasztas,
    mint az `analyze`-ban; csatorna-ertekek NEM modosulnak (nincs interpolacio)."""
    Z = label.shape[0]
    if scope == "slice":
        zs = [int(slice_index)]
    else:
        lo, hi = z_range if z_range is not None else (0, Z - 1)
        zs = list(range(max(0, int(lo)), min(Z - 1, int(hi)) + 1))
    chans = [(e, k) for e, k in mono_channels(spec) if keys is None or k in keys]
    parts: dict[str, list[np.ndarray]] = {k: [] for _, k in chans}
    zl: list[np.ndarray] = []
    n_roi = 0
    for z in zs:
        roi = region_mask(label[z], region)
        nz = int(roi.sum())
        if nz == 0:
            continue
        n_roi += nz
        zl.append(np.full(nz, z, dtype=np.int32))
        for _, k in chans:
            c = spec.channels[k]
            x = np.asarray(c.vol[z], dtype=np.float32)[roi]
            ok = (np.asarray(c.valid[z])[roi] != 0) & np.isfinite(x)
            parts[k].append(np.where(ok, x, np.nan).astype(np.float32))
    vals = {k: (np.concatenate(v) if v else np.empty(0, np.float32)) for k, v in parts.items()}
    return RoiVoxels(
        region=region,
        keys=[k for _, k in chans],
        energies={k: float(e) for e, k in chans},
        values=vals,
        n_roi=n_roi,
        z=(np.concatenate(zl) if zl else np.empty(0, np.int32)),
        flags={k: _channel_flags(spec, k) for _, k in chans},
    )


@dataclass
class MetricsResult:
    case: str
    scope: str
    slice_range: tuple[int, int]
    mask_name: str
    metrics: list  # list[spectral_metrics.Metric]
    pairs: list[tuple[float, float]]
    ratio_pair: tuple[float, float] | None
    auc_energies: list[float]
    caveats: list[str]
    excluded_channels: list[str]


def default_pairs(energies: list[float]) -> list[tuple[float, float]]:
    """Alap energia-parok: legalacsonyabb-70 es legalacsonyabb-100 (ha elerheto); kulonben a legalacsonyabb-legmagasabb."""
    es = sorted(energies)
    if len(es) < 2:
        return []
    low = es[0]
    out = []
    for hi in (70.0, 100.0):
        if hi in es and low < hi:
            out.append((low, hi))
    if not out:
        out.append((es[0], es[-1]))
    return out


def compute_metrics(
    label: np.ndarray,
    spec,
    regions: list[str],
    scope: str,
    slice_index: int | None = None,
    z_range: tuple[int, int] | None = None,
    pairs: list[tuple[float, float]] | None = None,
    ratio_pair: tuple[float, float] | None = None,
    auc_keys: list[str] | None = None,
    compare: tuple[str, str] | None = None,
    mask_name: str = "",
    vox_cache: dict | None = None,
) -> MetricsResult:
    """Spektralis mutatok regionkent (+ A-B regio-osszehasonlitas). Mutatok: meredekseg, kulonbseg, HU-arany (instabilitas-jelolessel),
    csillapitasi arany, AUC, regio-kulonbsegek. A metodus minden sorban jelolt (lasd spectral_metrics)."""
    import spectral_metrics as SM

    mono = mono_channels(spec)  # [(E, key)]
    key_of = {e: k for e, k in mono}
    energies = [e for e, _ in mono]
    pairs = [
        p
        for p in (pairs if pairs is not None else default_pairs(energies))
        if p[0] in key_of and p[1] in key_of and p[0] < p[1]
    ]
    if ratio_pair is not None and not (
        ratio_pair[0] in key_of and ratio_pair[1] in key_of and ratio_pair[0] < ratio_pair[1]
    ):
        ratio_pair = None
    if auc_keys is None:
        auc_keys = [k for _, k in mono]
    auc_e = [e for e, k in mono if k in auc_keys]
    need = sorted(
        {key_of[e] for p in pairs for e in p}
        | set(auc_keys)
        | ({key_of[e] for e in ratio_pair} if ratio_pair else set())
    )
    cache = vox_cache if vox_cache is not None else {}

    def get(region):
        ck = (region, scope, slice_index, z_range, tuple(need))
        if ck not in cache:
            cache[ck] = collect_voxels(label, spec, region, scope, slice_index, z_range, need)
        return cache[ck]

    metrics: list = []
    al = alignment_warning(spec)
    for reg in regions:
        v = get(reg)
        title = REGION_DEFS[reg]["title"]
        if v.n_roi == 0:
            continue
        done_pairs = list(pairs)
        if ratio_pair and ratio_pair not in done_pairs:
            done_pairs.append(ratio_pair)
        for e1, e2 in done_pairs:
            metrics += SM.pair_metrics(v, reg, title, key_of[e1], key_of[e2], e1, e2)
        if len(auc_keys) >= 2:
            metrics += SM.auc_metric(v, reg, title, auc_keys, auc_e)
    if compare and compare[0] in regions and compare[1] in regions and compare[0] != compare[1]:
        va, vb = get(compare[0]), get(compare[1])
        if va.n_roi and vb.n_roi:
            cmp_keys = [k for _, k in mono if k in need]
            metrics += SM.region_comparison(
                va,
                vb,
                compare[0],
                compare[1],
                REGION_DEFS[compare[0]]["title"],
                REGION_DEFS[compare[1]]["title"],
                cmp_keys,
                [spec.channels[k].energy_keV for k in cmp_keys],
                [(key_of[a], key_of[b], a, b) for a, b in pairs],
            )
    caveats = []
    if "wall_thrombus" in regions or "total" in regions:
        caveats.append(REGION_DEFS["wall_thrombus"]["note"])
    if al:
        caveats.append(al)
        for m in metrics:
            if m.region.split(" - ")[0] in ("wall_thrombus", "total") or " - " in m.region:
                m.flags.append("ALIGNMENT_UNCERTAINTY(case-level, see header)")
    zr = (0, -1)
    if scope == "slice":
        zr = (int(slice_index), int(slice_index))
    else:
        lo, hi = z_range if z_range is not None else (0, label.shape[0] - 1)
        zr = (max(0, int(lo)), min(label.shape[0] - 1, int(hi)))
    return MetricsResult(
        getattr(spec, "case", ""),
        scope,
        zr,
        mask_name,
        metrics,
        pairs,
        ratio_pair,
        auc_e,
        caveats,
        non_mono_channels(spec),
    )


def export_metrics_csv(mres: MetricsResult, path) -> None:
    """A spektralis mutatok KULON CSV-je ('#'-metaadat + tablazat). Anonimizalt azonosito; modszer + voxelhalmaz soronkent."""
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        meta = [
            ("case_id_anonymized", anon_case_id(mres.case)),
            ("mask", mres.mask_name),
            ("scope", mres.scope),
            ("slice_range", f"{mres.slice_range[0]}-{mres.slice_range[1]}"),
            ("energy_pairs_keV", "; ".join(f"{a:g}-{b:g}" for a, b in mres.pairs)),
            ("ratio_pair_keV", "" if mres.ratio_pair is None else f"{mres.ratio_pair[0]:g}/{mres.ratio_pair[1]:g}"),
            ("auc_energies_keV", ", ".join(f"{e:g}" for e in mres.auc_energies)),
            (
                "method",
                "ROI-mean based metrics on the common-valid voxel set of the channels used by each metric; NOT the mean of voxelwise metrics "
                "(identical for linear metrics: slope/difference/AUC; ratios differ)",
            ),
            ("unstable_denominator_threshold_HU", "20"),
            ("unit_HU", "HU (DICOM RescaleType HU)"),
            ("slope_unit", "HU/keV"),
            ("auc_unit", "HU*keV (trapezoid, no interpolation)"),
            (
                "region_definition",
                "label 1 = lumen; label 2 = wall + thrombus TOGETHER (not pure vessel wall); total = label 1+2",
            ),
            ("excluded_non_monoenergetic", "; ".join(mres.excluded_channels)),
            ("caveats", " | ".join(mres.caveats)),
        ]
        for k, v in meta:
            w.writerow([f"# {k}", v])
        w.writerow(
            [
                "region",
                "region_title",
                "metric",
                "label",
                "formula",
                "energies_keV",
                "value",
                "unit",
                "n_voxels_used",
                "n_roi",
                "method",
                "reliable",
                "flags",
            ]
        )
        for m in mres.metrics:
            w.writerow(
                [
                    m.region,
                    m.region_title,
                    m.name,
                    m.label,
                    m.formula,
                    m.energies,
                    "" if not np.isfinite(m.value) else f"{m.value:.6g}",
                    m.unit,
                    m.n_voxels,
                    m.n_roi,
                    m.method,
                    "yes" if m.reliable else "NO",
                    " | ".join(m.flags),
                ]
            )


def export_csv(res, path) -> None:
    """CSV: '#'-kommentes metaadat-fejlec + (regio x csatorna) tablazat (UTF-8). res: RoiResult vagy MultiRoiResult."""
    multi = res if isinstance(res, MultiRoiResult) else MultiRoiResult([res], list(res.warnings))
    r0 = multi.results[0]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        meta = [
            ("case_id_anonymized", anon_case_id(r0.case)),
            ("mask", r0.mask_name + (" (manual GT)" if r0.mask_is_manual else " (prediction)")),
            ("scope", r0.scope),
            ("slice_range", f"{r0.slice_range[0]}-{r0.slice_range[1]}"),
        ]
        for r in multi.results:
            meta += [
                (f"region[{r.region}]", r.region_title),
                (f"region_note[{r.region}]", r.region_note),
                (f"roi_voxels_total[{r.region}]", r.n_roi),
                (f"common_valid_voxels[{r.region}]", r.n_common),
            ]
        meta += [
            ("common_valid_definition", "regionkent: voxelek, amelyek MINDEN osszehasonlitott energian ervenyesek"),
            ("sd_definition", f"voxelek kozotti szoras (ddof={SD_DDOF}), nem meresi bizonytalansag"),
            ("unit", "HU (DICOM RescaleType HU; csak monoenergetikus VMI)"),
            ("excluded_non_monoenergetic", "; ".join(r0.excluded_channels)),
            ("note", "hianyzo energiak nincsenek interpolalva"),
            ("warnings", " | ".join(multi.warnings)),
        ]
        for k, v in meta:
            w.writerow([f"# {k}", v])
        w.writerow(
            [
                "region",
                "region_title",
                "channel",
                "energy_keV",
                "n_roi",
                "n_valid",
                "coverage",
                "mean_HU_own_valid",
                "sd_HU_own_valid",
                "n_common_valid",
                "mean_HU_common_valid",
                "sd_HU_common_valid",
                "slices_with_roi",
                "slices_with_data",
                "warnings",
            ]
        )
        for r in multi.results:
            for s in r.stats:
                w.writerow(
                    [
                        r.region,
                        r.region_title,
                        s.key,
                        f"{s.energy_keV:g}",
                        s.n_roi,
                        s.n_valid,
                        f"{s.coverage:.4f}",
                        f"{s.mean:.3f}",
                        f"{s.sd:.3f}",
                        s.n_common,
                        f"{s.mean_common:.3f}",
                        f"{s.sd_common:.3f}",
                        s.slices_with_roi,
                        s.slices_with_data,
                        " | ".join(s.warn),
                    ]
                )
