"""OPCIONALIS spektralis csatornak a Single scan nezethez (READ-ONLY; a spektralis adatot / DICOM-ot / szegmentaciot nem modositja).

A csatornak a `spectral_processed/<case>/spectral_manifest.json` alapjan toltodnek (az offline feldolgozas — `spectral_pipeline.py` — kimenete):
minden csatorna az app-racson ([Z,256,256], LPS-validalt leképezes) van, az ervenytelen terulet NaN + `<csatorna>_valid.npy`.
A csatornalista, a megjelenitesi tipus es a figyelmeztetesek a MANIFEST ADATAIBOL szarmaznak (nem betegspecifikus kulcsokbol):
uj beteg manifestje kulon GUI-kod nelkul megjelenik. Ha egy esethez nincs manifest (vagy nem illeszkedik a run racsahoz), `load_for_case` None-t ad
-> az alkalmazas PONTOSAN ugy mukodik, mint korabban.

Keresesi helyek (sorrendben): $AORTA_SPECTRAL_ROOT (pathsep-es lista), <repo>/spectral_processed, <repo>/../spectral_processed.
"""

from __future__ import annotations
import json, os, sys
from dataclasses import dataclass
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent

# manifest `type` -> megjelenitesi tipus (kind). A `conventional_anatomical` csak referencia (nem valaszthato csatorna).
KIND_BY_TYPE = {"monoenergetic_VMI": "hu", "iodine_map": "iodine", "vnc": "vnc", "material_removed": "matrem"}
KIND_ORDER = {
    "hu": 0,
    "iodine": 1,
    "vnc": 2,
    "matrem": 3,
}  # a legordulo sorrendje: keV novekvo, iodine, VNC, MAT_REMOVED
# alapertelmezett ablak (lo, hi) tipusonkent. HU-csatornak: ugyanaz, mint az anatomiai megjelenites (-160..440) -> csak a kontraszt-jelleg valtozik.
DEFAULT_WINDOW = {
    "hu": (-160.0, 440.0),
    "vnc": (-160.0, 240.0),
    "matrem": (-160.0, 240.0),
    "iodine": None,
}  # iodine: a manifest javaslata
UNIT_SUFFIX = {"hu": " HU", "vnc": " HU", "matrem": " HU?", "iodine": " iHU"}
UNIT_NOTE = {
    "hu": "HU (DICOM RescaleType HU)",
    "vnc": "HU-skala; a tipus a DICOM-leiras szerinti VNC (fuggetlenul nem igazolt)",
    "matrem": "HU-skala, de a rekonstrukcio TIPUSA NEM IGAZOLT",
    "iodine": "jodnak tulajdonithato HU-egyenertek (DICOM: Hounsfield Unit): NEM szoveti HU, NEM jodkoncentracio (mg/ml)",
}
PARTIAL_COVERAGE = 0.95  # ez alatt a csatorna 'reszleges' (jelolt, figyelmeztetessel)
WARN_KINDS = {"iodine", "matrem"}
# a lumen-kontur oldalirany teszt akkor NEM diszkriminativ, ha a csucs a 0-tol >1 px-re van (finomitva) vagy a kereso racs szelen
LAT_OFFCENTER_PX = 1.0
REG_SHIFT_WARN_MM = 0.05  # ~0.1 app-voxel: a P10nal igazolt illeszkedesi szint; efelett a csatorna figyelmeztetest kap


def spectral_roots() -> list[Path]:
    roots = []
    env = os.environ.get("AORTA_SPECTRAL_ROOT")
    if env:
        roots += [Path(p) for p in env.split(os.pathsep) if p]
    # v2 (javitott padding-kezeles) az elsodleges; v1 csak tartalek (nem modositjuk)
    roots += [
        HERE.parent / "spectral_processed_v2",
        HERE.parent.parent / "spectral_processed_v2",
        HERE.parent / "spectral_processed",
        HERE.parent.parent / "spectral_processed",
    ]
    return roots


def find_manifest(case: str) -> Path | None:
    for r in spectral_roots():
        p = r / case / "spectral_manifest.json"
        if p.exists():
            return p
    return None


@dataclass
class SpectralChannel:
    key: str
    label: str
    kind: str  # hu | iodine | vnc | matrem
    vol: np.ndarray  # mmap [Z,H,W] float32 (NaN = ervenytelen)
    valid: np.ndarray  # mmap [Z,H,W] uint8
    default_window: tuple[float, float]
    unit_suffix: str
    unit_note: str
    valid_fraction: float | None
    warn: bool
    qc_text: str
    short_note: str
    energy_keV: float | None = None  # csak monoenergetikus (kind=='hu') csatornanal ertelmezett


def _label(kind: str, ch: dict, key: str) -> str:
    if kind == "hu":
        return f"{ch['energy_keV']} keV" if ch.get("energy_keV") else key
    return {"iodine": "Iodine map (iodine-HU)", "vnc": "VNC", "matrem": "MAT_REMOVED (unconfirmed)"}[kind]


def _qc_text(key: str, label: str, kind: str, ch: dict, m: dict) -> tuple[str, str, bool]:
    """(tooltip/QC-szoveg, rovid GUI-jelzes, figyelmeztetes). Minden allitas a manifest szamaibol szarmazik."""
    cov = (ch.get("coverage") or {}).get("valid_fraction")
    reg = ch.get("registration_vs_ANAT_gradient_xcorr") or []
    shifts = [float(np.linalg.norm(r["shift_mm_zyx"])) for r in reg if "shift_mm_zyx" in r]
    nccs = [r["ncc"] for r in reg if "ncc" in r]
    nat = ch.get("native") or {}
    lat = ch.get("lateral_contour_test") or {}
    partial = cov is not None and cov < PARTIAL_COVERAGE
    rd = lat.get("refined_dy_dx_px") or [0, 0]
    pk = lat.get("peak_dy_dx_px") or [0, 0]
    lat_flag = bool(lat) and (max(abs(rd[0]), abs(rd[1])) > LAT_OFFCENTER_PX or max(abs(pk[0]), abs(pk[1])) >= 3)
    lines = [f"{label}  [{key}]"]
    if nat:
        lines.append(
            f"DICOM: series #{nat.get('series_number')} '{nat.get('SeriesDescription')}', kernel {nat.get('Kernel')}, "
            f"{nat.get('n_axial_slices')} axialis szelet, z-lepes {nat.get('z_step_mm')} mm"
        )
    lines.append(f"Osztalyozas: {ch.get('classification_certainty')}")
    if cov is not None:
        lines.append(
            f"Lefedettseg az app-racson: {100 * cov:.1f}% (az ervenytelen terulet NEM jelenik meg intenzitaskent)"
        )
    if shifts:
        lines.append(
            f"Illeszkedes (gradiens-keresztkorrelacio vs anatomiai CT, ervenyes z-blokkok): |eltolas| <= {max(shifts):.3f} mm, NCC {min(nccs):.2f}-{max(nccs):.2f}"
        )
    if lat:
        lines.append(
            f"Lumen-kontur oldalirany teszt: csucs (dy,dx)={lat.get('peak_dy_dx_px')} px (finomitva {lat.get('refined_dy_dx_px')}), "
            f"kontraszt@0 / max = {lat.get('contrast_at_0')} / {lat.get('contrast_at_peak')}"
        )
    short = []
    if partial:
        short.append(f"RESZLEGES lefedettseg ({100 * cov:.0f}%): az ervenytelen terulet satirozott, nincs intenzitas.")
    shift_flag = bool(shifts) and max(shifts) > REG_SHIFT_WARN_MM
    ia = ch.get("independent_alignment") or {}
    cen = ia.get("lumen_centroid")
    vr = ia.get("vessel_roi_gradient") or []
    icmax = ((m.get("registration_qc") or {}).get("anatomical_alignment") or {}).get("max_interchannel_shift_mm")
    if shift_flag:
        msg = (
            f"Az anatomiai CT-hez kepest ~{max(shifts):.2f} mm (> {REG_SHIFT_WARN_MM} mm) sub-voxel eltolas merheto; a kontur a spektralis kepen ennyivel elcsuszhat"
            + (f" ({max(shifts) / 0.46875:.1f} app-px)" if shifts else "")
            + "."
        )
        if icmax is not None:
            msg += f" A spektralis csatornak egymashoz kepest <= {icmax:.2f} mm."
        short.append(msg)
        if cen:
            lines.append(
                f"Lumen-tomegkozeppont (kep-alapu, kontur-fuggetlen) dy,dx = {cen['mean_dy_dx_mm']} mm az anatomiai CT-hez kepest"
            )
        ok_vr = [r for r in vr if r]
        if ok_vr:
            lines.append(
                "Erkornyezeti gradiens-eltolas (mm z,y,x): " + "; ".join(str(r["shift_mm_zyx"]) for r in ok_vr)
            )
    if lat_flag:
        short.append(
            "A lumen-kontur oldalirany teszt eltolt csucsot ad, de ez a teszt ezen a csatornan nem megbizhato indikator "
            "(a P10 ME100 kontrollban a referencia-csatorna is eltolt csucsot adott); az illeszkedes kep-alapu tesztekkel itelendo meg -> nem feltetel nelkul validalt."
        )
        ctl = (m.get("registration_qc") or {}).get(f"{key}_control_interpretation")
        if ctl:
            lines.append("KONTROLL: " + ctl)
    tinfo = m.get(f"{key}_type") or {}
    ev = ch.get("type_evidence") or tinfo.get("evidence") or {}
    if kind == "iodine":
        short.append(
            "Jod-HU: a jodnak tulajdonithato HU-egyenertek (DICOM egyseg: Hounsfield Unit) — NEM szoveti HU, NEM jodkoncentracio (mg/ml). A skala csatornaspecifikus: ne hasonlitsd szoveti HU-hoz."
        )
        lines.append("EGYSEG: " + UNIT_NOTE["iodine"])
        un = (ch.get("intensity_transform") or {}).get("units") if m.get("schema_version", 1) >= 2 else None
        if un:
            lines.append("DICOM-metaadat: " + un)
        rel = ch.get("iodine_relation")
        if rel:
            r2m = max(f["R2"] for f in rel["fits"].values())
            lines.append(
                f"Empirikus: {rel['interpretation']} (legjobb R2={r2m:.3f}; partner: {rel['partner_channel']}; E*={rel.get('implied_reference_keV_slope1')} keV). {rel.get('caveat', '')}"
            )
            if r2m <= 0.95:
                short.append(
                    "FIGYELEM: a (VMI - VNC) azonossag ennel a betegnel NEM teljesul -> a jodterkep tartalma/egysege nem igazolt."
                )
        if (m.get("registration_qc") or {}).get("weakest_channel"):
            lines.append(m["registration_qc"]["weakest_channel"])
    elif kind in ("matrem", "vnc"):
        lm = ev.get("lumen_mean_ANAT_vs_channel_HU") or (tinfo.get("evidence") or {}).get(
            "lumen_mean_ANAT_vs_MATREM_HU"
        )
        if kind == "matrem":
            short.append(
                "A rekonstrukcio TIPUSA NEM IGAZOLT" + (f" (lumen {lm[0]:.0f}->{lm[1]:.0f} HU)." if lm else ".")
            )
        else:
            short.append(
                "VNC a DICOM-leiras szerint (ImageType MAT_REMOVED); fuggetlenul nem igazolt"
                + (
                    f" — lumen {lm[0]:.0f}->{lm[1]:.0f} HU (a jod eltunt: VNC-szeru)."
                    if lm and lm[1] < 0.7 * lm[0]
                    else "."
                )
            )
        # csak az uj sema (caveat-tel, kizarolag lumen-jodra tamaszkodo) szovegeit mutatjuk; a regi 'interpretation' a megbizhatatlan csont-ROI-ra is epult
        if ev.get("interpretation") and ev.get("caveat"):
            lines.append(f"Intenzitas-bizonyitek: {ev['interpretation']} ({ev['caveat']})")
        for ik, ich in (m.get("channels") or {}).items():
            rel = ich.get("iodine_relation")
            if rel and rel.get("partner_channel") == key:
                r2m = max(f["R2"] for f in rel["fits"].values())
                lines.append(
                    f"Additiv azonossag: {ik} ~ VMI(E*) - {key} (legjobb R2={r2m:.3f}, E*={rel.get('implied_reference_keV_slope1')} keV) — "
                    + (
                        "TAMOGATJA a VNC-szeru (jod-szubtrahalt) jelleget, de a gyartoi mod nem igazolt"
                        if r2m > 0.95
                        else "NEM teljesul"
                    )
                )
        if tinfo.get("evidence_caveat"):
            lines.append("Megjegyzes: " + tinfo["evidence_caveat"])
        if tinfo.get("corroboration"):
            lines.append("Megerosito jel: " + tinfo["corroboration"])
        if (m.get("registration_qc") or {}).get(f"{key}_lateral_note"):
            lines.append(m["registration_qc"][f"{key}_lateral_note"])
    if not short:
        short.append(f"{label}: HU skala, lefedettseg {100 * cov:.0f}%." if cov is not None else label)
    lines.append("Kutatasi celu, nem klinikailag validalt.")
    warn = kind in WARN_KINDS or partial or lat_flag or shift_flag
    return "\n".join(l for l in lines if l), " ".join(short), warn


class SpectralSet:
    """Egy eset spektralis csatornai (lusta, mmap)."""

    def __init__(self, manifest_path: Path, expected_shape: tuple[int, int, int]):
        self.manifest_path = Path(manifest_path)
        self.root = self.manifest_path.parent
        m = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.manifest = m
        shp = tuple(m["app_grid"]["shape"])
        if tuple(expected_shape) != shp:
            raise ValueError(
                f"a spektralis racs {shp} nem egyezik a run racsaval {tuple(expected_shape)} — nem toltom be"
            )
        self.case = m.get("case", "")
        cands = []
        for key, ch in (m.get("channels") or {}).items():
            kind = KIND_BY_TYPE.get(ch.get("type"))
            if kind is None:  # pl. conventional_anatomical: csak referencia
                continue
            cands.append((KIND_ORDER[kind], float(ch.get("energy_keV") or 0), key, kind, ch))
        self.channels: dict[str, SpectralChannel] = {}
        for _, _, key, kind, ch in sorted(cands, key=lambda t: (t[0], t[1], t[2])):
            fp = self.root / ch["file"]
            vp = self.root / ch["valid_file"]
            if not (fp.exists() and vp.exists()):
                print(f"[spectral] {key}: hianyzo fajl, kihagyva ({fp.name})", file=sys.stderr)
                continue
            vol = np.load(fp, mmap_mode="r")
            valid = np.load(vp, mmap_mode="r")
            if tuple(vol.shape) != shp or tuple(valid.shape) != shp:
                print(f"[spectral] {key}: shape {vol.shape} != {shp}, kihagyva", file=sys.stderr)
                continue
            dw = DEFAULT_WINDOW[kind] or tuple(float(round(x)) for x in ch["display_window_suggested"])
            label = _label(kind, ch, key)
            qc, short, warn = _qc_text(key, label, kind, ch, m)
            cov = (ch.get("coverage") or {}).get("valid_fraction")
            self.channels[key] = SpectralChannel(
                key,
                label,
                kind,
                vol,
                valid,
                (float(dw[0]), float(dw[1])),
                UNIT_SUFFIX[kind],
                UNIT_NOTE[kind],
                cov,
                warn,
                qc,
                short,
                float(ch["energy_keV"]) if kind == "hu" and ch.get("energy_keV") is not None else None,
            )
        self.shape = shp

    def raw_slice(self, key: str, i: int) -> tuple[np.ndarray, np.ndarray]:
        """(nyers ertek [H,W] float32, ervenytelen-maszk [H,W] bool) — ervenytelen: valid==0 VAGY nem veges."""
        c = self.channels[key]
        x = np.asarray(c.vol[i], dtype=np.float32)
        inv = (np.asarray(c.valid[i]) == 0) | ~np.isfinite(x)
        return x, inv

    def raw_long(self, key: str, row: int) -> tuple[np.ndarray, np.ndarray]:
        """hosszanti metszet [Z,W] (fix sor), ugyanilyen ervenytelen-maszkkal"""
        c = self.channels[key]
        x = np.asarray(c.vol[:, row, :], dtype=np.float32)
        inv = (np.asarray(c.valid[:, row, :]) == 0) | ~np.isfinite(x)
        return x, inv


def load_for_case(case: str, expected_shape: tuple[int, int, int]) -> SpectralSet | None:
    """Spektralis csatornak az esethez, vagy None (nincs manifest / nem illeszkedik / nincs hasznalhato csatorna). SOHA nem dob kivetelt."""
    try:
        mp = find_manifest(case)
        if mp is None:
            return None
        s = SpectralSet(mp, expected_shape)
        return s if s.channels else None
    except Exception as e:  # hibas/nem illeszkedo adat -> a spektralis funkcio egyszeruen nem elerheto
        print(f"[spectral] {case}: nem toltheto ({type(e).__name__}: {e})", file=sys.stderr)
        return None


def normalize(raw: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """ablak -> [0,1] float32 (NaN -> 0; az ervenytelen teruletet a hivo kulon jeloli)"""
    d = (raw - lo) / max(hi - lo, 1e-6)
    return np.clip(np.nan_to_num(d, nan=0.0), 0.0, 1.0).astype(np.float32)
