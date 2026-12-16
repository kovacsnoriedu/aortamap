"""PRE↔POST anatomiai correspondence a centerline menti `s` [mm] koordinataban — NEM slice-index alapjan.

A P01-szakasz rovid, fokalis aorta-szegmens (aneurizma korul): a hasi horgonyok (renalis/SMA/celiac/bifurcatio)
es a csigolyaszintek NINCSENEK a FOV-ban. A megbizhato geometriai horgonyok: proximalis veg, ANEURIZMA-CSUCS (max
outer atmero), disztalis veg (+ opcionalisan a valltablak). Ezekbol epul egy landmark-constrained PIECEWISE-LINEAR
mapping (nem globalis offset). Minden horgony NEVESITETT, kezzel modosithato, es `use_as_anchor` ki/be kapcsolhato.

Egy anchor: dict(name, pre_s, post_s, use, confidence, source).  A mapping az ENGEDELYEZETT anchorokbol keszul.
"""

from __future__ import annotations
import json
from pathlib import Path
import numpy as np


def _profile(sw, key="outer_diam_mm"):
    s = np.array([r["s_mm"] for r in sw], float)
    v = np.array([r[key] if r[key] == r[key] else np.nan for r in sw], float)
    return s, v


def _xcorr_conf(pre_sw, post_sw):
    """A ket outer-atmero profil normalizalt kereszt-korrelacioja a legjobb globalis eltolasnal (0..1) — general confidence."""
    _, a = _profile(pre_sw)
    _, b = _profile(post_sw)
    a = np.nan_to_num(a)
    b = np.nan_to_num(b)
    if a.std() < 1e-6 or b.std() < 1e-6:
        return 0.0
    an = (a - a.mean()) / a.std()
    bn = (b - b.mean()) / b.std()
    from numpy import correlate

    c = correlate(an, bn, mode="full") / max(len(an), len(bn))
    return float(np.clip(c.max(), 0, 1))


def auto_seed_anchors(pre_sw, post_sw):
    """Geometria-vezerelt kezdo-horgonyok: proximalis veg, aneurizma-csucs (max outer atmero), disztalis veg."""

    def vessel_range(sw):
        idx = [i for i, r in enumerate(sw) if r["outer_mm2"] == r["outer_mm2"] and r["outer_mm2"] > 0]
        return idx[0], idx[-1]

    def apex(sw):
        s, v = _profile(sw)
        j = int(np.nanargmax(v))
        return sw[j]["s_mm"], float(v[j])

    p0, p1 = vessel_range(pre_sw)
    q0, q1 = vessel_range(post_sw)
    pa_s, pa_d = apex(pre_sw)
    qa_s, qa_d = apex(post_sw)
    gc = _xcorr_conf(pre_sw, post_sw)
    return [
        dict(
            name="Proximal end",
            pre_s=round(pre_sw[p0]["s_mm"], 1),
            post_s=round(post_sw[q0]["s_mm"], 1),
            use=True,
            confidence=round(0.6, 2),
            source="segment endpoint",
        ),
        dict(
            name="Max-diameter (aneurysm apex)",
            pre_s=round(pa_s, 1),
            post_s=round(qa_s, 1),
            use=True,
            confidence=round(min(0.95, 0.5 + 0.5 * gc), 2),
            source="outer-diameter peak",
        ),
        dict(
            name="Distal end",
            pre_s=round(pre_sw[p1]["s_mm"], 1),
            post_s=round(post_sw[q1]["s_mm"], 1),
            use=True,
            confidence=round(0.6, 2),
            source="segment endpoint",
        ),
    ]


def build_mapping(anchors):
    """Az ENGEDELYEZETT (use=True) horgonyokbol piecewise-linear PRE s -> POST s. Vissza: dict(pre[], post[], conf[])."""
    A = sorted([a for a in anchors if a.get("use", True)], key=lambda a: a["pre_s"])
    pre = np.array([a["pre_s"] for a in A], float)
    post = np.array([a["post_s"] for a in A], float)
    conf = np.array([a.get("confidence", 0.5) for a in A], float)
    return {"pre": pre, "post": post, "conf": conf, "n": len(A)}


def map_pre_to_post(mapping, s_pre):
    """PRE s -> POST s piecewise-linearisan (a szelso szakaszokon a szomszedos szegmens meredeksegevel extrapolal)."""
    pre, post = mapping["pre"], mapping["post"]
    if len(pre) == 0:
        return float(s_pre)
    if len(pre) == 1:
        return float(post[0] + (s_pre - pre[0]))  # tiszta eltolas ha csak 1 horgony
    return float(
        np.interp(
            s_pre,
            pre,
            post,
            left=post[0] + (s_pre - pre[0]) * (post[1] - post[0]) / (pre[1] - pre[0]),
            right=post[-1] + (s_pre - pre[-1]) * (post[-1] - post[-2]) / (pre[-1] - pre[-2]),
        )
    )


def correspondence_confidence(mapping, s_pre):
    """Confidence a PRE s korul: a legkozelebbi horgony confidence-e, a horgonytol tavolodva csokkentve (lin. a szomszedokig)."""
    pre, conf = mapping["pre"], mapping["conf"]
    if len(pre) == 0:
        return 0.0
    if len(pre) == 1:
        d = abs(s_pre - pre[0])
        return float(max(0.2, conf[0] - 0.01 * d))
    # a befoglalo szegmens ket vegpont-confidence-enek tavolsag-aranyos keverese, kis buntetessel a szegmens kozepe fele
    j = int(np.clip(np.searchsorted(pre, s_pre) - 1, 0, len(pre) - 2))
    t = (s_pre - pre[j]) / max(pre[j + 1] - pre[j], 1e-6)
    t = float(np.clip(t, 0, 1))
    base = (1 - t) * conf[j] + t * conf[j + 1]
    mid_penalty = 0.15 * (1 - abs(2 * t - 1))  # a szegmens kozepen a legbizonytalanabb
    return float(np.clip(base - mid_penalty, 0.0, 1.0))


def _ncc(a, b, mask):
    a = a[mask].astype(np.float64)
    b = b[mask].astype(np.float64)
    a -= a.mean()
    b -= b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-9))


def estimate_rotation(pre_ct, post_ct, mapping, z_pre, z_post, s_lo, s_hi, n=9, step=5.0, radius=90):
    """CIRCUMFERENTIAL rotacio phi = POST - PRE becsles a MAR megfeleltetett (s<->s) keresztmetszeteken.
    Kriterium: maszkolt (kozponti korong) CT-intenzitas normalizalt kereszt-korrelacio; a POST szeletet phi-vel forgatva
    keressuk a legjobb egyezest. (Ez rotation-CELU, ezert rotation-erzekeny similarity a helyes.) Vissza: (phi_deg, confidence, method_dict)."""
    from scipy.ndimage import rotate as ndrot

    H = pre_ct.shape[1]
    yy, xx = np.ogrid[:H, :H]
    disk = ((yy - H // 2) ** 2 + (xx - H // 2) ** 2) <= radius**2
    pairs = []
    for s in np.linspace(s_lo, s_hi, n):
        ip = int(np.clip(round(s / z_pre), 0, pre_ct.shape[0] - 1))
        jp = int(np.clip(round(map_pre_to_post(mapping, s) / z_post), 0, post_ct.shape[0] - 1))
        pairs.append((pre_ct[ip].astype(np.float32), post_ct[jp].astype(np.float32)))
    phis = np.arange(-180, 180, step)
    scores = []
    for phi in phis:
        scores.append(
            float(
                np.mean([_ncc(a, ndrot(b, float(phi), reshape=False, order=1, mode="nearest"), disk) for a, b in pairs])
            )
        )
    scores = np.array(scores)
    j = int(scores.argmax())
    best = float(phis[j])
    conf = float(np.clip((scores[j] - scores.mean()) / (scores[j] - scores.min() + 1e-9), 0, 1))
    method = {
        "method": "masked-NCC (central disk r=%dpx) on CT intensity, %d corresponded slices, grid %g deg"
        % (radius, n, step),
        "peak_ncc": round(float(scores[j]), 4),
        "confidence": round(conf, 3),
        "phis_deg": phis.tolist(),
        "scores": [round(float(x), 4) for x in scores],
    }
    return best, round(conf, 3), method


def save_mapping(anchors, pre_run, post_run, out_path):
    rec = {
        "pre_run": pre_run,
        "post_run": post_run,
        "type": "landmark_constrained_piecewise_linear",
        "coordinate": "centerline arc-length s [mm]",
        "anchors": anchors,
    }
    Path(out_path).write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(out_path)


def load_mapping(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
