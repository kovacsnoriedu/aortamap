"""Label Maker: EGYETLEN kepbetoltesi ut esetenkent (image_hu.npy az elsodleges) + a regi, image.npy-hez kotott munkamenet VESZTESEGMENTES atallitasa.

Hatter: ugyanahhoz az esethez ket kepfajl letezhet (image.npy = normalizalt [0,1], image_hu.npy = nyers HU). A munkamenet a kep ujjlenyomatahoz kotott, ezert a ket fajl
megnyitasa ket KULON munkamenetet hozott letre. Ez a modul (Qt-mentes):
  * check_hu()           - valodi HU-adat-e az image_hu.npy (nem normalizalt, nem ures; a FOV-n kivuli kitoltes -8192 jelzoertek nem szamit)
  * check_equivalent()   - a ket terfogat geometriailag egyezik-e: tombmeret, szeletsorrend (szomszedszelet-teszt), terbeli megfeleles (in-plane fazis-korrelacio: 0 eltolas),
                           ertek-egyezes a model-normalizalas (clip -160..440 -> [0,1]) utan
  * find_sessions()      - egy kep-ujjlenyomathoz kotott munkamenet-mappak (fo mappa, ujjlenyomat-szuffixes, %LOCALAPPDATA%)
  * migrate_session()    - a regi (image.npy-hez kotott) munkamenet atvetele az image_hu.npy-hez: maszk / thrombus / periaortic fajlok bajtra azonosan, a status
                           (reviewed, approved_at, hash-ek, naplo) valtozatlanul + 'migrated_session' esemeny; ELLENORZES utan cserel, a regi mappa KULON mentesbe kerul
  * unify_case()         - a fentiek egyben, utkozes eseten (mindket kephez szerkesztett mentes / geometriai elteres) SEMMIT nem ir felul / egyesit, csak jelent
A modell bemenete valtozatlan: a nyers HU normalizalasa a modell-adapterben tortenik (clip -160..440, /600), mint a tanitasi normalizalas.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

import label_maker_review as LMR

HU_NAME = "image_hu.npy"
NORM_NAME = "image.npy"
CLIP = (-160.0, 440.0)
PAD_LO, PAD_HI = -2000.0, 5000.0  # ezen kivuli ertek = kitoltes / jelzoertek (pl. -8192 a FOV-n kivul), nem szovet-HU


def _valid(h: np.ndarray) -> np.ndarray:
    return (h > PAD_LO) & (h < PAD_HI)


def check_hu(hu: np.ndarray, meta: dict | None = None) -> dict:
    """Valodi (nyers) HU-adat-e. Feltetelek: nem normalizalt tartomany; a ketto-szazalek feletti 'ervenyes' voxelekben van levego (<-300) es kontrasztos / csontos (>100) tartomany;
    a meta (ha van) image_domain=hu. A -8192-szeru kitoltes a FOV-n kivul szandekos jelzoertek, nem hiba."""
    rep = {"ok": False, "reason": "", "dtype": str(hu.dtype), "shape": list(hu.shape)}
    if meta and str(meta.get("image_domain", "")).lower() not in ("", "hu", "raw_hu", "raw"):
        rep["reason"] = f"a meta image_domain={meta.get('image_domain')} (nem HU)"
        return rep
    step = max(1, hu.shape[0] // 40)
    s = np.asarray(hu[::step]).astype(np.float32)
    s = s[np.isfinite(s)]
    if s.size == 0:
        rep["reason"] = "ures / nem veges"
        return rep
    v = s[_valid(s)]
    rep["padding_fraction"] = float(1.0 - v.size / max(s.size, 1))
    if v.size < 0.2 * s.size:
        rep["reason"] = "a voxelek tobbsege kitoltes / kiugro ertek"
        return rep
    p1, p50, p99 = (float(x) for x in np.percentile(v, [1, 50, 99]))
    rep.update({"hu_p1": p1, "hu_p50": p50, "hu_p99": p99, "hu_min": float(v.min()), "hu_max": float(v.max())})
    if v.min() > -20 and v.max() <= 3.0:
        rep["reason"] = "normalizalt [0,1] tartomany, nem HU"
        return rep
    if not (p1 < -300 and p99 > 100):
        rep["reason"] = f"nem tipikus CT-HU eloszlas (p1={p1:.0f}, p99={p99:.0f})"
        return rep
    rep["ok"] = True
    return rep


def check_equivalent(hu: np.ndarray, norm: np.ndarray, clip: tuple[float, float] = CLIP, sample: int = 60) -> dict:
    """A ket kepterfogat ugyanaz a racs-e (tombmeret + szeletsorrend + terbeli megfeleles + ertek-egyezes a normalizalas utan)."""
    lo, hi = clip
    rep: dict = {"ok": False, "shape_hu": list(hu.shape), "shape_norm": list(norm.shape), "reasons": []}
    if tuple(hu.shape) != tuple(norm.shape):
        rep["reasons"].append(f"tombmeret elter: {tuple(hu.shape)} vs {tuple(norm.shape)}")
        return rep
    n = hu.shape[0]
    zs = sorted(set(list(range(0, n, max(1, n // sample))) + [0, n - 1]))
    errs, corrs, shifts = [], [], []
    shift_bad = 0
    for z in zs:
        h = np.asarray(hu[z]).astype(np.float32)
        o = np.asarray(norm[z]).astype(np.float32)
        valid = _valid(h)
        e = (np.clip(h, lo, hi) - lo) / (hi - lo)
        errs.append(np.abs(e - o)[valid])
        if e[valid].std() > 1e-6 and o[valid].std() > 1e-6:
            corrs.append(float(np.corrcoef(e[valid], o[valid])[0, 1]))
        # terbeli megfeleles (in-plane): fazis-korrelacio -> az eltolas 0 kell legyen
        A = np.fft.fft2(e - e.mean())
        B = np.fft.fft2(o - o.mean())
        R = A * np.conj(B)
        R /= np.abs(R) + 1e-9
        r = np.fft.ifft2(R).real
        iy, ix = np.unravel_index(int(np.argmax(r)), r.shape)
        iy = iy if iy < h.shape[0] // 2 else iy - h.shape[0]
        ix = ix if ix < h.shape[1] // 2 else ix - h.shape[1]
        shifts.append((int(iy), int(ix)))
        # szeletsorrend: a szomszed szelet nem illeszkedhet jobban, mint az azonos index
        for dz in (-1, 1):
            if 0 <= z + dz < n:
                e2 = (np.clip(np.asarray(hu[z + dz]).astype(np.float32), lo, hi) - lo) / (hi - lo)
                if float(np.abs(e2 - o)[valid].mean()) <= float(np.abs(e - o)[valid].mean()):
                    shift_bad += 1
    err = np.concatenate(errs)
    rep.update(
        {
            "slices_checked": len(zs),
            "err_median": float(np.median(err)),
            "err_p99": float(np.percentile(err, 99)),
            "frac_err_gt_0p05": float((err > 0.05).mean()),
            "min_corr": (min(corrs) if corrs else None),
            "inplane_shifts": sorted(set(shifts)),
            "neighbor_better_count": shift_bad,
        }
    )
    if shift_bad:
        rep["reasons"].append(
            f"szeletsorrend: {shift_bad} esetben a szomszed szelet jobban illeszkedik (eltolt / fordított sorrend?)"
        )
    if any(s != (0, 0) for s in shifts):
        rep["reasons"].append(f"terbeli eltolas (in-plane): {sorted(set(shifts))}")
    if rep["err_median"] > 0.002 or rep["err_p99"] > 0.08 or rep["frac_err_gt_0p05"] > 0.02:
        rep["reasons"].append("az ertekek a normalizalas utan nem egyeznek (median/p99/arany)")
    if corrs and min(corrs) < 0.99:
        rep["reasons"].append(f"szeletenkenti korrelacio tul alacsony: {min(corrs):.4f}")
    rep["ok"] = not rep["reasons"]
    return rep


# --------------------------------------------------------------------------- munkamenet-keresés
def _status_summary(d: Path) -> dict | None:
    sp = Path(d) / LMR.STATUS_NAME
    if not sp.exists():
        return None
    try:
        s = json.loads(sp.read_text(encoding="utf-8"))
    except Exception:
        return {
            "dir": Path(d),
            "unreadable": True,
            "edits": True,
            "fp": None,
        }  # serult: ovatosan 'szerkesztettnek' tekintjuk (nem irjuk felul)
    return {
        "dir": Path(d),
        "fp": s.get("image_fingerprint_sha1"),
        "shape": s.get("image_shape"),
        "image_file": s.get("image_file"),
        "n_edited": int(s.get("n_edited", 0)),
        "n_reviewed": int(s.get("n_reviewed", 0)),
        "edits": bool(s.get("n_edited", 0) or s.get("n_reviewed", 0)),
        "format": s.get("format"),
        "unreadable": False,
    }


def candidate_session_dirs(image_dir: Path) -> list[Path]:
    """Az esethez tartozhato munkamenet-mappak: <kepmappa>/label_maker_session*, es %LOCALAPPDATA%/LabelMaker/sessions/<eset>_*."""
    image_dir = Path(image_dir)
    out = sorted(
        p
        for p in image_dir.glob(LMR.SESSION_DIRNAME + "*")
        if p.is_dir() and not p.name.startswith(LMR.SESSION_DIRNAME + "_legacy_") and ".migrating_" not in p.name
    )
    base = os.environ.get("LOCALAPPDATA") or str(Path.home())
    out += sorted(p for p in (Path(base) / "LabelMaker" / "sessions").glob(f"{image_dir.name}_*") if p.is_dir())
    return out


def find_sessions(image_dir: Path, fp: str, shape=None) -> list[dict]:
    res = []
    for d in candidate_session_dirs(image_dir):
        s = _status_summary(d)
        if s is not None and (s.get("fp") == fp or s.get("unreadable")):
            if shape is None or s.get("unreadable") or list(s.get("shape") or []) == list(shape):
                res.append(s)
    return res


# --------------------------------------------------------------------------- migracio
def _sha(p: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def migrate_session(
    legacy_dir: Path, hu_path: Path, fp_hu: str, shape, from_name: str = NORM_NAME, backup_root: Path | None = None
) -> dict:
    """A regi munkamenet atvetele az image_hu.npy-hez (fp_hu). Lepesek: (1) uj mappa felepitese a regi fajlokbol (reteg-fajlok bajtra azonosan; status valtozatlanul,
    csak a kephez-kotes mezoi + egy 'migrated_session' naplo-esemeny valtozik); (2) ELLENORZES (bajt / status / reviewed / hash-ek / reteg-crc); (3) csak sikeres ellenorzes utan:
    a regi mappa (es a celhelyen levo, szerkesztes nelkuli mas munkamenet) KULON mentesbe kerul, az uj mappa a helyere. Hiba eseten a regi allapot erintetlen."""
    legacy_dir = Path(legacy_dir)
    hu_path = Path(hu_path)
    image_dir = hu_path.parent
    stamp = time.strftime("%Y%m%d_%H%M%S")
    target = image_dir / LMR.SESSION_DIRNAME
    tmp = image_dir / f"{LMR.SESSION_DIRNAME}.migrating_{stamp}"
    backup = (
        Path(backup_root) if backup_root else image_dir
    ) / f"{LMR.SESSION_DIRNAME}_legacy_{Path(from_name).stem}_{stamp}"
    rep = {"ok": False, "legacy": str(legacy_dir), "target": str(target), "backup": str(backup), "errors": []}
    try:
        status = json.loads((legacy_dir / LMR.STATUS_NAME).read_text(encoding="utf-8"))
        tmp.mkdir(parents=True)
        for name in (LMR.MASK_NAME, LMR.THROMBUS_NAME, LMR.PERIAORTIC_NAME, "thrombus_meta.json"):
            if (legacy_dir / name).exists():
                shutil.copy2(legacy_dir / name, tmp / name)
        new = dict(status)
        new["image_file"] = hu_path.name
        new["image_fingerprint_sha1"] = fp_hu
        new["image_shape"] = [int(x) for x in shape]
        new["updated_at"] = LMR.now_iso()
        ev = list(new.get("events", []))
        ev.append(
            {
                "t": LMR.now_iso(),
                "action": "migrated_session",
                "slice": None,
                "from_image": from_name,
                "from_fingerprint": status.get("image_fingerprint_sha1"),
                "note": "munkamenet atvetele az image_hu.npy-hez (azonos racs, ellenorizve)",
            }
        )
        new["events"] = ev
        LMR._atomic_write_bytes(
            tmp / LMR.STATUS_NAME, lambda f: f.write(json.dumps(new, indent=1, ensure_ascii=False).encode("utf-8"))
        )
        txt = legacy_dir / LMR.TXT_NAME
        if txt.exists():
            t = txt.read_text(encoding="utf-8").replace(f"kep: {status.get('image_file')}", f"kep: {hu_path.name}")
            (tmp / LMR.TXT_NAME).write_text(t, encoding="utf-8")
        # ---- ellenorzes
        for name in (LMR.MASK_NAME, LMR.THROMBUS_NAME, LMR.PERIAORTIC_NAME, "thrombus_meta.json"):
            a, b = legacy_dir / name, tmp / name
            if a.exists() != b.exists() or (a.exists() and _sha(a) != _sha(b)):
                rep["errors"].append(f"{name}: nem bajtra azonos")
        chk = json.loads((tmp / LMR.STATUS_NAME).read_text(encoding="utf-8"))
        for key in (
            "reviewed_slices_0based",
            "edited_not_reviewed_0based",
            "n_edited",
            "n_reviewed",
            "slices",
            "created_at",
            "source",
            "depth",
        ):
            if chk.get(key) != status.get(key):
                rep["errors"].append(f"status.{key} elter")
        if chk.get("image_fingerprint_sha1") != fp_hu or chk.get("events", [])[:-1] != status.get("events", []):
            rep["errors"].append("status: kephez-kotes / naplo hibas")
        problems = LMR.verify_layers(tmp, chk)
        if problems:
            rep["errors"].append("reteg-ellenorzes: " + "; ".join(problems))
        if rep["errors"]:
            shutil.rmtree(tmp, ignore_errors=True)
            return rep
        # ---- csere (csak ellenorzes utan)
        if (
            target.exists() and target.resolve() != legacy_dir.resolve()
        ):  # a cel-mappa CSAK sajat (hu-hoz kotott, szerkesztes nelkuli) munkamenet lehet
            ts = _status_summary(target)
            if ts is None or ts.get("fp") != fp_hu or ts.get("edits"):
                rep["errors"].append(f"a cel-mappa ({target.name}) mas munkamenetet tartalmaz - nem nyulok hozza")
                shutil.rmtree(tmp, ignore_errors=True)
                return rep
        backup.mkdir(parents=True)
        for p in (legacy_dir, target):
            if p.exists() and p != tmp and (p == legacy_dir or p.resolve() == target.resolve()):
                dest = backup / p.name
                n = 1
                while dest.exists():
                    dest = backup / f"{p.name}_{n}"
                    n += 1
                shutil.move(str(p), str(dest))
        # a hu-hoz kotott, szerkesztes nelkuli (automatikus) masik munkamenetek is a mentesbe (hogy ne maradjon ket munkamenet)
        for s in find_sessions(image_dir, fp_hu, shape):
            if not s["edits"] and Path(s["dir"]).exists():
                dest = backup / Path(s["dir"]).name
                shutil.move(str(s["dir"]), str(dest if not dest.exists() else backup / (Path(s["dir"]).name + "_hu")))
        os.replace(tmp, target)
        rep["ok"] = True
    except Exception as exc:
        rep["errors"].append(f"{type(exc).__name__}: {exc}")
        shutil.rmtree(tmp, ignore_errors=True)
    return rep


def unify_case(hu_path: Path, load=np.load, log=print) -> dict:
    """Az eset egyseges kepvaltozata: az image_hu.npy (elsodleges) mellett ha letezik image.npy -> ellenorzes + (ha kell) a regi munkamenet atvetele.
    Visszaad: {"action": none|migrated|conflict|skipped, "messages": [...], ...}. Utkozes / elteres eseten SEMMIT nem ir."""
    hu_path = Path(hu_path)
    norm_path = hu_path.with_name(NORM_NAME)
    out: dict = {"action": "none", "messages": [], "hu_path": str(hu_path), "norm_path": str(norm_path)}
    if not norm_path.exists():
        # nincs masik kepvaltozat; de ha UGYANAHHOZ a kephez tobb szerkesztett munkamenet-mappa van (pl. masik gepen mentett munkamenet ide masolva), azt jelezzuk (nem egyesitunk, nem irunk felul)
        try:
            cur = [
                s
                for s in find_sessions(hu_path.parent, LMR.volume_fingerprint(np.asarray(load(hu_path, mmap_mode="r"))))
                if s["edits"]
            ]
        except Exception:
            cur = []
        if len(cur) > 1:
            out["action"] = "conflict"
            out["current_sessions"] = [str(s["dir"]) for s in cur]
            out["messages"].append(
                "UTKOZES: ugyanahhoz a kephez tobb szerkesztett munkamenet-mappa van ("
                + ", ".join(f"{Path(s['dir']).name}: {s['n_reviewed']} reviewed" for s in cur)
                + ") — semmit nem egyesitek / irok felul; a fo 'label_maker_session' tolt be. Dontsd el kezzel, melyik a frissebb."
            )
        return out
    hu = load(hu_path, mmap_mode="r")
    norm = load(norm_path, mmap_mode="r")
    meta = {}
    mp = hu_path.with_suffix(".meta.json")
    if mp.exists():
        try:
            meta = json.loads(mp.read_text(encoding="utf-8"))
        except Exception:
            meta = {}
    hu_rep = check_hu(hu, meta)
    out["hu_check"] = hu_rep
    if not hu_rep["ok"]:
        out["action"] = "skipped"
        out["messages"].append(f"az image_hu.npy nem igazolhatoan valodi HU-adat ({hu_rep['reason']}) - nem allitom at")
        return out
    eq = check_equivalent(hu, norm, tuple(meta.get("clip_hu", CLIP)))
    out["equivalence"] = eq
    if not eq["ok"]:
        out["action"] = "conflict"
        out["messages"].append(
            "az image.npy es az image_hu.npy NEM egyezik geometriailag: "
            + "; ".join(eq["reasons"])
            + " - semmit nem egyesitek / irok felul"
        )
        return out
    fp_hu = LMR.volume_fingerprint(np.asarray(hu))
    fp_norm = LMR.volume_fingerprint(np.asarray(norm))
    shape = list(hu.shape)
    legacy = [s for s in find_sessions(hu_path.parent, fp_norm, shape) if s["edits"]]
    current = [s for s in find_sessions(hu_path.parent, fp_hu, shape) if s["edits"]]
    out["legacy_sessions"] = [str(s["dir"]) for s in legacy]
    out["current_sessions"] = [str(s["dir"]) for s in current]
    if not legacy:
        return out
    if current or len(legacy) > 1:
        out["action"] = "conflict"
        out["messages"].append(
            "UTKOZES: "
            + (
                "mindket kepvaltozathoz letezik szerkesztett munkamenet"
                if current
                else "tobb, az image.npy-hez kotott szerkesztett munkamenet van"
            )
            + " - semmit nem egyesitek / irok felul; dontsd el kezzel, melyiket folytatod. image.npy-s: "
            + ", ".join(str(s["dir"]) for s in legacy)
            + (" | image_hu.npy-s: " + ", ".join(str(s["dir"]) for s in current) if current else "")
        )
        return out
    rep = migrate_session(legacy[0]["dir"], hu_path, fp_hu, shape)
    out["migration"] = rep
    if rep["ok"]:
        out["action"] = "migrated"
        out["messages"].append(
            f"A(z) image.npy-hez kotott munkamenet ({legacy[0]['n_reviewed']} reviewed szelet) veszteseg nelkul atkerult az image_hu.npy-hez; a regi mappa mentese: {rep['backup']}"
        )
    else:
        out["action"] = "conflict"
        out["messages"].append(
            "a munkamenet-atallitas ellenorzese SIKERTELEN, a regi mentes valtozatlan: " + "; ".join(rep["errors"])
        )
    return out


def main(argv=None) -> int:
    """CLI: py -3.13 label_maker_unify.py <eset-mappa> [--archive-old-image]   (az ellenorzott atallitas utan az image.npy-t is a mentesbe teszi)"""
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("case_dir")
    ap.add_argument("--archive-old-image", action="store_true")
    a = ap.parse_args(argv)
    hu = Path(a.case_dir) / HU_NAME
    rep = unify_case(hu)
    print(
        json.dumps(
            {k: v for k, v in rep.items() if k not in ("equivalence", "hu_check")},
            indent=1,
            ensure_ascii=False,
            default=str,
        )
    )
    print("equivalence:", json.dumps(rep.get("equivalence"), default=str)[:400])
    if (
        a.archive_old_image
        and rep["action"] in ("migrated", "none")
        and (Path(a.case_dir) / NORM_NAME).exists()
        and rep.get("equivalence", {}).get("ok")
    ):
        dest = Path(a.case_dir) / f"_legacy_backup_{time.strftime('%Y%m%d_%H%M%S')}"
        dest.mkdir()
        shutil.move(str(Path(a.case_dir) / NORM_NAME), str(dest / NORM_NAME))
        print("image.npy ->", dest)
    return 0 if rep["action"] in ("none", "migrated") else 1


if __name__ == "__main__":
    sys.exit(main())
