"""Label Maker: tartos (felhasznalo-kezelt) 'reviewed' jovahagyas + munkamenet-mentes + reviewed-only export.

Qt-mentes logika (headless tesztelheto). Fogalmak (a regi 'reviewed' = 'modositott' keveredest szetvalasztja):

* edited   - a szeletnek van munka-maszkja (kezzel szerkesztett / jovahagyaskor befagyasztott tartalom).
             Ezt a program automatikusan allitja (ecset, plaque-init, masolas).
* reviewed - a radiologus KIFEJEZETT jovahagyasa. KIZAROLAG az approve()/unapprove() hivasokkal valtozik.
             Szerkesztes, undo/redo, ujrapredikcio, mentes/betoltes SOHA nem allitja vissza.
* modified_since_approval - a jovahagyott szelet tartalma elter a jovahagyaskori allapottol (informacio, nem visszavonas).

Perzisztencia: a munkamenet-mappaban (`label_maker_session/`):
  manual_mask.npy       munka-maszk (edited szeletek tartalma; a tobbi 0)
  review_status.json    szeletenkenti allapot + idobelyegek + append-only esemenynapló
  reviewed_slices.txt   ember-olvashato szeletszam-lista (jovahagyott / szerkesztett-de-nem-jovahagyott)
"""

from __future__ import annotations

import csv
import hashlib
import shutil
import time
import zlib
import json
import os
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np

STATUS_FORMAT = "labelmaker_review_status_v1"
SESSION_DIRNAME = "label_maker_session"
MASK_NAME = "manual_mask.npy"
STATUS_NAME = "review_status.json"
TXT_NAME = "reviewed_slices.txt"
THROMBUS_NAME = (
    "thrombus_mask.npy"  # opcionalis, KULON thrombus-reteg (a lumen/fal maszktol fuggetlen; a fal-regioba agyazott)
)
PERIAORTIC_NAME = (
    "periaortic_mask.npy"  # opcionalis, KULON periaortic-reteg (0/1, manualis cimke; barmely masik cimkevel atfedhet)
)
BACKUP_DIRNAME = "_backup"  # a munkamenet-mappa alatt: elkulonitett, visszaallithato biztonsagi mentesek (tomoritett)
BACKUP_KEEP = 12  # ennyi biztonsagi mentest orzunk
BACKUP_MIN_INTERVAL_S = 600  # mentesek kozotti minimalis ido (az elso mentes egy futasban mindig keszit egyet)
CLASS_NAMES = {0: "background", 1: "lumen", 2: "wall_thrombus", 3: "plaque"}
PERIAORTIC_LEGEND = (
    "periaortic: KULON 0/1 reteg (manualis cimke; atfedhet masik cimkekkel), nem resze a maszk cimketerkepenek"
)


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def slice_hash(sl: np.ndarray | None) -> str:
    if sl is None:
        return ""
    return hashlib.md5(np.ascontiguousarray(sl, dtype=np.uint8).tobytes()).hexdigest()


def volume_fingerprint(image: np.ndarray) -> str:
    """Az image tartalmahoz kotott ujjlenyomat (shape + dtype + bajtok); a session csak a megfelelo kephez tartozhat."""
    h = hashlib.sha1()
    h.update(f"{tuple(image.shape)}|{image.dtype}".encode())
    arr = np.ascontiguousarray(image)
    h.update(memoryview(arr).cast("B"))
    return h.hexdigest()


def _atomic_write_bytes(path: Path, writer) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            writer(f)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def array_crc(arr: np.ndarray) -> int:
    """Gyors tartalom-ellenorzo osszeg (konzisztencia-ellenorzeshez, nem biztonsagi hash)."""
    return int(zlib.crc32(memoryview(np.ascontiguousarray(arr, dtype=np.uint8)).cast("B")))


_LAYER_FILES = {"manual_mask": MASK_NAME, "thrombus": THROMBUS_NAME, "periaortic": PERIAORTIC_NAME}
_LAST_BACKUP: dict[str, float] = {}


def verify_layers(session_dir: Path, status: dict) -> list[str]:
    """A status JSON `layers` bejegyzesei (alak + crc) vs a lemezen levo reteg-fajlok. Visszaad: problemak listaja (ures = konzisztens).
    Regi (layers nelkuli) munkamenet: nincs mit ellenorizni -> ures lista."""
    problems: list[str] = []
    for name, info in (status.get("layers") or {}).items():
        f = Path(session_dir) / _LAYER_FILES.get(name, name)
        if not f.exists():
            problems.append(f"{f.name}: hianyzik")
            continue
        try:
            a = np.load(f, allow_pickle=False)
        except Exception as exc:
            problems.append(f"{f.name}: nem olvashato ({exc})")
            continue
        if list(a.shape) != list(info.get("shape", a.shape)) or array_crc(a) != info.get("crc32"):
            problems.append(f"{f.name}: nem egyezik a status-szal (megszakadt mentes?)")
    return problems


def list_backups(session_dir: Path) -> list[Path]:
    b = Path(session_dir) / BACKUP_DIRNAME
    return sorted((p for p in b.iterdir() if p.is_dir()), key=lambda p: p.name) if b.is_dir() else []


def _backup_is_valid(bdir: Path) -> bool:
    try:
        st = json.loads((bdir / STATUS_NAME).read_text(encoding="utf-8"))
        with np.load(bdir / "layers.npz", allow_pickle=False) as z:
            for name, info in (st.get("layers") or {}).items():
                if name not in z.files or array_crc(z[name]) != info.get("crc32"):
                    return False
        return True
    except Exception:
        return False


def backup_session(session_dir: Path, force: bool = False) -> Path | None:
    """A jelenlegi (felulirasra varo) munkamenet elkulonitett, TOMORITETT biztonsagi masolata: _backup/<ido>[_unverified]/{status, txt, layers.npz}.
    Ritkitva (BACKUP_MIN_INTERVAL_S); egy futas elso mentese mindig keszit egyet. Ha a jelenlegi munkamenet NEM konzisztens, '_unverified' jelolest kap
    (igy a serult allapot sem vesz el). Csak az utolso BACKUP_KEEP marad. Hiba eseten nem akasztja meg a mentest (None)."""
    d = Path(session_dir)
    sp = d / STATUS_NAME
    if not sp.exists():
        return None
    key = str(d.resolve())
    now = time.time()
    if not force and key in _LAST_BACKUP and now - _LAST_BACKUP[key] < BACKUP_MIN_INTERVAL_S:
        return None
    try:
        status = json.loads(sp.read_text(encoding="utf-8"))
    except Exception:
        status = {}
    tag = "" if (status and not verify_layers(d, status)) else "_unverified"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    bdir = d / BACKUP_DIRNAME / f"{stamp}{tag}"
    n = 1
    while bdir.exists():
        bdir = d / BACKUP_DIRNAME / f"{stamp}{tag}_{n}"
        n += 1
    try:
        bdir.mkdir(parents=True)
        shutil.copy2(sp, bdir / STATUS_NAME)
        if (d / TXT_NAME).exists():
            shutil.copy2(d / TXT_NAME, bdir / TXT_NAME)
        arrays = {}
        for name, fn in _LAYER_FILES.items():
            if (d / fn).exists():
                try:
                    arrays[name] = np.load(d / fn, allow_pickle=False)
                except Exception:
                    pass
        np.savez_compressed(bdir / "layers.npz", **arrays)
        _LAST_BACKUP[key] = now
        old = list_backups(d)
        for p in old[:-BACKUP_KEEP]:
            shutil.rmtree(p, ignore_errors=True)
        return bdir
    except Exception as exc:
        print(f"[label_maker] biztonsagi mentes hiba (a mentes folytatodik): {exc}")
        shutil.rmtree(bdir, ignore_errors=True)
        return None


def latest_valid_backup(session_dir: Path) -> Path | None:
    for p in reversed(list_backups(session_dir)):
        if not p.name.endswith("_unverified") and "_unverified" not in p.name and _backup_is_valid(p):
            return p
    return None


def restore_backup(session_dir: Path, name: str | None = None) -> Path:
    """Egy biztonsagi mentes VISSZAALLITASA a munkamenet-mappaba (atomikus fajlcserekkel; elotte a jelenlegi allapot is mentesre kerul _unverified/forced).
    name=None: a legutolso ervenyes. Visszaadja a visszaallitott mentes mappajat."""
    d = Path(session_dir)
    bdir = (d / BACKUP_DIRNAME / name) if name else latest_valid_backup(d)
    if bdir is None or not bdir.is_dir() or not _backup_is_valid(bdir):
        raise FileNotFoundError("nincs ervenyes biztonsagi mentes")
    backup_session(d, force=True)  # a jelenlegi allapot se vesszen el
    with np.load(bdir / "layers.npz", allow_pickle=False) as z:
        for key in z.files:
            arr = z[key]
            _atomic_write_bytes(d / _LAYER_FILES[key], lambda f, a=arr: np.save(f, a))
    for fn in (TXT_NAME, STATUS_NAME):  # a status UTOLSO (az hatarozza meg a konzisztenciat)
        if (bdir / fn).exists():
            data = (bdir / fn).read_bytes()
            _atomic_write_bytes(d / fn, lambda f, b=data: f.write(b))
    return bdir


class ReviewState:
    """Egy eset (image) szeletenkenti szerkesztes/jovahagyas allapota."""

    def __init__(
        self, depth: int, case_id: str = "", image_name: str = "", image_shape=None, image_fp: str = ""
    ) -> None:
        self.depth = int(depth)
        self.case_id = case_id
        self.image_name = image_name
        self.image_shape = [int(x) for x in image_shape] if image_shape is not None else None
        self.image_fp = image_fp
        self.edited = np.zeros(self.depth, dtype=bool)
        self.reviewed = np.zeros(self.depth, dtype=bool)
        self._meta: dict[
            int, dict
        ] = {}  # z -> approved_at, approved_hash, unapproved_at, last_modified_at, modified_since_approval
        self.events: list[dict] = []
        self.created_at = now_iso()
        self.source = "new"  # new | session | legacy_import

    # ---- allapot-lekerdezes ----
    def is_reviewed(self, z: int) -> bool:
        return 0 <= z < self.depth and bool(self.reviewed[z])

    def is_edited(self, z: int) -> bool:
        return 0 <= z < self.depth and bool(self.edited[z])

    def modified_since_approval(self, z: int, mask_slice: np.ndarray | None) -> bool:
        if not self.is_reviewed(z):
            return False
        h = self._meta.get(z, {}).get("approved_hash", "")
        return bool(h) and slice_hash(mask_slice) != h

    def reviewed_indices(self) -> list[int]:
        return [int(z) for z in np.where(self.reviewed)[0]]

    def edited_indices(self) -> list[int]:
        return [int(z) for z in np.where(self.edited)[0]]

    def edited_not_reviewed(self) -> list[int]:
        return [int(z) for z in np.where(self.edited & ~self.reviewed)[0]]

    # ---- valtoztatasok ----
    def _log(self, action: str, z: int | None, **extra) -> None:
        ev = {"t": now_iso(), "action": action, "slice": None if z is None else int(z)}
        ev.update(extra)
        self.events.append(ev)

    def mark_edited(self, z: int) -> None:
        self.edited[z] = True

    def approve(self, z: int, mask_slice: np.ndarray, note: str = "") -> str:
        """Jovahagyas (vagy ujra-jovahagyas). A szelet tartalma a jovahagyas pillanataban 'befagy' (hash)."""
        if not (0 <= z < self.depth):
            raise IndexError(z)
        was = bool(self.reviewed[z])
        t = now_iso()
        self.edited[z] = True
        self.reviewed[z] = True
        m = self._meta.setdefault(int(z), {})
        m["approved_at"] = t
        m["approved_hash"] = slice_hash(mask_slice)
        m["modified_since_approval"] = False
        m["unapproved_at"] = None
        m["auto"] = False
        action = "reapprove" if was else "approve"
        self._log(action, z, note=note)
        return action

    def unapprove(self, z: int, note: str = "") -> bool:
        """KIFEJEZETT visszavonas. Az edited allapot es a maszk tartalma megmarad."""
        if not self.is_reviewed(z):
            return False
        self.reviewed[z] = False
        m = self._meta.setdefault(int(z), {})
        m["unapproved_at"] = now_iso()
        m["modified_since_approval"] = False
        m["auto"] = False
        self._log("unapprove", z, note=note)
        return True

    def register_edit(self, z: int, mask_slice: np.ndarray) -> bool:
        """UJ szerkesztes (v1 viselkedes): a nem jovahagyott szelet AUTOMATIKUSAN jovahagyott lesz; a mar jovahagyott marad
        (csak idobelyeg + a jovahagyaskori tartalom-hash frissul, mert a szerkesztes maga a jovahagyas). True = ITT lett jovahagyva."""
        if not (0 <= z < self.depth):
            return False
        self.edited[z] = True
        m = self._meta.setdefault(int(z), {})
        t = now_iso()
        if self.reviewed[z]:
            m["last_modified_at"] = t
            m["approved_hash"] = slice_hash(mask_slice)
            m["modified_since_approval"] = False
            return False
        self.reviewed[z] = True
        m["approved_at"] = t
        m["approved_hash"] = slice_hash(mask_slice)
        m["modified_since_approval"] = False
        m["unapproved_at"] = None
        m["last_modified_at"] = t
        m["auto"] = True  # szerkesztes altal automatikusan jovahagyott (egy Undo ezt visszavonhatja)
        self._log("approve", z, note="automatic: edited")
        return True

    def unapprove_auto(self, z: int) -> bool:
        """Egy szerkesztes Undo-jakor: CSAK az automatikusan (szerkesztessel) jovahagyott szelet jovahagyasa all vissza.
        Kifejezetten jovahagyott szelet (gomb) jovahagyasa Undo-val SOSEM vonodik vissza."""
        m = self._meta.get(int(z), {})
        if self.is_reviewed(z) and m.get("auto"):
            self.reviewed[z] = False
            m["unapproved_at"] = now_iso()
            m["auto"] = False
            self._log("unapprove", z, note="undo of automatic approval")
            return True
        return False

    def note_edit(self, z: int, mask_slice: np.ndarray | None) -> None:
        """Szerkesztes utan hivando: idobelyeg + (jovahagyott szelet eseten) naplozas. NEM vonja vissza a jovahagyast."""
        if not (0 <= z < self.depth):
            return
        t = now_iso()
        m = self._meta.setdefault(int(z), {})
        m["last_modified_at"] = t
        if self.is_reviewed(z):
            changed = self.modified_since_approval(z, mask_slice)
            if changed and not m.get("modified_since_approval"):
                self._log("edit_after_review", z)
            m["modified_since_approval"] = bool(changed)

    # ---- (de)szerializalas ----
    def to_dict(self, mask: np.ndarray | None = None) -> dict:
        slices = {}
        for z in sorted(set(self.edited_indices()) | set(self.reviewed_indices()) | set(self._meta)):
            m = dict(self._meta.get(z, {}))
            msa = bool(m.get("modified_since_approval", False))
            if mask is not None and self.is_reviewed(z):
                msa = self.modified_since_approval(z, mask[z])
            slices[str(z)] = {
                "slice_index_0based": int(z),
                "gui_slice_1based": int(z) + 1,
                "edited": bool(self.edited[z]),
                "reviewed": bool(self.reviewed[z]),
                "approved_at": m.get("approved_at"),
                "approved_hash": m.get("approved_hash"),
                "modified_since_approval": msa,
                "last_modified_at": m.get("last_modified_at"),
                "unapproved_at": m.get("unapproved_at"),
            }
        return {
            "format": STATUS_FORMAT,
            "case_id": self.case_id,
            "image_file": self.image_name,
            "image_shape": self.image_shape,
            "image_fingerprint_sha1": self.image_fp,
            "depth": self.depth,
            "mask_file": MASK_NAME,
            "created_at": self.created_at,
            "updated_at": now_iso(),
            "source": self.source,
            "n_edited": int(self.edited.sum()),
            "n_reviewed": int(self.reviewed.sum()),
            "reviewed_slices_0based": self.reviewed_indices(),
            "edited_not_reviewed_0based": self.edited_not_reviewed(),
            "slices": slices,
            "events": self.events,
        }

    @classmethod
    def from_dict(cls, d: dict, depth: int) -> "ReviewState":
        st = cls(
            depth,
            d.get("case_id", ""),
            d.get("image_file", ""),
            d.get("image_shape"),
            d.get("image_fingerprint_sha1", ""),
        )
        st.created_at = d.get("created_at", st.created_at)
        st.events = list(d.get("events", []))
        st.source = "session"
        for k, v in (d.get("slices") or {}).items():
            z = int(v.get("slice_index_0based", k))
            if not (0 <= z < depth):
                continue
            st.edited[z] = bool(v.get("edited", False)) or bool(v.get("reviewed", False))
            st.reviewed[z] = bool(v.get("reviewed", False))
            st._meta[z] = {
                k2: v.get(k2)
                for k2 in (
                    "approved_at",
                    "approved_hash",
                    "modified_since_approval",
                    "last_modified_at",
                    "unapproved_at",
                )
            }
        return st

    # ---- tartos mentes ----
    def save_session(
        self,
        session_dir: Path,
        manual_mask: np.ndarray | None,
        thrombus: np.ndarray | None = None,
        periaortic: np.ndarray | None = None,
        backup: bool = True,
    ) -> dict:
        """Munkamenet mentese: maszk + KULON retegek (thrombus, periaortic) + status JSON + txt. Minden fajl atomikus cserevel (temp + os.replace); a
        reteg-fajlok ELOBB, a status JSON UTOLSO (a statusban a reteg-fajlok crc-je: megszakadt mentes tobbe nem maradhat eszrevetlenul inkonzisztens —
        betoltaskor verify_layers jelzi, es az utolso ervenyes biztonsagi mentes all vissza). Mentes elott (ritkitva) tomoritett biztonsagi masolat keszul.
        A maszkban csak az edited szeletek tartalma marad. A jovahagyasi hash-ben (modified_since_approval) a szelet tartalma =
        maszk + 4*thrombus + 16*periaortic (igy minden reteg modositasa 'jovahagyas utani modositas'; reteg nelkuli regi hash valtozatlan)."""
        session_dir = Path(session_dir)
        session_dir.mkdir(parents=True, exist_ok=True)
        if backup:
            backup_session(session_dir)
        layers: dict[str, dict] = {}
        th_full = pa_full = None
        if thrombus is not None:
            th_full = (np.asarray(thrombus) > 0).astype(np.uint8)
            _atomic_write_bytes(session_dir / THROMBUS_NAME, lambda f: np.save(f, th_full))
            layers["thrombus"] = {"shape": list(th_full.shape), "crc32": array_crc(th_full)}
        if periaortic is not None:
            pa_full = (np.asarray(periaortic) > 0).astype(np.uint8)
            _atomic_write_bytes(session_dir / PERIAORTIC_NAME, lambda f: np.save(f, pa_full))
            layers["periaortic"] = {"shape": list(pa_full.shape), "crc32": array_crc(pa_full)}
        idx = self.edited_indices()
        if manual_mask is not None:
            out = np.zeros_like(manual_mask, dtype=np.uint8)
            if idx:
                out[idx] = manual_mask[idx]
            _atomic_write_bytes(session_dir / MASK_NAME, lambda f: np.save(f, out))
            layers["manual_mask"] = {"shape": list(out.shape), "crc32": array_crc(out)}
            mask_for_status = out
            if idx and (th_full is not None or pa_full is not None):
                mask_for_status = out.copy()
                if th_full is not None:
                    mask_for_status[idx] = mask_for_status[idx] + 4 * th_full[idx]
                if pa_full is not None:
                    mask_for_status[idx] = mask_for_status[idx] + 16 * pa_full[idx]
        else:
            mask_for_status = None
        d = self.to_dict(mask_for_status)
        d["layers"] = layers
        _atomic_write_bytes(session_dir / TXT_NAME, lambda f: f.write(self.txt_text(d).encode("utf-8")))
        _atomic_write_bytes(
            session_dir / STATUS_NAME, lambda f: f.write(json.dumps(d, indent=1, ensure_ascii=False).encode("utf-8"))
        )
        return d

    def txt_text(self, d: dict | None = None) -> str:
        d = d or self.to_dict()
        rev = self.reviewed_indices()
        ed = self.edited_not_reviewed()
        lines = [
            "# Label Maker - athnezett (reviewed = a radiologus altal JOVAHAGYOTT) szeletek",
            f"# eset: {self.case_id}   kep: {self.image_name}   szeletek: {self.depth}",
            f"# frissitve: {d.get('updated_at')}",
            f"# jovahagyott (reviewed) szeletek: {len(rev)} / {self.depth}",
            "# oszlopok: slice_index_0based, gui_slice_1based, approved_at, modified_since_approval",
        ]
        for z in rev:
            s = d["slices"].get(str(z), {})
            lines.append(
                f"{z}, {z + 1}, {s.get('approved_at')}, {'IGEN' if s.get('modified_since_approval') else 'nem'}"
            )
        lines += [
            "",
            f"# szerkesztett, de MEG NEM jovahagyott szeletek: {len(ed)}",
            "# slice_index_0based, gui_slice_1based",
        ]
        lines += [f"{z}, {z + 1}" for z in ed]
        return "\n".join(lines) + "\n"


def resolve_session_dir(image_path: Path | None, fp: str) -> list[Path]:
    """Keresesi/iras-sorrend: [<image_dir>/label_maker_session, %LOCALAPPDATA%/LabelMaker/sessions/<case>_<fp8>]"""
    out: list[Path] = []
    if image_path is not None:
        main = Path(image_path).parent / SESSION_DIRNAME
        out.append(main)
        out.append(
            main.parent / f"{main.name}_{fp[:8]}"
        )  # ujjlenyomat-szuffixes mappa: ide kerul az ELTERO kephez kotott fo mappa mellett nyitott kep munkamenete
    base = os.environ.get("LOCALAPPDATA") or str(Path.home())
    case = Path(image_path).parent.name if image_path is not None else "unknown"
    out.append(Path(base) / "LabelMaker" / "sessions" / f"{case}_{fp[:8]}")
    return out


def find_session_ex(image_path: Path | None, image_shape, fp: str):
    """Mint find_session, de a retegekkel is: visszaad (irasi_mappa_jeloltek, state|None, mask|None, uzenet, layers{thrombus|periaortic: ndarray|None}).
    Konzisztencia-ellenorzes (verify_layers); ha a munkamenet serult / megszakadt mentes miatt inkonzisztens, az utolso ERVENYES biztonsagi mentes toltodik
    be (a fo fajlokat NEM irja felul; a kovetkezo mentes elott _unverified biztonsagi masolat keszul rola). Megnyitaskor NEM hoz letre fajlt."""
    depth = int(image_shape[0])
    cands = resolve_session_dir(image_path, fp)
    msgs: list[str] = []
    foreign: set[Path] = set()
    for d in cands:
        sp = d / STATUS_NAME
        if not sp.exists():
            continue
        try:
            data = json.loads(sp.read_text(encoding="utf-8"))
            if data.get("format") != STATUS_FORMAT:
                raise ValueError("ismeretlen formatum")
            if (
                list(data.get("image_shape") or []) != [int(x) for x in image_shape]
                or data.get("image_fingerprint_sha1") != fp
            ):
                msgs.append(
                    f"{d}: a mentett munkamenet MAS kephez tartozik (shape/ujjlenyomat) - nem toltom be, nem irom felul."
                )
                foreign.add(d)
                continue
            order = [d] + [c for c in cands if c != d]
            problems = verify_layers(d, data)
            if problems:
                bk = latest_valid_backup(d)
                if bk is None:
                    msgs.append(
                        f"{d}: a munkamenet inkonzisztens ({'; '.join(problems)}), nincs ervenyes biztonsagi mentes - a fajlokat valtoztatas nelkul toltom be."
                    )
                else:
                    bdata = json.loads((bk / STATUS_NAME).read_text(encoding="utf-8"))
                    st = ReviewState.from_dict(bdata, depth)
                    with np.load(bk / "layers.npz", allow_pickle=False) as z:
                        mask = z["manual_mask"].astype(np.uint8) if "manual_mask" in z.files else None
                        layers = {
                            "thrombus": z["thrombus"] if "thrombus" in z.files else None,
                            "periaortic": z["periaortic"] if "periaortic" in z.files else None,
                        }
                    return (
                        order,
                        st,
                        mask,
                        (
                            f"FIGYELEM: a munkamenet inkonzisztens volt ({'; '.join(problems)}); visszaallitva a biztonsagi mentesbol: "
                            f"{bk.name}. A fo fajlok erintetlenek."
                        ),
                        layers,
                    )
            st = ReviewState.from_dict(data, depth)
            mp = d / MASK_NAME
            mask = np.load(mp, allow_pickle=False).astype(np.uint8) if mp.exists() else None
            if mask is not None and tuple(mask.shape) != tuple(image_shape):
                msgs.append(f"{mp}: maszk-meret nem egyezik - nem toltom be.")
                foreign.add(d)
                continue
            layers = {"thrombus": None, "periaortic": None}
            tp = d / THROMBUS_NAME
            if tp.exists():
                try:
                    th = np.load(tp, allow_pickle=False)
                    if tuple(th.shape) == tuple(image_shape):
                        layers["thrombus"] = th
                except Exception as exc:
                    msgs.append(f"{tp.name}: nem olvashato ({exc})")
            pp = d / PERIAORTIC_NAME
            if pp.exists():
                try:
                    pa = np.load(pp, allow_pickle=False)
                    if tuple(pa.shape) == tuple(image_shape):
                        layers["periaortic"] = pa
                except Exception as exc:
                    msgs.append(f"{pp.name}: nem olvashato ({exc})")
            return (
                order,
                st,
                mask,
                (
                    f"Munkamenet visszatoltve: {d}  ({int(st.reviewed.sum())} jovahagyott, "
                    f"{int((st.edited & ~st.reviewed).sum())} szerkesztett-nem-jovahagyott szelet)"
                ),
                layers,
            )
        except Exception as exc:  # serult session: ne irjuk felul csendben
            msgs.append(f"{d}: nem olvashato munkamenet ({exc}) - nem toltom be, nem irom felul.")
            foreign.add(d)
    order = []
    for c in cands:
        c2 = (c.parent / f"{c.name}_{fp[:8]}") if (c in foreign and not c.name.endswith(f"_{fp[:8]}")) else c
        if c2 not in order:
            order.append(c2)
    return order, None, None, " | ".join(msgs), {"thrombus": None, "periaortic": None}


def find_session(image_path: Path | None, image_shape, fp: str):
    """Visszaadja (irasi_mappa_jeloltek, betoltott_state|None, mask|None, uzenet). (Kompatibilis a korabbi hivokkal; a retegekhez: find_session_ex.)"""
    return find_session_ex(image_path, image_shape, fp)[:4]


def import_legacy_mask(mask: np.ndarray, txt_path: Path | None, depth: int) -> ReviewState:
    """Regi (v1) manual_mask.npy betoltese: a v1-ben a modositott szelet = reviewed, ezert reviewed-kent jon be."""
    st = ReviewState(depth)
    idx = None
    if txt_path is not None and Path(txt_path).exists():
        idx = []
        for line in Path(txt_path).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                idx.append(int(line.split(",")[0]))
            except ValueError:
                pass
    if idx is None:
        idx = [int(z) for z in np.where(mask.reshape(mask.shape[0], -1).any(axis=1))[0]]
    for z in idx:
        if 0 <= z < depth:
            st.approve(z, mask[z], note="legacy import (v1: modositott szelet = reviewed)")
    st.source = "legacy_import"
    st._log("legacy_import", None, n_reviewed=int(st.reviewed.sum()))
    return st


def export_reviewed_only(
    state: ReviewState,
    manual_mask: np.ndarray,
    out_root: Path,
    case_id: str,
    label_legend: dict | None = None,
    thrombus: np.ndarray | None = None,
    periaortic: np.ndarray | None = None,
) -> dict:
    """KIZAROLAG a reviewed=True szeletek exportalasa referencia-GT-kent. Az ellenorizetlen szeletek 0-k es NEM jelennek meg
    jovahagyottkent; nem helyettesitjuk predikcioval/regi GT-vel. Az eredeti cimke-azonositok (0,1,2,3) valtozatlanok.
    Uj, idobelyeges mappat hoz letre (nem ir felul semmit). Visszaad: osszegzo dict."""
    rev = state.reviewed_indices()
    if not rev:
        raise ValueError("Nincs reviewed szelet - nincs mit exportalni.")
    out_dir = Path(out_root) / f"reviewed_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    n = 1
    while out_dir.exists():
        out_dir = Path(out_root) / f"reviewed_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{n}"
        n += 1
    out_dir.mkdir(parents=True)
    full = np.zeros_like(manual_mask, dtype=np.uint8)
    full[rev] = manual_mask[rev]
    compact = np.ascontiguousarray(manual_mask[rev], dtype=np.uint8)
    th_rev = None
    hash_mask = manual_mask
    if thrombus is not None:
        th_rev = np.zeros_like(manual_mask, dtype=np.uint8)
        th_rev[rev] = (np.asarray(thrombus)[rev] > 0).astype(np.uint8)
        hash_mask = manual_mask.astype(np.uint8).copy()
        hash_mask[rev] = manual_mask[rev] + 4 * th_rev[rev]
    pa_rev = None
    if periaortic is not None:
        pa_rev = np.zeros_like(manual_mask, dtype=np.uint8)
        pa_rev[rev] = (np.asarray(periaortic)[rev] > 0).astype(np.uint8)
        hash_mask = hash_mask.astype(np.uint8).copy() if hash_mask is manual_mask else hash_mask
        hash_mask[rev] = hash_mask[rev] + 16 * pa_rev[rev]
    d = state.to_dict(hash_mask)
    stem = f"{case_id or 'case'}_reviewed"
    np.save(out_dir / f"{stem}_labels.npy", full)
    extra_files: list[str] = []
    if th_rev is not None:
        np.save(out_dir / f"{stem}_thrombus.npy", th_rev)  # KULON thrombus-maszk (0/1), csak reviewed szeleteken
        both = full.copy()
        both[(th_rev > 0) & (full == 2)] = (
            4  # kombinalt terkep: a thrombus a fal-region BELUL = 4 (a lumen/fal/plaque azonositok valtozatlanok)
        )
        np.save(out_dir / f"{stem}_labels_with_thrombus.npy", both)
        extra_files += [f"{stem}_thrombus.npy", f"{stem}_labels_with_thrombus.npy"]
    if pa_rev is not None:
        np.save(
            out_dir / f"{stem}_periaortic.npy", pa_rev
        )  # KULON periaortic-maszk (0/1), csak reviewed szeleteken; atfedhet a tobbi cimkevel
        extra_files.append(f"{stem}_periaortic.npy")
    np.savez_compressed(
        out_dir / f"{stem}_labels_compact.npz",
        slice_indices=np.asarray(rev, dtype=np.int32),
        labels=compact,
        depth=np.int32(state.depth),
        case_id=np.asarray(case_id),
        **({"periaortic": np.ascontiguousarray(pa_rev[rev])} if pa_rev is not None else {}),
    )
    present = sorted(int(v) for v in np.unique(compact))
    with open(out_dir / f"{stem}_slices.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "case_id",
                "slice_index_0based",
                "gui_slice_1based",
                "reviewed",
                "approved_at",
                "modified_since_approval",
                "last_modified_at",
                "n_background",
                "n_lumen_1",
                "n_wall_thrombus_2",
                "n_plaque_3",
                "n_other_labels",
                "n_thrombus_layer",
                "n_periaortic_layer",
            ]
        )
        for z in rev:
            s = d["slices"].get(str(z), {})
            sl = manual_mask[z]
            cnt = [int((sl == c).sum()) for c in (0, 1, 2, 3)]
            w.writerow(
                [
                    case_id,
                    z,
                    z + 1,
                    True,
                    s.get("approved_at"),
                    s.get("modified_since_approval"),
                    s.get("last_modified_at"),
                    *cnt,
                    int(sl.size - sum(cnt)),
                    (int((th_rev[z] > 0).sum()) if th_rev is not None else ""),
                    (int((pa_rev[z] > 0).sum()) if pa_rev is not None else ""),
                ]
            )
    (out_dir / f"{stem}_slices.txt").write_text(
        "# reviewed (jovahagyott) szeletek - 0-alapu index, 1-alapu GUI szelet\n"
        + "\n".join(f"{z}, {z + 1}" for z in rev)
        + "\n",
        encoding="utf-8",
    )
    summary = {
        "format": "labelmaker_reviewed_export_v1",
        "case_id": case_id,
        "exported_at": now_iso(),
        "image_file": state.image_name,
        "image_shape": state.image_shape,
        "image_fingerprint_sha1": state.image_fp,
        "n_reviewed": len(rev),
        "depth": state.depth,
        "reviewed_slices_0based": rev,
        "n_modified_since_approval": int(
            sum(1 for z in rev if d["slices"].get(str(z), {}).get("modified_since_approval"))
        ),
        "label_ids_present": present,
        "label_legend": label_legend or CLASS_NAMES,
        "policy": "Csak reviewed=True szeletek tartalmaznak cimkeket. A tobbi szelet 0 es NEM ervenyes GT (a reviewed lista az iranyado). "
        "Nincs modell-predikcio vagy korabbi GT behelyettesitve. A cimke-azonositok az eredetiek (a plaque=3 is).",
        "unreviewed_edited_slices_not_exported": state.edited_not_reviewed(),
        "files": [f"{stem}_labels.npy", f"{stem}_labels_compact.npz", f"{stem}_slices.csv", f"{stem}_slices.txt"]
        + extra_files,
        "thrombus_exported": th_rev is not None,
        "thrombus_policy": (
            "A thrombus KULON reteg (0/1), a fal-regioba agyazott; a *_labels_with_thrombus.npy-ban 4-es kod a fal-region belul. "
            "Az AUTOMATIKUS thrombus-jelolt (AAE) NEM ground truth; csak a radiologus altal jovahagyott (reviewed) szeleteken ervenyes."
            if th_rev is not None
            else None
        ),
        "thrombus_voxels_in_reviewed": (int(th_rev.sum()) if th_rev is not None else None),
        "periaortic_exported": pa_rev is not None,
        "periaortic_policy": (
            PERIAORTIC_LEGEND
            + ". A *_periaortic.npy 0/1 reteg csak a reviewed szeleteken ervenyes; az eredeti cimke-azonositok (0,1,2,3,4) valtozatlanok."
            if pa_rev is not None
            else None
        ),
        "periaortic_voxels_in_reviewed": (int(pa_rev.sum()) if pa_rev is not None else None),
        "periaortic_overlap_with_labels_voxels": (
            int(((pa_rev > 0) & (full > 0)).sum()) if pa_rev is not None else None
        ),
        "out_dir": str(out_dir),
    }
    (out_dir / f"{stem}_export.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    return summary
