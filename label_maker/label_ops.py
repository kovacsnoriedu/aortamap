"""Label Maker: a negy cimke (lumen / wall / thrombus / periaortic) szerkesztesi muveletei — Qt-mentes, headless tesztelheto.

Adatmodell (a mentesi formatum valtozatlan; az uj cimke KULON reteg, igy a regi mentesek es a lumen/fal maszk erintetlenek):
  mask  [H,W] uint8   0 hatter, 1 lumen, 2 fal-REGIO (fal + thrombus egyutt, mint a modell/GT 2-es cimkeje), 3 plaque
  thr   [H,W] uint8   0/1 thrombus; MINDIG a mask==2 regio reszhalmaza (nested invarians)
  peri  [H,W] uint8   0/1 PERIAORTIC (manualis cimke a periaortikus elteres jelolesere; a modell nem predikalja). FUGGETLEN reteg: barmely masik
                      cimkevel atfedhet, ezert a rajzolasa / torlese / masolasa SEMMILYEN masik cimkevel nem hat kolcson (nincs adatvesztes).
Az 'exkluziv' cimkek (pixelenkent pontosan egy): lumen = mask==1 ; wall = mask==2 & thr==0 ; thrombus = thr==1 (& mask==2) ; plaque = mask==3.
A periaortic = peri==1 (nem exkluziv).

Szerkesztesi szabaly: az AKTIV cimke mindig felulirja a masikat a rajzolt teruleten (lumen / wall / thrombus kozott), igy egyik cimke sem
akadalyozza a masik kezi javitasat; az invarians (thrombus ⊂ fal-regio) automatikusan megmarad. A periaortic ettol fuggetlen: nem irja felul, es
nem is irhatja felul a masik cimke.
  Draw   lumen    mask=1, thr=0          Draw wall  mask=2, thr=0 (tiszta fal)       Draw thrombus  mask=2, thr=1 (plaque-ot nem irja)
  Erase  lumen    csak a lumen-pixelek -> 0     Erase wall  csak a TISZTA fal-pixelek -> 0 (a thrombus marad)     Erase thrombus  thr=0 (a fal-regio marad)
  Draw periaortic  peri=1 (a mask / thr valtozatlan)       Erase periaortic  peri=0 (a mask / thr valtozatlan)
Mentesi cimke-prioritas (kombinalt terkep): lumen(1) > plaque(3) > thrombus(4) > wall(2) > hatter — ld. combined_map(). A periaortic NINCS a kombinalt
terkepben (atfedhet); kulon 0/1 reteg-fajlban mentodik / exportalodik.
"""

from __future__ import annotations

import numpy as np

LUMEN, WALL, PLAQUE, THROMBUS, PERIAORTIC = 1, 2, 3, 4, 5
NAMES = {LUMEN: "lumen", WALL: "wall", PLAQUE: "plaque", THROMBUS: "thrombus", PERIAORTIC: "periaortic"}


def label_set(mask: np.ndarray, thr: np.ndarray | None, label: int, peri: np.ndarray | None = None) -> np.ndarray:
    """Az adott cimke pixel-halmaza (bool, mask alakja). A periaortic fuggetlen reteg (nem exkluziv)."""
    t = (thr > 0) if thr is not None else np.zeros(mask.shape, bool)
    if label == LUMEN:
        return mask == LUMEN
    if label == WALL:
        return (mask == WALL) & ~t
    if label == PLAQUE:
        return mask == PLAQUE
    if label == THROMBUS:
        return t & (mask == WALL)
    if label == PERIAORTIC:
        return (peri > 0) if peri is not None else np.zeros(mask.shape, bool)
    raise ValueError(f"ismeretlen cimke: {label}")


def paint(
    mask: np.ndarray, thr: np.ndarray | None, region: np.ndarray, label: int, draw: bool, peri: np.ndarray | None = None
) -> None:
    """A `region` (bool) teruleten rajzol / torol; mask, thr es peri IN PLACE (view is lehet). thr=None: nincs thrombus-reteg; peri=None: nincs
    periaortic-reteg. A periaortic rajzolasa / torlese CSAK a peri-reteget irja; a lumen / wall / thrombus muveletek a peri-reteget nem erintik."""
    if not region.any():
        return
    if label == PERIAORTIC:
        if peri is None:
            raise ValueError("a periaortic-reteg nincs inicializalva")
        peri[region] = 1 if draw else 0
        return
    if label == THROMBUS and thr is None:
        raise ValueError("a thrombus-reteg nincs inicializalva")
    if draw:
        if label == THROMBUS:
            sel = region & (mask != PLAQUE)
            mask[sel] = WALL
            thr[sel] = 1
        else:
            mask[region] = label
            if thr is not None:
                thr[region] = 0
    else:
        if label == THROMBUS:
            thr[region] = 0
        elif label == WALL:
            sel = region & (mask == WALL)
            if thr is not None:
                sel &= ~(thr > 0)
            mask[sel] = 0
        else:
            mask[region & (mask == label)] = 0


def paste_label(
    src_mask: np.ndarray,
    src_thr: np.ndarray | None,
    dst_mask: np.ndarray,
    dst_thr: np.ndarray | None,
    label: int,
    src_peri: np.ndarray | None = None,
    dst_peri: np.ndarray | None = None,
) -> int:
    """Az aktiv cimke maszkjanak masolasa a forras-szeletrol a celszeletre (IN PLACE a celon): a cel regi, azonos cimkeju pixelei torlodnek,
    majd a forras pixelei rakerulnek (lumen / wall / thrombus: felulirva a masik cimkeket; periaortic: CSAK a peri-reteg valtozik, a masik cimkek
    erintetlenek). Visszaadja a bemasolt pixelek szamat."""
    src = label_set(src_mask, src_thr, label, src_peri)
    paint(dst_mask, dst_thr, label_set(dst_mask, dst_thr, label, dst_peri), label, draw=False, peri=dst_peri)
    paint(dst_mask, dst_thr, src, label, draw=True, peri=dst_peri)
    return int(src.sum())


def combined_map(mask: np.ndarray, thr: np.ndarray | None) -> np.ndarray:
    """Mentesi/export kombinalt terkep a KOVETKEZETES prioritassal: lumen(1) > plaque(3) > thrombus(4) > wall(2) > hatter(0).
    (A nested invarians miatt thrombus csak a fal-regioban van, ezert lumennel/plaque-kal nem utkozik; a prioritas az esetleges serult bemenetre vedi a kimenetet.)
    A periaortic reteg (atfedhet) NEM resze; kulon fajl."""
    out = mask.astype(np.uint8, copy=True)
    if thr is not None:
        out[(thr > 0) & (out == WALL)] = THROMBUS
    return out


def enforce_nesting(mask: np.ndarray, thr: np.ndarray | None) -> int:
    """Biztonsagi halo (pl. betoltott regi/serult adatra): a thrombus-pixelek, amelyek nincsenek fal-regioban, torlodnek. Visszaadja a torolt pixelek szamat."""
    if thr is None:
        return 0
    bad = (thr > 0) & (mask != WALL)
    n = int(bad.sum())
    if n:
        thr[bad] = 0
    return n
