"""Szabalyalapu utofeldolgozas a wall-predikcion. Mindegyik fuggveny a TELJES kotetre dolgozik
(pred [Z,H,W] argmax + wprob [Z,H,W] a fal-valoszinuseg), es javitott pred-et ad vissza.
Ezek a megfigyelt visszatero hibat celozzak: szisztematikus ~1-2px kulso TUL-szegmentalas + szorvanyos komponensek + z-jitter.

1) pp_threshold  : fal-konfidencia kalibracio  -- a bizonytalan (alacsony wprob) fal-pixeleket hatterre veszi (a kulso ~1px gyuru levagasa)
2) pp_small_cc   : kis kulonallo komponensek eltavolitasa (szorvanyos fal/lumen blobok)
3) pp_zsmooth    : enyhe z-iranyu (tengely menti) simitas -- szeletenkenti jitter csokkentese, a GAP-eket (run-hatarokat) nem lepi at
"""

from __future__ import annotations
import numpy as np


def _runs(vsi):
    vsi = np.asarray(vsi)
    runs = []
    s = 0
    for i in range(1, len(vsi)):
        if int(vsi[i]) != int(vsi[i - 1]) + 1:
            runs.append((s, i - 1))
            s = i
    runs.append((s, len(vsi) - 1))
    return runs


def pp_threshold(pred, wprob, t):
    """WALL-ONLY, KULSO-HATAR threshold: a fal (argmax==2) alacsony (wprob<t) pixeleit hatterre veszi, DE csak a KULSO
    hataron — a fal eltavolitasa utan a ver belsejeben keletkezo hatter-lyukakat visszatolti FALnak, hogy NE lyukassza
    ki a lument/er belsejet. A LUMEN (argmax==1) maszkot SEMMILYEN modon nem valtoztatja. t a [0,1] tartomanyban:
    t=0 -> teljes argmax-fal marad; t=1 -> gyakorlatilag csak a legmagabb-konfidenciaju fal marad (kivul trimmelve)."""
    from scipy.ndimage import binary_fill_holes

    out = pred.copy()
    for z in range(pred.shape[0]):
        sl = out[z]
        low = (sl == 2) & (wprob[z] < t)  # csak fal-pixelek; a lumen (==1) erintetlen
        if not low.any():
            continue
        sl[low] = 0
        ves = sl > 0
        interior = binary_fill_holes(ves) & ~ves  # a ver belsejeben keletkezett lyukak (belso perem) -> vissza fal
        if interior.any():
            sl[interior] = 2  # csak a KULSO peremet vagtuk le; belso lyuk nincs; lumen valtozatlan
    return out


def pp_small_cc(pred, min_wall=20, min_lumen=20):
    """Szeletenkent: a min_wall-nal kisebb fal- es min_lumen-nal kisebb lumen-komponenseket torli (szorvanyos blobok)."""
    from scipy.ndimage import label

    out = pred.copy()
    for i in range(pred.shape[0]):
        for cls, mn in ((2, min_wall), (1, min_lumen)):
            m = out[i] == cls
            if not m.any():
                continue
            lab, n = label(m)
            if n <= 1 and m.sum() >= mn:
                continue
            for c in range(1, n + 1):
                cc = lab == c
                if cc.sum() < mn:
                    out[i][cc] = 0
    return out


def pp_zsmooth(pred, vsi, window=1, classes=(0, 1, 2)):
    """Tengely menti tobbsegi szures (+-window szelet) a FOLYTONOS run-okon belul (gap-et nem lep at). window=1 -> 3-szeletes ablak."""
    out = pred.copy()
    for rs, re in _runs(vsi):
        block = pred[rs : re + 1]
        Z = block.shape[0]
        if Z < 3:
            continue
        sm = block.copy()
        for i in range(Z):
            a = max(0, i - window)
            b = min(Z, i + window + 1)
            win = block[a:b]
            # per-osztaly szavazat, a legtobb elofordulasu osztaly nyer (dontetlennel az eredeti marad)
            counts = np.stack([(win == c).sum(0) for c in classes], 0)  # [C,H,W]
            best = np.array(classes)[counts.argmax(0)]
            # csak ott irjuk felul, ahol egyertelmu tobbseg van (>fele az ablaknak)
            maxc = counts.max(0)
            clear = maxc > (b - a) / 2.0
            cur = block[i]
            sm[i] = np.where(clear, best, cur)
        out[rs : re + 1] = sm
    return out


def apply_chain(pred, wprob, vsi, t=None, min_wall=None, zsmooth=None):
    """Lancolt utofeldolgozas a megadott lepesekkel (sorrend: threshold -> small_cc -> zsmooth)."""
    out = pred
    if t is not None:
        out = pp_threshold(out, wprob, t)
    if min_wall is not None:
        out = pp_small_cc(out, min_wall=min_wall, min_lumen=min_wall)
    if zsmooth is not None:
        out = pp_zsmooth(out, vsi, window=zsmooth)
    return out
