"""Longitudinalis aortafal-elemzo (kutatasi eszkoz, NEM klinikai) - onallo, kibovitett alkalmazas.

Fulek:
  * Single scan             - a meglevo egy-felveteles nezet es meres (valtozatlan funkcio)
  * Longitudinal comparison - PRE/POST anatomiai correspondence nezet (valtozatlan funkcio)
  * Model Evaluator         - modell-ertekeles a kezi GT-n (a fejlesztoi GT-cache-t igenyli; a csomag nem tartalmaz betegadatot)
  * Kiegyenesites           - UJ: NIfTI CT + aorta-maszk betoltese, kontrollpontok, sajat Eikonal-alapu erkozepvonal, kiegyenesites (validalt unfolding)

Inditas:  LongitudinalAnalysis.exe            (vagy forraskodbol: python longitudinal_app.py)
          LongitudinalAnalysis.exe --version | --selftest
Belso: LongitudinalAnalysis.exe --cli <predict_mask|model_eval_cli> ...   (a torch-os alfolyamat; a GUI hivja)
"""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ.setdefault("QT_API", "pyside6")
for _s in (
    sys.stdout,
    sys.stderr,
):  # a Windows-konzol kodlapja (cp1250/852) nem tudja a nyilakat / ekezeteket -> ne omoljon ossze a naplozas
    try:
        if _s is not None:
            _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
APP_VERSION = "1.0 (TDK melleklet)"
HERE_ROOT = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE_ROOT, os.path.join(HERE_ROOT, "longitudinal"), os.path.join(HERE_ROOT, "eval")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _cli(argv):
    """Alfolyamat-mod: a csomagolt exe sajat maga futtatja a torch-os CLI-ket (nincs kulon Python)."""
    for s in (sys.stdout, sys.stderr):  # ablakos modban is legyen kimenet
        if s is None:
            sys.stdout = sys.stderr = open(os.devnull, "w")
    mod = argv[0]
    if mod not in ("predict_mask", "model_eval_cli"):
        print(f"ismeretlen CLI: {mod}")
        return 2
    m = __import__(mod)
    sys.argv = [mod + ".py", *argv[1:]]
    m.main()
    return 0


if len(sys.argv) > 2 and sys.argv[1] == "--cli":
    sys.exit(_cli(sys.argv[2:]))
if "--version" in sys.argv[1:]:
    print(f"LongitudinalAnalysis {APP_VERSION}")
    sys.exit(0)

import glob
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import appenv

import matplotlib

matplotlib.use("QtAgg")
from PySide6 import QtCore, QtGui, QtWidgets

import gui as G  # a meglevo longitudinalis GUI (valtozatlan osztalyok)
import cl_core as CC  # centerline / kiegyenesites mag (Eikonal + unfolding)
import centerline_qc as QC  # a korabbi kiegyenesito felulet


# ================================================================================================ Single scan / Comparison: adat nelkuli indulas
class LazyTab(QtWidgets.QWidget):
    """Amig nincs betoltott run, egy rovid utmutato + gombok; utana a valodi (valtozatlan) fulet epiti fel."""

    def __init__(self, title, help_text, buttons, factory):
        super().__init__()
        self.factory = factory
        self._lay = QtWidgets.QVBoxLayout(self)
        self.page = QtWidgets.QWidget()
        pl = QtWidgets.QVBoxLayout(self.page)
        pl.addStretch(1)
        lab = QtWidgets.QLabel(f"<h3>{title}</h3>{help_text}")
        lab.setWordWrap(True)
        lab.setTextFormat(QtCore.Qt.RichText)
        lab.setAlignment(QtCore.Qt.AlignCenter)
        pl.addWidget(lab)
        self.status = QtWidgets.QLabel("")
        self.status.setAlignment(QtCore.Qt.AlignCenter)
        self.status.setWordWrap(True)
        for text, slot in buttons:
            b = QtWidgets.QPushButton(text)
            b.setMaximumWidth(360)
            b.clicked.connect(lambda _=False, s=slot: s(self))
            pl.addWidget(b, 0, QtCore.Qt.AlignCenter)
        pl.addWidget(self.status)
        pl.addStretch(2)
        self._lay.addWidget(self.page)
        self.inner = None
        self.runs = {}

    def build(self, *args):
        try:
            QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
            inner = self.factory(*args)
        except Exception as ex:
            import traceback

            traceback.print_exc()
            self.status.setText(f"Betöltési hiba: {type(ex).__name__}: {ex}")
            return
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        self.page.setVisible(False)
        self._lay.addWidget(inner)
        self.inner = inner


def _pick_run(parent, title):
    d = QtWidgets.QFileDialog.getExistingDirectory(parent, title, str(appenv.RESULTS))
    if not d:
        return None
    if not (Path(d) / "inference" / "ct.npy").exists():
        QtWidgets.QMessageBox.critical(
            parent, "Hiba", "A mappában nincs inference/ct.npy (Stage 2 run-mappa kell: run_YYYYMMDD_HHMMSS)."
        )
        return None
    return d


def _single_open(tab):
    d = _pick_run(tab, "Stage 2 run megnyitása (Single scan)")
    if d:
        tab.build(d)


def _cmp_pick(role):
    def f(tab):
        d = _pick_run(tab, f"{role} run megnyitása")
        if d:
            tab.runs[role] = d
            tab.status.setText("  |  ".join(f"{k}: {Path(v).parent.name}/{Path(v).name}" for k, v in tab.runs.items()))
            if "PRE" in tab.runs and "POST" in tab.runs:
                tab.build(tab.runs["PRE"], tab.runs["POST"])

    return f


NO_DATA = (
    "Ez a csomag <b>nem tartalmaz betegadatot</b>. Nyisd meg a saját Stage 2 run-mappádat "
    "(<code>run_*/inference/ct.npy</code>, <code>labels_*.npy</code>, <code>spacing.json</code>, <code>summary.json</code>). "
    f"Alapértelmezett keresési hely: <code>{appenv.RESULTS}</code>."
)


def make_single():
    runs = sorted(glob.glob(str(appenv.RESULTS / "*" / "run_*")))
    t = LazyTab("Single scan", NO_DATA, [("Run megnyitása…", _single_open)], lambda d: G.SingleScanTab(d))
    if runs:
        t.build(runs[-1])
    return t


def make_compare():
    pre, post = G.find_pair()
    t = LazyTab(
        "Longitudinal comparison",
        NO_DATA + "<br>Válaszd ki az első (PRE) és a második (POST) időpont run-mappáját.",
        [("PRE run megnyitása…", _cmp_pick("PRE")), ("POST run megnyitása…", _cmp_pick("POST"))],
        lambda a, b: G.ComparisonTab(a, b),
    )
    if pre and post:
        t.build(pre, post)
    return t


def make_evaluator():
    ev = G.ModelEvaluatorTab()
    ev.status.setText(
        "Megjegyzés: a kiértékeléshez a fejlesztői kézi GT-gyorsítótár szükséges (betegadat, nincs a csomagban); anélkül a futtatás hibaüzenettel áll le."
    )
    return ev


# ================================================================================================ Kiegyenesites ful
class StraightenTab(QtWidgets.QWidget):
    """NIfTI CT + aorta-maszk -> kontrollpontok -> sajat Eikonal centerline -> kiegyenesites. A korabbi, kulon ablakban indulo
    felulet (centerline_qc.MainWindow) valtozatlan funkcioval, ebbe a fulbe beagyazva."""

    def __init__(self):
        super().__init__()
        self.win = None
        self.stack = QtWidgets.QStackedLayout(self)
        page = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(page)
        v.addStretch(1)
        info = QtWidgets.QLabel(
            "<h3>Kiegyenesítés (érközépvonal + straightening)</h3>"
            "Töltsd be az <b>eredeti CT-t</b> és az <b>aorta-maszkot</b> (NIfTI, azonos geometria). A saját <b>Eikonal-alapú</b> módszer kiszámítja az "
            "érközépvonalat, a <b>kontrollpontok</b> (Ctrl+bal klikk / A) hozzáadásával, mozgatásával és törlésével javítható, majd a validált "
            "eljárással (0,5 mm, ROI 140 mm) <b>kiegyenesíthető</b> a CT. Az eredmények a kimeneti mappába kerülnek.<br>"
            "Az aorta-maszkot (pl. TotalSegmentator) előre kell elkészíteni; a program nem szegmentál."
        )
        info.setWordWrap(True)
        info.setTextFormat(QtCore.Qt.RichText)
        info.setMaximumWidth(900)
        v.addWidget(info, 0, QtCore.Qt.AlignCenter)
        form = QtWidgets.QFormLayout()
        fw = QtWidgets.QWidget()
        fw.setLayout(form)
        fw.setMaximumWidth(900)
        self.e_ct, self.e_mask, self.e_out = QtWidgets.QLineEdit(), QtWidgets.QLineEdit(), QtWidgets.QLineEdit()
        self.e_out.setPlaceholderText(f"(üres = {appenv.STRAIGHTENING}\\<eset>)")
        for label, e, mode in (
            ("Eredeti CT (NIfTI):", self.e_ct, "ct"),
            ("Aorta-maszk (NIfTI):", self.e_mask, "mask"),
            ("Kimeneti mappa (opcionális):", self.e_out, "out"),
        ):
            row = QtWidgets.QHBoxLayout()
            row.addWidget(e, 1)
            b = QtWidgets.QPushButton("Tallózás…")
            b.clicked.connect(lambda _=False, m=mode: self._browse(m))
            row.addWidget(b)
            rw = QtWidgets.QWidget()
            rw.setLayout(row)
            row.setContentsMargins(0, 0, 0, 0)
            form.addRow(label, rw)
        v.addWidget(fw, 0, QtCore.Qt.AlignCenter)
        self.b_load = QtWidgets.QPushButton("Betöltés és középvonal-számítás")
        self.b_load.setMaximumWidth(360)
        self.b_load.clicked.connect(self.load)
        v.addWidget(self.b_load, 0, QtCore.Qt.AlignCenter)
        self.msg = QtWidgets.QLabel("")
        self.msg.setWordWrap(True)
        self.msg.setAlignment(QtCore.Qt.AlignCenter)
        v.addWidget(self.msg)
        v.addStretch(2)
        self.stack.addWidget(page)

    def _browse(self, mode):
        if mode == "out":
            d = QtWidgets.QFileDialog.getExistingDirectory(
                self, "Kimeneti mappa", self.e_out.text() or str(appenv.STRAIGHTENING)
            )
            if d:
                self.e_out.setText(d)
            return
        start = str(Path(self.e_ct.text()).parent) if self.e_ct.text() else ""
        p, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Eredeti CT (NIfTI)" if mode == "ct" else "Aorta-maszk (NIfTI, azonos geometria)",
            start,
            "NIfTI (*.nii *.nii.gz)",
        )
        if p:
            (self.e_ct if mode == "ct" else self.e_mask).setText(p)
            if mode == "ct" and not self.e_mask.text():
                for c in ("ts_aorta.nii.gz", "aorta_mask.nii.gz", "aorta.nii.gz"):
                    if (Path(p).parent / c).exists():
                        self.e_mask.setText(str(Path(p).parent / c))
                        break

    def load(self, ct=None, mask=None, out=None):
        ct, mask, out = (
            (ct or self.e_ct.text().strip()),
            (mask or self.e_mask.text().strip()),
            (out or self.e_out.text().strip() or None),
        )
        if not ct or not mask:
            self.msg.setText("Add meg az eredeti CT-t és az aorta-maszkot.")
            return None
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        self.msg.setText("Betöltés…")
        QtWidgets.QApplication.processEvents()
        try:
            case = CC.load_case(ct=ct, mask=mask, out=out, log=lambda *a: None)
        except Exception as ex:
            self.msg.setText(f"Betöltési hiba: {ex}")
            QtWidgets.QMessageBox.critical(self, "Betöltési hiba", str(ex))
            return None
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        win = QC.MainWindow(case)
        win.embed_host = self
        self.set_window(win)
        return win

    def set_window(self, win):
        old = self.win
        win.setWindowFlags(QtCore.Qt.WindowType.Widget)  # ne kulon ablak legyen, hanem a ful tartalma
        self.stack.addWidget(win)
        self.stack.setCurrentWidget(win)
        win.show()
        self.win = win
        if old is not None and old is not win:
            try:
                old.close()
            finally:
                self.stack.removeWidget(old)
                old.deleteLater()

    def shutdown(self):
        if self.win is not None:
            self.win.close()


# ================================================================================================ foablak
class Main(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"Aortafal — longitudinális elemző {APP_VERSION}  (kutatási eszköz, nem klinikai)")
        self.resize(1650, 1000)
        self.tabs = QtWidgets.QTabWidget()
        self.setCentralWidget(self.tabs)
        self.single = make_single()
        self.cmp = make_compare()
        self.ev = make_evaluator()
        self.straight = StraightenTab()
        self.tabs.addTab(self.single, "Single scan")
        self.tabs.addTab(self.cmp, "Longitudinal comparison")
        self.tabs.addTab(self.ev, "Model Evaluator")
        self.tabs.addTab(self.straight, "Kiegyenesítés")

    def closeEvent(self, e):
        try:
            self.straight.shutdown()
        finally:
            e.accept()


# ================================================================================================ onteszt (fejnelkul)
def make_phantom(dst: Path):
    """Szintetikus, gorbult 'ér' (NEM betegadat): CT + aorta-maszk NIfTI. Demo es teszt."""
    import SimpleITK as sitk

    sx, sy, sz = 0.8, 0.8, 1.0
    nx, ny, nz = 150, 150, 230
    zz = np.arange(nz) * sz
    cx = 60 + 22 * np.sin(zz / 70.0 * np.pi)
    cy = 60 + 14 * (1 - np.cos(zz / 110.0 * np.pi))
    rad = 10 + 5 * np.exp(-(((zz - 120) / 35.0) ** 2))
    Y, X = np.meshgrid(np.arange(ny) * sy, np.arange(nx) * sx, indexing="ij")
    ct = np.full((nz, ny, nx), -60.0, np.float32)
    mask = np.zeros((nz, ny, nx), np.uint8)
    for k in range(nz):
        d = np.hypot(X - cx[k], Y - cy[k])
        ct[k][d <= rad[k] + 2.5] = 45.0
        ct[k][d <= rad[k] - 0.5] = 330.0
        mask[k][d <= rad[k] + 2.5] = 1
    rng = np.random.default_rng(0)
    ct += rng.normal(0, 6, ct.shape).astype(np.float32)
    for arr, name, dt in (
        (ct, "phantom_ct.nii.gz", sitk.sitkFloat32),
        (mask, "phantom_aorta_mask.nii.gz", sitk.sitkUInt8),
    ):
        im = sitk.GetImageFromArray(arr.astype(np.float32) if dt == sitk.sitkFloat32 else arr)
        im.SetSpacing((sx, sy, sz))
        im.SetOrigin((-60.0, -60.0, 0.0))
        sitk.WriteImage(sitk.Cast(im, dt), str(dst / name))
    return dst / "phantom_ct.nii.gz", dst / "phantom_aorta_mask.nii.gz"


def selftest():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    fails = []

    def check(c, m):
        print(("OK   " if c else "FAIL ") + m, flush=True)
        if not c:
            fails.append(m)

    w = Main()
    w.show()
    names = [w.tabs.tabText(i) for i in range(w.tabs.count())]
    check(names == ["Single scan", "Longitudinal comparison", "Model Evaluator", "Kiegyenesítés"], f"fülek: {names}")
    check(appenv.DATA_ROOT.exists() and appenv.RESULTS.exists(), f"adatmappa: {appenv.DATA_ROOT}")
    check(Path(appenv.MODELS_DIR).joinpath("best_model.pt").exists(), f"mellékelt modell: {appenv.MODELS_DIR}")
    tmp = Path(tempfile.mkdtemp(prefix="aorta_selftest_"))
    ct, mk = make_phantom(tmp)
    win = w.straight.load(str(ct), str(mk), str(tmp / "out"))
    check(win is not None, "Kiegyenesítés fül: CT + maszk betöltve (fantom)")
    w.tabs.setCurrentWidget(w.straight)
    rc = QC.run_selftest(win)
    check(
        rc == 0,
        "a beágyazott Kiegyenesítés teljes folyamat-önteszt (centerline, CP szerkesztés, kiegyenesítés, jóváhagyás)",
    )

    # --- a torch-os alfolyamat (Run prediction) a mellékelt modellel, a fantom kiegyenesített CT-jének egy szakaszán
    import subprocess
    import SimpleITK as sitk

    st = Path(win.case.out_dir) / "straightened" / "straightened_ct.nii.gz"
    check(st.exists(), "a kiegyenesített CT kimenet létezik")
    big = sitk.ReadImage(str(st))
    z0 = max(0, big.GetSize()[2] // 2 - 20)
    small = tmp / "small_straightened.nii.gz"
    sitk.WriteImage(big[:, :, z0 : z0 + 40], str(small))
    p = subprocess.run(
        appenv.cli_cmd(
            "predict_mask",
            [
                "--straightened-ct",
                str(small),
                "--model-run",
                appenv.MODELS_DIR,
                "--threshold",
                "0.84",
                "--case",
                "selftest_phantom",
            ],
        ),
        capture_output=True,
        text=True,
        timeout=1500,
    )
    res = None
    for line in reversed((p.stdout or "").strip().splitlines()):
        try:
            res = json.loads(line)
            break
        except Exception:
            continue
    check(
        res is not None and res.get("ok") and Path(res["mask_final"]).exists(),
        f"predict_mask alfolyamat (mellékelt modell): {(res or {}).get('selector_label') or (p.stderr or '')[-300:]}",
    )

    # --- Model Evaluator: GT-adat nélkül érthető hibaüzenettel áll le (nem összeomlás)
    if not os.environ.get("AORTA_GT_CACHE"):
        pe = subprocess.run(
            appenv.cli_cmd("model_eval_cli", ["--model-run", appenv.MODELS_DIR, "--threshold", "0.84"]),
            capture_output=True,
            text=True,
            timeout=600,
        )
        ev = None
        for line in reversed((pe.stdout or "").strip().splitlines()):
            try:
                ev = json.loads(line)
                break
            except Exception:
                continue
        check(
            ev is not None and ev.get("ok") is False and "GT" in str(ev.get("error")),
            "Model Evaluator: GT-adat nélkül érthető hibaüzenet",
        )

    # --- opcionális: valódi Stage 2 run-ok (csak ha megadod: --run <run_mappa> [--run2 <run_mappa>])
    def arg(n):
        return sys.argv[sys.argv.index(n) + 1] if n in sys.argv else None

    if arg("--run"):
        w.single.build(arg("--run"))
        inner = w.single.inner
        check(inner is not None and inner.panel.N > 0, f"Single scan: run betöltve ({w.single.status.text()})")
        if inner is not None:
            inner._calc()
            inner._export("json")
            check(
                bool(inner.summary.text()) and inner.expmsg.text().startswith("mentve"),
                "Single scan: régió-számítás + export",
            )
        if arg("--run2"):
            w.cmp.build(arg("--run"), arg("--run2"))
            check(w.cmp.inner is not None, "Longitudinal comparison: PRE/POST betöltve")
    w.close()
    print("\nSELFTEST", "PASS" if not fails else f"FAIL ({len(fails)})")
    return 0 if not fails else 1


def main():
    if "--selftest" in sys.argv[1:]:
        return selftest()
    if "--make-phantom" in sys.argv[1:]:
        d = Path(sys.argv[sys.argv.index("--make-phantom") + 1])
        d.mkdir(parents=True, exist_ok=True)
        print(*make_phantom(d))
        return 0
    app = QtWidgets.QApplication(sys.argv)
    w = Main()
    w.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
