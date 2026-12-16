"""Ellenorzo/mero GUI a Stage 2 eredmenyhez (PySide6, torch NELKUL — csak a mentett kimenetek).

Tabok:
  • Single scan          — a jol bevalt egy-felveteles nezet (kereszt + longitudinal + info + osszecsukhato regionalis panel).
  • Longitudinal comparison — ugyanannak a betegnek ket idopontja (PRE/POST) egymas mellett, ANATOMIAI correspondence
    (`PRE s ↔ POST s`, NEM slice-index) alapjan szinkronizalva; kezzel modosithato horgonyokkal.

A meresek a Stage 2 swise_metrics.csv-bol jonnek (region_stats), NINCS uj meresi logika.
wall area = total vessel area − lumen area ;  total vessel area = lumen + wall (outer kontur).
Ez az iteracio MEG NEM szamit PRE–POST falvastagsag/terfogat kulonbseget — csak correspondence + szinkron viewer.

Futtatas (3.12, PySide6):  py -3.12 longitudinal/gui.py
"""

from __future__ import annotations
import argparse, glob, json, os, subprocess, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # appenv (a csomag gyokerben)
import appenv
import region_stats as RS
import correspondence as CO

try:  # OPCIONALIS spektralis csatornak (Single scan); hiba/hianyzas eseten a funkcio egyszeruen nem elerheto
    import spectral as SPEC
except Exception:  # pragma: no cover
    SPEC = None
try:
    import spectral_roi_gui as SRG  # OPCIONALIS Spectral ROI Analysis ablak
except Exception:  # pragma: no cover
    SRG = None

import matplotlib

matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as Canvas
from matplotlib.figure import Figure
from skimage.measure import find_contours
from PySide6 import QtWidgets, QtCore, QtGui

COL = np.array([[0, 0, 0], [0.15, 0.5, 1.0], [1.0, 0.35, 0.2]])
ANCHOR_COLORS = ["#ffcc00", "#ff5bd8", "#5bff9d", "#5bd8ff", "#ff8c42", "#c46bff"]
# inference (torch) alfolyamat interpretere — HORDOZHATO: az AORTA_PY313 kornyezeti valtozobol,
# kulonben a fejlesztoi gep 3.13-a. A munkatars a sajat torch-os Python-jara allitsa: set AORTA_PY313=C:\...\python.exe
PY313 = sys.executable  # csomagolt valtozatban az exe sajat maga (appenv.cli_cmd); forraskodbol az aktualis interpreter
PREDICT_MASK = str(HERE / "predict_mask.py")
DEF_MODELS = appenv.MODELS_DIR

WALL_THICKNESS_DOC = (
    "Mean wall thickness — definicio (Stage 2, measure.py::measure_slice; VALTOZATLAN):\n"
    "• distance_transform_edt(NEM lumen) × in_plane_spacing → minden pixel tavolsaga a legkozelebbi lumen-pixelig (mm).\n"
    "• Meresi pontok: a kulso (total vessel) kontur pixelei (outer & NEM erosion(outer)).\n"
    "• Ertek/pont: az adott kontur-pixel legrovidebb tavolsaga a lumenig (a falon at).\n"
    "• MINDEN kulso-kontur pixel egy minta (izotrop DT, nem szog szerinti). Atlaguk = mean wall thickness.\n"
    "• Egyseg: mm (0.46875 mm/px). A θ-mintas T(s,θ) terkep KULON termek.\n\n"
    "Region length = n_slices × longitudinal_spacing ;  Volume = Σ area_i × longitudinal_spacing (spacing a metadatabol)."
)


def all_runs():
    return sorted(glob.glob(str(appenv.RESULTS / "*" / "run_*")))


# =============================================================== egy felvetel panelje
class ScanPanel(QtWidgets.QWidget):
    sliceChanged = QtCore.Signal(int)
    maskChanged = QtCore.Signal()
    orientationChanged = QtCore.Signal()
    loaded = QtCore.Signal()

    def __init__(self, title, spectral=False):
        super().__init__()
        self.run = None
        self.anchors_slice = []
        self.valid = None  # [(slice_idx, name, used)]
        self.flip_lr = False
        self.flip_ud = False
        self.rot_angle = 0.0  # CSAK megjelenites (adat/meres valtozatlan)
        self._cross_view = None
        self._long_view = None
        self._pan = None  # zoom/pan allapot (display-only)
        # --- opcionalis spektralis csatorna (CSAK a hatterkep; kontur/meres/szelet/zoom valtozatlan) ---
        self.spectral_enabled = bool(spectral) and SPEC is not None
        self.spec = None
        self.channel_key = None
        self._chan_win = {}
        self._qc_text = ""
        v = QtWidgets.QVBoxLayout(self)
        bar = QtWidgets.QHBoxLayout()
        v.addLayout(bar)
        self.title = QtWidgets.QLabel(f"<b>{title}</b>")
        bar.addWidget(self.title)
        b_open = QtWidgets.QPushButton("Open run…")
        b_open.clicked.connect(self._open_run)
        bar.addWidget(b_open)
        bar.addWidget(QtWidgets.QLabel("Mask:"))
        self.mask_combo = QtWidgets.QComboBox()
        self.mask_combo.currentTextChanged.connect(self._on_mask)
        bar.addWidget(self.mask_combo, 1)
        b_mf = QtWidgets.QPushButton("Mask file…")
        b_mf.clicked.connect(self._open_mask_file)
        bar.addWidget(b_mf)
        if self.spectral_enabled:
            self._build_channel_row(v)

        vsplit = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        v.addWidget(vsplit, 8)  # atmerethezheto cross/longitudinal
        self.fig = Figure(figsize=(4.5, 5.0))
        self.canvas = Canvas(self.fig)
        self.ax = self.fig.add_subplot(111)
        self.ax.set_xticks([])
        self.ax.set_yticks([])
        self.canvas.setMinimumHeight(220)
        vsplit.addWidget(self.canvas)
        self.lfig = Figure(figsize=(4.5, 1.8))
        self.lcanvas = Canvas(self.lfig)
        self.lax = self.lfig.add_subplot(111)
        self.lax.set_xticks([])
        self.lax.set_yticks([])
        self.lcanvas.setMinimumHeight(110)
        vsplit.addWidget(self.lcanvas)
        vsplit.setSizes([500, 200])
        # (a longitudinal kattintas-ugras a kozos _on_press/_on_release-ben van, hogy ne utkozzon a pannal)

        row = QtWidgets.QHBoxLayout()
        v.addLayout(row)
        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider.valueChanged.connect(self._on_slice)
        row.addWidget(QtWidgets.QLabel("Slice:"))
        row.addWidget(self.slider, 1)
        self.spin = QtWidgets.QSpinBox()
        self.spin.valueChanged.connect(self._on_slice)
        row.addWidget(self.spin)

        tog = QtWidgets.QHBoxLayout()
        v.addLayout(tog)
        self.cb_seg = QtWidgets.QCheckBox("Seg")
        self.cb_lum = QtWidgets.QCheckBox("Lumen")
        self.cb_wall = QtWidgets.QCheckBox("Wall")
        self.cb_cont = QtWidgets.QCheckBox("Contours")
        for c in (self.cb_seg, self.cb_lum, self.cb_wall, self.cb_cont):
            c.setChecked(True)
            c.stateChanged.connect(self._redraw)
            tog.addWidget(c)
        tog.addWidget(QtWidgets.QLabel("Opacity:"))
        self.opacity = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.opacity.setRange(0, 100)
        self.opacity.setValue(45)
        self.opacity.setMaximumWidth(110)
        self.opacity.valueChanged.connect(self._redraw)
        tog.addWidget(self.opacity)
        self.cc_cb = QtWidgets.QCheckBox("Keep main vessel component only")
        self.cc_cb.setToolTip(RS.CC_DOC)
        self.cc_cb.stateChanged.connect(self._toggle_cc)
        tog.addWidget(self.cc_cb)

        # --- orientacio (CSAK megjelenites) + nezet-reset ---
        orow = QtWidgets.QHBoxLayout()
        v.addLayout(orow)
        orow.addWidget(QtWidgets.QLabel("Orient:"))
        self.cb_flr = QtWidgets.QCheckBox("Flip LR")
        self.cb_fud = QtWidgets.QCheckBox("Flip UD")
        for c in (self.cb_flr, self.cb_fud):
            c.stateChanged.connect(self._orient_changed)
            orow.addWidget(c)
        orow.addWidget(QtWidgets.QLabel("Rot°:"))
        self.angle_spin = QtWidgets.QDoubleSpinBox()
        self.angle_spin.setRange(-180, 180)
        self.angle_spin.setSingleStep(1.0)
        self.angle_spin.setDecimals(1)
        self.angle_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.angle_slider.setRange(-1800, 1800)
        self.angle_slider.setMaximumWidth(140)
        self.angle_spin.valueChanged.connect(lambda v: self._set_angle(v, from_spin=True))
        self.angle_slider.valueChanged.connect(lambda v: self._set_angle(v / 10.0, from_spin=False))
        orow.addWidget(self.angle_spin)
        orow.addWidget(self.angle_slider)
        b_ro = QtWidgets.QPushButton("Reset orient")
        b_ro.clicked.connect(self._reset_orient)
        orow.addWidget(b_ro)
        b_reset = QtWidgets.QPushButton("Reset view")
        b_reset.clicked.connect(self._reset_view)
        orow.addWidget(b_reset)
        orow.addStretch(1)
        # zoom (Ctrl+gorgo) + pan (huzas) mindket vasznon — CSAK megjelenites
        for cv, ax in ((self.canvas, self.ax), (self.lcanvas, self.lax)):
            cv.mpl_connect("scroll_event", self._on_scroll)
            cv.mpl_connect("button_press_event", self._on_press)
            cv.mpl_connect("motion_notify_event", self._on_motion)
            cv.mpl_connect("button_release_event", self._on_release)

        # --- inference (uj prediction a betoltott straightened CT-n, kivalasztott modellbol) ---
        inf = QtWidgets.QHBoxLayout()
        v.addLayout(inf)
        inf.addWidget(QtWidgets.QLabel("Model:"))
        self.model_lbl = QtWidgets.QLineEdit()
        self.model_lbl.setReadOnly(True)
        self.model_dir = DEF_MODELS
        inf.addWidget(self.model_lbl, 1)
        b_sm = QtWidgets.QPushButton("Select model…")
        b_sm.clicked.connect(self._select_model)
        inf.addWidget(b_sm)
        inf.addWidget(QtWidgets.QLabel("Threshold:"))
        self.thr = QtWidgets.QDoubleSpinBox()
        self.thr.setRange(0.0, 1.0)
        self.thr.setDecimals(2)
        self.thr.setSingleStep(0.01)
        self.thr.setValue(0.84)
        self.thr.setToolTip(
            "Wall (kulso hatar) prediction threshold — CSAK a falat befolyasolja, a lumen maszkot sose valtoztatja. Tartomany 0.00–1.00."
        )
        inf.addWidget(self.thr)
        self.b_run = QtWidgets.QPushButton("Run prediction")
        self.b_run.clicked.connect(self._run_prediction)
        inf.addWidget(self.b_run)
        self.inf_status = QtWidgets.QLabel("")
        v.addWidget(self.inf_status)

        self.info = QtWidgets.QLabel()
        self.info.setStyleSheet("font-family:Consolas,monospace; font-size:11px;")
        self.info.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        self.info.setWordWrap(True)
        v.addWidget(self.info)

    # ---- egyseges mask-kezeles: raw + CC-postproc (csak predikciora) + meres ----
    def _set_mask(self, raw_label, is_manual, name, valid=None):
        # PREDIKCIOS maszknal a wall-threshold okozta belso lyukakat kitoltjuk (csak kulso hatar trimmeles; lumen valtozatlan).
        # Manual GT-t SOHA nem modositjuk.
        if not is_manual:
            raw_label = RS.fill_interior_holes(raw_label)
        self._raw_label = raw_label
        self.is_manual_mask = bool(is_manual)
        self._mask_name = name
        self.valid = valid
        self._refresh_mask()

    def _refresh_mask(self):
        px = self.run["px_mm"]
        self.cc_applied = bool(self.cc_cb.isChecked()) and not self.is_manual_mask  # manual GT-t SOHA nem modositja
        if self.cc_applied:
            self.label, self.cc_uncertain = RS.track_main_vessel(self._raw_label)  # slice-aware tracking + QC-flag
        else:
            self.label, self.cc_uncertain = self._raw_label, None
        # a meres mindig a MEGJELENITETT maszkbol (measure_core = azonos a swise_metrics modszerrel), igy kep<->szam konzisztens
        self.sw = RS.measure_volume(self.label, px, self.z_mm, self.valid if self.is_manual_mask else None)
        self._redraw()
        self._update_info()
        self.maskChanged.emit()

    def _toggle_cc(self):
        if self.run is not None:
            self._refresh_mask()

    # ---- betoltes ----
    def load(self, run_dir):
        self.run = RS.load_run(run_dir)
        r = self.run
        self.z_mm = r["z_mm"]
        self.N = r["n"]
        self.ct = r["ct"]
        self.disp_mask_path = r["mask_path"]
        self.i = self.N // 2
        self._init_spectral()  # ujratolteskor mindig az anatomiai (alap) csatornara all vissza
        self.mask_combo.blockSignals(True)
        self.mask_combo.clear()
        self._masks = RS.list_masks(run_dir)
        if RS.manual_gt_dir(r["case"]):
            self._masks["manual_gt"] = RS.MANUAL_GT  # kulon, illesztett betoltes (valid_slice_indices)
        self._masks.update(RS.case_store_masks(r["case"]))  # GUI-bol korabban generalt predikciok
        for k in self._masks:
            self.mask_combo.addItem(k)
        if r["variant"] in self._masks:
            self.mask_combo.setCurrentText(r["variant"])
        self.mask_combo.blockSignals(False)
        # alap modell = a run-hoz tartozo checkpoint (ha megvan a models mappaban)
        mr = r.get("model_run", "")
        cand = str(Path(DEF_MODELS) / mr) if mr else DEF_MODELS
        self.model_dir = cand if Path(cand).exists() else DEF_MODELS
        self.model_lbl.setText(self.model_dir)
        for w in (self.slider, self.spin):
            w.blockSignals(True)
            w.setRange(0, self.N - 1)
            w.setValue(self.i)
            w.blockSignals(False)
        self._set_mask(r["label"], is_manual=False, name=r["variant"], valid=None)  # alap: a run cal-variansa (raw)
        self._update_inference_availability()
        self.loaded.emit()

    def _update_inference_availability(self):
        """A 'Run prediction' csak akkor mukodik, ha van nyers straightened CT + modell-mappa + torch (PY313).
        A viewer-csomagban ezek nincsenek -> a gombot kiszurkitjuk es elmagyarazzuk (a maszkok a legordulobol jonnek)."""
        ct_ok = bool(self.run) and Path(self.run["ct_path"]).exists()
        model_ok = Path(self.model_dir).exists()
        py_ok = appenv.inference_available()
        ok = ct_ok and model_ok and py_ok
        self.b_run.setEnabled(ok)
        if ok:
            self.inf_status.setText("")
            self.b_run.setToolTip(
                "Uj prediction a betoltott straightened CT-n a kivalasztott modellbol (torch alfolyamat)."
            )
        else:
            miss = []
            if not ct_ok:
                miss.append("nyers straightened CT (csomagold ki a straightened_ct zipet a results/ ala)")
            if not py_ok:
                miss.append("torch-Python (allitsd be: AORTA_PY313 kornyezeti valtozo a sajat python.exe-re)")
            if not model_ok:
                miss.append("modell-mappa (nyomd meg a 'Select model…'-t)")
            self.b_run.setToolTip(
                "A 'Run prediction' meg nem futtathato.\nHianyzik:\n • "
                + "\n • ".join(miss)
                + "\n\n(A nezegeteshez nem kell — a maszkokat a fenti 'Mask' legordulobol valaszd: base / cal_0.84 / manual_gt.)"
            )
            self.inf_status.setText("ℹ Run prediction beallitas: " + "; ".join(miss))

    def set_anchors(self, anchors_s):
        """anchors_s: [(s_mm, name, used)] -> a longitudinal nezeten fuggoleges vonalak."""
        self.anchors_slice = [(int(round(s / self.z_mm)), nm, used) for (s, nm, used) in anchors_s]
        self._draw_long()

    def set_slice(self, i, emit=True):
        self.i = int(np.clip(i, 0, self.N - 1))
        for w in (self.slider, self.spin):
            w.blockSignals(True)
            w.setValue(self.i)
            w.blockSignals(False)
        self._draw_slice()
        self._draw_long()
        self._update_info()
        if emit:
            self.sliceChanged.emit(self.i)

    # ---- rajz ----
    def _overlay(self, ct2d, lab2d):
        a = self.opacity.value() / 100.0
        rgb = np.stack([ct2d] * 3, -1).astype(np.float32)
        if self.cb_seg.isChecked() and lab2d is not None:
            if self.cb_lum.isChecked():
                m = lab2d == 1
                rgb[m] = (1 - a) * rgb[m] + a * COL[1]
            if self.cb_wall.isChecked():
                m = lab2d == 2
                rgb[m] = (1 - a) * rgb[m] + a * COL[2]
        return np.clip(rgb, 0, 1)

    def _contours(self, ax, lab2d):
        if not (self.cb_seg.isChecked() and self.cb_cont.isChecked() and lab2d is not None):
            return
        if self.cb_lum.isChecked():
            for c in find_contours((lab2d == 1).astype(float), 0.5):
                ax.plot(c[:, 1], c[:, 0], "cyan", lw=0.9)
        for c in find_contours((lab2d > 0).astype(float), 0.5):
            ax.plot(c[:, 1], c[:, 0], "lime", lw=0.9)

    # orientacio (CSAK megjelenites): a rajzolt tomböt transzformalja, az adat/meres valtozatlan
    def _orient_cross(self, a, order=1):
        if abs(self.rot_angle) > 1e-3:
            from scipy.ndimage import rotate as _ndrot

            a = _ndrot(
                a.astype(np.float32),
                self.rot_angle,
                reshape=False,
                order=order,
                mode="constant",
                cval=(0.0 if order == 0 else float(a.min())),
            )
            if order == 0:
                a = np.round(a).astype(np.uint8)
        if self.flip_lr:
            a = a[:, ::-1]
        if self.flip_ud:
            a = a[::-1, :]
        return np.ascontiguousarray(a)

    def _orient_long(self, a):  # [W,Z]: flip_ud=keresztmetszet tukor, flip_lr=s irany forditas
        if self.flip_ud:
            a = a[::-1, :]
        if self.flip_lr:
            a = a[:, ::-1]
        return np.ascontiguousarray(a)

    def _lx(self, i):
        return (self.N - 1 - i) if self.flip_lr else i  # longitudinal display-oszlop <-> szelet

    def _draw_slice(self):
        self.ax.clear()
        self.ax.set_xticks([])
        self.ax.set_yticks([])
        lab = self._orient_cross(self.label[self.i], order=0) if self.label is not None else None
        bg, inv = self._bg_slice()  # alap: self.ct[i] (valtozatlan); spektralis csatornan: ablakolt csatorna
        ct2d = self._orient_cross(bg, order=1)
        rgb = self._overlay(ct2d, lab)
        if inv is not None and inv.any():  # ervenytelen terulet: NINCS intenzitas, jelolt (satirozott) szin
            rgb = self._paint_invalid(rgb, self._orient_cross(inv.astype(np.uint8), order=0).astype(bool))
        self.ax.imshow(rgb)
        self._contours(self.ax, lab)
        self.ax.set_title(
            f"slice {self.i}   s = {self.sw[self.i]['s_mm']:.1f} mm" + self._channel_title_suffix(), fontsize=9
        )
        if self._cross_view:
            self.ax.set_xlim(self._cross_view[0])
            self.ax.set_ylim(self._cross_view[1])
        self.canvas.draw_idle()

    def _draw_long(self):
        self.lax.clear()
        self.lax.set_xticks([])
        self.lax.set_yticks([])
        cy = self.ct.shape[1] // 2
        bgL, invL = self._bg_long(cy)  # [Z,W]; alap: self.ct[:, cy, :] (valtozatlan)
        ctL = self._orient_long(bgL.T)
        labL = self._orient_long(self.label[:, cy, :].T) if self.label is not None else None
        rgbL = self._overlay(ctL, labL)
        if invL is not None and invL.any():
            rgbL = self._paint_invalid(rgbL, self._orient_long(invL.T.astype(np.uint8)).astype(bool))
        self.lax.imshow(rgbL, aspect="auto")
        if self.cb_seg.isChecked() and self.cb_cont.isChecked() and labL is not None:
            for c in find_contours((labL > 0).astype(float), 0.5):
                self.lax.plot(c[:, 1], c[:, 0], "lime", lw=0.6)
        for k, (si, nm, used) in enumerate(self.anchors_slice):
            col = ANCHOR_COLORS[k % len(ANCHOR_COLORS)]
            self.lax.axvline(self._lx(si), color=col, lw=1.6 if used else 0.8, ls="-" if used else "--")
        if getattr(self, "cc_uncertain", None) is not None:  # QC: component-tracking bizonytalan szeletek
            for z in np.where(self.cc_uncertain)[0]:
                self.lax.axvline(self._lx(int(z)), color="orange", lw=0.6, alpha=0.6)
        self.lax.axvline(self._lx(self.i), color="white", lw=1.0)
        if self._long_view:
            self.lax.set_xlim(self._long_view[0])
            self.lax.set_ylim(self._long_view[1])
        self.lcanvas.draw_idle()

    def _redraw(self):
        if self.run is None:
            return
        self._draw_slice()
        self._draw_long()

    def _update_info(self):
        r = self.run
        m = RS.slice_measure(self.sw, self.i)
        f = lambda x: f"{x:.1f}" if x == x else "n/a"
        nunc = int(self.cc_uncertain.sum()) if getattr(self, "cc_uncertain", None) is not None else 0
        pp = (
            f"ON (track main vessel; {nunc} uncertain sz)"
            if getattr(self, "cc_applied", False)
            else ("N/A (manual GT)" if getattr(self, "is_manual_mask", False) else "OFF")
        )
        src = (
            "manual GT (measure_core)"
            if self.is_manual_mask
            else "measure_core (displayed mask; interior holes filled)"
        )
        self.info.setText(
            f"case: {r['case']}   run: {Path(r['run_dir']).name}\n"
            f"CT : {Path(r['ct_path']).name}   mask: {Path(self.disp_mask_path).name}\n"
            f"Postprocessing: {pp}   |   meas src: {src} | in-plane {r['px_mm']} mm/px | long {self.z_mm} mm\n"
            f"slice {self.i}  s={self.sw[self.i]['s_mm']:.1f}mm | lumen {f(m['lumen_mm2'])}  wall {f(m['wall_mm2'])}  "
            f"total {f(m['outer_mm2'])} mm²  th {f(m['wall_thick_mean_mm'])}mm" + self._channel_info_line()
        )

    # ---- opcionalis spektralis csatorna (CSAK hatterkep; maszk/kontur/meres/szelet/zoom valtozatlan) ----
    PRESETS_HU = {
        "Default": None,
        "Soft tissue (L40/W400)": (40.0, 400.0),
        "Vascular (L200/W600)": (200.0, 600.0),
        "Wide (L300/W1500)": (300.0, 1500.0),
    }
    PRESETS_IODINE = {"Default": None, "Wide (0 - 1000)": (500.0, 1000.0)}
    INVALID_RGB = (0.18, 0.18, 0.30)
    INVALID_HATCH_RGB = (0.34, 0.34, 0.50)

    def _build_channel_row(self, v):
        self.spec_row = QtWidgets.QWidget()
        h = QtWidgets.QHBoxLayout(self.spec_row)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(QtWidgets.QLabel("Channel:"))
        self.chan_combo = QtWidgets.QComboBox()
        self.chan_combo.setMinimumWidth(190)
        self.chan_combo.currentIndexChanged.connect(self._on_channel)
        h.addWidget(self.chan_combo)
        h.addWidget(QtWidgets.QLabel("WL:"))
        self.wl_spin = QtWidgets.QDoubleSpinBox()
        self.wl_spin.setRange(-3000, 8000)
        h.addWidget(self.wl_spin)
        h.addWidget(QtWidgets.QLabel("WW:"))
        self.ww_spin = QtWidgets.QDoubleSpinBox()
        self.ww_spin.setRange(1, 10000)
        h.addWidget(self.ww_spin)
        for sp in (self.wl_spin, self.ww_spin):
            sp.setDecimals(0)
            sp.setSingleStep(10)
            sp.setKeyboardTracking(False)
            sp.valueChanged.connect(self._on_window_changed)
        self.preset_combo = QtWidgets.QComboBox()
        self.preset_combo.currentIndexChanged.connect(self._on_preset)
        h.addWidget(self.preset_combo)
        b_qc = QtWidgets.QPushButton("QC info")
        b_qc.clicked.connect(self._show_qc)
        h.addWidget(b_qc)
        h.addStretch(1)
        v.addWidget(self.spec_row)
        self.chan_note = QtWidgets.QLabel("")
        self.chan_note.setWordWrap(True)
        v.addWidget(self.chan_note)
        self.spec_row.setVisible(False)
        self.chan_note.setVisible(False)

    def _init_spectral(self):
        """uj run betoltesekor: spektralis csatornak keresese; nincs/ nem illeszkedik -> a sor rejtett, minden a regi."""
        self.spec = None
        self.channel_key = None
        self._chan_win = {}
        self._qc_text = ""
        if not self.spectral_enabled:
            return
        shp = tuple(self.ct.shape) if self.ct is not None else None
        self.spec = SPEC.load_for_case(self.run["case"], shp) if shp else None
        if self.spec is None:
            self.spec_row.setVisible(False)
            self.chan_note.setVisible(False)
            return
        self.chan_combo.blockSignals(True)
        self.chan_combo.clear()
        self.chan_combo.addItem("Anatomical CT (default)", None)
        self.chan_combo.setItemData(
            0,
            "A jelenlegi anatomiai CT (Stage 2 ct.npy, HU -160..440 -> 0..1), valtozatlan megjelenites.",
            QtCore.Qt.ToolTipRole,
        )
        for i, (key, ch) in enumerate(self.spec.channels.items(), start=1):
            self.chan_combo.addItem(ch.label, key)
            self.chan_combo.setItemData(i, ch.qc_text, QtCore.Qt.ToolTipRole)
            self._chan_win[key] = ch.default_window
        self.chan_combo.setCurrentIndex(0)
        self.chan_combo.blockSignals(False)
        self.spec_row.setVisible(True)
        self._sync_channel_controls()

    def _sync_channel_controls(self):
        """a WL/WW, preset es jelzes-szoveg a kivalasztott csatornahoz (nem rajzol, nem nyul a szelethez/nezethez)"""
        key = self.channel_key
        for w in (self.wl_spin, self.ww_spin, self.preset_combo):
            w.blockSignals(True)
        self.preset_combo.clear()
        if key is None:
            lo, hi = -160.0, 440.0  # az anatomiai alap normalizalas (informacio; fix)
            self.wl_spin.setSuffix(" HU")
            self.ww_spin.setSuffix(" HU")
            for w in (self.wl_spin, self.ww_spin, self.preset_combo):
                w.setEnabled(False)
            self.preset_combo.addItem("fixed (Stage 2)")
            self.chan_note.setVisible(False)
            self.chan_note.setText("")
            self._qc_text = ""
        else:
            ch = self.spec.channels[key]
            lo, hi = self._chan_win[key]
            self.wl_spin.setSuffix(ch.unit_suffix)
            self.ww_spin.setSuffix(ch.unit_suffix)
            for w in (self.wl_spin, self.ww_spin, self.preset_combo):
                w.setEnabled(True)
            presets = self.PRESETS_IODINE if ch.kind == "iodine" else self.PRESETS_HU
            self.preset_combo.addItem("Custom (manual)")
            self.preset_combo.addItems(list(presets))  # 0 = kezi (nem alkalmaz semmit)
            self.preset_combo.setCurrentIndex(self._preset_index_for(ch, presets, (lo, hi)))  # a TAROLT ablakot tukrozi
            self.chan_note.setText(("⚠ " if ch.warn else "") + ch.short_note)
            self.chan_note.setStyleSheet("color:#c05800;" if ch.warn else "color:#555;")
            self.chan_note.setVisible(True)
            self._qc_text = ch.qc_text
        self.wl_spin.setValue((lo + hi) / 2.0)
        self.ww_spin.setValue(hi - lo)
        for w in (self.wl_spin, self.ww_spin, self.preset_combo):
            w.blockSignals(False)

    @staticmethod
    def _preset_index_for(ch, presets, win):
        """a tarolt (lo,hi) ablakhoz tartozo preset-lista index: 1=Default, nevesitett preset, kulonben 0=Custom"""

        def same(a, b):
            return abs(a[0] - b[0]) < 1e-6 and abs(a[1] - b[1]) < 1e-6

        if same(win, ch.default_window):
            return 1
        for i, (name, wlww) in enumerate(presets.items(), start=1):
            if wlww is not None and same(win, (wlww[0] - wlww[1] / 2.0, wlww[0] + wlww[1] / 2.0)):
                return i
        return 0

    def _on_channel(self, idx):
        if self.spec is None:
            return
        self.channel_key = self.chan_combo.itemData(idx)
        self._sync_channel_controls()
        self._redraw()
        self._update_info()  # CSAK ujrarajz: a szelet, nezet, maszk, meres valtozatlan

    def _on_window_changed(self, *_):
        key = self.channel_key
        if key is None or self.spec is None:
            return
        wl, ww = self.wl_spin.value(), max(1.0, self.ww_spin.value())
        self._chan_win[key] = (wl - ww / 2.0, wl + ww / 2.0)
        self.preset_combo.blockSignals(True)
        self.preset_combo.setCurrentIndex(0)
        self.preset_combo.blockSignals(False)  # kezi allitas -> 'Custom'
        self._redraw()
        self._update_info()

    def _on_preset(self, idx):
        key = self.channel_key
        if key is None or self.spec is None or idx < 1:
            return  # 0 = 'Custom (manual)': nincs teendo
        ch = self.spec.channels[key]
        presets = self.PRESETS_IODINE if ch.kind == "iodine" else self.PRESETS_HU
        name = self.preset_combo.itemText(idx)
        wlww = presets.get(name)
        lo, hi = ch.default_window if wlww is None else (wlww[0] - wlww[1] / 2.0, wlww[0] + wlww[1] / 2.0)
        self._chan_win[key] = (lo, hi)
        for w in (self.wl_spin, self.ww_spin):
            w.blockSignals(True)
        self.wl_spin.setValue((lo + hi) / 2.0)
        self.ww_spin.setValue(hi - lo)
        for w in (self.wl_spin, self.ww_spin):
            w.blockSignals(False)
        self._redraw()
        self._update_info()

    def _show_qc(self):
        txt = self._qc_text or (
            "Anatomical CT (default): a Stage 2 ct.npy, a jelenlegi megjelenites.\n"
            "Spektralis csatornakhoz valaszd ki a Channel legordulobol."
        )
        QtWidgets.QMessageBox.information(self, "Channel QC info", txt)

    def _bg_slice(self):
        """(hatterkep [H,W] float32 0..1, ervenytelen-maszk vagy None). Alap csatorna: PONTOSAN a regi self.ct[i]."""
        if self.channel_key is None or self.spec is None:
            return self.ct[self.i].astype(np.float32), None
        raw, inv = self.spec.raw_slice(self.channel_key, self.i)
        lo, hi = self._chan_win[self.channel_key]
        return SPEC.normalize(raw, lo, hi), inv

    def _bg_long(self, row):
        if self.channel_key is None or self.spec is None:
            return self.ct[:, row, :].astype(np.float32), None
        raw, inv = self.spec.raw_long(self.channel_key, row)
        lo, hi = self._chan_win[self.channel_key]
        return SPEC.normalize(raw, lo, hi), inv

    def _paint_invalid(self, rgb, inv):
        """az ervenytelen (lefedettseg-en kivuli / NaN) pixelek: satirozott kek-szurke — SEMMILYEN intenzitas nem latszik"""
        rgb = rgb.copy()
        rgb[inv] = self.INVALID_RGB
        yy, xx = np.indices(inv.shape)
        hatch = (((yy + xx) // 4) % 2 == 0) & inv
        rgb[hatch] = self.INVALID_HATCH_RGB
        return rgb

    def _channel_title_suffix(self):
        if self.channel_key is None or self.spec is None:
            return ""
        ch = self.spec.channels[self.channel_key]
        return f"   [{ch.label}]"

    def _channel_info_line(self):
        if self.channel_key is None or self.spec is None:
            return ""
        ch = self.spec.channels[self.channel_key]
        lo, hi = self._chan_win[self.channel_key]
        cov = f"{100 * ch.valid_fraction:.0f}%" if ch.valid_fraction is not None else "?"
        return f"\nchannel: {ch.label} [{ch.key}] | window {lo:.0f}..{hi:.0f} ({ch.unit_note}) | coverage {cov}" + (
            "  | WARNING: see QC info" if ch.warn else ""
        )

    # ---- orientacio (display-only) ----
    def _orient_changed(self):
        self.flip_lr = self.cb_flr.isChecked()
        self.flip_ud = self.cb_fud.isChecked()
        self._cross_view = self._long_view = None  # orientaciovaltaskor a zoom-nezet visszaall
        self._redraw()
        self.orientationChanged.emit()

    def _set_angle(self, deg, from_spin):
        deg = float(np.clip(deg, -180, 180))
        self.rot_angle = deg
        (self.angle_slider if from_spin else self.angle_spin).blockSignals(True)
        if from_spin:
            self.angle_slider.setValue(int(round(deg * 10)))
        else:
            self.angle_spin.setValue(deg)
        (self.angle_slider if from_spin else self.angle_spin).blockSignals(False)
        self._cross_view = None
        self._draw_slice()
        self.orientationChanged.emit()

    def _reset_orient(self):
        self.cb_flr.setChecked(False)
        self.cb_fud.setChecked(False)
        self.angle_spin.setValue(0.0)  # -> _set_angle -> redraw
        self.flip_lr = self.flip_ud = False
        self.rot_angle = 0.0
        self._cross_view = self._long_view = None
        self._redraw()
        self.orientationChanged.emit()

    def set_orientation(self, flip_lr, flip_ud, rot_angle):  # a 'same orientation to both' / auto-align hasznalja
        self.cb_flr.blockSignals(True)
        self.cb_fud.blockSignals(True)
        self.angle_spin.blockSignals(True)
        self.angle_slider.blockSignals(True)
        self.cb_flr.setChecked(flip_lr)
        self.cb_fud.setChecked(flip_ud)
        self.angle_spin.setValue(float(rot_angle))
        self.angle_slider.setValue(int(round(rot_angle * 10)))
        self.cb_flr.blockSignals(False)
        self.cb_fud.blockSignals(False)
        self.angle_spin.blockSignals(False)
        self.angle_slider.blockSignals(False)
        self.flip_lr, self.flip_ud, self.rot_angle = flip_lr, flip_ud, float(rot_angle)
        self._cross_view = self._long_view = None
        self._redraw()

    # ---- zoom (Ctrl+gorgo, kurzorra) + pan (huzas) + reset — CSAK megjelenites ----
    def _reset_view(self):
        self._cross_view = self._long_view = None
        self._redraw()

    def _on_scroll(self, e):
        if e.inaxes is None or e.xdata is None:
            return
        try:
            ctrl = bool(e.guiEvent.modifiers() & QtCore.Qt.ControlModifier)
        except Exception:
            ctrl = True
        if not ctrl:
            return
        ax = e.inaxes
        sc = 1 / 1.2 if e.button == "up" else 1.2
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        ax.set_xlim(e.xdata + (x0 - e.xdata) * sc, e.xdata + (x1 - e.xdata) * sc)
        ax.set_ylim(e.ydata + (y0 - e.ydata) * sc, e.ydata + (y1 - e.ydata) * sc)
        self._store_view(ax)
        ax.figure.canvas.draw_idle()

    def _on_press(self, e):
        if e.inaxes is None or e.button != 1:
            return
        self._pan = {"ax": e.inaxes, "x0": e.x, "y0": e.y, "xd": e.xdata, "moved": False, "long": e.inaxes is self.lax}
        e.inaxes.start_pan(e.x, e.y, 1)

    def _on_motion(self, e):
        if self._pan is None or e.x is None:
            return
        if abs(e.x - self._pan["x0"]) + abs(e.y - self._pan["y0"]) > 3:
            self._pan["moved"] = True
        self._pan["ax"].drag_pan(1, None, e.x, e.y)
        self._store_view(self._pan["ax"])
        self._pan["ax"].figure.canvas.draw_idle()

    def _on_release(self, e):
        if self._pan is None:
            return
        p = self._pan
        self._pan = None
        try:
            p["ax"].end_pan()
        except Exception:
            pass
        if not p["moved"]:  # kattintas (nem pan): longitudinal -> szeletugras
            if p["long"] and p["xd"] is not None:
                self.set_slice(self._lx(int(round(p["xd"]))), emit=True)
        else:
            self._store_view(p["ax"])

    def _store_view(self, ax):
        if ax is self.ax:
            self._cross_view = (ax.get_xlim(), ax.get_ylim())
        elif ax is self.lax:
            self._long_view = (ax.get_xlim(), ax.get_ylim())

    # ---- interakcio ----
    def _on_slice(self, v):
        self.set_slice(int(v), emit=True)

    def _on_mask(self, name):
        if not name or self.run is None or name not in self._masks:
            return
        try:
            if self._masks[name] == RS.MANUAL_GT:
                gt, valid = RS.load_manual_gt(self.run["case"], self.N)
                if gt is None:
                    raise ValueError("nincs manual_mask ehhez az esethez")
                self.disp_mask_path = str(RS.manual_gt_dir(self.run["case"])) + "\\manual_mask.npy"
                self._set_mask(gt, is_manual=True, name=name, valid=valid)  # manual GT-t SOHA nem postprocesszal
            elif name == self.run["variant"]:
                self.disp_mask_path = self.run["mask_path"]
                self._set_mask(np.load(self.run["mask_path"]), is_manual=False, name=name)
            else:
                lab = RS.load_mask_file(self._masks[name], self.ct.shape)
                self.disp_mask_path = self._masks[name]
                self._set_mask(lab, is_manual=False, name=name)
        except Exception as ex:
            QtWidgets.QMessageBox.critical(self, "Mask hiba", str(ex))
            return

    def _open_run(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Stage 2 run", str(appenv.RESULTS))
        if d and (Path(d) / "inference" / "ct.npy").exists():
            self.load(d)
            self.sliceChanged.emit(self.i)
        elif d:
            QtWidgets.QMessageBox.critical(self, "Hiba", "Nincs inference/ct.npy.")

    def _open_mask_file(self):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Mask", self.run["run_dir"] if self.run else "", "Mask (*.npy *.nii *.nii.gz)"
        )
        if not p:
            return
        try:
            lab = RS.load_mask_file(p, self.ct.shape)
        except Exception as ex:
            QtWidgets.QMessageBox.critical(self, "Mask hiba", str(ex))
            return
        self._masks[Path(p).name] = p
        self.mask_combo.blockSignals(True)
        self.mask_combo.addItem(Path(p).name)
        self.mask_combo.setCurrentText(Path(p).name)
        self.mask_combo.blockSignals(False)
        self.disp_mask_path = p
        self._set_mask(lab, is_manual=False, name=Path(p).name)

    # ---- inference (uj prediction alfolyamattal: torch 3.13; a GUI torch-mentes marad) ----
    def _select_model(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Modell-run mappa (config.json + best_model.pt)", DEF_MODELS
        )
        if d:
            if not (Path(d) / "best_model.pt").exists() or not (Path(d) / "config.json").exists():
                QtWidgets.QMessageBox.critical(self, "Modell hiba", "A mappaban nincs best_model.pt + config.json.")
                return
            self.model_dir = d
            self.model_lbl.setText(d)
            self._update_inference_availability()

    def _run_prediction(self):
        if self.run is None:
            return
        import subprocess, json as _json

        ct = self.run["ct_path"]
        if not Path(ct).exists():
            QtWidgets.QMessageBox.critical(self, "CT hiba", f"A straightened CT nem talalhato:\n{ct}")
            return
        thr = float(self.thr.value())
        self.b_run.setEnabled(False)
        self.inf_status.setText(
            f"inference fut… (model {Path(self.model_dir).name}, thr {thr:.2f}) — ez a torch alfolyamat ~fel perc"
        )
        QtWidgets.QApplication.processEvents()
        cmd = appenv.cli_cmd(
            "predict_mask",
            [
                "--straightened-ct",
                ct,
                "--model-run",
                self.model_dir,
                "--threshold",
                f"{thr:.2f}",
                "--case",
                self.run["case"],
            ],
        )
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, cwd=str(appenv.DATA_ROOT))
        finally:
            self.b_run.setEnabled(True)
        out = (p.stdout or "").strip().splitlines()
        res = None
        for line in reversed(out):
            try:
                res = _json.loads(line)
                break
            except Exception:
                continue
        if res is None or res.get("error"):
            msg = (res or {}).get("error") if res else (p.stderr or "")[-800:]
            QtWidgets.QMessageBox.critical(self, "Inference hiba", str(msg))
            self.inf_status.setText("inference SIKERTELEN")
            return
        label = res["selector_label"]
        self._masks[label] = res["mask_final"]
        self.mask_combo.blockSignals(True)
        if self.mask_combo.findText(label) < 0:
            self.mask_combo.addItem(label)
        self.mask_combo.blockSignals(False)
        self.mask_combo.setCurrentText(label)  # betolti + meri az uj maszkot
        self.inf_status.setText(f"kesz: {label}  ->  {res['mask_final']}")


# =============================================================== osszecsukhato doboz
class Collapsible(QtWidgets.QWidget):
    def __init__(self, title):
        super().__init__()
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.btn = QtWidgets.QToolButton()
        self.btn.setText("▼ " + title)
        self.btn.setCheckable(True)
        self.btn.setChecked(True)
        self.btn.setStyleSheet("QToolButton{border:none;font-weight:bold;}")
        self.btn.clicked.connect(self._toggle)
        lay.addWidget(self.btn)
        self.body = QtWidgets.QWidget()
        self.bodylay = QtWidgets.QVBoxLayout(self.body)
        lay.addWidget(self.body)
        self._title = title

    def _toggle(self):
        vis = self.btn.isChecked()
        self.body.setVisible(vis)
        self.btn.setText(("▼ " if vis else "► ") + self._title)

    def add(self, w):
        self.bodylay.addWidget(w)


# =============================================================== Single scan tab
class SingleScanTab(QtWidgets.QWidget):
    def __init__(self, run_dir):
        super().__init__()
        root = QtWidgets.QHBoxLayout(self)
        self.panel = ScanPanel("Single scan", spectral=True)
        root.addWidget(self.panel, 3)  # spektralis Channel valaszto (opcionalis)
        self.panel.sliceChanged.connect(lambda i: (self._draw_plot(), self._update_current()))
        self.panel.maskChanged.connect(lambda: (self._draw_plot(), self._update_current()))
        right = QtWidgets.QVBoxLayout()
        root.addLayout(right, 2)
        b_info = QtWidgets.QPushButton("Measurement info")
        b_info.clicked.connect(lambda: QtWidgets.QMessageBox.information(self, "Measurement info", WALL_THICKNESS_DOC))
        right.addWidget(b_info)
        self.cur = QtWidgets.QLabel()
        self.cur.setStyleSheet("font-family:Consolas,monospace;font-size:13px;")
        self.cur.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        right.addWidget(self.cur)

        self.b_sroi = QtWidgets.QPushButton("Spectral ROI Analysis")
        self.b_sroi.clicked.connect(self._open_sroi)
        right.addWidget(self.b_sroi)
        self._sroi = None
        self.panel.loaded.connect(self._sync_sroi_btn)
        self.box = Collapsible("Selected region")
        right.addWidget(self.box)
        frm = QtWidgets.QFormLayout()
        w = QtWidgets.QWidget()
        w.setLayout(frm)
        self.start = QtWidgets.QSpinBox()
        self.end = QtWidgets.QSpinBox()
        self.start.valueChanged.connect(self._draw_plot)
        self.end.valueChanged.connect(self._draw_plot)
        frm.addRow("Start slice:", self.start)
        frm.addRow("End slice:", self.end)
        self.box.add(w)
        b_calc = QtWidgets.QPushButton("Calculate selected region")
        b_calc.clicked.connect(self._calc)
        self.box.add(b_calc)
        self.summary = QtWidgets.QLabel("(valassz tartomanyt es Calculate)")
        self.summary.setStyleSheet("font-family:Consolas,monospace;font-size:13px;")
        self.summary.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        self.box.add(self.summary)
        eb = QtWidgets.QWidget()
        ebl = QtWidgets.QHBoxLayout(eb)
        b1 = QtWidgets.QPushButton("Export JSON")
        b1.clicked.connect(lambda: self._export("json"))
        b2 = QtWidgets.QPushButton("Export CSV")
        b2.clicked.connect(lambda: self._export("csv"))
        ebl.addWidget(b1)
        ebl.addWidget(b2)
        self.box.add(eb)
        self.expmsg = QtWidgets.QLabel("")
        self.expmsg.setWordWrap(True)
        self.box.add(self.expmsg)

        self.pfig = Figure(figsize=(4, 2.6))
        self.pcanvas = Canvas(self.pfig)
        self.pax = self.pfig.add_subplot(111)
        right.addWidget(self.pcanvas, 1)
        self.pcanvas.mpl_connect("button_press_event", self._click_plot)
        self.panel.loaded.connect(self._reset_region)  # uj case/run -> Start/End az aktualis szeletszamra
        self.panel.load(run_dir)

    def _sync_sroi_btn(self):
        self.b_sroi.setVisible(SRG is not None and self.panel.spec is not None)  # csak ha van spektralis adat

    def _open_sroi(self):
        if SRG is None or self.panel.spec is None:
            return
        if self._sroi is None:
            self._sroi = SRG.SpectralRoiDialog(self.panel, lambda: (self.start.value(), self.end.value()), self)
        self._sroi.refresh_regions()
        self._sroi.show()
        self._sroi.raise_()

    def _reset_region(self):
        N = self.panel.N
        for w, val in ((self.start, 0), (self.end, N - 1)):
            w.blockSignals(True)
            w.setRange(0, N - 1)
            w.setValue(val)
            w.blockSignals(False)
        self._draw_plot()
        self._update_current()
        self._update_current()
        self._draw_plot()

    def _update_current(self):
        m = RS.slice_measure(self.panel.sw, self.panel.i)
        f = lambda x, u="mm²": f"{x:9.1f} {u}" if x == x else "     n/a"
        self.cur.setText(
            f"Current slice: {self.panel.i}   (s = {self.panel.sw[self.panel.i]['s_mm']:.1f} mm)\n\n"
            f"Lumen area:          {f(m['lumen_mm2'])}\n"
            f"Wall area:           {f(m['wall_mm2'])}   (= total − lumen)\n"
            f"Total vessel area:   {f(m['outer_mm2'])}   (outer contour)\n"
            f"Mean wall thickness: {f(m['wall_thick_mean_mm'], 'mm')}"
        )

    def _calc(self):
        p = self.panel
        s = RS.region_summary(p.sw, self.start.value(), self.end.value(), p.z_mm)
        self._region = s
        self.summary.setText(
            f"Selected region: {s['start']}–{s['end']}\nSlices: {s['n_slices']}   Length: {s['length_mm']:.1f} mm\n\n"
            f"Mean lumen area:        {s['mean_lumen_mm2']:9.1f} mm²\nMean wall area:         {s['mean_wall_mm2']:9.1f} mm²\n"
            f"Mean total vessel area: {s['mean_outer_mm2']:9.1f} mm²\nMean wall thickness:    {s['mean_thick_mm']:9.2f} mm\n\n"
            f"Lumen volume:         {s['lumen_vol_mm3']:10.1f} mm³ ({s['lumen_vol_ml']:.2f} ml)\n"
            f"Wall volume:          {s['wall_vol_mm3']:10.1f} mm³ ({s['wall_vol_ml']:.2f} ml)\n"
            f"Total vessel volume:  {s['outer_vol_mm3']:10.1f} mm³ ({s['outer_vol_ml']:.2f} ml)"
        )

    def _export(self, fmt):
        p = self.panel
        s = getattr(self, "_region", None) or RS.region_summary(p.sw, self.start.value(), self.end.value(), p.z_mm)
        od = Path(p.run["run_dir"]) / "regions"
        od.mkdir(exist_ok=True)
        fp = od / f"region_{s['start']}_{s['end']}_{time.strftime('%Y%m%d_%H%M%S')}.{fmt}"
        RS.export_region(p.run, s, fp, fmt=fmt, postproc=getattr(p, "cc_applied", False))
        self.expmsg.setText(f"mentve: {fp}")

    def _draw_plot(self):
        p = self.panel
        self.pax.clear()
        xs = [r["s_idx"] for r in p.sw]
        self.pax.plot(xs, [r["lumen_mm2"] for r in p.sw], lw=1, label="lumen")
        self.pax.plot(xs, [r["wall_mm2"] for r in p.sw], lw=1, label="wall")
        self.pax.plot(xs, [r["outer_mm2"] for r in p.sw], lw=1, label="total vessel")
        a, b = sorted((self.start.value(), self.end.value()))
        self.pax.axvspan(a, b, color="orange", alpha=0.2)
        self.pax.axvline(p.i, color="k", lw=0.8, ls=":")
        self.pax.set_xlabel("slice")
        self.pax.set_ylabel("area (mm²)")
        self.pax.legend(fontsize=7)
        self.pax.grid(alpha=0.3)
        self.pfig.tight_layout()
        self.pcanvas.draw_idle()

    def _click_plot(self, e):
        if e.inaxes is self.pax and e.xdata is not None:
            self.panel.set_slice(int(round(e.xdata)), emit=True)


# =============================================================== Longitudinal comparison tab
class ComparisonTab(QtWidgets.QWidget):
    def __init__(self, pre_run, post_run):
        super().__init__()
        self.anchors = []
        self._syncing = False
        root = QtWidgets.QVBoxLayout(self)
        split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        root.addWidget(split, 1)  # atmerethezheto: nezetek <-> also panel
        vieww = QtWidgets.QWidget()
        views = QtWidgets.QHBoxLayout(vieww)
        self.pre = ScanPanel("Timepoint 1 / PRE")
        self.post = ScanPanel("Timepoint 2 / POST")
        views.addWidget(self.pre, 1)
        views.addWidget(self.post, 1)
        split.addWidget(vieww)

        bottom = QtWidgets.QWidget()
        bl = QtWidgets.QVBoxLayout(bottom)
        split.addWidget(bottom)
        split.setSizes([680, 340])
        self.readout = QtWidgets.QLabel()
        self.readout.setStyleSheet("font-family:Consolas,monospace;font-size:13px;")
        self.readout.setAlignment(QtCore.Qt.AlignCenter)
        bl.addWidget(self.readout)

        # --- PRE/POST matched-region morphometric change (a mapping menten megfeleltetve) ---
        self.rbox = Collapsible("Matched-region morphometric change (PRE → POST)")
        rc = QtWidgets.QWidget()
        rl = QtWidgets.QHBoxLayout(rc)
        frm = QtWidgets.QFormLayout()
        self.r_start = QtWidgets.QSpinBox()
        self.r_end = QtWidgets.QSpinBox()
        frm.addRow("PRE Start slice:", self.r_start)
        frm.addRow("PRE End slice:", self.r_end)
        b_rc = QtWidgets.QPushButton("Calculate region")
        b_rc.clicked.connect(self._calc_region)
        frm.addRow(b_rc)
        rl.addLayout(frm)
        self.reg_head = QtWidgets.QLabel()
        self.reg_change = QtWidgets.QLabel()
        for w in (self.reg_head, self.reg_change):
            w.setStyleSheet("font-family:Consolas,monospace;font-size:12px;")
            w.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
            w.setAlignment(QtCore.Qt.AlignTop)
        rl.addWidget(self.reg_head, 1)
        rl.addWidget(self.reg_change, 2)
        self.rbox.add(rc)
        bl.addWidget(self.rbox)

        # --- horgony-panel ---
        ap = QtWidgets.QHBoxLayout()
        bl.addLayout(ap, 1)
        self.table = QtWidgets.QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Landmark", "PRE s [mm]", "POST s [mm]", "conf", "anchor"])
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.table.itemChanged.connect(self._table_edited)
        ap.addWidget(self.table, 3)
        btns = QtWidgets.QVBoxLayout()
        ap.addLayout(btns, 1)
        for txt, fn in [
            ("Auto-seed anchors", self._auto_seed),
            ("Auto-align rotation", self._auto_rotation),
            ("Set PRE = current", self._set_pre_cur),
            ("Set POST = current", self._set_post_cur),
            ("Add landmark", self._add_row),
            ("Save mapping", self._save),
            ("Load mapping", self._load),
            ("Validate (montage)", self._validate),
        ]:
            b = QtWidgets.QPushButton(txt)
            b.clicked.connect(fn)
            btns.addWidget(b)
        self.rot_lbl = QtWidgets.QLabel("Estimated rotation: —")
        btns.addWidget(self.rot_lbl)
        self.sync_cb = QtWidgets.QCheckBox("Sync PRE→POST (anatomical)")
        self.sync_cb.setChecked(True)
        btns.addWidget(self.sync_cb)
        self.same_orient = QtWidgets.QCheckBox("Apply same orientation to both")
        btns.addWidget(self.same_orient)
        self.same_orient.stateChanged.connect(self._apply_same_orient)
        btns.addStretch(1)

        self.pre.load(pre_run)
        self.post.load(post_run)
        self.r_start.setRange(0, self.pre.N - 1)
        self.r_end.setRange(0, self.pre.N - 1)
        self.r_start.setValue(self.pre.N // 4)
        self.r_end.setValue(3 * self.pre.N // 4)
        self.pre.sliceChanged.connect(self._pre_moved)
        self.pre.orientationChanged.connect(self._apply_same_orient)
        self._auto_seed()
        self.pre.loaded.connect(self._on_reload)
        self.post.loaded.connect(self._on_reload)  # uj CT/run -> reset + ujra-auto-seed

    def _on_reload(self):
        for w in (self.r_start, self.r_end):
            w.blockSignals(True)
            w.setRange(0, self.pre.N - 1)
            w.blockSignals(False)
        self.r_start.blockSignals(True)
        self.r_start.setValue(0)
        self.r_start.blockSignals(False)
        self.r_end.blockSignals(True)
        self.r_end.setValue(self.pre.N - 1)
        self.r_end.blockSignals(False)
        self._auto_seed()

    def _calc_region(self):
        # PRE tartomany + a mapping alapjan MEGFELELTETETT POST tartomany (a terfogat a validalt region_summary-bol: Sum(area*dz))
        ps, pe = self.r_start.value(), self.r_end.value()
        s = RS.region_summary(self.pre.sw, ps, pe, self.pre.z_mm)
        jp0 = int(
            np.clip(
                round(CO.map_pre_to_post(self.mapping, self.pre.sw[s["start"]]["s_mm"]) / self.post.z_mm),
                0,
                self.post.N - 1,
            )
        )
        jp1 = int(
            np.clip(
                round(CO.map_pre_to_post(self.mapping, self.pre.sw[s["end"]]["s_mm"]) / self.post.z_mm),
                0,
                self.post.N - 1,
            )
        )
        sp = RS.region_summary(self.post.sw, jp0, jp1, self.post.z_mm)
        # regio-confidence a mapping-bol (PRE start/mid/end atlaga)
        conf = float(
            np.mean(
                [
                    CO.correspondence_confidence(self.mapping, self.pre.sw[z]["s_mm"])
                    for z in (s["start"], (s["start"] + s["end"]) // 2, s["end"])
                ]
            )
        )
        self.reg_head.setText(
            "Matched region (anatomical mapping)\n"
            f"  PRE  slices {s['start']}–{s['end']}   ({s['length_mm']:.1f} mm, {s['n_slices']} sz)\n"
            f"  POST slices {sp['start']}–{sp['end']}   ({sp['length_mm']:.1f} mm, {sp['n_slices']} sz)\n"
            f"  correspondence confidence: {conf:.2f}\n"
            f"  ({self.mapping['n']} anchor)   [morphometric change — NEM therapy response]"
        )

        def blk(name, pre, post, unit, kind="pct"):
            d = post - pre
            out = f"{name}:\n  {pre:.2f} → {post:.2f} {unit}\n  Δ = {d:+.2f} {unit}\n"
            if kind == "pct":
                out += f"  Δ% = {(100 * d / pre):+.1f}%\n" if abs(pre) > 1e-9 else "  Δ% = —\n"
            elif kind == "pp":
                out = f"{name}:\n  {pre:.1f}% → {post:.1f}%\n  Δ = {d:+.1f} percentage points\n"
            return out + "\n"

        lv0, wv0, tv0 = s["lumen_vol_ml"], s["wall_vol_ml"], s["outer_vol_ml"]
        lv1, wv1, tv1 = sp["lumen_vol_ml"], sp["wall_vol_ml"], sp["outer_vol_ml"]
        wf0 = 100 * wv0 / tv0 if tv0 > 0 else float("nan")
        wf1 = 100 * wv1 / tv1 if tv1 > 0 else float("nan")
        self.reg_change.setText(
            "Morphometric change (PRE → POST)\n\n"
            + blk("Lumen volume", lv0, lv1, "ml")
            + blk("Wall volume", wv0, wv1, "ml")
            + blk("Total vessel volume", tv0, tv1, "ml")
            + blk("Mean wall thickness", s["mean_thick_mm"], sp["mean_thick_mm"], "mm")
            + blk("Wall fraction", wf0, wf1, "%", kind="pp")
        )

    def _auto_rotation(self):
        lo, hi = self.pre.sw[self.r_start.value()]["s_mm"], self.pre.sw[self.r_end.value()]["s_mm"]
        if hi < lo:
            lo, hi = hi, lo
        phi, conf, method = CO.estimate_rotation(
            self.pre.ct, self.post.ct, self.mapping, self.pre.z_mm, self.post.z_mm, lo, hi
        )
        self.post.set_orientation(self.post.flip_lr, self.post.flip_ud, phi)
        self.rot_lbl.setText(f"Estimated rotation: {phi:+.1f}°  (conf {conf:.2f})")
        od = Path(self.pre.run["run_dir"]).parent.parent / "comparisons_gui"
        od.mkdir(parents=True, exist_ok=True)
        p = od / f"rotation_{self.pre.run['case']}_{time.strftime('%Y%m%d_%H%M%S')}.json"
        p.write_text(
            json.dumps(
                {
                    "phi_deg": phi,
                    "confidence": conf,
                    "s_range_mm": [lo, hi],
                    **method,
                    "applied_to": "POST (display-only)",
                    "note": "manualisan feluliirhato a POST Rot° mezoben",
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    def _apply_same_orient(self, *a):
        if self.same_orient.isChecked():
            self.post.set_orientation(self.pre.flip_lr, self.pre.flip_ud, self.pre.rot_angle)

    # ---- horgonyok ----
    def _rebuild(self):
        self.mapping = CO.build_mapping(self.anchors)
        cols = [(a["pre_s"], a["name"], a.get("use", True)) for a in self.anchors]
        self.pre.set_anchors(cols)
        self.post.set_anchors([(a["post_s"], a["name"], a.get("use", True)) for a in self.anchors])
        self._refresh_table()
        self._pre_moved(self.pre.i)

    def _auto_seed(self):
        self.anchors = CO.auto_seed_anchors(self.pre.sw, self.post.sw)
        self._rebuild()

    def _add_row(self):
        self.anchors.append(
            dict(
                name=f"Landmark {len(self.anchors) + 1}",
                pre_s=round(self.pre.sw[self.pre.i]["s_mm"], 1),
                post_s=round(self.post.sw[self.post.i]["s_mm"], 1),
                use=True,
                confidence=0.5,
                source="manual",
            )
        )
        self._rebuild()

    def _selected(self):
        r = self.table.currentRow()
        return r if 0 <= r < len(self.anchors) else None

    def _set_pre_cur(self):
        r = self._selected()
        if r is not None:
            self.anchors[r]["pre_s"] = round(self.pre.sw[self.pre.i]["s_mm"], 1)
            self.anchors[r]["source"] = "manual"
            self._rebuild()

    def _set_post_cur(self):
        r = self._selected()
        if r is not None:
            self.anchors[r]["post_s"] = round(self.post.sw[self.post.i]["s_mm"], 1)
            self.anchors[r]["source"] = "manual"
            self._rebuild()

    def _refresh_table(self):
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.anchors))
        for i, a in enumerate(self.anchors):
            self.table.setItem(i, 0, QtWidgets.QTableWidgetItem(a["name"]))
            self.table.setItem(i, 1, QtWidgets.QTableWidgetItem(f"{a['pre_s']:.1f}"))
            self.table.setItem(i, 2, QtWidgets.QTableWidgetItem(f"{a['post_s']:.1f}"))
            ci = QtWidgets.QTableWidgetItem(f"{a.get('confidence', 0.5):.2f}")
            ci.setFlags(ci.flags() & ~QtCore.Qt.ItemIsEditable)
            self.table.setItem(i, 3, ci)
            chk = QtWidgets.QTableWidgetItem()
            chk.setFlags(chk.flags() | QtCore.Qt.ItemIsUserCheckable)
            chk.setCheckState(QtCore.Qt.Checked if a.get("use", True) else QtCore.Qt.Unchecked)
            self.table.setItem(i, 4, chk)
        self.table.blockSignals(False)

    def _table_edited(self, item):
        r, c = item.row(), item.column()
        if not (0 <= r < len(self.anchors)):
            return
        a = self.anchors[r]
        try:
            if c == 0:
                a["name"] = item.text()
            elif c == 1:
                a["pre_s"] = float(item.text())
                a["source"] = "manual"
            elif c == 2:
                a["post_s"] = float(item.text())
                a["source"] = "manual"
            elif c == 4:
                a["use"] = item.checkState() == QtCore.Qt.Checked
        except ValueError:
            pass
        self._rebuild()

    # ---- szinkron ----
    def _pre_moved(self, i):
        if self._syncing or not hasattr(self, "mapping"):
            return
        s_pre = self.pre.sw[i]["s_mm"]
        s_post = CO.map_pre_to_post(self.mapping, s_pre)
        conf = CO.correspondence_confidence(self.mapping, s_pre)
        j = int(np.clip(round(s_post / self.post.z_mm), 0, self.post.N - 1))
        if self.sync_cb.isChecked():
            self._syncing = True
            self.post.set_slice(j, emit=False)
            self._syncing = False
        self.readout.setText(
            f"PRE  slice {i:>4}  s = {s_pre:6.1f} mm      ↔      POST  slice {j:>4}  s = {s_post:6.1f} mm      "
            f"|  correspondence confidence: {conf:.2f}   ({self.mapping['n']} anchor)"
        )

    # ---- mentes / validacio ----
    def _save(self):
        od = Path(self.pre.run["run_dir"]).parent.parent / "comparisons_gui"
        od.mkdir(parents=True, exist_ok=True)
        p = od / f"mapping_{self.pre.run['case']}_{time.strftime('%Y%m%d_%H%M%S')}.json"
        CO.save_mapping(self.anchors, self.pre.run["run_dir"], self.post.run["run_dir"], p)
        QtWidgets.QMessageBox.information(self, "Mentve", f"Mapping elmentve (inspectable):\n{p}")

    def _load(self):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Mapping JSON", "", "JSON (*.json)")
        if p:
            self.anchors = CO.load_mapping(p)["anchors"]
            self._rebuild()

    def _validate(self, n=5):
        s_list = np.linspace(self.pre.sw[0]["s_mm"], self.pre.sw[-1]["s_mm"], n)
        fig = Figure(figsize=(6, 2.3 * n))
        axs = fig.subplots(n, 2)
        for k, sp in enumerate(s_list):
            ip = int(np.clip(round(sp / self.pre.z_mm), 0, self.pre.N - 1))
            spost = CO.map_pre_to_post(self.mapping, sp)
            jp = int(np.clip(round(spost / self.post.z_mm), 0, self.post.N - 1))
            for ax, panel, idx, tag, sv in [
                (axs[k][0], self.pre, ip, "PRE", sp),
                (axs[k][1], self.post, jp, "POST", spost),
            ]:
                ax.imshow(panel._overlay(panel.ct[idx].astype(np.float32), panel.label[idx]))
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_title(f"{tag} slice {idx}  s={sv:.1f}mm", fontsize=8)
        fig.suptitle("Correspondence-validacio: PRE ↔ POST anatomiailag megfeleltetett szeletek", fontsize=10)
        fig.tight_layout()
        od = Path(self.pre.run["run_dir"]).parent.parent / "comparisons_gui"
        od.mkdir(parents=True, exist_ok=True)
        outp = od / f"validation_{time.strftime('%Y%m%d_%H%M%S')}.png"
        fig.savefig(outp, dpi=110)
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("Correspondence validacio")
        lay = QtWidgets.QVBoxLayout(dlg)
        lab = QtWidgets.QLabel()
        lab.setPixmap(QtGui.QPixmap(str(outp)).scaledToHeight(760, QtCore.Qt.SmoothTransformation))
        sc = QtWidgets.QScrollArea()
        sc.setWidget(lab)
        lay.addWidget(sc)
        dlg.resize(680, 800)
        dlg.show()
        self._valdlg = dlg


# =============================================================== Model Evaluator tab
MODEL_EVAL_CLI = str(HERE / "model_eval_cli.py")
PER_PAT_COLS = [
    "patient",
    "seen",
    "n_slices",
    "lumen_dice",
    "wall_dice",
    "lumen_area_err_mm2",
    "wall_area_err_mm2",
    "mean_thick_gt_mm",
    "mean_thick_pred_mm",
    "thick_mae_mm",
    "thick_bias_mm",
]


class ModelEvaluatorTab(QtWidgets.QWidget):
    """Modell-checkpoint kiertekelese MINDEN manualis GT betegen (model_eval_cli alfolyamat). Rendezheto per-beteg tabla +
    osszesito + tobb-modell osszehasonlitas. Minden futas kulon mentessel (checkpoint hash, threshold, preprocessing)."""

    def __init__(self):
        super().__init__()
        self.model_dir = DEF_MODELS
        root = QtWidgets.QVBoxLayout(self)
        bar = QtWidgets.QHBoxLayout()
        root.addLayout(bar)
        b_sm = QtWidgets.QPushButton("Select model…")
        b_sm.clicked.connect(self._select)
        bar.addWidget(b_sm)
        self.model_lbl = QtWidgets.QLineEdit(self.model_dir)
        self.model_lbl.setReadOnly(True)
        bar.addWidget(self.model_lbl, 1)
        bar.addWidget(QtWidgets.QLabel("Threshold:"))
        self.thr = QtWidgets.QDoubleSpinBox()
        self.thr.setRange(0.0, 1.0)
        self.thr.setDecimals(2)
        self.thr.setSingleStep(0.01)
        self.thr.setValue(0.84)
        self.thr.setToolTip("Wall-only threshold (0.00–1.00) — a lumen maszkot nem valtoztatja.")
        bar.addWidget(self.thr)
        self.b_run = QtWidgets.QPushButton("Run evaluation")
        self.b_run.clicked.connect(self._run)
        bar.addWidget(self.b_run)
        self.status = QtWidgets.QLabel("")
        root.addWidget(self.status)

        split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        root.addWidget(split, 1)
        self.tbl = QtWidgets.QTableWidget(0, len(PER_PAT_COLS))
        self.tbl.setHorizontalHeaderLabels(PER_PAT_COLS)
        self.tbl.setSortingEnabled(True)
        self.tbl.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        split.addWidget(self.tbl)
        low = QtWidgets.QWidget()
        ll = QtWidgets.QHBoxLayout(low)
        split.addWidget(low)
        split.setSizes([560, 340])
        self.summary = QtWidgets.QLabel("(futtass egy kiertekelest)")
        self.summary.setStyleSheet("font-family:Consolas,monospace;font-size:12px;")
        self.summary.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        self.summary.setAlignment(QtCore.Qt.AlignTop)
        ll.addWidget(self.summary, 1)
        cmpw = QtWidgets.QVBoxLayout()
        ll.addLayout(cmpw, 1)
        cmpw.addWidget(QtWidgets.QLabel("Model comparison (minden futas egy sor):"))
        self.cmp = QtWidgets.QTableWidget(0, 6)
        self.cmp.setHorizontalHeaderLabels(["Model", "thr", "wallDice", "lumenDice", "thickMAE", "n_pat"])
        self.cmp.setSortingEnabled(True)
        self.cmp.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        cmpw.addWidget(self.cmp)

    def _select(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Modell-run (config.json + best_model.pt)", DEF_MODELS)
        if d and (Path(d) / "best_model.pt").exists():
            self.model_dir = d
            self.model_lbl.setText(d)
        elif d:
            QtWidgets.QMessageBox.critical(self, "Modell hiba", "Nincs best_model.pt + config.json.")

    def _run(self):
        thr = float(self.thr.value())
        self.b_run.setEnabled(False)
        self.status.setText(f"kiertekeles fut… {Path(self.model_dir).name} thr {thr:.2f} (torch alfolyamat, ~1 perc)")
        QtWidgets.QApplication.processEvents()
        cmd = appenv.cli_cmd("model_eval_cli", ["--model-run", self.model_dir, "--threshold", f"{thr:.2f}"])
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, cwd=str(appenv.DATA_ROOT))
        finally:
            self.b_run.setEnabled(True)
        res = None
        for line in reversed((p.stdout or "").strip().splitlines()):
            try:
                res = json.loads(line)
                break
            except Exception:
                continue
        if not res or not res.get("ok"):
            QtWidgets.QMessageBox.critical(self, "Eval hiba", str((res or {}).get("error") or (p.stderr or "")[-900:]))
            self.status.setText("kiertekeles SIKERTELEN")
            return
        self._load_eval(res["json"])

    def _load_eval(self, jpath):
        ev = json.loads(Path(jpath).read_text(encoding="utf-8"))
        rows = ev["per_patient"]
        self.tbl.setSortingEnabled(False)
        self.tbl.setRowCount(len(rows))
        for i, r in enumerate(rows):
            for c, k in enumerate(PER_PAT_COLS):
                it = QtWidgets.QTableWidgetItem()
                it.setData(QtCore.Qt.DisplayRole, r[k])
                self.tbl.setItem(i, c, it)
        self.tbl.setSortingEnabled(True)
        s = ev["summary"]
        a = s["all"]

        def blk(tag, d):
            if not d:
                return f"{tag}: —\n"
            wd, ld, mae = d["wall_dice"], d["lumen_dice"], d["thick_mae_mm"]
            return (
                f"{tag} (n={d['n_patients']}):\n"
                f"  Wall Dice : micro {d['wall_dice_micro']:.4f} | mean {wd['mean']:.4f}±{wd['sd']:.4f} | med {wd['median']:.4f} | [{wd['min']:.3f},{wd['max']:.3f}]\n"
                f"  Lumen Dice: micro {d['lumen_dice_micro']:.4f} | mean {ld['mean']:.4f}±{ld['sd']:.4f} | med {ld['median']:.4f} | [{ld['min']:.3f},{ld['max']:.3f}]\n"
                f"  Thick MAE : {mae['mean']:.3f}±{mae['sd']:.3f} mm | med {mae['median']:.3f} | bias {s['all']['thick_bias_mm']['mean']:+.3f} mm\n"
            )

        self.summary.setText(
            f"Model: {ev['model_name']}   sha1 {ev['model_sha1']}   threshold: {ev['threshold']}\n"
            f"preprocessing: img {ev['preprocessing']['img_size']} FOV {ev['preprocessing']['crop_fov_mm']}mm  (training-azonos)\n\n"
            + blk("ALL", s["all"])
            + blk("UNSEEN", s["unseen"])
            + blk("SEEN", s["seen"])
        )
        # comparison sor
        r = self.cmp.rowCount()
        self.cmp.insertRow(r)
        vals = [
            ev["model_name"],
            ev["threshold"],
            a["wall_dice"]["mean"],
            a["lumen_dice"]["mean"],
            a["thick_mae_mm"]["mean"],
            a["n_patients"],
        ]
        for c, val in enumerate(vals):
            it = QtWidgets.QTableWidgetItem()
            it.setData(QtCore.Qt.DisplayRole, val)
            self.cmp.setItem(r, c, it)
        self.status.setText(f"kesz: {ev['model_name']} thr {ev['threshold']} — {a['n_patients']} beteg  ({jpath})")


class Main(QtWidgets.QMainWindow):
    def __init__(self, pre_run, post_run):
        super().__init__()
        self.setWindowTitle("Aortafal — Single scan | Longitudinal comparison | Model Evaluator")
        self.resize(1650, 1000)
        tabs = QtWidgets.QTabWidget()
        self.setCentralWidget(tabs)
        tabs.addTab(SingleScanTab(pre_run), "Single scan")
        if post_run:
            tabs.addTab(ComparisonTab(pre_run, post_run), "Longitudinal comparison")
        tabs.addTab(ModelEvaluatorTab(), "Model Evaluator")


def find_pair():
    pre = sorted(glob.glob(str(appenv.RESULTS / "P01_kezeles_elott" / "run_*")))
    post = sorted(glob.glob(str(appenv.RESULTS / "P01_kezeles_utan" / "run_*")))
    return (pre[-1] if pre else (all_runs()[-1] if all_runs() else None)), (post[-1] if post else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pre", default=None)
    ap.add_argument("--post", default=None)
    a = ap.parse_args()
    pre, post = find_pair()
    pre = a.pre or pre
    post = a.post or post
    if not pre:
        sys.exit("Nincs Stage 2 run.")
    app = QtWidgets.QApplication(sys.argv)
    m = Main(pre, post)
    m.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
