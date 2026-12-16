"""Centerline QC / korrekcios GUI (kutatasi eszkoz, NEM klinikai).

Indítás:  py -3.13 centerline_qc.py --case STUDY_09
          py -3.13 centerline_qc.py --ct <ct.nii.gz> --mask <aorta_mask.nii.gz> [--ref <centerline_edit.mrk.json>] [--out <mappa>]

Munkafolyamat: eredeti CT + aorta-maszk betoltese -> automatikus C Eikonal centerline ('eredeti') -> kezdeti kontrollpontok -> a kontrollpontok
hozzaadasa / mozgatasa / torlese -> ujraszamitas (csak a megvaltozott szakaszok) -> eredeti vs korrigalt osszehasonlitas -> kiegyenesites
(validalt unfolding) + elonezet -> JOVAHAGYAS: <out>/approved/ (kontrollpontok + vegleges centerline + meta + hash-ek).
A pipeline fajljait / adatait az eszkoz nem modositja.

Vezerles:  bal klikk = keresztezes (crosshair) / CP huzasa;  Ctrl+bal klikk = CP hozzaadasa;  jobb klikk egy CP-n = torles;  gorgo = szeletek;
           A = CP a crosshair helyen;  Del = kijelolt CP torlese;  R = ujraszamitas;  Ctrl+Z / Ctrl+Y = undo / redo;  Ctrl+S = piszkozat mentese.
"""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ.setdefault("QT_API", "pyside6")
import argparse
import json
import subprocess
import time
import traceback
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

import matplotlib

matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6 import QtCore, QtGui, QtWidgets

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cl_core as C  # noqa: E402

COL_ORIG = "#17d4ff"  # eredeti (auto)
COL_COR = "#ff3df0"  # korrigalt
COL_REF = "#7dff4a"  # referencia (kezi)
COL_CP = "#ffd400"
COL_SEL = "#ff5a2a"
VIEWS = {"axial": (0, 1, 2), "coronal": (0, 2, 1), "sagittal": (1, 2, 0)}  # (h, v, n) index-tengelyek (x=0,y=1,z=2)


# ================================================================================================ szal-segedek
class Task(QtCore.QThread):
    done = QtCore.Signal(object, object)
    failed = QtCore.Signal(object, str)
    progress = QtCore.Signal(float)

    def __init__(self, tag, fn, parent=None):
        super().__init__(parent)
        self.tag, self.fn = tag, fn

    def run(self):
        try:
            self.done.emit(self.tag, self.fn(self.progress.emit))
        except Exception:
            self.failed.emit(self.tag, traceback.format_exc())


# ================================================================================================ nezet (axialis / koronalis / szagittalis)
class SliceView(FigureCanvasQTAgg):
    def __init__(self, win: "MainWindow", kind: str):
        self.fig = Figure(figsize=(4, 4), facecolor="black")
        super().__init__(self.fig)
        self.win, self.kind = win, kind
        self.ax = self.fig.add_axes([0.0, 0.0, 1.0, 1.0])
        self.ax.set_axis_off()
        case = win.case
        nz, ny, nx = case.ct_arr.shape
        self.h, self.v, self.n = VIEWS[kind]
        dims = (nx, ny, nz)
        self.nh, self.nv = dims[self.h], dims[self.v]
        self.origin = "upper" if kind == "axial" else "lower"
        extent = (
            (-0.5, self.nh - 0.5, self.nv - 0.5, -0.5)
            if self.origin == "upper"
            else (-0.5, self.nh - 0.5, -0.5, self.nv - 0.5)
        )
        self.im = self.ax.imshow(
            np.zeros((self.nv, self.nh), np.float32),
            cmap="gray",
            vmin=-100,
            vmax=400,
            origin=self.origin,
            extent=extent,
            interpolation="bilinear",
            aspect="equal",
        )
        self.ov = self.ax.imshow(
            np.zeros((self.nv, self.nh, 4), np.float32),
            origin=self.origin,
            extent=extent,
            interpolation="nearest",
            aspect="equal",
        )
        self.ax.set_xlim(extent[0], extent[1])
        self.ax.set_ylim(extent[2], extent[3])
        mk = lambda c, **k: self.ax.plot([], [], color=c, **k)[0]
        self.lines = {
            "orig": mk(COL_ORIG, lw=0.9, alpha=0.85),
            "orig_n": mk(COL_ORIG, lw=2.2),
            "cor": mk(COL_COR, lw=0.9, alpha=0.85),
            "cor_n": mk(COL_COR, lw=2.2),
            "ref": mk(COL_REF, lw=0.9, ls="--", alpha=0.9),
            "ref_n": mk(COL_REF, lw=2.0, ls="--"),
        }
        self.cp_sc = self.ax.scatter([], [], s=46, zorder=5, linewidths=1.2)
        self.cp_txt: list = []
        self.cx = self.ax.axvline(0, color="#ffffff", lw=0.5, alpha=0.5)
        self.cy = self.ax.axhline(0, color="#ffffff", lw=0.5, alpha=0.5)
        self.title = self.ax.text(0.01, 0.99, kind, transform=self.ax.transAxes, color="#ffffff", fontsize=9, va="top")
        self.info = self.ax.text(0.01, 0.01, "", transform=self.ax.transAxes, color="#cccccc", fontsize=8, va="bottom")
        self._press = None
        self.mpl_connect("button_press_event", self._on_press)
        self.mpl_connect("motion_notify_event", self._on_move)
        self.mpl_connect("button_release_event", self._on_release)
        self.mpl_connect("scroll_event", self._on_scroll)
        self.setMinimumSize(260, 260)

    # ---- kirajzolas
    def render(self):
        w, case = self.win, self.win.case
        x, y, z = [
            int(np.clip(round(w.cross[i]), 0, d - 1))
            for i, d in enumerate((case.ct_arr.shape[2], case.ct_arr.shape[1], case.ct_arr.shape[0]))
        ]
        if self.kind == "axial":
            img, m = case.ct_arr[z], case.M[z]
            nc = z
        elif self.kind == "coronal":
            img, m = case.ct_arr[:, y, :], case.M[:, y, :]
            nc = y
        else:
            img, m = case.ct_arr[:, :, x], case.M[:, :, x]
            nc = x
        self.im.set_data(img)
        self.im.set_clim(w.vmin, w.vmax)
        rgba = np.zeros(img.shape + (4,), np.float32)
        if w.show_domain:
            b = m & ~ndi.binary_erosion(m)
            rgba[b] = (1.0, 0.85, 0.1, 0.55)
        self.ov.set_data(rgba)
        for key, curve, on in (
            ("orig", w.orig_final, w.show_orig),
            ("cor", None if w.res is None else w.res.final, w.show_cor),
            ("ref", case.ref_curve, w.show_ref),
        ):
            if curve is None or not on:
                self.lines[key].set_data([], [])
                self.lines[key + "_n"].set_data([], [])
                continue
            idx = case.phys_to_idx(curve)
            hh, vv, nn = idx[:, self.h], idx[:, self.v], idx[:, self.n]
            near = np.abs(nn - nc) <= (1.6 if self.kind == "axial" else 2.5)
            if self.kind == "axial":  # axialisan csak a sikhoz kozeli pontok (a vetulet felrevezeto lenne)
                self.lines[key].set_data([], [])
                self.lines[key + "_n"].set_data(np.where(near, hh, np.nan), np.where(near, vv, np.nan))
                self.lines[key + "_n"].set_marker("o")
                self.lines[key + "_n"].set_markersize(4)
                self.lines[key + "_n"].set_linestyle("none")
            else:
                self.lines[key].set_data(hh, vv)
                self.lines[key + "_n"].set_data(np.where(near, hh, np.nan), np.where(near, vv, np.nan))
                self.lines[key + "_n"].set_marker("")
                self.lines[key + "_n"].set_linestyle("-" if key != "ref" else "--")
        # kontrollpontok
        for t in self.cp_txt:
            t.remove()
        self.cp_txt = []
        if len(w.cps) and w.show_cp:
            idx = case.phys_to_idx(w.cps)
            hh, vv, nn = idx[:, self.h], idx[:, self.v], idx[:, self.n]
            near = np.abs(nn - nc) <= 3.0
            fc = [(COL_SEL if i == w.sel else COL_CP) for i in range(len(w.cps))]
            ec = ["#000000" if nr else "#888888" for nr in near]
            self.cp_sc.set_offsets(np.c_[hh, vv])
            self.cp_sc.set_facecolors(fc)
            self.cp_sc.set_edgecolors(ec)
            self.cp_sc.set_alpha(None)
            self.cp_sc.set_sizes([70 if i == w.sel else (46 if near[i] else 18) for i in range(len(w.cps))])
            for i in range(len(w.cps)):
                self.cp_txt.append(
                    self.ax.text(
                        hh[i] + 2.2,
                        vv[i] - 2.2,
                        str(i + 1),
                        color=(COL_SEL if i == w.sel else "#ffffff"),
                        fontsize=8,
                        alpha=1.0 if near[i] else 0.45,
                        zorder=6,
                        clip_on=True,
                    )
                )
        else:
            self.cp_sc.set_offsets(np.zeros((0, 2)))
        cr = (x, y, z)
        self.cx.set_xdata([w.cross[self.h]] * 2)
        self.cy.set_ydata([w.cross[self.v]] * 2)
        self.info.set_text(f"{'xyz'[self.n]} = {cr[self.n]} (iso idx, 1 mm)")
        self.draw_idle()

    # ---- esemenyek (a logika a windowban van; itt csak adat-koordinata es hit-test)
    def hit_cp(self, ex, ey) -> int | None:
        w = self.win
        if not len(w.cps) or not w.show_cp:
            return None
        idx = w.case.phys_to_idx(w.cps)
        xy = self.ax.transData.transform(np.c_[idx[:, self.h], idx[:, self.v]])
        d = np.hypot(xy[:, 0] - ex, xy[:, 1] - ey)
        i = int(np.argmin(d))
        return i if d[i] <= 10 else None

    def _on_press(self, e):
        if e.inaxes is not self.ax or e.xdata is None:
            return
        ctrl = bool(QtGui.QGuiApplication.keyboardModifiers() & QtCore.Qt.KeyboardModifier.ControlModifier)
        self.handle_press(e.xdata, e.ydata, int(e.button), e.x, e.y, ctrl)

    def handle_press(self, xd, yd, button, ex, ey, ctrl):
        w = self.win
        i = self.hit_cp(ex, ey)
        if button == 3:
            if i is not None:
                w.delete_cp(i)
            return
        if button != 1:
            return
        if ctrl:
            w.add_cp_inplane(self.kind, xd, yd)
            return
        if i is not None:
            w.select_cp(i)
            w.begin_drag(i, self.kind)
            self._press = "cp"
        else:
            self._press = "cross"
            w.set_cross_inplane(self.kind, xd, yd)

    def _on_move(self, e):
        if self._press is None or e.inaxes is not self.ax or e.xdata is None:
            return
        self.handle_move(e.xdata, e.ydata)

    def handle_move(self, xd, yd):
        if self._press == "cp":
            self.win.drag_to(self.kind, xd, yd)
        elif self._press == "cross":
            self.win.set_cross_inplane(self.kind, xd, yd)

    def _on_release(self, e):
        self.handle_release()

    def handle_release(self):
        if self._press == "cp":
            self.win.end_drag()
        self._press = None

    def _on_scroll(self, e):
        self.win.scroll_slice(self.kind, 1 if e.step > 0 else -1)


# ================================================================================================ kiegyenesitett elonezet
class StraightPanel(QtWidgets.QWidget):
    def __init__(self, win: "MainWindow"):
        super().__init__()
        self.win = win
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.fig = Figure(figsize=(5, 4), facecolor="black")
        self.canvas = FigureCanvasQTAgg(self.fig)
        gs = self.fig.add_gridspec(
            1, 3, width_ratios=[1, 1, 1.15], left=0.07, right=0.99, top=0.93, bottom=0.07, wspace=0.28
        )
        self.axN, self.axB, self.axS = (self.fig.add_subplot(gs[0, i]) for i in range(3))
        for ax, t in ((self.axN, "longitudinal (N)"), (self.axB, "longitudinal (B)"), (self.axS, "cross-section")):
            ax.set_title(t, color="white", fontsize=8)
            ax.tick_params(colors="#bbbbbb", labelsize=7)
            for s in ax.spines.values():
                s.set_color("#555555")
        self.imN = self.imB = self.imS = None
        self.lnN = self.axN.axhline(0, color=COL_COR, lw=0.8)
        self.lnB = self.axB.axhline(0, color=COL_COR, lw=0.8)
        self.src_label = self.fig.text(0.01, 0.005, "", color="#cccccc", fontsize=7, va="bottom")
        lay.addWidget(self.canvas, 1)
        row = QtWidgets.QHBoxLayout()
        self.slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.slider.setRange(0, 1000)
        self.slider.setValue(500)
        self.follow = QtWidgets.QCheckBox("follow")
        self.follow.setChecked(True)
        self.follow.setToolTip(
            "A csúszka a crosshair-t a korrigált centerline megfelelő pontjára viszi mindhárom nézetben."
        )
        row.addWidget(QtWidgets.QLabel("position along centerline"))
        row.addWidget(self.slider, 1)
        row.addWidget(self.follow)
        self.pos_label = QtWidgets.QLabel("0 mm")
        self.pos_label.setMinimumWidth(110)
        row.addWidget(self.pos_label)
        lay.addLayout(row)
        self.slider.valueChanged.connect(self._slider)
        self.canvas.mpl_connect("button_press_event", self._click)
        self.canvas.mpl_connect(
            "scroll_event", lambda e: self.slider.setValue(self.slider.value() + (10 if e.step > 0 else -10))
        )
        self._busy = False

    def frac(self) -> float:
        return self.slider.value() / 1000.0

    def set_frac(self, f: float):
        self._busy = True
        self.slider.setValue(int(round(np.clip(f, 0, 1) * 1000)))
        self._busy = False
        self.update_view(cheap=True)

    def _slider(self, *_):
        if self._busy:
            return
        self.update_view(cheap=True)
        if self.follow.isChecked() and self.win.res is not None:
            self.win.goto_arclength_frac(self.frac(), from_slider=True)

    def _click(self, e):
        if e.inaxes in (self.axN, self.axB) and e.ydata is not None and self._len:
            self.slider.setValue(int(round(np.clip(e.ydata / self._len, 0, 1) * 1000)))

    _len = 0.0

    def update_view(self, cheap: bool = False):
        w = self.win
        src = w.straight_source()
        if src is None:
            self.src_label.set_text("no centerline yet")
            self.canvas.draw_idle()
            return
        pN, pB, sec_fn, step, half, kind = src
        L = pN.shape[0]
        self._len = (L - 1) * step
        i = int(round(self.frac() * (L - 1)))
        ext = (-half, half, -step / 2, self._len + step / 2)
        if self.imN is None or self.imN.get_array().shape != pN.shape or not cheap:
            self.axN.clear()
            self.axB.clear()
            for ax, t in ((self.axN, "longitudinal (N)"), (self.axB, "longitudinal (B)")):
                ax.set_title(t, color="white", fontsize=8)
                ax.tick_params(colors="#bbbbbb", labelsize=7)
            self.imN = self.axN.imshow(
                pN,
                cmap="gray",
                vmin=w.vmin,
                vmax=w.vmax,
                origin="lower",
                extent=ext,
                aspect="equal",
                interpolation="bilinear",
            )
            self.imB = self.axB.imshow(
                pB,
                cmap="gray",
                vmin=w.vmin,
                vmax=w.vmax,
                origin="lower",
                extent=ext,
                aspect="equal",
                interpolation="bilinear",
            )
            self.lnN = self.axN.axhline(i * step, color=COL_COR, lw=0.8)
            self.lnB = self.axB.axhline(i * step, color=COL_COR, lw=0.8)
            self.axN.set_ylabel("arc (mm)", color="#bbbbbb", fontsize=7)
        else:
            self.imN.set_clim(w.vmin, w.vmax)
            self.imB.set_clim(w.vmin, w.vmax)
            self.lnN.set_ydata([i * step] * 2)
            self.lnB.set_ydata([i * step] * 2)
        sec = sec_fn(i)
        if self.imS is None or self.imS.get_array().shape != sec.shape or not cheap:
            self.axS.clear()
            self.axS.set_title("cross-section", color="white", fontsize=8)
            self.axS.tick_params(colors="#bbbbbb", labelsize=7)
            self.imS = self.axS.imshow(
                sec,
                cmap="gray",
                vmin=w.vmin,
                vmax=w.vmax,
                origin="upper",
                extent=(-half, half, half, -half),
                aspect="equal",
                interpolation="bilinear",
            )
            self.axS.plot([0], [0], "+", color=COL_COR, ms=8)
        else:
            self.imS.set_data(sec)
            self.imS.set_clim(w.vmin, w.vmax)
        self.pos_label.setText(f"{i * step:.0f} / {self._len:.0f} mm")
        self.src_label.set_text(kind)
        self.canvas.draw_idle()


# ================================================================================================ eltérés-profil
class DevPlot(FigureCanvasQTAgg):
    def __init__(self, win: "MainWindow"):
        self.fig = Figure(figsize=(8, 1.6), facecolor="#111111")
        super().__init__(self.fig)
        self.win = win
        self.ax = self.fig.add_axes([0.05, 0.25, 0.93, 0.68], facecolor="#111111")
        self.setMinimumHeight(120)
        self.setMaximumHeight(170)
        self.mpl_connect("button_press_event", self._click)
        self._s = None

    def _click(self, e):
        if e.inaxes is self.ax and e.xdata is not None and self._s:
            self.win.goto_arclength_frac(float(np.clip(e.xdata / self._s, 0, 1)), from_slider=False)

    def update_plot(self):
        w = self.win
        ax = self.ax
        ax.clear()
        ax.tick_params(colors="#bbbbbb", labelsize=7)
        for s in ax.spines.values():
            s.set_color("#555555")
        if w.res is None or w.orig_final is None:
            self.draw_idle()
            return
        cor = w.res.final
        s = C.arclen(cor)
        self._s = float(s[-1])
        d = C.deviation(cor, w.orig_final)["d_a"]
        ax.plot(s, d, color=COL_COR, lw=1.4, label="corrected → original")
        if w.case.ref_curve is not None:
            ax.plot(s, C.deviation(cor, w.case.ref_curve)["d_a"], color=COL_REF, lw=1.0, label="corrected → reference")
            so = C.arclen(w.orig_final)
            ax.plot(
                so,
                C.deviation(w.orig_final, w.case.ref_curve)["d_a"],
                color=COL_ORIG,
                lw=0.9,
                ls="--",
                label="original → reference",
            )
        if len(w.cps):
            s_cp, dcp = C.cp_arclengths(w.cps, cor)
            for i, sc in enumerate(s_cp):
                ax.axvline(sc, color=COL_SEL if i == w.sel else COL_CP, lw=0.8, alpha=0.8)
        ax.axvline(w.pos_arclen(), color="white", lw=0.6, ls=":")
        top = float(np.nanmax(d))
        for ln in ax.get_lines():
            y = np.asarray(ln.get_ydata(), float)
            if y.size > 2:
                top = max(top, float(np.nanpercentile(y, 99)))
        ax.set_xlim(0, self._s)
        ax.set_ylim(0, min(max(3.0, top * 1.15), 20.0))
        ax.set_ylabel("mm", color="#bbbbbb", fontsize=7)
        ax.set_xlabel("arclength (mm)", color="#bbbbbb", fontsize=7)
        ax.legend(fontsize=6, loc="upper right", facecolor="#222222", labelcolor="#dddddd", framealpha=0.8, ncol=3)
        self.draw_idle()


# ================================================================================================ foablak
_WINDOWS: list = []  # a kesobb megnyitott ablakok referenciai (GC ellen)


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, case: C.Case, auto_start: bool = True):
        super().__init__()
        self.case = case
        self.corr = C.Corrector(case)
        self.setWindowTitle(f"Centerline QC — {case.name}  (kutatási eszköz, nem klinikai)")
        self.resize(1560, 980)
        nz, ny, nx = case.ct_arr.shape
        self.cross = np.array([nx / 2, ny / 2, nz / 2], float)
        self.vmin, self.vmax = -100.0, 400.0
        self.show_orig = self.show_cor = self.show_cp = True
        self.show_ref = case.ref_curve is not None
        self.show_domain = False
        self.orig_raw = self.orig_final = None
        self.res: C.CLResult | None = None
        self.cps = np.zeros((0, 3))
        self.sel: int | None = None
        self.undo: list = []
        self.redo: list = []
        self.preview: dict | None = None
        self.straight: tuple | None = C.load_straightened(case.straight_dir)
        self.approved_sha: str | None = None
        self._tasks: set = set()
        self._busy = False
        self._pending = False
        self._drag = None
        self._dbf = None
        self._seq = 0
        self.domain, self.sigma, self.power = "vessel", C.DEFAULT_SIGMA_MM, C.DEFAULT_POWER
        self.log_lines: list[str] = []
        ap = case.approved_dir / "APPROVED.json"
        if ap.exists():
            try:
                self.approved_sha = json.loads(ap.read_text(encoding="utf-8")).get("centerline_sha1")
            except Exception:
                pass
        self._build_ui()
        self._build_menu()
        self._timer = QtCore.QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(250)
        self._timer.timeout.connect(self._start_job)
        self._shortcuts()
        self.log(
            f"eset: {case.name} | CT {case.geometry['ct_size']} → iso {case.geometry['iso_size']} @1 mm | vessel voxels {case.geometry['vessel_voxels_iso']}"
        )
        if not case.geometry["direction_is_identity"]:
            self.log(
                "FIGYELEM: a CT iranymatrixa nem identitas — a nezet index-terben jelenik meg (a szamitas fizikai LPS-ben helyes)."
            )
        self._init_pending = bool(auto_start)
        if auto_start:
            QtCore.QTimer.singleShot(50, self.start_initial)

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        cw = QtWidgets.QWidget()
        self.setCentralWidget(cw)
        grid = QtWidgets.QGridLayout(cw)
        grid.setContentsMargins(2, 2, 2, 2)
        grid.setSpacing(3)
        self.v_ax = SliceView(self, "axial")
        self.v_co = SliceView(self, "coronal")
        self.v_sa = SliceView(self, "sagittal")
        self.straight_panel = StraightPanel(self)
        grid.addWidget(self.v_ax, 0, 0)
        grid.addWidget(self.v_co, 0, 1)
        grid.addWidget(self.v_sa, 1, 0)
        grid.addWidget(self.straight_panel, 1, 1)
        self.devplot = DevPlot(self)
        grid.addWidget(self.devplot, 2, 0, 1, 2)
        grid.setRowStretch(0, 5)
        grid.setRowStretch(1, 5)
        grid.setRowStretch(2, 1)
        self.views = [self.v_ax, self.v_co, self.v_sa]

        dock = QtWidgets.QDockWidget("Centerline QC", self)
        dock.setFeatures(QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetMovable)
        sc = QtWidgets.QScrollArea()
        sc.setWidgetResizable(True)
        box = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(box)
        lay.setContentsMargins(6, 6, 6, 6)
        sc.setWidget(box)
        dock.setWidget(sc)
        dock.setMinimumWidth(370)
        dock.setMaximumWidth(470)
        self.addDockWidget(QtCore.Qt.DockWidgetArea.RightDockWidgetArea, dock)

        # --- eset / betoltes
        g = QtWidgets.QGroupBox("Case")
        gl = QtWidgets.QVBoxLayout(g)
        self.lbl_case = QtWidgets.QLabel(
            f"<b>{self.case.name}</b><br>CT: {self.case.ct_path.name}<br>aorta mask: {self.case.mask_path.name}<br>"
            f"reference: {self.case.ref_path.name if self.case.ref_path else '—'}"
        )
        self.lbl_case.setWordWrap(True)
        gl.addWidget(self.lbl_case)
        self.lbl_status = QtWidgets.QLabel("…")
        self.lbl_status.setWordWrap(True)
        gl.addWidget(self.lbl_status)
        lay.addWidget(g)

        # --- centerline
        g = QtWidgets.QGroupBox("Centerline (C Eikonal)")
        f = QtWidgets.QFormLayout(g)
        self.cb_domain = QtWidgets.QComboBox()
        self.cb_domain.addItems(["vessel (whole aorta, TS)", "lumen (adaptive contrast)"])
        self.cb_domain.setToolTip(
            "A keresés tartománya. vessel = a TS-aorta legnagyobb összefüggő komponense; lumen = szakaszonkénti adaptív kontrasztos lumen\n"
            "(gyenge kontrasztú szakaszon automatikusan a teljes érre esik vissza; a mentett fájlban pontonként szerepel)."
        )
        self.sp_sigma = QtWidgets.QDoubleSpinBox()
        self.sp_sigma.setRange(0, 30)
        self.sp_sigma.setDecimals(1)
        self.sp_sigma.setSingleStep(1)
        self.sp_sigma.setValue(self.sigma)
        self.sp_sigma.setSuffix(" mm")
        self.sp_sigma.setToolTip(
            "Ívhossz-Gauss simítás σ (javasolt 6–10 mm; tekergős érnél 10). Az eredeti és a korrigált görbére egyaránt érvényes."
        )
        self.ck_auto = QtWidgets.QCheckBox("Auto-recompute after each edit")
        self.ck_auto.setChecked(True)
        b_rc = QtWidgets.QPushButton("Recompute now (R)")
        b_rc.clicked.connect(lambda: self.request_recompute(now=True))
        f.addRow("Domain", self.cb_domain)
        f.addRow("Smoothing σ", self.sp_sigma)
        f.addRow(self.ck_auto)
        f.addRow(b_rc)
        self.cb_domain.currentIndexChanged.connect(self._params_changed)
        self.sp_sigma.valueChanged.connect(self._params_changed)
        lay.addWidget(g)

        # --- kontrollpontok
        g = QtWidgets.QGroupBox("Control points")
        gl = QtWidgets.QVBoxLayout(g)
        self.tbl = QtWidgets.QTableWidget(0, 6)
        self.tbl.setHorizontalHeaderLabels(["#", "x", "y", "z", "→curve", "snap"])
        self.tbl.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.tbl.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
        self.tbl.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tbl.verticalHeader().setVisible(False)
        self.tbl.setMinimumHeight(190)
        self.tbl.horizontalHeader().setStretchLastSection(True)
        for c, wd in enumerate((28, 58, 58, 58, 50, 40)):
            self.tbl.setColumnWidth(c, wd)
        self.tbl.itemSelectionChanged.connect(self._table_sel)
        gl.addWidget(self.tbl)
        r = QtWidgets.QHBoxLayout()
        for txt, fn, tip in (
            (
                "Add at crosshair (A)",
                self.add_cp_crosshair,
                "Új kontrollpont a crosshair helyén (Ctrl+bal klikk egy nézetben: a klikk helyén).",
            ),
            (
                "Delete (Del)",
                lambda: self.delete_cp(self.sel),
                "A kijelölt kontrollpont törlése (jobb klikk egy CP-n is).",
            ),
        ):
            b = QtWidgets.QPushButton(txt)
            b.clicked.connect(fn)
            b.setToolTip(tip)
            r.addWidget(b)
        gl.addLayout(r)
        r = QtWidgets.QHBoxLayout()
        for txt, fn in (
            ("Undo", self.do_undo),
            ("Redo", self.do_redo),
            ("Reset to auto CPs", self.reset_cps),
            ("Load CPs…", self.load_cps_dialog),
        ):
            b = QtWidgets.QPushButton(txt)
            b.clicked.connect(fn)
            r.addWidget(b)
        gl.addLayout(r)
        self.ck_snap = QtWidgets.QCheckBox("Snap new/moved CP to vessel centre (≤3 mm)")
        self.ck_snap.setToolTip(
            "Az új/mozgatott pontot a közeli (3 mm) legnagyobb érközép-távolságú voxelre húzza (DBF max)."
        )
        gl.addWidget(self.ck_snap)
        self.lbl_order = QtWidgets.QLabel("")
        self.lbl_order.setWordWrap(True)
        self.lbl_order.setStyleSheet("color:#e0a040;")
        gl.addWidget(self.lbl_order)
        lay.addWidget(g)

        # --- megjelenites
        g = QtWidgets.QGroupBox("Display")
        gl = QtWidgets.QGridLayout(g)
        self.ck_orig = QtWidgets.QCheckBox("original (auto)")
        self.ck_orig.setChecked(True)
        self.ck_orig.setStyleSheet(f"color:{COL_ORIG};")
        self.ck_cor = QtWidgets.QCheckBox("corrected")
        self.ck_cor.setChecked(True)
        self.ck_cor.setStyleSheet(f"color:{COL_COR};")
        self.ck_ref = QtWidgets.QCheckBox("reference (hand-edited)")
        self.ck_ref.setChecked(self.show_ref)
        self.ck_ref.setEnabled(self.case.ref_curve is not None)
        self.ck_ref.setStyleSheet(f"color:{COL_REF};")
        self.ck_cp = QtWidgets.QCheckBox("control points")
        self.ck_cp.setChecked(True)
        self.ck_dom = QtWidgets.QCheckBox("vessel domain outline")
        for i, c in enumerate((self.ck_orig, self.ck_cor, self.ck_ref, self.ck_cp, self.ck_dom)):
            gl.addWidget(c, i // 2, i % 2)
            c.toggled.connect(self._display_changed)
        self.sl_wl = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.sl_wl.setRange(-200, 800)
        self.sl_wl.setValue(150)
        self.sl_ww = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.sl_ww.setRange(50, 1500)
        self.sl_ww.setValue(500)
        gl.addWidget(QtWidgets.QLabel("level"), 3, 0)
        gl.addWidget(self.sl_wl, 3, 1)
        gl.addWidget(QtWidgets.QLabel("window"), 4, 0)
        gl.addWidget(self.sl_ww, 4, 1)
        self.sl_wl.valueChanged.connect(self._display_changed)
        self.sl_ww.valueChanged.connect(self._display_changed)
        lay.addWidget(g)

        # --- osszehasonlitas
        g = QtWidgets.QGroupBox("Original vs corrected")
        gl = QtWidgets.QVBoxLayout(g)
        self.lbl_cmp = QtWidgets.QLabel("—")
        self.lbl_cmp.setWordWrap(True)
        self.lbl_cmp.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        gl.addWidget(self.lbl_cmp)
        lay.addWidget(g)

        # --- straightening
        g = QtWidgets.QGroupBox("Straightening (validated unfolding, 0.5 mm)")
        gl = QtWidgets.QVBoxLayout(g)
        self.btn_straight = QtWidgets.QPushButton("Run straightening on current centerline")
        self.btn_straight.clicked.connect(self.run_straightening)
        self.btn_straight.setToolTip(
            "A VALIDÁLT unfolding-kóddal (Catmull-Rom, 0.5 mm ívhossz, ROI 140 mm @ 0.5 mm) kiegyenesíti az eredeti CT-t → <out>/straightened/."
        )
        self.pb = QtWidgets.QProgressBar()
        self.pb.setRange(0, 100)
        self.pb.setValue(0)
        self.lbl_str = QtWidgets.QLabel("")
        self.lbl_str.setWordWrap(True)
        gl.addWidget(self.btn_straight)
        gl.addWidget(self.pb)
        gl.addWidget(self.lbl_str)
        lay.addWidget(g)

        # --- mentes / jovahagyas
        g = QtWidgets.QGroupBox("Save")
        gl = QtWidgets.QVBoxLayout(g)
        b = QtWidgets.QPushButton("Save draft (Ctrl+S)")
        b.clicked.connect(self.save_draft)
        b.setToolTip(
            "Piszkozat: <out>/session/control_points_draft.json (automatikusan is mentődik minden újraszámítás után). NEM approved."
        )
        self.btn_approve = QtWidgets.QPushButton("Approve → final files…")
        self.btn_approve.clicked.connect(self.approve_dialog)
        self.btn_approve.setStyleSheet(
            "QPushButton { background:#2a6a3a; color:white; font-weight:bold; padding:6px; }"
        )
        self.btn_approve.setToolTip(
            "A végleges kontrollpontok + centerline + meta külön mappába: <out>/approved/ (az előző approved a _history alá kerül)."
        )
        b2 = QtWidgets.QPushButton("Open output folder")
        b2.clicked.connect(self.open_out)
        gl.addWidget(b)
        gl.addWidget(self.btn_approve)
        gl.addWidget(b2)
        lay.addWidget(g)

        self.logbox = QtWidgets.QPlainTextEdit()
        self.logbox.setReadOnly(True)
        self.logbox.setMaximumHeight(120)
        lay.addWidget(self.logbox)
        lay.addStretch(1)
        self.statusBar().showMessage("Ready")

    def _build_menu(self):
        self.menu_case = self.menuBar().addMenu("&Case")
        self.menu_case.aboutToShow.connect(self._fill_case_menu)
        self._fill_case_menu()

    def _fill_case_menu(self):
        m = self.menu_case
        m.clear()
        for name in sorted(C.PRESETS):
            st = C.case_status(name)
            mark = {"approved": "✔ ", "draft": "✎ ", "new": "    "}[st["state"]]
            a = m.addAction(f"{mark}{name}  [{st['state']}]" + ("   ← current" if name == self.case.name else ""))
            a.triggered.connect(lambda _=False, n=name: self.switch_case(name=n))
        if C.PRESETS:
            m.addSeparator()
            m.addAction("Next unapproved case", self.next_unapproved)
        else:
            m.addSeparator()
        m.addAction("Open CT + aorta mask…", self.open_custom)

    def next_unapproved(self):
        names = sorted(C.PRESETS)
        start = names.index(self.case.name) + 1 if self.case.name in names else 0
        for n in names[start:] + names[:start]:
            if n != self.case.name and C.case_status(n)["state"] != "approved":
                self.switch_case(name=n)
                return
        QtWidgets.QMessageBox.information(self, "Cases", "Every preset case is approved.")

    def open_custom(self):
        ct, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Original CT (NIfTI)", "", "NIfTI (*.nii *.nii.gz)")
        if not ct:
            return
        mk, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Aorta mask (NIfTI, same geometry as the CT)", str(Path(ct).parent), "NIfTI (*.nii *.nii.gz)"
        )
        if mk:
            self.switch_case(ct=ct, mask=mk)

    def switch_case(self, name=None, ct=None, mask=None, ref=None, out=None):
        if self._tasks or self._busy:
            QtWidgets.QMessageBox.information(self, "Case", "Wait for the running computation to finish.")
            return None
        self.save_draft(quiet=True)
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        try:
            case = C.load_case(name=name, ct=ct, mask=mask, ref=ref, out=out, log=self.log)
        except Exception as exc:
            QtWidgets.QApplication.restoreOverrideCursor()
            QtWidgets.QMessageBox.critical(self, "Load failed", str(exc))
            return None
        QtWidgets.QApplication.restoreOverrideCursor()
        win = MainWindow(case)
        host = getattr(self, "embed_host", None)
        if host is not None:  # beagyazott (fulbe tett) hasznalat: az uj eset ugyanabba a fulbe kerul
            win.embed_host = host
            host.set_window(win)
            return win
        _WINDOWS.append(win)
        win.show()
        self.close()
        return win

    def _shortcuts(self):
        def sc(key, fn):
            q = QtGui.QShortcut(QtGui.QKeySequence(key), self)
            q.setContext(
                QtCore.Qt.ShortcutContext.WidgetWithChildrenShortcut
            )  # beagyazva: csak ennek a fulnek a fokuszaban
            q.activated.connect(fn)

        sc("A", self.add_cp_crosshair)
        sc("Delete", lambda: self.delete_cp(self.sel))
        sc("R", lambda: self.request_recompute(now=True))
        sc("Ctrl+Z", self.do_undo)
        sc("Ctrl+Y", self.do_redo)
        sc("Ctrl+S", self.save_draft)

    # ------------------------------------------------------------------ log / allapot
    def log(self, msg: str):
        stamp = time.strftime("%H:%M:%S")
        self.log_lines.append(f"{stamp} {msg}")
        self.logbox.appendPlainText(f"{stamp} {msg}")
        print(msg, flush=True)

    def _tick(self, msg: str):
        self.statusBar().showMessage(msg)

    def wait_idle(self, timeout: float = 600.0):
        t0 = time.time()
        app = QtWidgets.QApplication.instance()
        while (
            self._tasks or self._busy or self._timer.isActive() or self._init_pending
        ) and time.time() - t0 < timeout:
            app.processEvents()
            time.sleep(0.02)
        app.processEvents()

    def _run(self, tag, fn, on_done, on_fail=None, progress=None):
        t = Task(tag, fn, self)
        self._tasks.add(t)

        def fin(tag_, res):
            self._tasks.discard(t)
            on_done(res)

        def fail(tag_, tb):
            self._tasks.discard(t)
            self.log(f"HIBA ({tag_}): {tb.splitlines()[-1]}")
            if on_fail:
                on_fail(tb)
            else:
                QtWidgets.QMessageBox.critical(self, "Error", tb[-1500:])

        t.done.connect(fin)
        t.failed.connect(fail)
        if progress:
            t.progress.connect(progress)
        t.finished.connect(t.deleteLater)
        t.start()
        return t

    # ------------------------------------------------------------------ inditas: eredeti auto centerline + kezdeti CP-k
    def start_initial(self):
        self._init_pending = False
        self.lbl_status.setText("Computing original (automatic) C Eikonal centerline… (cached afterwards)")
        self.setEnabled(False)

        def job(_p):
            raw, info = C.auto_original(self.case, self.domain, self.power, log=lambda m: self.log(m))
            return raw, info

        def done(res):
            self.orig_raw, info = res
            self.orig_final = C.finalize_curve(self.orig_raw, self.sigma)
            self.setEnabled(True)
            d = C.load_session(self.case)
            if d is not None and len(d["control_points_lps"]) >= 2:
                self.cps = C.normalize_cps(d["control_points_lps"])
                p = d.get("params", {})
                self._set_params(p.get("domain", self.domain), p.get("sigma_mm", self.sigma))
                self.log(f"piszkozat betöltve: {len(self.cps)} kontrollpont ({d.get('saved')})")
            else:
                self.cps = C.init_control_points(self.orig_final, 40.0)
                self.log(f"kezdeti kontrollpontok az automatikus centerline-ból: {len(self.cps)} db")
            mid = self.orig_final[len(self.orig_final) // 2]
            self.cross = self.case.phys_to_idx(mid)[0]
            self.request_recompute(now=True)

        self._run("init", job, done, on_fail=lambda tb: self.setEnabled(True))

    def _set_params(self, domain, sigma):
        self.domain, self.sigma = domain, float(sigma)
        for w in (self.cb_domain, self.sp_sigma):
            w.blockSignals(True)
        self.cb_domain.setCurrentIndex(0 if domain == "vessel" else 1)
        self.sp_sigma.setValue(float(sigma))
        for w in (self.cb_domain, self.sp_sigma):
            w.blockSignals(False)

    # ------------------------------------------------------------------ ujraszamitas (szalon, gyorsitotarral)
    def _params_changed(self, *_):
        self.domain = "vessel" if self.cb_domain.currentIndex() == 0 else "lumen"
        self.sigma = float(self.sp_sigma.value())
        if self.orig_raw is not None:
            self.orig_final = C.finalize_curve(self.orig_raw, self.sigma)
        self.request_recompute()

    def request_recompute(self, now: bool = False):
        if self.orig_raw is None or len(self.cps) < 2:
            return
        if now or self.ck_auto.isChecked():
            if now:
                self._timer.stop()
                self._start_job()
            else:
                self._timer.start()
        else:
            self.lbl_status.setText(
                "<span style='color:#e0a040'>edited — press R (Recompute now) to update the centerline</span>"
            )
        self.refresh_all()

    def _start_job(self):
        if self._busy:
            self._pending = True
            return
        self._busy = True
        self._pending = False
        self._seq += 1
        seq = self._seq
        cps, dom, sg, pw = self.cps.copy(), self.domain, self.sigma, self.power
        self._tick("Recomputing centerline…")
        self.lbl_status.setText("Recomputing…")

        def job(_p):
            r = self.corr.compute(cps, dom, sg, pw)
            pv = C.quick_preview(self.case, r.final, half=70.0, res=1.0)
            snaps = self.corr.snap_distances(cps, dom)
            return r, pv, snaps, cps

        def done(out):
            r, pv, snaps, used = out
            self._busy = False
            if self._pending or not np.array_equal(used, self.cps):
                self._pending = False
                self._start_job()
                return
            self.res, self.preview, self.snaps = r, pv, snaps
            self.log(
                f"centerline újraszámolva ({r.info['n_segments']} szakasz, gyorsítótár-találat {r.info['cache_hits']}, fallback {r.info['n_fallback']}, hiba {r.info['n_failed']})"
            )
            self.lbl_status.setText(self._status_text())
            self._tick("Centerline updated")
            self.refresh_all()
            self.save_draft(quiet=True)

        def fail(tb):
            self._busy = False
            self.lbl_status.setText("Recompute failed (see log)")
            QtWidgets.QMessageBox.warning(self, "Recompute failed", tb[-900:])

        self._run("recompute", job, done, on_fail=fail)

    def _status_text(self) -> str:
        cur = C.sha1_array(self.res.final) if self.res is not None else None
        if self.approved_sha is None:
            ap = "<span style='color:#e0a040'>not approved</span>"
        elif cur == self.approved_sha:
            ap = "<span style='color:#5fd068'>APPROVED (current)</span>"
        else:
            ap = "<span style='color:#e0a040'>edited since last approval</span>"
        return f"{ap}<br>domain: {self.domain} · σ {self.sigma:g} mm · {len(self.cps)} control points"

    # ------------------------------------------------------------------ kontrollpont-muveletek
    def _push_undo(self, pre=None):
        self.undo.append((self.cps.copy() if pre is None else pre.copy(), self.sel))
        self.redo.clear()
        if len(self.undo) > 200:
            self.undo.pop(0)

    def do_undo(self):
        if not self.undo:
            return
        self.redo.append((self.cps.copy(), self.sel))
        self.cps, self.sel = self.undo.pop()
        self.request_recompute()
        self.refresh_all()

    def do_redo(self):
        if not self.redo:
            return
        self.undo.append((self.cps.copy(), self.sel))
        self.cps, self.sel = self.redo.pop()
        self.request_recompute()
        self.refresh_all()

    def _recenter(self, p_lps: np.ndarray) -> np.ndarray:
        if self._dbf is None:
            self._dbf = ndi.distance_transform_edt(self.case.M).astype(np.float32)
        idx = np.rint(self.case.phys_to_idx(p_lps)[0]).astype(int)  # x,y,z
        r = 3
        lo = np.maximum(idx[::-1] - r, 0)
        hi = np.minimum(idx[::-1] + r + 1, np.array(self._dbf.shape))
        sub = self._dbf[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]]
        if sub.size == 0 or sub.max() <= 0:
            return p_lps
        zyx = np.array(np.unravel_index(int(np.argmax(sub)), sub.shape)) + lo
        return self.case.idx_to_phys(zyx[::-1].astype(float))[0]

    def _normalize(self):
        """z-novekvo sorrend (a pipeline konvencioja); a kijeloles indexet tukrozi."""
        if len(self.cps) >= 2 and self.cps[0, 2] > self.cps[-1, 2]:
            self.cps = self.cps[::-1].copy()
            if self.sel is not None:
                self.sel = len(self.cps) - 1 - self.sel

    def add_cp_lps(self, p_lps: np.ndarray):
        p = np.asarray(p_lps, float)
        if self.ck_snap.isChecked():
            p = self._recenter(p)
        curve = self.res.final if self.res is not None else self.orig_final
        i = C.insertion_index(self.cps, p, curve) if len(self.cps) else 0
        self._push_undo()
        self.cps = np.insert(self.cps, i, p, axis=0)
        self.sel = i
        self._normalize()
        self.log(f"kontrollpont hozzáadva (#{self.sel + 1}): {np.round(p, 1).tolist()}")
        self.request_recompute()
        self.refresh_all()

    def add_cp_crosshair(self):
        self.add_cp_lps(self.case.idx_to_phys(self.cross)[0])

    def add_cp_inplane(self, kind: str, h: float, v: float):
        hh, vv, nn = VIEWS[kind]
        idx = self.cross.copy()
        idx[hh] = h
        idx[vv] = v
        self.add_cp_lps(self.case.idx_to_phys(idx)[0])

    def delete_cp(self, i):
        if i is None or not (0 <= i < len(self.cps)):
            return
        if len(self.cps) <= 2:
            self._tick("Legalább 2 kontrollpont (a két végpont) kell.")
            return
        self._push_undo()
        self.cps = np.delete(self.cps, i, axis=0)
        self.sel = None if self.sel is None or self.sel == i else (self.sel - 1 if self.sel > i else self.sel)
        self.log(f"kontrollpont törölve (#{i + 1})")
        self.request_recompute()
        self.refresh_all()

    def select_cp(self, i):
        self.sel = i
        self.refresh_all(table=True)

    def begin_drag(self, i: int, kind: str):
        self._drag = {"i": i, "kind": kind, "pre": self.cps.copy(), "moved": False}

    def drag_to(self, kind: str, h: float, v: float):
        d = self._drag
        if d is None or d["kind"] != kind:
            return
        hh, vv, nn = VIEWS[kind]
        idx = self.case.phys_to_idx(self.cps[d["i"]])[0]
        idx[hh] = h
        idx[vv] = v
        self.cps[d["i"]] = self.case.idx_to_phys(idx)[0]
        d["moved"] = True
        for vw in self.views:
            vw.render()
        self._update_table_row(d["i"])

    def end_drag(self):
        d, self._drag = self._drag, None
        if d is None or not d["moved"]:
            return
        if self.ck_snap.isChecked():
            self.cps[d["i"]] = self._recenter(self.cps[d["i"]])
        self._push_undo(d["pre"])
        self._normalize()
        self.log(f"kontrollpont mozgatva (#{(self.sel if self.sel is not None else d['i']) + 1})")
        self.request_recompute()
        self.refresh_all()

    def reset_cps(self):
        if self.orig_final is None:
            return
        self._push_undo()
        self.cps = C.init_control_points(self.orig_final, 40.0)
        self.sel = None
        self.log("kontrollpontok visszaállítva az automatikus centerline-ra")
        self.request_recompute()
        self.refresh_all()

    def load_cps_dialog(self):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Control points (.mrk.json)",
            str(self.case.ref_path.parent if self.case.ref_path else self.case.out_dir),
            "Markups (*.mrk.json *.json)",
        )
        if p:
            self.load_cps(Path(p))

    def load_cps(self, path: Path):
        cps = C.read_cps(path)
        if len(cps) < 2:
            QtWidgets.QMessageBox.warning(self, "Load CPs", "Legalább 2 pont kell.")
            return
        self._push_undo()
        self.cps = cps
        self.sel = None
        self.log(f"kontrollpontok betöltve: {path.name} ({len(cps)} pont)")
        self.request_recompute()
        self.refresh_all()

    # ------------------------------------------------------------------ navigacio
    def set_cross_inplane(self, kind: str, h: float, v: float):
        hh, vv, _ = VIEWS[kind]
        dims = (self.case.ct_arr.shape[2], self.case.ct_arr.shape[1], self.case.ct_arr.shape[0])
        self.cross[hh] = np.clip(h, 0, dims[hh] - 1)
        self.cross[vv] = np.clip(v, 0, dims[vv] - 1)
        self._sync_straight_from_cross()
        self.refresh_views()

    def scroll_slice(self, kind: str, step: int):
        n = VIEWS[kind][2]
        dims = (self.case.ct_arr.shape[2], self.case.ct_arr.shape[1], self.case.ct_arr.shape[0])
        self.cross[n] = np.clip(round(self.cross[n]) + step, 0, dims[n] - 1)
        self._sync_straight_from_cross()
        self.refresh_views()

    def pos_arclen(self) -> float:
        if self.res is None:
            return 0.0
        return float(C.arclen(self.res.final)[-1] * self.straight_panel.frac())

    def goto_arclength_frac(self, f: float, from_slider: bool):
        if self.res is None:
            return
        s = C.arclen(self.res.final)
        p = np.array([np.interp(f * s[-1], s, self.res.final[:, k]) for k in range(3)])
        self.cross = self.case.phys_to_idx(p)[0]
        if not from_slider:
            self.straight_panel.set_frac(f)
        self.refresh_views()
        self.devplot.update_plot()

    def _sync_straight_from_cross(self):
        if self.res is None:
            return
        p = self.case.idx_to_phys(self.cross)[0]
        s = C.arclen(self.res.final)
        j = int(np.argmin(np.linalg.norm(self.res.final - p, axis=1)))
        if self.straight_panel.follow.isChecked():
            self.straight_panel.set_frac(float(s[j] / max(s[-1], 1e-9)))
        self.devplot.update_plot()

    # ------------------------------------------------------------------ megjelenites
    def _display_changed(self, *_):
        self.show_orig, self.show_cor = self.ck_orig.isChecked(), self.ck_cor.isChecked()
        self.show_ref, self.show_cp, self.show_domain = (
            self.ck_ref.isChecked() and self.case.ref_curve is not None,
            self.ck_cp.isChecked(),
            self.ck_dom.isChecked(),
        )
        lv, ww = self.sl_wl.value(), self.sl_ww.value()
        self.vmin, self.vmax = lv - ww / 2.0, lv + ww / 2.0
        self.refresh_views()
        self.straight_panel.update_view(cheap=True)

    def refresh_views(self):
        for v in self.views:
            v.render()

    def refresh_all(self, table: bool = True):
        self.refresh_views()
        self.straight_panel.update_view(cheap=False)
        self.devplot.update_plot()
        self._update_table()
        self._update_compare()
        self._update_straight_status()

    def straight_source(self):
        """(plane_N, plane_B, section_fn, step_mm, half_mm, label) — a teljes (aktualis) kiegyenesites, kulonben a gyors elonezet."""
        if self.res is None or self.preview is None:
            return None
        if self.straight is not None and self.straight[1].get("centerline_sha1") == C.sha1_array(self.res.final):
            arr = self.straight[0]
            c = arr.shape[1] // 2
            half = (arr.shape[1] - 1) * C.RES_MM / 2.0
            return (
                arr[:, :, c],
                arr[:, c, :],
                (lambda i: arr[i]),
                C.ARC_STEP_MM,
                half,
                "full straightening (0.5 mm, validated unfolding) — current",
            )
        pv = self.preview
        half = float(pv["grid"][-1])
        return (
            pv["plane_N"],
            pv["plane_B"],
            pv["section"],
            pv["res"],
            half,
            "quick preview (1 mm iso CT) — run straightening for the validated full-resolution volume",
        )

    def _update_straight_status(self):
        if self.res is None:
            self.lbl_str.setText("")
            return
        cur = C.sha1_array(self.res.final)
        if self.straight is None:
            self.lbl_str.setText("Straightening not run yet. (Preview above is a quick 1 mm resampling.)")
        elif self.straight[1].get("centerline_sha1") == cur:
            i = self.straight[1]
            self.lbl_str.setText(
                f"<span style='color:#5fd068'>Current</span> — {i['n_slices']} slices, {i['length_mm']:.0f} mm, {i['seconds']} s<br>{i['file']}"
            )
        else:
            self.lbl_str.setText(
                "<span style='color:#e0a040'>Stale</span> — the centerline changed since the last straightening. Run it again."
            )

    def _update_table(self):
        n = len(self.cps)
        self.tbl.blockSignals(True)
        self.tbl.setRowCount(n)
        dcur = np.full(n, np.nan)
        order_bad = False
        if self.res is not None and n:
            s_cp, dcur = C.cp_arclengths(self.cps, self.res.final)
            order_bad = bool((np.diff(s_cp) < -1e-6).any())
        snaps = getattr(self, "snaps", None)
        for i in range(n):
            vals = [
                str(i + 1),
                *[f"{v:.1f}" for v in self.cps[i]],
                f"{dcur[i]:.1f}" if np.isfinite(dcur[i]) else "—",
                f"{snaps[i]:.1f}" if snaps is not None and len(snaps) == n else "—",
            ]
            for c, t in enumerate(vals):
                it = QtWidgets.QTableWidgetItem(t)
                it.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
                if c == 5 and snaps is not None and len(snaps) == n and snaps[i] > C.SNAP_FALLBACK_MM:
                    it.setBackground(QtGui.QColor("#7a3030"))
                    it.setToolTip(
                        "A pont a keresési tartományon kívül van (> 6 mm): a szakasz a teljes érre esik vissza."
                    )
                self.tbl.setItem(i, c, it)
        if self.sel is not None and 0 <= self.sel < n:
            self.tbl.selectRow(self.sel)
        else:
            self.tbl.clearSelection()
        self.tbl.blockSignals(False)
        self.lbl_order.setText(
            "Control point order differs from the curve order (a point was moved past a neighbour) — check numbering."
            if order_bad
            else ""
        )

    def _update_table_row(self, i: int):
        if i < self.tbl.rowCount():
            for c in range(3):
                self.tbl.item(i, 1 + c).setText(f"{self.cps[i][c]:.1f}")

    def _table_sel(self):
        r = self.tbl.selectionModel().selectedRows()
        self.sel = r[0].row() if r else None
        self.refresh_views()
        self.devplot.update_plot()
        if self.sel is not None:
            self.cross = self.case.phys_to_idx(self.cps[self.sel])[0]
            self._sync_straight_from_cross()
            self.refresh_views()

    def _update_compare(self):
        if self.res is None or self.orig_final is None:
            self.lbl_cmp.setText("—")
            return
        cor, orig = self.res.final, self.orig_final
        dv = C.deviation(cor, orig)
        j = int(np.argmax(dv["d_a"]))
        qc = C.qc_indicators(self.case, self.res)
        lines = [
            f"length: original {dv['len_b']:.1f} mm · corrected {dv['len_a']:.1f} mm",
            f"corrected→original: mean {dv['mean']:.2f} · p95 {dv['p95']:.2f} · max {dv['max']:.2f} mm (at {C.arclen(cor)[j]:.0f} mm)",
            f"end shift: start {dv['end0_mm']:.1f} mm · end {dv['end1_mm']:.1f} mm · Hausdorff {dv['sym_hausdorff']:.1f} mm",
        ]
        if self.case.ref_curve is not None:
            do = C.deviation(orig, self.case.ref_curve)
            dc = C.deviation(cor, self.case.ref_curve)
            lines.append(
                f"vs reference: original mean {do['mean']:.2f}/max {do['max']:.1f} · corrected mean {dc['mean']:.2f}/max {dc['max']:.1f} mm"
            )
        cv = qc.get("curvature", {})
        lines.append(
            f"QC: inside vessel {100 * qc['inside_vessel_frac']:.0f} % · min curvature radius {cv.get('min_radius_of_curvature_mm', float('nan')):.0f} mm"
            f" · fallback seg {qc['n_fallback_segments']} · failed seg {qc['n_failed_segments']}"
        )
        if qc["n_failed_segments"]:
            lines.append(
                "<span style='color:#e06060'>A failed segment was replaced by a straight line — move/add control points.</span>"
            )
        self.lbl_cmp.setText("<br>".join(lines))
        self.lbl_status.setText(self._status_text())

    # ------------------------------------------------------------------ straightening
    def run_straightening(self, sync: bool = False):
        if self.res is None:
            return
        final = self.res.final.copy()
        self.btn_straight.setEnabled(False)
        self.pb.setValue(0)
        self.log("kiegyenesítés indul (validált unfolding)…")

        def job(prog):
            return C.straighten(self.case, final, log=lambda m: None, progress=prog)

        def done(info):
            self.btn_straight.setEnabled(True)
            self.pb.setValue(100)
            self.straight = C.load_straightened(self.case.straight_dir)
            self.log(f"kiegyenesítés kész: {info['n_slices']} szelet, {info['seconds']} s → {info['file']}")
            self.refresh_all()

        def fail(tb):
            self.btn_straight.setEnabled(True)
            QtWidgets.QMessageBox.warning(self, "Straightening failed", tb[-900:])

        t = self._run("straighten", job, done, on_fail=fail, progress=lambda f: self.pb.setValue(int(f * 100)))
        if sync:
            self.wait_idle()

    # ------------------------------------------------------------------ mentes / jovahagyas
    def _params(self) -> dict:
        return {
            "domain": self.domain,
            "sigma_mm": self.sigma,
            "power": self.power,
            "iso_h_mm": C.ISO_H,
            "iso_margin_mm": C.ISO_MARGIN_MM,
            "snap_fallback_mm": C.SNAP_FALLBACK_MM,
            "init_cp_spacing_mm": 40.0,
        }

    def save_draft(self, quiet: bool = False):
        if not len(self.cps):
            return
        C.save_session(self.case, self.cps, self._params())
        if not quiet:
            self._tick(f"Draft saved: {self.case.session_dir / 'control_points_draft.json'}")

    def approve_dialog(self):
        if self.res is None or self._busy or self._tasks:
            QtWidgets.QMessageBox.information(self, "Approve", "Wait for the running computation to finish.")
            return
        cur = C.sha1_array(self.res.final)
        st_ok = self.straight is not None and self.straight[1].get("centerline_sha1") == cur
        box = QtWidgets.QMessageBox(self)
        box.setWindowTitle("Approve centerline")
        box.setText(f"Approve this centerline and control points as FINAL for {self.case.name}?")
        box.setInformativeText(
            f"{len(self.cps)} control points · length {C.arclen(self.res.final)[-1]:.0f} mm · domain {self.domain} · σ {self.sigma:g} mm\n"
            f"straightening: {'current' if st_ok else 'NOT current for this centerline'}\nOutput: {self.case.approved_dir}\n(the previous approved set is moved to _history)"
        )
        note = QtWidgets.QLineEdit()
        note.setPlaceholderText("optional note (e.g. 'corrected iliac end, CP 7')")
        box.layout().addWidget(note, box.layout().rowCount(), 0, 1, box.layout().columnCount())
        b_ok = box.addButton("Approve", QtWidgets.QMessageBox.ButtonRole.AcceptRole)
        b_st = (
            box.addButton("Straighten first, then approve", QtWidgets.QMessageBox.ButtonRole.ActionRole)
            if not st_ok
            else None
        )
        box.addButton(QtWidgets.QMessageBox.StandardButton.Cancel)
        box.exec()
        c = box.clickedButton()
        if c is b_ok:
            self.approve(note.text())
        elif b_st is not None and c is b_st:
            self.run_straightening()
            QtWidgets.QMessageBox.information(
                self, "Straightening", "When the straightening finishes, press Approve again."
            )

    def approve(self, note: str = ""):
        info = self.straight[1] if self.straight is not None else None
        d = C.approve(self.case, self.cps, self.res, self.orig_final, self._params(), info, note=note)
        self.approved_sha = C.sha1_array(self.res.final)
        self.log(f"APPROVED → {d}")
        self.lbl_status.setText(self._status_text())
        self._tick(f"Approved: {d}")
        return d

    def open_out(self):
        self.case.out_dir.mkdir(parents=True, exist_ok=True)
        try:
            os.startfile(str(self.case.out_dir))
        except Exception:
            subprocess.Popen(["explorer", str(self.case.out_dir)])

    def closeEvent(self, e):
        try:
            self.save_draft(quiet=True)
        except Exception:
            pass
        for t in list(self._tasks):
            t.wait(2000)
        e.accept()


# ================================================================================================ belepesi pont / selftest
def build_arg_parser():
    ap = argparse.ArgumentParser(description="Centerline QC / correction tool")
    ap.add_argument("--case", default=None, help=f"előre definiált eset: {', '.join(sorted(C.PRESETS))}")
    ap.add_argument("--ct", default=None)
    ap.add_argument("--mask", default=None)
    ap.add_argument("--ref", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument(
        "--status", action="store_true", help="az előre definiált esetek állapota (new / draft / approved), majd kilép"
    )
    ap.add_argument(
        "--selftest",
        action="store_true",
        help="fejnélküli teljes folyamat-teszt (offscreen), ideiglenes kimeneti mappával",
    )
    ap.add_argument(
        "--screenshot", default=None, help="az ablak képernyőképe (a betöltés + számítás után) PNG-be, majd kilép"
    )
    return ap


def main(argv=None):
    a = build_arg_parser().parse_args(argv)
    if a.status:
        for n in sorted(C.PRESETS):
            st = C.case_status(n)
            print(
                f"{n:10s} {st['state']:9s} "
                + (
                    f"approved {st.get('approved_at')}  straightening_current={st.get('straightening_current')}"
                    if st["state"] == "approved"
                    else (
                        f"draft saved {st.get('saved')} ({st.get('n_control_points')} CP)"
                        if st["state"] == "draft"
                        else ""
                    )
                )
            )
        return 0
    if a.selftest or a.screenshot:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")  # offscreen: betutipus a Windows-mappabol
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    if a.case is None and a.ct is None:
        a.case = "STUDY_09"
        print("(nincs --case/--ct: alapértelmezett eset STUDY_09 / P08)")
    try:
        case = C.load_case(name=a.case, ct=a.ct, mask=a.mask, ref=a.ref, out=a.out)
    except Exception as exc:
        print("Betöltési hiba:", exc)
        return 2
    win = MainWindow(case)
    _WINDOWS.append(win)
    win.show()
    if a.selftest:
        return run_selftest(win)
    if a.screenshot:
        win.wait_idle()
        win.refresh_all()
        QtWidgets.QApplication.processEvents()
        win.grab().save(a.screenshot)
        print("screenshot:", a.screenshot)
        return 0
    return app.exec()


def run_selftest(win: MainWindow) -> int:
    """Teljes folyamat fejnelkul: betoltes -> auto -> CP hozzaadas / mozgatas (egerszeru esemenyekkel) / torles -> ujraszamitas -> kiegyenesites -> jovahagyas."""
    fails = []

    def check(c, m):
        print(("OK   " if c else "FAIL ") + m, flush=True)
        if not c:
            fails.append(m)

    win.wait_idle()
    check(
        win.res is not None and win.orig_final is not None and len(win.cps) >= 2,
        f"betöltés + automatikus centerline + kezdeti CP-k ({len(win.cps)} db)",
    )
    d0 = C.deviation(win.res.final, win.orig_final)
    check(d0["max"] < 3.0, f"a kezdeti CP-kből számolt görbe ≈ az eredeti (max {d0['max']:.2f} mm)")
    n0 = len(win.cps)
    # --- CP hozzaadasa: Ctrl+klikk helyett kozvetlen handle_press ctrl=True a koronalis nezeten
    s = C.arclen(win.res.final)
    pm = win.res.final[int(len(s) * 0.3)]
    idx = win.case.phys_to_idx(pm)[0]
    win.cross = idx.copy()
    v = win.v_co
    v.render()
    QtWidgets.QApplication.processEvents()
    xy = v.ax.transData.transform([[idx[0] + 3.0, idx[2]]])[0]
    v.handle_press(idx[0] + 3.0, idx[2], 1, xy[0], xy[1], True)
    win.wait_idle()
    check(len(win.cps) == n0 + 1, "Ctrl+klikk (koronális nézet) → új kontrollpont")
    sel = win.sel
    check(sel is not None and win.res is not None, "az új pont ki van jelölve, az újraszámítás lefutott")
    # --- CP mozgatasa huzassal (axialis nezeten, 4 mm): press a CP-n, move, release
    win.cross = win.case.phys_to_idx(win.cps[sel])[0].copy()
    va = win.v_ax
    va.render()
    QtWidgets.QApplication.processEvents()
    ci = win.case.phys_to_idx(win.cps[sel])[0]
    xy = va.ax.transData.transform([[ci[0], ci[1]]])[0]
    before = win.cps[sel].copy()
    va.handle_press(ci[0], ci[1], 1, xy[0], xy[1], False)
    va.handle_move(ci[0] + 4.0, ci[1] + 1.0)
    va.handle_release()
    win.wait_idle()
    moved = np.linalg.norm(win.cps[sel] - before)
    check(3.0 < moved < 6.0, f"CP húzása az axiális nézeten (elmozdulás {moved:.1f} mm)")
    d1 = C.deviation(win.res.final, win.orig_final)
    check(
        d1["max"] > 0.5, f"a korrigált görbe eltér az eredetitől (max {d1['max']:.2f} mm)"
    )  # (csak onteszt: adatfuggetlen kuszob)
    # --- undo / redo
    pre = win.cps.copy()
    win.do_undo()
    win.wait_idle()
    check(np.linalg.norm(win.cps[sel] - before) < 1e-6, "Undo visszaállítja a mozgatás előtti pontot")
    win.do_redo()
    win.wait_idle()
    check(np.allclose(win.cps, pre), "Redo")
    # --- torles jobb klikkel
    n1 = len(win.cps)
    ci = win.case.phys_to_idx(win.cps[sel])[0]
    win.cross = ci.copy()
    va.render()
    QtWidgets.QApplication.processEvents()
    xy = va.ax.transData.transform([[ci[0], ci[1]]])[0]
    va.handle_press(ci[0], ci[1], 3, xy[0], xy[1], False)
    win.wait_idle()
    check(len(win.cps) == n1 - 1, "jobb klikk egy CP-n → törlés")
    # --- ket vegpont nem torolheto (min. 2)
    while len(win.cps) > 2:
        win.delete_cp(1)
    win.delete_cp(0)
    check(len(win.cps) == 2, "legalább 2 kontrollpont marad")
    win.reset_cps()
    win.wait_idle()
    check(len(win.cps) >= 2 and win.res is not None, "Reset to auto CPs + újraszámítás")
    # --- kiegyenesites
    win.run_straightening(sync=True)
    win.wait_idle()
    check(
        win.straight is not None and win.straight[1]["centerline_sha1"] == C.sha1_array(win.res.final),
        "kiegyenesítés lefutott, az előnézet a teljes (aktuális) térfogatot használja",
    )
    check(win.straight_source()[5].startswith("full"), "a kiegyenesített előnézet a validált teljes felbontású adat")
    win.refresh_all()
    QtWidgets.QApplication.processEvents()
    # --- jovahagyas
    d = win.approve("selftest")
    files = {p.name for p in d.iterdir() if p.is_file()}
    need = {
        "control_points_final.mrk.json",
        "centerline_final.mrk.json",
        "centerline_final.npy",
        "centerline_final.csv",
        "centerline_final.vtp",
        "final_meta.json",
        "APPROVED.json",
        "straightened_ct.nii.gz",
        "straighten_info.json",
    }
    check(need <= files, f"approved fájlok: {sorted(need - files) or 'mind megvan'}")
    meta = json.loads((d / "final_meta.json").read_text(encoding="utf-8"))
    check(meta["straightening"].get("current_for_this_centerline") is True, "approved meta: a kiegyenesítés aktuális")
    check("APPROVED (current)" in win._status_text(), "státusz: APPROVED (current)")
    win.add_cp_crosshair()
    win.wait_idle()
    check("edited since" in win._status_text(), "jóváhagyás utáni szerkesztés → 'edited since last approval'")
    win._fill_case_menu()
    n_act = len([a for a in win.menu_case.actions() if not a.isSeparator()])
    check(
        n_act == len(C.PRESETS) + (2 if C.PRESETS else 1),
        f"Case menü: {len(C.PRESETS)} előre definiált eset + Next unapproved + Open custom ({n_act} elem)",
    )
    check(
        C.case_status(win.case.out_dir.name, out_root=win.case.out_dir.parent)["state"] == "approved",
        "case_status: approved",
    )
    win.grab().save(str(win.case.out_dir / "selftest_window.png"))
    print("\nSELFTEST", "PASS" if not fails else f"FAIL ({len(fails)})")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
