"""Spectral ROI Analysis ablak (Single scan): tobbfuleles, atmeretezheto. Csak valasztas + megjelenites; a szamitas:
spectral_roi.py / spectral_metrics.py / spectral_view.py. A nehez szamitas hatterszalon fut (a GUI nem fagy).

Fulek: ROI Curves (gorbek + kvantitativ mutatok) | Reconstructions (egymas melletti rekonstrukciok) |
       Parametric Maps (jod-overlay, meredekseg- es kulonbsegterkep) | Comparison (3-4. szakasz, meg nincs)."""

from __future__ import annotations

import numpy as np
from PySide6 import QtWidgets, QtCore
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as Canvas
from matplotlib.figure import Figure

import spectral_roi as SR

COLS = [
    "Region",
    "Channel",
    "keV",
    "mean HU (common)",
    "SD (common)",
    "n common",
    "mean HU (own valid)",
    "SD (own)",
    "n valid / n ROI",
    "coverage",
]
MCOLS = ["Region", "Metric", "Formula", "Energies (keV)", "Value", "Unit", "n voxels", "Method", "Reliability / flags"]
STYLE = {
    "lumen": ("#d62728", "o"),
    "wall_thrombus": ("#1f77b4", "s"),
    "total": ("#2ca02c", "^"),
}  # fix szin/jel regionkent


class _Worker(QtCore.QThread):
    """Hatterszal: a szamitas (memmap-olvasas + numpy) nem blokkolja a GUI-t."""

    done = QtCore.Signal(object, object, str)

    def __init__(self, fn, parent=None):
        super().__init__(parent)
        self._fn = fn

    def run(self):
        try:
            a, b = self._fn()
            self.done.emit(a, b, "")
        except Exception as exc:  # a GUI-nak jelezzuk, nem dobunk a szalbol
            self.done.emit(None, None, f"{type(exc).__name__}: {exc}")


class SpectralRoiDialog(QtWidgets.QDialog):
    def __init__(self, panel, get_range, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Spectral ROI Analysis")
        self.resize(1350, 820)
        self.panel, self.get_range, self.res, self.mres = panel, get_range, None, None
        self._worker = None
        self._vox_cache: dict = {}
        outer = QtWidgets.QVBoxLayout(self)
        self.tabs = QtWidgets.QTabWidget()
        outer.addWidget(self.tabs)

        # ================================================= 1. ROI Curves
        curves = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(curves)
        top = QtWidgets.QHBoxLayout()
        v.addLayout(top)
        top.addWidget(QtWidgets.QLabel("Regions:"))
        self.region_cbs: dict[str, QtWidgets.QCheckBox] = {}
        for k, d in SR.REGION_DEFS.items():
            cb = QtWidgets.QCheckBox(d["title"])
            cb.setToolTip(d["note"])
            cb.setStyleSheet(f"QCheckBox{{color:{STYLE[k][0]};}}")
            self.region_cbs[k] = cb
            top.addWidget(cb)
        self.b_run = QtWidgets.QPushButton("Compute")
        top.addStretch(1)
        top.addWidget(self.b_run)
        opt = QtWidgets.QHBoxLayout()
        v.addLayout(opt)
        self.scope = QtWidgets.QComboBox()
        self.scope.addItem("Current slice", "slice")
        self.scope.addItem("Whole segment (Start–End slice)", "segment")
        opt.addWidget(QtWidgets.QLabel("Scope:"))
        opt.addWidget(self.scope)
        self.cb_common = QtWidgets.QCheckBox("Plot common-valid ROI")
        self.cb_common.setChecked(True)
        self.cb_common.setToolTip(
            "Régiónként: csak azok a voxelek, amelyek MINDEN energián érvényesek (objektív keV-összehasonlítás). Kikapcsolva: csatornánkénti érvényes ROI."
        )
        self.cb_sd = QtWidgets.QCheckBox("Show SD error bars")
        self.cb_sd.setChecked(True)
        self.cb_sd.setToolTip(
            "A voxelek közötti szórás (nem mérési bizonytalanság). Több régiónál zsúfolt lehet — kikapcsolható."
        )
        opt.addWidget(self.cb_common)
        opt.addWidget(self.cb_sd)
        opt.addStretch(1)
        self.b_csv = QtWidgets.QPushButton("Export ROI CSV")
        self.b_csv.setEnabled(False)
        self.b_fig = QtWidgets.QPushButton("Export curve figure…")
        self.b_fig.setEnabled(False)
        opt.addWidget(self.b_csv)
        opt.addWidget(self.b_fig)
        mrow = QtWidgets.QHBoxLayout()
        v.addLayout(mrow)
        mrow.addWidget(QtWidgets.QLabel("Energy pair (keV):"))
        self.e_lo = QtWidgets.QComboBox()
        self.e_hi = QtWidgets.QComboBox()
        mrow.addWidget(self.e_lo)
        mrow.addWidget(QtWidgets.QLabel("–"))
        mrow.addWidget(self.e_hi)
        mrow.addSpacing(10)
        mrow.addWidget(QtWidgets.QLabel("Compare A − B:"))
        self.cmp_a = QtWidgets.QComboBox()
        self.cmp_b = QtWidgets.QComboBox()
        mrow.addWidget(self.cmp_a)
        mrow.addWidget(QtWidgets.QLabel("vs"))
        mrow.addWidget(self.cmp_b)
        mrow.addStretch(1)
        self.b_mcsv = QtWidgets.QPushButton("Export metrics CSV")
        self.b_mcsv.setEnabled(False)
        mrow.addWidget(self.b_mcsv)
        for cbx in (
            self.e_lo,
            self.e_hi,
            self.cmp_a,
            self.cmp_b,
            self.scope,
        ):  # a hosszu feliratok ne diktaljak az ablak min. szelesseget
            cbx.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
            cbx.setMinimumContentsLength(8)
        self.info = QtWidgets.QLabel()
        self.info.setWordWrap(True)
        v.addWidget(self.info)
        self.warn = QtWidgets.QLabel()
        self.warn.setWordWrap(True)
        self.warn.setStyleSheet("color:#b35900;")
        v.addWidget(self.warn)

        split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        v.addWidget(split, 1)
        upper = QtWidgets.QWidget()
        body = QtWidgets.QHBoxLayout(upper)
        body.setContentsMargins(0, 0, 0, 0)
        self.fig = Figure(figsize=(4.5, 3.4))
        self.canvas = Canvas(self.fig)
        self.ax = self.fig.add_subplot(111)
        self.canvas.setMinimumSize(280, 200)
        body.addWidget(self.canvas, 2)
        self.table = QtWidgets.QTableWidget(0, len(COLS))
        self.table.setHorizontalHeaderLabels(COLS)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        body.addWidget(self.table, 3)
        split.addWidget(upper)
        lower = QtWidgets.QWidget()
        lv = QtWidgets.QVBoxLayout(lower)
        lv.setContentsMargins(0, 0, 0, 0)
        self.mnote = QtWidgets.QLabel()
        self.mnote.setWordWrap(True)
        self.mnote.setStyleSheet("color:#8a8a8a;")
        self.mnote.setText(
            "Spectral metrics are computed from ROI MEANS on the common-valid voxel set of the channels each metric uses "
            "(NOT the mean of voxelwise metrics; identical for linear metrics). Unit of slope: HU/keV; AUC: HU·keV "
            "(trapezoid over the available energies, no interpolation). Label 2 = wall + thrombus together, not pure wall."
        )
        lv.addWidget(self.mnote)
        self.mtable = QtWidgets.QTableWidget(0, len(MCOLS))
        self.mtable.setHorizontalHeaderLabels(MCOLS)
        self.mtable.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.mtable.horizontalHeader().setStretchLastSection(True)
        lv.addWidget(self.mtable, 1)
        split.addWidget(lower)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        self.foot = QtWidgets.QLabel()
        self.foot.setWordWrap(True)
        v.addWidget(self.foot)
        self.tabs.addTab(curves, "ROI Curves")

        # ================================================= 2. Reconstructions (lusta)
        self._recon_host = QtWidgets.QWidget()
        QtWidgets.QVBoxLayout(self._recon_host)
        self._recon = None
        self.tabs.addTab(self._recon_host, "Reconstructions")

        # ================================================= 3. Parametric Maps (lusta)
        self._maps_host = QtWidgets.QWidget()
        QtWidgets.QVBoxLayout(self._maps_host)
        self._maps = None
        self.tabs.addTab(self._maps_host, "Parametric Maps")

        # ================================================= 4. meg nem megvalositott ful (nyiltan jelolve)
        for title, text in (
            (
                "Comparison",
                "Comparison (stage 3-4 — not implemented yet)\n\nPlanned: PRE–POST spectral comparison (needs a validated spatial "
                "registration and a record of contrast phase / injection protocol / reconstruction parameters), region-to-region "
                "comparison, difference maps.",
            ),
        ):
            w = QtWidgets.QWidget()
            lay = QtWidgets.QVBoxLayout(w)
            lab = QtWidgets.QLabel(text)
            lab.setWordWrap(True)
            lab.setAlignment(QtCore.Qt.AlignTop)
            lay.addWidget(lab, 1)
            idx = self.tabs.addTab(w, title)
            self.tabs.setTabEnabled(idx, False)
            self.tabs.setTabToolTip(idx, "Not implemented yet — see the description inside.")

        self.tabs.currentChanged.connect(self._tab_changed)
        self.b_run.clicked.connect(self.compute_async)
        self.b_csv.clicked.connect(self.export)
        self.b_mcsv.clicked.connect(self.export_metrics)
        self.b_fig.clicked.connect(self.export_curve_figure)
        self.cb_common.toggled.connect(self._show)
        self.cb_sd.toggled.connect(self._show)
        for sig in (panel.sliceChanged, panel.maskChanged, panel.loaded):
            sig.connect(self._stale)
        self.refresh_regions()
        if not self.selected_regions():  # alap: lumen (ha van), kulonben az elso elerheto
            for k, cb in self.region_cbs.items():
                if cb.isEnabled():
                    cb.setChecked(True)
                    break

    # ------------------------------------------------------------------ vezerlok
    def selected_regions(self) -> list[str]:
        return [k for k, cb in self.region_cbs.items() if cb.isChecked() and cb.isEnabled()]

    def refresh_regions(self):
        p = self.panel
        avail = SR.available_regions(p.label) if p.label is not None else []
        for k, cb in self.region_cbs.items():
            cb.setEnabled(k in avail)
            if k not in avail:
                cb.setChecked(False)
        self.b_run.setEnabled(p.spec is not None and bool(avail) and self._worker is None)
        self._fill_energy_combos()

    def _fill_energy_combos(self):
        spec = self.panel.spec
        es = [e for e, _ in SR.mono_channels(spec)] if spec is not None else []
        cur = (self.e_lo.currentData(), self.e_hi.currentData())
        for cb in (self.e_lo, self.e_hi):
            cb.blockSignals(True)
            cb.clear()
            for e in es:
                cb.addItem(f"{e:g}", e)
            cb.blockSignals(False)
        if es:
            lo = cur[0] if cur[0] in es else es[0]
            hi = cur[1] if cur[1] in es else es[-1]
            self.e_lo.setCurrentIndex(es.index(lo))
            self.e_hi.setCurrentIndex(es.index(hi))
        regs = list(SR.REGION_DEFS)
        for cb, default in ((self.cmp_a, "wall_thrombus"), (self.cmp_b, "lumen")):
            prev = cb.currentData()
            cb.blockSignals(True)
            cb.clear()
            cb.addItem("— none —", None)
            for k in regs:
                cb.addItem(SR.REGION_DEFS[k]["title"], k)
            j = cb.findData(prev if prev is not None else default)
            cb.setCurrentIndex(max(0, j))
            cb.blockSignals(False)

    def _stale(self, *a):
        self._vox_cache.clear()
        self.refresh_regions()
        if self.res is not None:
            self.foot.setText(
                "<i>A szegmentáció/szelet változott az utolsó számítás óta — nyomj Compute-ot az újraszámoláshoz.</i>"
            )

    def _tab_changed(self, idx):
        if idx == 2 and self._maps is None:
            try:
                import spectral_maps_gui as SMG

                self._maps = SMG.ParametricMapsTab(self.panel, self.get_range, self._maps_host)
                self._maps_host.layout().addWidget(self._maps)
            except Exception as exc:
                self._maps_host.layout().addWidget(QtWidgets.QLabel(f"Parametric Maps tab failed to load: {exc}"))
        if idx == 1 and self._recon is None:
            try:
                import spectral_recon_gui as SRG

                self._recon = SRG.ReconstructionsTab(self.panel, self._recon_host)
                self._recon_host.layout().addWidget(self._recon)
            except Exception as exc:
                self._recon_host.layout().addWidget(QtWidgets.QLabel(f"Reconstructions tab failed to load: {exc}"))

    # ------------------------------------------------------------------ szamitas
    def _compute_job(self, regs, scope, sl, lo, hi, mask_name, manual, pair, cmp_pair):
        p = self.panel
        res = SR.analyze_multi(
            p.label, p.spec, regs, scope, slice_index=sl, z_range=(lo, hi), mask_name=mask_name, mask_is_manual=manual
        )
        pairs = SR.default_pairs([e for e, _ in SR.mono_channels(p.spec)])
        if pair is not None and pair[0] < pair[1] and pair not in pairs:
            pairs.append(pair)
        mres = SR.compute_metrics(
            p.label,
            p.spec,
            regs,
            scope,
            slice_index=sl,
            z_range=(lo, hi),
            pairs=pairs,
            ratio_pair=pair,
            compare=cmp_pair,
            mask_name=mask_name,
            vox_cache=self._vox_cache,
        )
        return res, mres

    def _gather(self):
        p = self.panel
        regs = self.selected_regions()
        if p.spec is None or p.label is None or not regs:
            return None
        scope = self.scope.currentData()
        lo, hi = self.get_range()
        pair = None
        if (
            self.e_lo.currentData() is not None
            and self.e_hi.currentData() is not None
            and self.e_lo.currentData() < self.e_hi.currentData()
        ):
            pair = (float(self.e_lo.currentData()), float(self.e_hi.currentData()))
        a, b = self.cmp_a.currentData(), self.cmp_b.currentData()
        cmp_pair = (a, b) if (a and b and a != b) else None
        return (
            regs,
            scope,
            p.i,
            lo,
            hi,
            getattr(p, "_mask_name", ""),
            getattr(p, "is_manual_mask", False),
            pair,
            cmp_pair,
        )

    def compute(self):
        """Szinkron szamitas (tesztekhez / scriptekhez); a gomb a compute_async-ot hivja."""
        job = self._gather()
        if job is None:
            self.foot.setText("<i>Válassz legalább egy (elérhető) régiót.</i>")
            return
        self.res, self.mres = self._compute_job(*job)
        self._enable_exports()
        self._show()

    def compute_async(self):
        if self._worker is not None:
            return
        job = self._gather()
        if job is None:
            self.foot.setText("<i>Válassz legalább egy (elérhető) régiót.</i>")
            return
        self.b_run.setEnabled(False)
        self.b_run.setText("Computing…")
        self.foot.setText("<i>Számítás folyamatban (háttérszálon)…</i>")
        self._worker = _Worker(lambda: self._compute_job(*job), self)
        self._worker.done.connect(self._async_done)
        self._worker.start()

    def _async_done(self, res, mres, err):
        w, self._worker = self._worker, None
        if w is not None:
            w.wait()
            w.deleteLater()
        self.b_run.setText("Compute")
        self.refresh_regions()
        if err:
            self.foot.setText(f"<span style='color:#c00'>Számítási hiba: {err}</span>")
            return
        self.res, self.mres = res, mres
        self._enable_exports()
        self._show()

    def _enable_exports(self):
        self.b_csv.setEnabled(self.res is not None)
        self.b_fig.setEnabled(self.res is not None)
        self.b_mcsv.setEnabled(self.mres is not None and bool(self.mres.metrics))

    def closeEvent(self, ev):
        if self._worker is not None:
            self._worker.wait(5000)
        super().closeEvent(ev)

    # ------------------------------------------------------------------ megjelenites
    def _show(self, *a):
        m = self.res
        if m is None:
            return
        self.foot.setText("")
        z0, z1 = m.slice_range
        regs = " | ".join(
            f"<span style='color:{STYLE[r.region][0]}'><b>{r.region_title}</b></span>: ROI {r.n_roi}, közös {r.n_common}"
            for r in m.results
        )
        self.info.setText(
            f"<b>{m.case}</b> | maszk: {m.mask_name or '?'} ({'manual GT' if m.mask_is_manual else 'prediction'}) | "
            f"szelet: {z0}" + (f"–{z1}" if z1 != z0 else "") + f" | {regs}"
        )
        self.warn.setText("<br>".join("⚠ " + w for w in m.warnings))
        rows = [(r, s) for r in m.results for s in r.stats]
        self.table.setRowCount(len(rows))
        f = lambda x, d=1: "—" if x != x else f"{x:.{d}f}"
        for i, (r, s) in enumerate(rows):
            vals = [
                r.region_title,
                s.label,
                f"{s.energy_keV:g}",
                f(s.mean_common),
                f(s.sd_common),
                str(s.n_common),
                f(s.mean),
                f(s.sd),
                f"{s.n_valid}/{s.n_roi}",
                "—" if s.coverage != s.coverage else f"{100 * s.coverage:.1f}%" + (" ⚠" if s.warn else ""),
            ]
            for j, t in enumerate(vals):
                it = QtWidgets.QTableWidgetItem(t)
                if s.warn:
                    it.setToolTip("\n".join(s.warn))
                self.table.setItem(i, j, it)
        self.table.resizeColumnsToContents()
        ax = self.ax
        ax.clear()
        common = self.cb_common.isChecked()
        sd = self.cb_sd.isChecked()
        n = len(m.results)
        xs_all = set()
        for ri, r in enumerate(m.results):
            pts = [
                (s.energy_keV, s.mean_common if common else s.mean, s.sd_common if common else s.sd) for s in r.stats
            ]
            pts = [t for t in pts if t[1] == t[1]]
            if not pts:
                continue
            x, y, e = (np.array(c, float) for c in zip(*pts))
            xs_all.update(x.tolist())
            col, mk = STYLE[r.region]
            xj = (
                x + (ri - (n - 1) / 2) * 0.6 if (sd and n > 1) else x
            )  # kis vizszintes eltolas: az error bar-ok ne fedjek egymast
            ax.errorbar(
                xj,
                y,
                yerr=np.nan_to_num(e) if sd else None,
                color=col,
                marker=mk,
                capsize=3 if sd else 0,
                lw=1.3,
                ms=5,
                label=r.region_title,
            )
        if xs_all:
            ax.set_xticks(sorted(xs_all))
        ax.set_xlabel("energy (keV)")
        ax.set_ylabel("mean HU")
        ax.grid(alpha=0.3)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=7, loc="best")
        ax.set_title(
            ("common-valid ROI (per region)" if common else "per-channel valid ROI")
            + (" ±SD between voxels" if sd else ""),
            fontsize=8,
        )
        self.fig.tight_layout()
        self.canvas.draw_idle()
        self._show_metrics()

    def _show_metrics(self):
        mr = self.mres
        if mr is None:
            return
        ms = mr.metrics
        self.mtable.setRowCount(len(ms))
        for i, m in enumerate(ms):
            val = "—" if not np.isfinite(m.value) else f"{m.value:.4g}"
            rel = "OK" if m.reliable and not m.flags else ("OK*" if m.reliable else "NOT RELIABLE")
            flags = "; ".join(m.flags)
            vals = [
                m.region_title,
                m.label,
                m.formula,
                m.energies,
                val,
                m.unit,
                f"{m.n_voxels}/{m.n_roi}",
                m.method,
                rel + ((": " + flags) if flags else ""),
            ]
            for j, t in enumerate(vals):
                it = QtWidgets.QTableWidgetItem(t)
                it.setToolTip(f"{m.label}\n{m.formula}\ninputs: {m.inputs}\n{flags}")
                if not m.reliable:
                    it.setForeground(QtCore.Qt.darkYellow)
                self.mtable.setItem(i, j, it)
        self.mtable.resizeColumnsToContents()
        if mr.caveats:
            self.warn.setText(
                self.warn.text()
                + ("<br>" if self.warn.text() else "")
                + "<br>".join("⚠ " + c for c in mr.caveats if c not in self.warn.text())
            )

    # ------------------------------------------------------------------ export
    def export(self):
        if self.res is None:
            return
        tag = "_".join(r.region for r in self.res.results)
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export ROI CSV", f"spectral_roi_{SR.anon_case_id(self.res.case)}_{tag}.csv", "CSV (*.csv)"
        )
        if path:
            SR.export_csv(self.res, path)
            self.foot.setText(f"Mentve: {path}")

    def export_metrics(self):
        if self.mres is None or not self.mres.metrics:
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Export spectral metrics CSV",
            f"spectral_metrics_{SR.anon_case_id(self.mres.case)}.csv",
            "CSV (*.csv)",
        )
        if path:
            SR.export_metrics_csv(self.mres, path)
            self.foot.setText(f"Mentve: {path}")

    def export_curve_figure(self):
        if self.res is None:
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Export curve figure",
            f"spectral_curves_{SR.anon_case_id(self.res.case)}.png",
            "PNG (*.png);;SVG (*.svg);;PDF (*.pdf)",
        )
        if not path:
            return
        z0, z1 = self.res.slice_range
        t = self.fig.suptitle(
            f"{SR.anon_case_id(self.res.case)} | slices {z0}–{z1} | label 2 = wall + thrombus (not pure wall) | research use",
            fontsize=7,
        )
        try:
            self.fig.savefig(path, dpi=300, bbox_inches="tight")
            self.foot.setText(f"Mentve: {path}")
        finally:
            t.remove()
            self.canvas.draw_idle()
