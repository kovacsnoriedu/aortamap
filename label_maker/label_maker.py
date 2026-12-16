from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import label_maker_review as LMR
import label_maker_unify as UNI  # egyetlen kepbetoltesi ut (image_hu.npy) + a regi munkamenet atvetele
import thrombus_candidate as TC  # THROMBUS_PATCH_V1
import label_ops as LO  # harom cimke (lumen / wall / thrombus) szerkesztesi logikaja
from PySide6.QtCore import QEvent, QObject, QPointF, QTimer, Qt
from PySide6.QtGui import QAction, QColor, QImage, QKeySequence, QPainter, QPen, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDockWidget,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QStatusBar,
    QToolBar,
    QToolTip,
    QVBoxLayout,
    QWidget,
)


# CT windowing presetek (WL=Window Level/Center, WW=Window Width), esszerű radiologiai HU-ertekek.
# A felhasznalo ezeket a GUI-ban manualisan felulirhatja. "Auto" = percentilis auto-ablak (a korabbi viselkedes).
WINDOW_PRESETS: dict[str, tuple[float, float]] = {
    "Soft tissue": (40.0, 400.0),
    "Vascular / CTA": (200.0, 600.0),
    "Calcium": (300.0, 1500.0),
}


@dataclass
class VolumeData:
    image: np.ndarray
    gt: np.ndarray | None = None
    prediction: np.ndarray | None = None
    manual_mask: np.ndarray | None = None
    edited_slices: np.ndarray | None = None
    thrombus: np.ndarray | None = (
        None  # KULON thrombus-reteg (0/1, a fal-regioba agyazott); nem irja a lumen/fal maszkot
    )
    periaortic: np.ndarray | None = (
        None  # KULON periaortic-reteg (0/1, manualis cimke; barmely masik cimkevel atfedhet; a modell nem predikalja)
    )
    aae: np.ndarray | None = None  # Aortic-AAE elozetes (0 bg, 1 blood, 2 calcified, 3 noncalcified) a labeler racson
    aae_meta: dict | None = None
    aae_dir: Path | None = None
    image_path: Path | None = None
    gt_path: Path | None = None
    model_path: Path | None = None

    @property
    def depth(self) -> int:
        return int(self.image.shape[0])


class DelayedToolTipFilter(QObject):
    def __init__(self, widget: QWidget, text: str, delay_ms: int = 2000) -> None:
        super().__init__(widget)
        self.widget = widget
        self.text = text
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(delay_ms)
        self.timer.timeout.connect(self._show_tooltip)

    def eventFilter(self, watched, event) -> bool:  # noqa: ANN001
        if watched is self.widget and event.type() == QEvent.Type.Enter:
            self.timer.start()
        elif watched is self.widget and event.type() in (
            QEvent.Type.Leave,
            QEvent.Type.MouseButtonPress,
            QEvent.Type.Hide,
        ):
            self.timer.stop()
            QToolTip.hideText()
        return super().eventFilter(watched, event)

    def _show_tooltip(self) -> None:
        if self.widget.isVisible() and self.widget.underMouse():
            QToolTip.showText(
                self.widget.mapToGlobal(self.widget.rect().center()),
                self.text,
                self.widget,
            )


class SlicePanel(QLabel):
    def __init__(self, title: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.title = title
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(110, 110)
        self.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored
        )  # a pixmap merete ne diktalja az elrendezest
        self.setStyleSheet("QLabel { background: #111; color: #d7d7d7; border: 1px solid #333; }")
        self.setText(title)
        self._qimage: QImage | None = None
        self._source_shape: tuple[int, int] | None = None
        self._badge: str | None = None
        self._zoom = 1.0
        self._zoom_center = (0.5, 0.5)
        self._brush_radius = 0
        self._brush_pos: tuple[int, int] | None = None
        self.show_brush = False
        self._brush_color = QColor(255, 255, 255)  # az aktiv cimke szine (Draw: halvany kitoltes)
        self._brush_erase = False  # Erase: szaggatott korvonal + minusz, kitoltes nelkul
        self.edit_callback = None
        self.paint_begin_callback = None
        self.paint_end_callback = None
        self.wheel_callback = None
        self.setMouseTracking(True)

    def set_array(self, arr: np.ndarray | None, badge: str | None = None) -> None:
        self._badge = badge
        if arr is None:
            self._qimage = None
            self._source_shape = None
            self.setPixmap(QPixmap())
            self.setText(self.title)
            return

        rgba = np.ascontiguousarray(arr.astype(np.uint8))
        h, w, _ = rgba.shape
        self._source_shape = (h, w)
        self._qimage = QImage(rgba.data, w, h, 4 * w, QImage.Format.Format_RGBA8888).copy()
        self._update_pixmap()

    def mousePressEvent(self, event) -> None:  # noqa: ANN001
        if event.button() == Qt.MouseButton.LeftButton:
            if self.paint_begin_callback is not None:
                self.paint_begin_callback()
            self._handle_paint_event(event)
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: ANN001
        if event.buttons() & Qt.MouseButton.LeftButton:
            self._handle_paint_event(event)
        elif self.show_brush and self._source_shape is not None:
            pos = self._event_to_image_xy(event.position().x(), event.position().y())
            self._brush_pos = pos
            self._update_pixmap()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: ANN001
        if event.button() == Qt.MouseButton.LeftButton and self.paint_end_callback is not None:
            self.paint_end_callback()
        super().mouseReleaseEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: ANN001
        self._brush_pos = None
        self._update_pixmap()
        super().leaveEvent(event)

    def wheelEvent(self, event) -> None:  # noqa: ANN001
        if self.wheel_callback is not None:
            focus = self._event_to_image_fraction(event.position().x(), event.position().y())
            self.wheel_callback(
                event.angleDelta().y(),
                focus,
                bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier),
                bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier),
            )
            event.accept()
            return
        super().wheelEvent(event)

    def set_zoom(self, zoom: float, center: tuple[float, float] | None = None) -> None:
        self._zoom = max(1.0, min(float(zoom), 8.0))
        if center is not None:
            cx, cy = center
            self._zoom_center = (max(0.0, min(float(cx), 1.0)), max(0.0, min(float(cy), 1.0)))
        self._update_pixmap()

    def set_zoom_center(self, center: tuple[float, float]) -> None:
        cx, cy = center
        self._zoom_center = (max(0.0, min(float(cx), 1.0)), max(0.0, min(float(cy), 1.0)))
        self._update_pixmap()

    def set_brush_radius(self, radius: int) -> None:
        self._brush_radius = max(1, int(radius))
        self._update_pixmap()

    def set_brush_style(self, color: QColor, erase: bool) -> None:
        """Az ecsetkurzor megjelenese (csak a megjelenitett pixmapre rajzol; a kepet / annotaciot sosem modositja)."""
        self._brush_color = QColor(color)
        self._brush_erase = bool(erase)
        self._update_pixmap()

    def _handle_paint_event(self, event) -> None:  # noqa: ANN001
        if self._source_shape is None or self.pixmap() is None:
            return
        pos = self._event_to_image_xy(event.position().x(), event.position().y())
        if pos is not None:
            self._brush_pos = pos
            self._update_pixmap()
            if self.edit_callback is not None:
                self.edit_callback(*pos)

    def _event_to_image_xy(self, px: float, py: float) -> tuple[int, int] | None:
        if self._source_shape is None:
            return None
        pix = self.pixmap()
        if pix is None or pix.isNull():
            return None

        label_w = max(1, self.width())
        label_h = max(1, self.height())
        pix_w = pix.width()
        pix_h = pix.height()
        left = (label_w - pix_w) / 2
        top = (label_h - pix_h) / 2
        if px < left or py < top or px >= left + pix_w or py >= top + pix_h:
            return None

        src_h, src_w = self._source_shape
        crop_x0, crop_y0, crop_w, crop_h = self._crop_rect(src_w, src_h)
        x = int(crop_x0 + (px - left) / max(pix_w, 1) * crop_w)
        y = int(crop_y0 + (py - top) / max(pix_h, 1) * crop_h)
        return max(0, min(x, src_w - 1)), max(0, min(y, src_h - 1))

    def _event_to_image_fraction(self, px: float, py: float) -> tuple[float, float] | None:
        if self._source_shape is None:
            return None
        xy = self._event_to_image_xy(px, py)
        if xy is None:
            return None
        x, y = xy
        src_h, src_w = self._source_shape
        fx = x / max(src_w - 1, 1)
        fy = y / max(src_h - 1, 1)
        return fx, fy

    def resizeEvent(self, event) -> None:  # noqa: ANN001
        super().resizeEvent(event)
        self._update_pixmap()

    def _update_pixmap(self) -> None:
        if self._qimage is None:
            return
        src_w = self._qimage.width()
        src_h = self._qimage.height()
        crop_x0, crop_y0, crop_w, crop_h = self._crop_rect(src_w, src_h)
        pix = QPixmap.fromImage(self._qimage.copy(crop_x0, crop_y0, crop_w, crop_h))
        scaled = pix.scaled(
            self.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        if self._badge:
            painter = QPainter(scaled)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(20, 20, 20, 150))
            painter.drawRoundedRect(6, 6, 74, 18, 3, 3)
            painter.setPen(QColor(255, 220, 70))
            painter.drawText(12, 20, self._badge)
            painter.end()
        if self.show_brush and self._brush_pos is not None and self._brush_radius > 0:
            x, y = self._brush_pos
            if crop_x0 <= x < crop_x0 + crop_w and crop_y0 <= y < crop_y0 + crop_h:
                sx = scaled.width() / max(crop_w, 1)
                sy = scaled.height() / max(crop_h, 1)
                painter = QPainter(scaled)
                painter.setRenderHint(QPainter.RenderHint.Antialiasing)
                # a tenyleges ecset (apply_brush: a kozeppixeltol <= r tavolsagra levo pixelek) kepernyo-meretben, nagyitassal egyutt:
                # kozeppont = a kozeppixel kozepe, sugar = (r + 0.5) kepernyo-pixel-ekvivalens
                cx = (x - crop_x0 + 0.5) * sx
                cy = (y - crop_y0 + 0.5) * sy
                radius = max(2.0, (self._brush_radius + 0.5) * (sx + sy) / 2)
                if (
                    not self._brush_erase
                ):  # DRAW: halvany, atttetszo kitoltes az aktiv cimke szinevel (a kep alatta jol latszik)
                    fill = QColor(self._brush_color)
                    fill.setAlpha(55)
                    painter.setBrush(fill)
                    painter.setPen(QPen(QColor(0, 0, 0, 180), 1.0))
                    painter.drawEllipse(QPointF(cx, cy), radius + 1, radius + 1)
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    ring = QColor(self._brush_color).lighter(135)
                    ring.setAlpha(235)
                    painter.setPen(QPen(ring, 1.6))
                    painter.drawEllipse(QPointF(cx, cy), radius, radius)
                else:  # ERASE: kitoltes nelkul, szaggatott korvonal + minusz (nem csak szin kulonbozteti meg)
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.setPen(QPen(QColor(0, 0, 0, 200), 3.0))
                    painter.drawEllipse(QPointF(cx, cy), radius, radius)
                    dash = QPen(QColor(255, 255, 255, 245), 1.6, Qt.PenStyle.CustomDashLine)
                    dash.setDashPattern([3.0, 2.5])
                    painter.setPen(dash)
                    painter.drawEllipse(QPointF(cx, cy), radius, radius)
                    m = max(3.0, min(radius * 0.45, 9.0))
                    painter.setPen(QPen(QColor(0, 0, 0, 220), 3.4))
                    painter.drawLine(QPointF(cx - m, cy), QPointF(cx + m, cy))
                    painter.setPen(QPen(QColor(255, 255, 255, 255), 1.8))
                    painter.drawLine(QPointF(cx - m, cy), QPointF(cx + m, cy))
                painter.end()
        self.setPixmap(scaled)

    def _crop_rect(self, width: int, height: int) -> tuple[int, int, int, int]:
        if self._zoom <= 1.0:
            return 0, 0, width, height
        crop_w = max(1, int(round(width / self._zoom)))
        crop_h = max(1, int(round(height / self._zoom)))
        cx = int(round(self._zoom_center[0] * max(width - 1, 1)))
        cy = int(round(self._zoom_center[1] * max(height - 1, 1)))
        x0 = max(0, min(width - crop_w, cx - crop_w // 2))
        y0 = max(0, min(height - crop_h, cy - crop_h // 2))
        return x0, y0, crop_w, crop_h


class PredictionAdapter:
    """Placeholder for model-specific inference.

    The next iteration can replace `predict_volume` with the exact model loading
    code once the checkpoint format is fixed.
    """

    def __init__(self) -> None:
        self.model_path: Path | None = None

    def load(self, model_path: Path) -> None:
        self.model_path = model_path

    def predict_volume(self, image: np.ndarray) -> np.ndarray:
        if self.model_path is None:
            return np.zeros(image.shape, dtype=np.uint8)

        try:
            return self._predict_with_portable_pipeline(image)
        except Exception as exc:  # keep the UI alive while the skeleton evolves
            raise RuntimeError(f"Model prediction failed: {exc}") from exc

    def _predict_with_portable_pipeline(self, image: np.ndarray) -> np.ndarray:
        """ONALLO betoltes+inference: nincs kulso 'run_pipeline' fuggoseg. A train_seg.py-vel AZONOS U-Netet
        epiti a checkpoint 'arch' mezoje alapjan, kezeli a DDP 'module.' prefixet es a nyers-HU bemenetet."""
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        class DoubleConv(nn.Module):
            def __init__(self, ci, co):
                super().__init__()
                g = min(8, co)
                self.net = nn.Sequential(
                    nn.Conv2d(ci, co, 3, padding=1, bias=False),
                    nn.GroupNorm(g, co),
                    nn.ReLU(True),
                    nn.Conv2d(co, co, 3, padding=1, bias=False),
                    nn.GroupNorm(g, co),
                    nn.ReLU(True),
                )

            def forward(self, x):
                return self.net(x)

        def norm_skips(skips, depth):
            n = depth - 1
            if skips is None:
                return [True] * n
            v = [bool(s) for s in skips]
            return v if len(v) == n else [True] * n

        class UNet(nn.Module):
            def __init__(self, in_ch, out_ch, base, depth, skip_connections=None):
                super().__init__()
                self.skips = norm_skips(skip_connections, depth)
                chs = [base * (2**i) for i in range(depth)]
                self.inc = DoubleConv(in_ch, chs[0])
                self.downs = nn.ModuleList(
                    [nn.Sequential(nn.MaxPool2d(2), DoubleConv(chs[i], chs[i + 1])) for i in range(depth - 1)]
                )
                self.upconvs = nn.ModuleList(
                    [nn.ConvTranspose2d(chs[i], chs[i - 1], 2, stride=2) for i in range(depth - 1, 0, -1)]
                )
                self.ups = nn.ModuleList(
                    [
                        DoubleConv(chs[i - 1] * (2 if self.skips[i - 1] else 1), chs[i - 1])
                        for i in range(depth - 1, 0, -1)
                    ]
                )
                self.head = nn.Conv2d(chs[0], out_ch, 1)

            def forward(self, x):
                s = [self.inc(x)]
                for d in self.downs:
                    s.append(d(s[-1]))
                f = s[-1]
                for j, (uc, up) in enumerate(zip(self.upconvs, self.ups)):
                    f = uc(f)
                    sk = s[-2 - j]
                    if f.shape[-2:] != sk.shape[-2:]:
                        f = F.interpolate(f, size=sk.shape[-2:], mode="nearest")
                    level = len(s) - 2 - j
                    f = up(torch.cat([sk, f], 1) if self.skips[level] else f)
                return self.head(f)

        import types as _types

        assert self.model_path is not None
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        def _robust_load():
            # Ha a checkpoint egy HIANYZO modulra hivatkozik (pl. kulso scheduler-csomag a scheduler/optimizer
            # state-ben), stubbolt modullal ujraprobaljuk. Inference-hez csak a model_state (sulyok) kellenek.
            err = None
            for _ in range(15):
                try:
                    return torch.load(str(self.model_path), map_location=device, weights_only=False)
                except ModuleNotFoundError as e:
                    err = e
                    name = getattr(e, "name", None)
                    if not name or name in sys.modules:
                        raise
                    stub = _types.ModuleType(name)

                    class _Dummy:
                        def __init__(self, *a, **k):
                            pass

                        def __setstate__(self, s):
                            try:
                                self.__dict__.update(s)
                            except Exception:
                                pass

                        def __getattr__(self, n):
                            return None

                    stub.__getattr__ = lambda n: _Dummy
                    sys.modules[name] = stub
                    print(f"[label_maker] hianyzo modul stubbolva a checkpoint betoltesehez: {name}")
            raise err

        ckpt = _robust_load()
        state = ckpt.get("model_state", ckpt) if isinstance(ckpt, dict) else ckpt
        state = {(k[7:] if k.startswith("module.") else k): v for k, v in state.items()}  # DDP-prefix biztositas
        arch = ckpt.get("arch", {}) if isinstance(ckpt, dict) else {}
        in_ch = int(state["inc.net.0.weight"].shape[1]) if "inc.net.0.weight" in state else int(arch.get("in_ch", 3))
        out_ch = int(state["head.weight"].shape[0]) if "head.weight" in state else int(arch.get("out_ch", 3))
        base = (
            int(arch.get("base", state["inc.net.0.weight"].shape[0]))
            if "inc.net.0.weight" in state
            else int(arch.get("base", 32))
        )
        if arch.get("depth"):
            depth = int(arch["depth"])
        else:
            depth = 1 + len({k.split(".")[1] for k in state if k.startswith("downs.")})  # arch nelkul: a downs-bol
        skips = arch.get("skip_connections")

        model = UNet(in_ch, out_ch, base, depth, skips).to(device)
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing or unexpected:
            print(f"[label_maker] checkpoint-figyelem: hianyzo={list(missing)[:5]} varatlan={list(unexpected)[:5]}")
        model.eval()

        img = image.astype(np.float32)
        if img.max() > 1.5 or img.min() < -0.5:  # nyers HU -> a tanitassal azonos normalizalas
            img = (np.clip(img, -160.0, 440.0) + 160.0) / 600.0
        left = in_ch // 2
        offs = list(range(-left, in_ch - left))
        Z = img.shape[0]
        prediction = np.zeros(image.shape, dtype=np.uint8)
        with torch.no_grad():
            for z in range(Z):
                chans = [img[min(max(z + o, 0), Z - 1)] for o in offs]
                x = torch.from_numpy(np.ascontiguousarray(np.stack(chans, 0)[None])).to(device)
                logits = model(x)
                if logits.shape[1] == 1:
                    prediction[z] = (logits[0, 0] >= 0).detach().cpu().numpy().astype(np.uint8)
                else:
                    prediction[z] = torch.argmax(logits, dim=1)[0].detach().cpu().numpy().astype(np.uint8)
        return prediction


class LabelMakerWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Mask Label Maker")
        self.resize(1500, 920)
        _scr = QApplication.primaryScreen()
        if _scr is not None:
            _ag = _scr.availableGeometry()
            self.resize(min(1500, _ag.width()), min(920, _ag.height() - 40))

        self.volume: VolumeData | None = None
        self.prediction_adapter = PredictionAdapter()
        self.slice_index = 0
        self.panels: list[SlicePanel] = []
        self.edit_mode = "draw"
        self.brush_radius = 5
        self.annotation_class = 1
        self.global_overlay_alpha = 0.42
        self.class_overlay_alpha = {
            1: 0.42,
            2: 0.42,
            3: 0.42,
            4: 0.60,
            5: 0.60,
        }  # 3 = plaque, 4 = thrombus, 5 = periaortic (kulon retegek)
        # --- automatikus thrombus-jelolt (AAE noncalcified ∩ fal ∩ NOT lumen; NEM ground truth) ---
        self.thrombus_params = (
            TC.load_default_params()
        )  # a reszletes parameterek a hatterben: thrombus_params.json (az orvosi GUI-ban nem jelennek meg)
        self.thrombus_enabled = True  # 'Thrombus prediction: ON / OFF' kapcsolo
        self._session_thrombus_flag: bool | None = (
            None  # a munkamenetbol visszatoltott ON/OFF allapot (None = nincs mentett)
        )
        self.thrombus_report: dict | None = None
        self._thrombus_initialized = False
        self._stroke_before_thrombus: dict[int, np.ndarray] = {}
        self.brightness = 0
        self.contrast = 100
        # --- CT windowing (CSAK megjelenites; a HU/model-input/maszkok VALTOZATLANOK) ---
        self.window_preset = "Vascular / CTA"  # alapertelmezett: Vascular / CTA (WL 200 / WW 600) — indulaskor es az elso kepnel is ervenyes. Auto | Soft tissue | Vascular / CTA | Calcium | Manual
        self.win_center, self.win_width = WINDOW_PRESETS["Vascular / CTA"]  # WL / WW (HU)
        self._img_is_hu = False  # betolteskor detektalt: nyers HU vagy normalizalt [0,1]
        self._hu_clip = (-160.0, 440.0)  # normalizalt kep -> HU visszakepzes (a training-clip)
        # --- semi-automatic calcified plaque candidate (HU-kuszob; csak raw HU-n) ---
        self.plaque_hu_lo = 350.0  # also HU kuszob (kontraszttal telt lumen felett; a falra szukitve biztonsagos)
        self.plaque_hu_hi = 3000.0  # felso HU kuszob (calcium/metal is bele)
        self.plaque_min_cc = 3  # kis komponens kiszures (px/szelet)
        self.middle_row_uses_gt = False
        self.middle_row_overlay_visible = True
        self.zoom_factor = 1.0
        self.zoom_center = (0.5, 0.5)
        self.undo_stack: list[dict[str, object]] = []
        self.redo_stack: list[dict[str, object]] = []
        self.follow_next_slice = False
        self.column_headers: list[QLabel] = []
        self._stroke_before_masks: dict[int, np.ndarray] = {}
        self._stroke_before_edited: dict[int, bool] = {}
        self._stroke_slices: list[int] = []
        self._stroke_painted = False
        self.w_key_down = False
        self.tooltip_filters: list[DelayedToolTipFilter] = []
        # --- tartos jovahagyas (reviewed) + munkamenet ---
        self.review: LMR.ReviewState | None = None
        self.session_dirs: list[Path] = []
        self.session_dir_used: Path | None = None
        self._autosave_timer = QTimer(self)
        self._autosave_timer.setSingleShot(True)
        self._autosave_timer.setInterval(1500)
        self._autosave_timer.timeout.connect(lambda: self.save_session(silent=True))
        self._retry_timer = QTimer(self)  # sikertelen mentes utani ujraprobalkozas
        self._retry_timer.setSingleShot(True)
        self._retry_timer.setInterval(10000)
        self._retry_timer.timeout.connect(lambda: self.save_session(silent=True))
        self._save_failed = False
        self._last_save_detail = ""
        self._stroke_before_periaortic = {}

        self._build_actions()
        self._build_ui()
        self._build_shortcuts()
        app = QApplication.instance()
        if app is not None:
            app.installEventFilter(self)
        self.setStatusBar(QStatusBar())
        self.statusBar().showMessage("Load an image volume to begin.")

    def eventFilter(self, watched, event) -> bool:  # noqa: ANN001
        # A szelet-szam / Brush doboz szoveges szerkeszto: a Ctrl+V-t (szoveg-beillesztes) elnyelne, igy a cimke-masolas nem futott le, amig a fokusz a dobozban volt.
        # A ShortcutOverride-ot nem fogadjuk el -> a Ctrl+V / Ctrl+Shift+V ablak-gyorsbillentyu (cimke masolasa a szomszedos szeletre) ott is mukodik.
        if (
            event.type() == QEvent.Type.ShortcutOverride
            and event.key() == Qt.Key.Key_V
            and (event.modifiers() & Qt.KeyboardModifier.ControlModifier)
            and watched in getattr(self, "_paste_passthrough", ())
        ):
            event.ignore()
            return True
        if event.type() == QEvent.Type.KeyPress and event.key() == Qt.Key.Key_W:
            if not event.isAutoRepeat():
                self.w_key_down = True
        elif event.type() == QEvent.Type.KeyRelease and event.key() == Qt.Key.Key_W:
            if not event.isAutoRepeat():
                self.w_key_down = False
        return super().eventFilter(watched, event)

    def _build_actions(self) -> None:
        toolbar = QToolBar("Data")
        toolbar.setMovable(False)
        self.addToolBar(toolbar)

        load_image = QAction("Load Image", self)
        load_image.triggered.connect(self.load_image)
        toolbar.addAction(load_image)

        load_gt = QAction("Load GT", self)
        load_gt.triggered.connect(self.load_gt)
        toolbar.addAction(load_gt)

        load_model = QAction("Load Model", self)
        load_model.triggered.connect(self.load_model)
        toolbar.addAction(load_model)

        rerun = QAction("Run Prediction", self)
        rerun.triggered.connect(self.run_prediction)
        toolbar.addAction(rerun)

        self.thrombus_action = QAction("Thrombus prediction: ON", self)
        self.thrombus_action.setCheckable(True)
        self.thrombus_action.setChecked(True)
        self.thrombus_action.setToolTip(
            "AUTOMATIKUS thrombus pre-label (AAE) ON/OFF. OFF: csak az automatikus elojeloles kapcsol ki.\n"
            "A thrombus KEZI rajzolasa / torlese / masolasa, a korabban javitott thrombus megjelenitese, mentese es exportja mindig mukodik.\n"
            "ON: az elojeloles lefut a nem szerkesztett / nem jovahagyott szeleteken (nem ground truth); a kezi javitasokat sosem irja felul."
        )
        self.thrombus_action.toggled.connect(self.set_thrombus_enabled)
        toolbar.addAction(self.thrombus_action)

        toolbar.addSeparator()
        save_as = QAction("Save Mask… (Ctrl+S)", self)
        save_as.setToolTip(
            "Maszk mentese: fajlnev es hely valaszthato (Ctrl+S). A hattér-munkamenet automatikusan is mentodik."
        )
        save_as.triggered.connect(self.save_as)
        toolbar.addAction(save_as)

        load_mask = QAction("Load Mask…", self)
        load_mask.setToolTip("Korabban mentett maszk betoltese (a jovahagyott szeletekkel egyutt)")
        load_mask.triggered.connect(self.load_annotation)
        toolbar.addAction(load_mask)

        export_reviewed = QAction("Export Reviewed…", self)
        export_reviewed.setToolTip(
            "KIZAROLAG a reviewed szeletek exportalasa referencia-GT-kent (a munkamenetet nem erinti)"
        )
        export_reviewed.triggered.connect(self.export_reviewed_only)
        toolbar.addAction(export_reviewed)

        shortcuts_action = QAction("Shortcuts", self)
        shortcuts_action.triggered.connect(self.show_shortcuts_dialog)
        toolbar.addAction(shortcuts_action)

        toolbar.addSeparator()
        self.undo_action = QAction("Undo", self)
        self.undo_action.setShortcut("Ctrl+Z")
        self.undo_action.triggered.connect(self.undo)
        toolbar.addAction(self.undo_action)

        self.redo_action = QAction("Redo", self)
        self.redo_action.setShortcut("Ctrl+Y")
        self.redo_action.triggered.connect(self.redo)
        toolbar.addAction(self.redo_action)
        self._update_history_actions()

    def _build_ui(self) -> None:
        root = QWidget()
        outer = QVBoxLayout(root)
        outer.setContentsMargins(8, 4, 8, 4)
        outer.setSpacing(4)

        # --- fejlec: program neve (+ jovahagyott szeletek szama) ---
        header = QHBoxLayout()
        self.title_label = QLabel("Label Maker")
        self.title_label.setStyleSheet("font-size: 15px; font-weight: 600;")
        self.review_count_label = QLabel("")
        self.review_count_label.setStyleSheet("color: #8fbf8f;")
        header.addWidget(self.title_label)
        header.addStretch(1)
        header.addWidget(self.review_count_label)
        outer.addLayout(header)

        # --- EGYETLEN vezerlosor: Brightness | Contrast | Window | (GT a kozepso sorban) | modell neve ---
        image_controls = QHBoxLayout()
        image_controls.addWidget(QLabel("Brightness"))
        self.brightness_slider = QSlider(Qt.Orientation.Horizontal)
        self.brightness_slider.setRange(-100, 100)
        self.brightness_slider.setValue(self.brightness)
        self.brightness_slider.setFixedWidth(110)
        self.brightness_slider.valueChanged.connect(self._set_brightness)
        image_controls.addWidget(self.brightness_slider)
        image_controls.addWidget(QLabel("Contrast"))
        self.contrast_slider = QSlider(Qt.Orientation.Horizontal)
        self.contrast_slider.setRange(25, 250)
        self.contrast_slider.setValue(self.contrast)
        self.contrast_slider.setFixedWidth(110)
        self.contrast_slider.valueChanged.connect(self._set_contrast)
        image_controls.addWidget(self.contrast_slider)
        reset_display_button = QPushButton("Reset")
        reset_display_button.clicked.connect(self.reset_display_adjustments)
        self._add_delayed_tooltip(reset_display_button, "Reset brightness and contrast")
        image_controls.addWidget(reset_display_button)

        # CT windowing (WL/WW + presetek) — CSAK a megjelenitest modositja
        image_controls.addSpacing(8)
        image_controls.addWidget(QLabel("Window"))
        self.window_combo = QComboBox()
        self.window_combo.addItems(["Auto", *WINDOW_PRESETS.keys(), "Manual"])
        self.window_combo.setCurrentText(self.window_preset)
        self.window_combo.currentTextChanged.connect(self._apply_window_preset)
        self._add_delayed_tooltip(
            self.window_combo,
            "CT ablak preset. Auto = percentilis auto-ablak.\n"
            "Soft tissue / Vascular (CTA) / Calcium = radiologiai HU-ablakok.\n"
            "A WL/WW kezi allitasa 'Manual'-ra valt. CSAK a megjelenitest valtoztatja.",
        )
        image_controls.addWidget(self.window_combo)
        image_controls.addWidget(QLabel("WL"))
        self.wl_spin = QDoubleSpinBox()
        self.wl_spin.setRange(-1024.0, 3071.0)
        self.wl_spin.setDecimals(0)
        self.wl_spin.setSingleStep(10.0)
        self.wl_spin.setValue(self.win_center)
        self.wl_spin.setFixedWidth(88)
        self.wl_spin.valueChanged.connect(self._set_win_center)
        self._add_delayed_tooltip(self.wl_spin, "Window Level / Center (HU)")
        image_controls.addWidget(self.wl_spin)
        image_controls.addWidget(QLabel("WW"))
        self.ww_spin = QDoubleSpinBox()
        self.ww_spin.setRange(1.0, 4000.0)
        self.ww_spin.setDecimals(0)
        self.ww_spin.setSingleStep(10.0)
        self.ww_spin.setValue(self.win_width)
        self.ww_spin.setFixedWidth(88)
        self.ww_spin.valueChanged.connect(self._set_win_width)
        self._add_delayed_tooltip(self.ww_spin, "Window Width (HU)")
        image_controls.addWidget(self.ww_spin)

        self.apply_gt_button = QPushButton("GT in middle row")
        self.apply_gt_button.setCheckable(True)
        self.apply_gt_button.clicked.connect(self.toggle_middle_row_source)
        self._add_delayed_tooltip(
            self.apply_gt_button,
            "Toggle middle row between model prediction and GT.\n"
            "Szerkesztett / jovahagyott szeletek mindig a kezi maszkot mutatjak.",
        )
        image_controls.addWidget(self.apply_gt_button)

        # a betoltott modell neve — mindig lathato
        image_controls.addSpacing(8)
        image_controls.addWidget(QLabel("Model:"))
        self.model_path_text = QLabel("")
        self.model_path_text.setMinimumWidth(150)
        self.model_path_text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        image_controls.addWidget(self.model_path_text, 1)
        self._set_model_label(None)
        outer.addLayout(image_controls)

        # --- szeletnezet: fejlec-sor (X-1 / X / X+1 + Reviewed jelolo), majd Raw / Prediction / GT sorok ---
        grid = QGridLayout()
        grid.setSpacing(6)
        row_names = ["Raw", "Prediction", "GT"]
        col_names = ["X-1", "X", "X+1"]

        self.review_button = QPushButton("Reviewed")
        self.review_button.setCheckable(True)
        self.review_button.setStyleSheet("QPushButton:checked { background: #1f8f4f; color: white; }")
        self.review_button.setFixedWidth(84)
        self.review_button.clicked.connect(self.toggle_reviewed)
        self._add_delayed_tooltip(
            self.review_button,
            "A jelenlegi szelet jovahagyott (reviewed) jelolese / visszavonasa (Ctrl+R).\n"
            "A kezzel szerkesztett szelet automatikusan reviewed lesz; ezzel a gombbal valtoztatas nelkul\n"
            "atnezett szeletet is jovahagyhatsz. A jovahagyas tartos; csak ezzel a gombbal vonhato vissza.",
        )
        grid.addWidget(self.review_button, 0, 0)
        for col, col_name in enumerate(col_names):
            header_lbl = QLabel(col_name)
            header_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            header_lbl.setMinimumHeight(22)
            self.column_headers.append(header_lbl)
            grid.addWidget(header_lbl, 0, col + 1)

        for row, row_name in enumerate(row_names):
            label = QLabel(row_name)
            label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            label.setMinimumWidth(72)
            grid.addWidget(label, row + 1, 0)

            for col, col_name in enumerate(col_names):
                panel = SlicePanel(f"{row_name} {col_name}")
                self.panels.append(panel)
                grid.addWidget(panel, row + 1, col + 1)

        for col in range(1, 4):
            grid.setColumnStretch(col, 1)
        for row in range(1, 4):
            grid.setRowStretch(row, 1)

        # --- alsó vezerlosor (egyetlen sor) ---
        controls = QHBoxLayout()
        controls.setSpacing(6)
        self.slice_slider = QSlider(Qt.Orientation.Horizontal)
        self.slice_slider.setEnabled(False)
        self.slice_slider.setMinimumWidth(160)  # szuk ablakban ne nyomodjon ossze pontta
        self.slice_slider.valueChanged.connect(self.set_slice)

        self.slice_spin = QSpinBox()
        self.slice_spin.setEnabled(False)
        self.slice_spin.valueChanged.connect(self.set_slice)

        self.slice_label = QLabel("Slice: - / -")
        self.slice_label.setMinimumWidth(110)

        self.draw_button = QPushButton("Draw")
        self.draw_button.setCheckable(True)
        self.draw_button.setChecked(True)
        self.erase_button = QPushButton("Erase")
        self.erase_button.setCheckable(True)
        self.mode_group = QButtonGroup(self)
        self.mode_group.setExclusive(True)
        self.mode_group.addButton(self.draw_button)
        self.mode_group.addButton(self.erase_button)
        self.draw_button.clicked.connect(lambda: self._set_edit_mode("draw"))
        self.erase_button.clicked.connect(lambda: self._set_edit_mode("erase"))
        self._add_delayed_tooltip(self.draw_button, "Draw mask pixels\nShortcut: E toggles draw/erase")
        self._add_delayed_tooltip(self.erase_button, "Erase mask pixels\nShortcut: E toggles draw/erase")

        self.class_one_button = QPushButton("Lumen")
        self.class_one_button.setCheckable(True)
        self.class_one_button.setChecked(True)
        self.class_one_button.setStyleSheet("QPushButton:checked { background: #1e9e63; color: white; }")
        self.class_two_button = QPushButton("Wall")
        self.class_two_button.setCheckable(True)
        self.class_two_button.setStyleSheet("QPushButton:checked { background: #b93f38; color: white; }")
        self.class_group = QButtonGroup(self)
        self.class_group.setExclusive(True)
        self.class_group.addButton(self.class_one_button, 1)
        self.class_group.addButton(self.class_two_button, 2)
        self.class_one_button.clicked.connect(lambda: self._set_annotation_class(1))
        self.class_two_button.clicked.connect(lambda: self._set_annotation_class(2))
        self._add_delayed_tooltip(self.class_one_button, "Annotate lumen class\nShortcut: Q switches class")
        self._add_delayed_tooltip(
            self.class_two_button,
            "Annotate wall class (the active label is always drawn on top)\nShortcut: Q switches class",
        )
        self.class_four_button = QPushButton("Thrombus")
        self.class_four_button.setCheckable(True)
        self.class_four_button.setStyleSheet("QPushButton:checked { background: #a040d0; color: white; }")
        self.class_group.addButton(self.class_four_button, 4)
        self.class_four_button.clicked.connect(lambda: self._set_annotation_class(4))
        self._add_delayed_tooltip(
            self.class_four_button,
            "Thrombus label (the active label is always drawn on top of lumen / wall).\n"
            "Draw: add, Erase: remove thrombus only. Shortcut: T",
        )
        self.class_five_button = QPushButton("Periaortic")
        self.class_five_button.setCheckable(True)
        self.class_five_button.setStyleSheet("QPushButton:checked { background: #1f8fd6; color: white; }")
        self.class_group.addButton(self.class_five_button, 5)
        self.class_five_button.clicked.connect(lambda: self._set_annotation_class(5))
        self._add_delayed_tooltip(
            self.class_five_button,
            "Periaortic label: MANUAL marking of a periaortic abnormality (no model prediction).\n"
            "Independent layer: it never overwrites, and is never overwritten by, lumen / wall / thrombus.\n"
            "Draw: add, Erase: remove periaortic only. Shortcut: P",
        )

        self.brush_spin = QSpinBox()
        self.brush_spin.setRange(1, 80)
        self.brush_spin.setValue(self.brush_radius)
        self.brush_spin.setSuffix(" px")
        self.brush_spin.valueChanged.connect(self._set_brush_radius)

        self.global_overlay_slider = QSlider(Qt.Orientation.Horizontal)
        self.global_overlay_slider.setRange(0, 100)
        self.global_overlay_slider.setValue(int(round(self.global_overlay_alpha * 100)))
        self.global_overlay_slider.setFixedWidth(70)
        self.global_overlay_slider.valueChanged.connect(self._set_global_overlay_alpha)

        self.lumen_overlay_slider = QSlider(Qt.Orientation.Horizontal)
        self.lumen_overlay_slider.setRange(0, 100)
        self.lumen_overlay_slider.setValue(int(round(self.class_overlay_alpha[1] * 100)))
        self.lumen_overlay_slider.setFixedWidth(60)
        self.lumen_overlay_slider.valueChanged.connect(lambda value: self._set_class_overlay_alpha(1, value))

        self.wall_overlay_slider = QSlider(Qt.Orientation.Horizontal)
        self.wall_overlay_slider.setRange(0, 100)
        self.wall_overlay_slider.setValue(int(round(self.class_overlay_alpha[2] * 100)))
        self.wall_overlay_slider.setFixedWidth(60)
        self.wall_overlay_slider.valueChanged.connect(lambda value: self._set_class_overlay_alpha(2, value))

        self.thrombus_overlay_slider = QSlider(Qt.Orientation.Horizontal)
        self.thrombus_overlay_slider.setRange(0, 100)
        self.thrombus_overlay_slider.setValue(int(round(self.class_overlay_alpha[4] * 100)))
        self.thrombus_overlay_slider.setFixedWidth(60)
        self.thrombus_overlay_slider.valueChanged.connect(lambda value: self._set_class_overlay_alpha(4, value))

        self.periaortic_overlay_slider = QSlider(Qt.Orientation.Horizontal)
        self.periaortic_overlay_slider.setRange(0, 100)
        self.periaortic_overlay_slider.setValue(int(round(self.class_overlay_alpha[5] * 100)))
        self.periaortic_overlay_slider.setFixedWidth(60)
        self.periaortic_overlay_slider.valueChanged.connect(lambda value: self._set_class_overlay_alpha(5, value))

        self.save_unreviewed_gt_checkbox = QCheckBox("Unreviewed: save GT")
        self.save_unreviewed_gt_checkbox.setChecked(False)
        self._add_delayed_tooltip(
            self.save_unreviewed_gt_checkbox,
            "Ctrl+S mentesnel: a reviewed szeletek a kezi maszkot kapjak.\n"
            "Bepipalva: a tobbi szelet a GT-t kapja (teljes kotet).\n"
            "Kikapcsolva: csak a reviewed szeletek kerulnek a fajlba (a tobbi 0).",
        )

        prev_button = QPushButton("Prev")
        prev_button.clicked.connect(lambda: self.set_slice(self.slice_index - 1))
        self._add_delayed_tooltip(prev_button, "Go to previous slice\nShortcut: A")
        next_button = QPushButton("Next")
        next_button.clicked.connect(lambda: self.set_slice(self.slice_index + 1))
        self._add_delayed_tooltip(next_button, "Go to next slice\nShortcut: D")

        controls.addWidget(self.slice_label)
        controls.addWidget(prev_button)
        controls.addWidget(self.slice_slider, 1)
        controls.addWidget(next_button)
        controls.addWidget(self.slice_spin)
        controls.addSpacing(10)
        controls.addWidget(self.draw_button)
        controls.addWidget(self.erase_button)
        controls.addSpacing(8)
        mode_separator = QFrame()  # finom elvalaszto: Draw/Erase  |  cimkevalaszto gombok
        mode_separator.setFrameShape(QFrame.Shape.VLine)
        mode_separator.setFrameShadow(QFrame.Shadow.Sunken)
        controls.addWidget(mode_separator)
        controls.addSpacing(8)
        controls.addWidget(self.class_one_button)
        controls.addWidget(self.class_two_button)
        controls.addWidget(self.class_four_button)
        controls.addWidget(self.class_five_button)
        controls.addSpacing(6)
        controls.addWidget(QLabel("Brush"))
        controls.addWidget(self.brush_spin)
        controls.addSpacing(6)
        controls.addWidget(self.save_unreviewed_gt_checkbox)

        opacity_row = QHBoxLayout()  # masodik, keskeny sor: atlatszosagi csuszkak (Opacity, L, W, T, P)
        opacity_row.setSpacing(6)
        opacity_row.addStretch(1)
        opacity_row.addWidget(QLabel("Opacity"))
        opacity_row.addWidget(self.global_overlay_slider)
        for tag, slider in (
            ("L", self.lumen_overlay_slider),
            ("W", self.wall_overlay_slider),
            ("T", self.thrombus_overlay_slider),
            ("P", self.periaortic_overlay_slider),
        ):
            opacity_row.addWidget(QLabel(tag))
            opacity_row.addWidget(slider)

        outer.addLayout(grid, 1)
        outer.addLayout(controls)
        outer.addLayout(opacity_row)
        # kis kepernyon (pl. 1536x864) a tartalom gorgethetove valik, ahelyett hogy a vezerlok a kepernyon kivul lognanak
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidget(root)
        self.setCentralWidget(scroll)
        self.panels[4].edit_callback = self.apply_brush
        self.panels[4].paint_begin_callback = self.begin_stroke
        self.panels[4].paint_end_callback = self.end_stroke
        self.panels[4].show_brush = True
        for panel in self.panels:
            panel.wheel_callback = self.set_zoom_from_wheel
            panel.set_brush_radius(self.brush_radius)
        self._update_follow_indicator()
        self._sync_thrombus_ui()
        self._paste_passthrough = [
            self.slice_spin,
            self.slice_spin.lineEdit(),
            self.brush_spin,
            self.brush_spin.lineEdit(),
        ]
        for _edit in self._paste_passthrough:
            _edit.installEventFilter(self)
        self._save_state_label = QLabel("")  # a mentes allapota (Mentve ✓ / ⚠ sikertelen)
        self.statusBar().addPermanentWidget(self._save_state_label)
        self._update_brush_cursor()

    def _set_model_label(self, path) -> None:
        """A betoltott modell neve mindig lathato (fajlnev + szulo mappa; teljes ut: tooltip)."""
        if path is None:
            self.model_path_text.setText("No model loaded")
            self.model_path_text.setStyleSheet("color: #e0a040; font-weight: 600;")
            self.model_path_text.setToolTip("Nincs modell betoltve — a kozepso sor a GT / ures predikcio.")
            return
        pth = Path(str(path))
        self.model_path_text.setText(f"{pth.parent.name}/{pth.name}" if pth.parent.name else pth.name)
        self.model_path_text.setStyleSheet("color: #7fd68a; font-weight: 600;")
        self.model_path_text.setToolTip(str(pth))

    def _add_delayed_tooltip(self, widget: QWidget, text: str) -> None:
        tooltip_filter = DelayedToolTipFilter(widget, text, delay_ms=2000)
        widget.installEventFilter(tooltip_filter)
        self.tooltip_filters.append(tooltip_filter)

    def _build_shortcuts(self) -> None:
        QShortcut(QKeySequence("E"), self, activated=self.toggle_edit_mode)
        QShortcut(QKeySequence("Ctrl+S"), self, activated=self.save_as)
        QShortcut(QKeySequence("Ctrl+R"), self, activated=self.toggle_reviewed)
        QShortcut(QKeySequence("A"), self, activated=lambda: self.set_slice(self.slice_index - 1))
        QShortcut(QKeySequence("D"), self, activated=lambda: self.set_slice(self.slice_index + 1))
        QShortcut(QKeySequence("Q"), self, activated=self.toggle_annotation_class)
        QShortcut(QKeySequence("T"), self, activated=lambda: self._set_annotation_class(4))
        QShortcut(QKeySequence("P"), self, activated=lambda: self._set_annotation_class(5))
        QShortcut(QKeySequence("R"), self, activated=self.toggle_middle_row_overlay)
        QShortcut(QKeySequence("Ctrl+F"), self, activated=self.toggle_follow_next_slice)
        QShortcut(QKeySequence("Ctrl+V"), self, activated=lambda: self.paste_active_label(+1))
        QShortcut(QKeySequence("Ctrl+Shift+V"), self, activated=lambda: self.paste_active_label(-1))

    def show_shortcuts_dialog(self) -> None:
        shortcuts = [
            ("E", "Toggle draw / erase"),
            ("Q", "Switch class: lumen <-> wall"),
            ("T", "Select the Thrombus label (only when 'Thrombus prediction' is ON)"),
            ("P", "Select the Periaortic label (manual label)"),
            ("R", "Toggle middle-row overlay"),
            ("A", "Previous slice"),
            ("D", "Next slice"),
            ("Ctrl+S", "Save mask (Save As: fajlnev + hely)"),
            ("Ctrl+R", "Mark / unmark current slice as reviewed"),
            ("Ctrl+Z", "Undo"),
            ("Ctrl+Y", "Redo"),
            ("Ctrl+F", "Toggle follow-next-slice mode"),
            ("Ctrl+V", "Copy the ACTIVE label's mask (lumen / wall / thrombus / periaortic) to the NEXT slice"),
            (
                "Ctrl+Shift+V",
                "Copy the ACTIVE label's mask (lumen / wall / thrombus / periaortic) to the PREVIOUS slice",
            ),
            ("Ctrl + mouse wheel", "Zoom all views"),
            ("W + mouse wheel", "Change brush size"),
            ("Mouse wheel", "Pan up/down when zoomed"),
            ("Shift + mouse wheel", "Pan left/right when zoomed"),
        ]
        text = "\n".join(f"{key:22} {description}" for key, description in shortcuts)
        QMessageBox.information(self, "Keyboard Shortcuts", text)

    def load_image(self) -> None:
        path = self._choose_file("Load image volume", "NumPy files (*.npy)")
        if path is None:
            return
        try:
            self.open_image_path(path)  # ugyanaz az egyseges ut, mint inditaskor
        except Exception as exc:
            self._error("Could not load image", str(exc))

    def _unify_image_path(self, path: Path) -> tuple[Path, list[str], bool]:
        """Egyetlen kepbetoltesi ut esetenkent: (1) az image.npy megnyitasa -> az ugyanabban a mappaban levo, ELLENORZOTTAN valodi HU-t tartalmazo es geometriailag azonos
        image_hu.npy nyilik meg helyette; (2) az image_hu.npy megnyitasakor a regi, image.npy-hez kotott munkamenet veszteseg nelkul atkerul (ellenorzes utan; a regi mappa
        kulon mentesbe). Utkozes / elteres eseten SEMMIT nem ir felul / egyesit, csak jelez. Visszaad: (megnyitando ut, uzenetek, volt-e utkozes)."""
        path = Path(path)
        msgs: list[str] = []
        conflict = False
        try:
            if path.name == UNI.NORM_NAME and path.with_name(UNI.HU_NAME).exists():
                hu_p = path.with_name(UNI.HU_NAME)
                hu = np.load(hu_p, mmap_mode="r")
                nm = np.load(path, mmap_mode="r")
                meta = {}
                if hu_p.with_suffix(".meta.json").exists():
                    import json as _json

                    meta = _json.loads(hu_p.with_suffix(".meta.json").read_text(encoding="utf-8"))
                chk = UNI.check_hu(hu, meta)
                if not chk["ok"]:
                    msgs.append(f"image.npy nyitva (az image_hu.npy nem igazolhatoan valodi HU: {chk['reason']})")
                else:
                    eq = UNI.check_equivalent(hu, nm, tuple(meta.get("clip_hu", UNI.CLIP)))
                    if eq["ok"]:
                        msgs.append(
                            "az image.npy helyett az image_hu.npy nyílt meg (egységes képbetöltési út; azonos rács, ellenőrizve)"
                        )
                        path = hu_p
                    else:
                        conflict = True
                        msgs.append(
                            "ELTÉRÉS: az image.npy és az image_hu.npy nem azonos rács ("
                            + "; ".join(eq["reasons"])
                            + ") — a kért fájl nyílt meg, semmi nem lett átállítva"
                        )
            if path.name == UNI.HU_NAME:
                rep = UNI.unify_case(path)
                msgs += rep["messages"]
                conflict = conflict or rep["action"] == "conflict"
        except Exception as exc:  # az atallitas hibaja ne akadalyozza a kep megnyitasat; a mentesek erintetlenek
            msgs.append(f"kepvaltozat-ellenorzes hiba ({exc}) — nem allitottam at semmit")
        return path, msgs, conflict

    def open_image_path(self, path: Path, gt_path: Path | None = None) -> None:
        """Kep megnyitasa fajlutvonalbol (GUI-bol es inditaskor/teszthez is). Visszatolti a mentett munkamenetet."""
        if not self._can_leave_current():  # sikertelen mentes eseten (egyedul) megerosites kell a kepvaltashoz
            return
        path, unify_msgs, unify_conflict = self._unify_image_path(Path(path))
        self._pending_unify_msgs = unify_msgs
        if unify_conflict:
            QMessageBox.warning(self, "Képváltozat / munkamenet ütközés", "\n\n".join(unify_msgs))
        image = _ensure_zyx(np.load(path, allow_pickle=False), "image")
        gt = None
        if gt_path is not None:
            gt = _ensure_zyx(np.load(gt_path, allow_pickle=False), "ground truth")
            _check_shape(gt, image, "ground truth")
            gt = gt.astype(np.uint8)
        else:
            gt = _try_neighbor_mask(path, image.shape)
        self._open_loaded_image(path, image, gt, gt_path)

    def _open_loaded_image(
        self, path: Path, image: np.ndarray, gt: np.ndarray | None, gt_path: Path | None = None
    ) -> None:
        self._flush_autosave()  # az elozo eset munkamenete ne vesszen el
        self.volume = VolumeData(image=image, gt=gt, image_path=path, gt_path=gt_path)
        self._init_manual_tracking()
        restored_msg = self._restore_session()
        aae_msg = self._load_aae_auto()
        if aae_msg:
            restored_msg = (restored_msg + "  |  " if restored_msg else "") + aae_msg
        flag = self._session_thrombus_flag  # mentett ON/OFF; ha nincs: ON, ha van AAE pre-label vagy mentett thrombus
        if flag is None:
            flag = self.volume.aae is not None or (
                self.volume.thrombus is not None and bool(self.volume.thrombus.any())
            )
        self.thrombus_enabled = bool(flag)
        self._sync_thrombus_ui()
        self._detect_image_domain()  # HU vs normalizalt [0,1] a windowinghoz
        self._clear_history()
        self.slice_index = image.shape[0] // 2
        self._configure_slice_controls()
        self.run_prediction(silent=True)
        self._maybe_run_thrombus_prelabel(
            force=False
        )  # ON + van AAE: thrombus pre-label (a mentett reteg / jovahagyott szeletek erintetlenek)
        self.refresh()
        extra = "  |  ".join(getattr(self, "_pending_unify_msgs", []) or [])
        self._pending_unify_msgs = []
        self.statusBar().showMessage(
            f"Loaded image: {path}"
            + (f"  |  {restored_msg}" if restored_msg else "")
            + (f"  |  {extra}" if extra else "")
        )

    def load_gt(self) -> None:
        if self.volume is None:
            self._error("Load image first", "Please load an image volume before loading a mask.")
            return
        path = self._choose_file("Load ground-truth mask", "NumPy files (*.npy)")
        if path is None:
            return
        try:
            gt = _ensure_zyx(np.load(path, allow_pickle=False), "ground truth")
            _check_shape(gt, self.volume.image, "ground truth")
        except Exception as exc:
            self._error("Could not load GT", str(exc))
            return

        self.volume.gt = gt.astype(np.uint8)
        self.volume.gt_path = path
        self.refresh()
        self.statusBar().showMessage(f"Loaded GT: {path}")

    def load_model(self) -> None:
        path = self._choose_file("Load model checkpoint", "Model files (*.pt *.pth);;All files (*)")
        if path is None:
            return
        self.prediction_adapter.load(path)
        self._set_model_label(path)
        if self.volume is not None:
            self.run_prediction()
        self.statusBar().showMessage(f"Loaded model: {path}")

    def run_prediction(self, silent: bool = False) -> None:
        if self.volume is None:
            return
        try:
            self.setCursor(Qt.CursorShape.WaitCursor)
            prediction = self.prediction_adapter.predict_volume(self.volume.image)
            _check_shape(prediction, self.volume.image, "prediction")
            self.volume.prediction = prediction.astype(np.uint8)
            if self.volume.manual_mask is not None:
                unreviewed = ~self.volume.edited_slices if self.volume.edited_slices is not None else slice(None)
                self.volume.manual_mask[unreviewed] = self.volume.prediction[unreviewed]
            if not silent:
                self._maybe_run_thrombus_prelabel(
                    force=True
                )  # uj predikcio -> a thrombus pre-label a nem jovahagyott szeleteken frissul
            self.refresh()
        except Exception as exc:
            self.volume.prediction = np.zeros(self.volume.image.shape, dtype=np.uint8)
            if not silent:
                self._error("Prediction failed", str(exc))
        finally:
            self.unsetCursor()

    def initialize_plaque_candidate(self) -> None:
        """Semi-automatikus calcified plaque elojeloles: raw HU + fal-regio + HU-kuszob -> plaque (class 3).
        A lument SOHA nem irja felul; undo-kompatibilis; ujra futtathato (a fal-regioban ujraszamit)."""
        if self.volume is None:
            self._error("Nincs kép", "Előbb tölts be egy képet.")
            return
        if not self._img_is_hu:
            self._error(
                "Raw HU szükséges",
                "A calcified plaque előjelölés RAW HU straightened CT-t igényel.\n"
                "A jelenlegi kép normalizált [0,1] — a HU-alapú plaque initialization nem megbízható / nem elérhető.\n"
                "Tölts be raw HU képet (a windowing és a prediction ekkor is működik).",
            )
            return
        base = self._edit_base_volume()
        if base is None or int((base == 2).sum()) == 0:
            self._error(
                "Nincs fal-régió",
                "A plaque-keresés a FAL (class 2) régióra korlátozódik (a lument kizárja).\n"
                "Előbb futtass predikciót (Run Prediction) vagy tölts be GT-t, hogy legyen fal-régió.",
            )
            return
        region = base == 2
        lumen = base == 1
        try:
            cand = generate_plaque_candidate(
                self.volume.image,
                {"region": region, "lumen": lumen, "is_hu": True, "hu_clip": self._hu_clip},
                method="hu_threshold",
                hu_lo=self.plaque_hu_lo,
                hu_hi=self.plaque_hu_hi,
                min_cc=self.plaque_min_cc,
            )
        except Exception as exc:
            self._error("Plaque init hiba", str(exc))
            return

        self._ensure_manual_slice(0)
        mm = self.volume.manual_mask
        assert mm is not None and self.volume.edited_slices is not None
        existing3 = (mm == 3) & region
        affected = np.where((cand | existing3).reshape(cand.shape[0], -1).any(axis=1))[0]
        if int(cand.sum()) == 0 and int(existing3.sum()) == 0:
            self.statusBar().showMessage(
                f"Plaque candidate: nincs jelölt a [{self.plaque_hu_lo:.0f}, {self.plaque_hu_hi:.0f}] HU tartományban."
            )
            return
        if int((mm == 3).sum()) > 0:
            answer = QMessageBox.question(
                self,
                "Plaque újraszámítás",
                "Már van plaque (class 3) a maszkban. Az előjelölés a FAL-régióban ÚJRASZÁMÍTJA "
                "(az ott lévő plaque-ot felülírja).\n\nFolytatod?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                self.statusBar().showMessage("Plaque előjelölés megszakítva.")
                return

        before = {int(z): mm[z].copy() for z in affected}
        before_edited = {int(z): self._is_edited(int(z)) for z in affected}
        for z in affected:
            sl = mm[z]
            sl[(sl == 3) & region[z]] = 2  # elozo plaque vissza fal-nak a regioban (tiszta re-run)
            paint = cand[z] & (sl != 1)  # a LUMENT (1) sosem irjuk felul
            sl[paint] = 3
            self.volume.edited_slices[z] = True
        after = {int(z): mm[z].copy() for z in affected}
        after_edited = {int(z): True for z in affected}
        auto = self._auto_approve_edits([int(z) for z in affected])
        self.undo_stack.append(
            {
                "auto_approved": auto,
                "slices": [int(z) for z in affected],
                "before": before,
                "after": after,
                "before_edited": before_edited,
                "after_edited": after_edited,
            }
        )
        self.redo_stack.clear()
        self._update_history_actions()
        self.refresh()
        self.statusBar().showMessage(
            f"Plaque candidate kész: {int(cand.sum())} voxel, HU [{self.plaque_hu_lo:.0f}, {self.plaque_hu_hi:.0f}], "
            f"{len(affected)} szelet. Kézzel javítható; Undo: Ctrl+Z."
        )

    # ------------------------------------------------------------------
    # Harom cimke: lumen / wall / thrombus.  A thrombus a fal-regioba agyazott (mask==2 resze), kulon retegben tarolva (thrombus_mask.npy).
    # Szerkesztesi szabaly (label_ops.py): az AKTIV cimke mindig felulirja a masikat a rajzolt teruleten; a mentesi prioritas:
    # lumen > plaque > thrombus > wall (combined_map).  Az AUTOMATIKUS thrombus-jelolt (AAE) NEM ground truth; csak kiindulasi maszk.
    #   thrombus_candidate = AAE_noncalcified ∩ jelenlegi_fal_regio ∩ NOT lumen  + finomito szabalyok (reszletes parameterek: thrombus_params.json)
    # A 'Thrombus prediction: ON/OFF' kapcsolo: OFF = nincs predikcio, nincs thrombus-reteg (nem latszik, nem szerkesztheto, nem mentodik).
    # ------------------------------------------------------------------
    def _thrombus_shown(self, z: int) -> bool:
        """A szelet thrombusa resze-e az annotacionak (latszik / mentodik / exportalodik): a KEZI (szerkesztett / jovahagyott) szeleteken MINDIG;
        a nem szerkesztett szeleteken az AUTOMATIKUS pre-label csak akkor, ha a 'Thrombus prediction' ON."""
        return bool(self.thrombus_enabled or self._is_edited(z) or self._is_approved(z))

    def _thrombus_any(self) -> bool:
        """Van-e MENTENDO thrombus (a kezi szeleteken mindig; az automatikus jelolt csak ON-nal)."""
        if self.volume is None or self.volume.thrombus is None:
            return False
        if self.thrombus_enabled:
            return bool(self.volume.thrombus.any())
        idx = [z for z in range(self.volume.depth) if self._thrombus_shown(z)]
        return bool(idx) and any(self.volume.thrombus[z].any() for z in idx)

    def _thrombus_for_save(self) -> np.ndarray | None:
        """A menteshez a thrombus-reteg: ON: a teljes reteg; OFF: a nem kezi (automatikus) szeletek nullazva — a kezi javitasok (a kezzel uresre torolt szeletek is) megmaradnak."""
        if self.volume is None or self.volume.thrombus is None:
            return None
        if self.thrombus_enabled:
            return self.volume.thrombus
        out = self.volume.thrombus.copy()
        for z in range(self.volume.depth):
            if not self._thrombus_shown(z):
                out[z] = 0
        return out

    def _ensure_thrombus(self) -> None:
        assert self.volume is not None
        if self.volume.thrombus is None:
            self.volume.thrombus = np.zeros(self.volume.image.shape, dtype=np.uint8)

    def _ensure_periaortic(self) -> None:
        assert self.volume is not None
        if self.volume.periaortic is None:
            self.volume.periaortic = np.zeros(self.volume.image.shape, dtype=np.uint8)

    def _periaortic_slice_copy(self, z: int) -> np.ndarray:
        assert self.volume is not None
        if self.volume.periaortic is None:
            return np.zeros(self.volume.image.shape[1:], dtype=np.uint8)
        return self.volume.periaortic[z].copy()

    def _restore_periaortic_slices(self, slices, data) -> None:
        self._ensure_periaortic()
        assert self.volume is not None and self.volume.periaortic is not None
        for z in slices:
            self.volume.periaortic[int(z)] = data[int(z)]

    def _with_periaortic(self, rgba: np.ndarray, z: int, visible: bool = True) -> np.ndarray:
        """A periaortic reteg (vilagoskek) a kozepso sor overlay-re (csak megjelenites). Fuggetlen reteg: a tobbi cimke fole kerul, atlatszoan."""
        if self.volume is None or not visible or self.volume.periaortic is None or z < 0 or z >= self.volume.depth:
            return rgba
        p = self.volume.periaortic[z] > 0
        if p.any() and p.shape == rgba.shape[:2]:
            a = max(0.0, min(float(self.class_overlay_alpha.get(5, 0.6)), 1.0))
            col = np.array([40, 170, 255], dtype=np.float32)
            rgba[p, :3] = ((1.0 - a) * rgba[p, :3].astype(np.float32) + a * col).astype(np.uint8)
        return rgba

    def _thrombus_slice_copy(self, z: int) -> np.ndarray:
        assert self.volume is not None
        if self.volume.thrombus is None:
            return np.zeros(self.volume.image.shape[1:], dtype=np.uint8)
        return self.volume.thrombus[z].copy()

    def _restore_thrombus_slices(self, slices, data) -> None:
        self._ensure_thrombus()
        assert self.volume is not None and self.volume.thrombus is not None
        for z in slices:
            self.volume.thrombus[int(z)] = data[int(z)]

    def _review_content(self, z: int) -> np.ndarray:
        """A jovahagyasi hash tartalma: maszk-szelet + 4*thrombus-szelet (ha a thrombus ON; igy a thrombus-modositas is 'jovahagyas utani modositas')."""
        assert self.volume is not None and self.volume.manual_mask is not None
        m = self.volume.manual_mask[z]
        if self.volume.thrombus is not None and self.volume.thrombus[z].any() and self._thrombus_shown(z):
            m = m.astype(np.uint8) + 4 * (self.volume.thrombus[z] > 0).astype(np.uint8)
        if (
            self.volume.periaortic is not None and self.volume.periaortic[z].any()
        ):  # periaortic: +16 (reteg nelkuli regi hash valtozatlan)
            m = m.astype(np.uint8) + 16 * (self.volume.periaortic[z] > 0).astype(np.uint8)
        return m

    def _current_label_slice(self, z: int) -> np.ndarray | None:
        """A szelet JELENLEGI (szerkesztheto) maszkja: szerkesztett szeleten a kezi maszk, kulonben a szerkesztes alap-kotete
        (betoltott modell predikcioja; ennek hianyaban / ures predikcional a GT) — ugyanaz, ahonnan az ecset indul."""
        if self.volume is None or z < 0 or z >= self.volume.depth:
            return None
        if self._is_edited(z) and self.volume.manual_mask is not None:
            return _safe_slice(self.volume.manual_mask, z)
        return _safe_slice(self._edit_base_volume(), z)

    def _current_labels_volume(self) -> np.ndarray:
        """A JELENLEGI maszk minden szeletre (lumen=1, fal-regio=2): amit az orvos szerkeszt."""
        assert self.volume is not None
        out = np.zeros(self.volume.image.shape, dtype=np.uint8)
        for z in range(self.volume.depth):
            sl = self._current_label_slice(z)
            if sl is not None:
                out[z] = sl
        return out

    def _effective_thrombus_slice(self, z: int) -> np.ndarray | None:
        """A megjelenitett / mentett thrombus: a reteg ∩ a JELENLEGI fal-regio (nested invarians). A kezi szeleteken mindig; az automatikus jelolt csak ON-nal."""
        if (
            self.volume is None
            or self.volume.thrombus is None
            or z < 0
            or z >= self.volume.depth
            or not self._thrombus_shown(z)
        ):
            return None
        t = self.volume.thrombus[z] > 0
        if not t.any():
            return None
        cur = self._current_label_slice(z)
        if cur is None:
            return None
        t = t & (cur == TC.WALL)
        return t if t.any() else None

    def _effective_thrombus_volume(self) -> np.ndarray:
        assert self.volume is not None
        out = np.zeros(self.volume.image.shape, dtype=np.uint8)
        for z in range(self.volume.depth):
            e = self._effective_thrombus_slice(z)
            if e is not None:
                out[z] = e.astype(np.uint8)
        return out

    def _with_thrombus(self, rgba: np.ndarray, z: int, visible: bool = True) -> np.ndarray:
        """A thrombus (lila) a kozepso sor overlay-re (csak megjelenites; kikapcsolt thrombusnal nincs). A cimkek exkluzivak, igy az aktiv
        cimke mindig latszik (nincs takaras)."""
        if self.volume is None or not visible:
            return rgba
        t = self._effective_thrombus_slice(z)
        if t is not None and t.shape == rgba.shape[:2]:
            a = max(0.0, min(float(self.class_overlay_alpha.get(4, 0.6)), 1.0))
            col = np.array([200, 80, 255], dtype=np.float32)
            rgba[t, :3] = ((1.0 - a) * rgba[t, :3].astype(np.float32) + a * col).astype(np.uint8)
        return rgba

    # ---- AAE-elozetes (a thrombus pre-label bemenete) ----
    def _load_aae_auto(self) -> str:
        if self.volume is None:
            return ""
        self.volume.aae, self.volume.aae_meta, self.volume.aae_dir = None, None, None
        try:
            d = TC.find_aae_dir(self.volume.image_path)
            if d is None:
                return ""
            return self._load_aae_from(d)
        except Exception as exc:
            return f"AAE-elojelolo nem toltheto: {exc}"

    def _load_aae_from(self, d: Path) -> str:
        assert self.volume is not None
        arr, meta = TC.load_aae(d, self.volume.image.shape)
        self.volume.aae, self.volume.aae_meta, self.volume.aae_dir = arr, meta, Path(d)
        if meta.get("in_plane_mm_per_px"):
            self.thrombus_params.pixel_mm = float(meta["in_plane_mm_per_px"])
        if meta.get("z_step_mm"):
            self.thrombus_params.slice_step_mm = float(meta["z_step_mm"])
        return "thrombus pre-label bemenet (AAE) betoltve"

    # ---- a ON/OFF kapcsolo ----
    def _sync_thrombus_ui(self) -> None:
        on = bool(self.thrombus_enabled)
        if hasattr(self, "thrombus_action"):
            self.thrombus_action.blockSignals(True)
            self.thrombus_action.setChecked(on)
            self.thrombus_action.setText(f"Thrombus prediction: {'ON' if on else 'OFF'}")
            self.thrombus_action.blockSignals(False)
        if hasattr(
            self, "class_four_button"
        ):  # a kezi thrombus-szerkesztes a kapcsolotol FUGGETLEN: a gomb mindig latszik / hasznalhato
            self.class_four_button.setVisible(True)
            self.class_four_button.setEnabled(True)
        if hasattr(self, "thrombus_overlay_slider"):
            self.thrombus_overlay_slider.setEnabled(True)

    def set_thrombus_enabled(self, on: bool) -> None:
        """Thrombus prediction ON/OFF — KIZAROLAG az AUTOMATIKUS pre-labelt kapcsolja. OFF: nem fut elojeloles, az automatikus jelolt nem latszik / nem mentodik;
        a thrombus KEZI kezelese (rajzolas, torles, masolas, megjelenites, mentes, export) valtozatlanul mukodik. ON: az elojeloles lefut (csak a NEM szerkesztett /
        NEM jovahagyott szeleteken; a kezi javitasokat - a kezzel uresre torolt szeleteket is - sosem irja felul)."""
        on = bool(on)
        changed = on != self.thrombus_enabled
        self.thrombus_enabled = on
        self._sync_thrombus_ui()
        if self.volume is None or not changed:
            return
        if on:
            if self.volume.thrombus is None:  # a mentett reteg visszahozasa (ha van)
                for d in self.session_dirs or []:
                    th = TC.load_layer(d, self.volume.image.shape)
                    if th is not None:
                        self.volume.thrombus = th
                        self._thrombus_initialized = True
                        break
            self._maybe_run_thrombus_prelabel(force=True)
            if self.volume.aae is None:
                self.statusBar().showMessage(
                    "Thrombus: ON — ehhez az esethez nincs AAE pre-label, a thrombus kézzel rajzolható (T)."
                )
            else:
                self.statusBar().showMessage(
                    "Thrombus: ON — pre-label kész a nem jóváhagyott szeleteken (nem ground truth). A jóváhagyott szeletek érintetlenek."
                )
        else:
            self.statusBar().showMessage(
                "Thrombus pre-label: OFF — csak az automatikus előjelölés kikapcsolva; a thrombus kézi rajzolása, törlése, másolása és mentése működik."
            )
        if self.review is not None:
            self.review._log("thrombus_enabled", None, enabled=on)  # esemeny: a beallitas a munkamenetbe is mentodik
        self._autosave_timer.start()
        self.refresh()

    def _maybe_run_thrombus_prelabel(self, force: bool = False) -> None:
        """A thrombus pre-label pipeline futtatasa, ha ON es van AAE-bemenet (kulonben nem csinal semmit)."""
        if not self.thrombus_enabled or self.volume is None or self.volume.aae is None:
            return
        if force or not self._thrombus_initialized:
            self.init_thrombus_candidate(silent=True)

    def init_thrombus_candidate(self, silent: bool = True) -> None:
        """thrombus_candidate = AAE_noncalcified ∩ jelenlegi fal-regio ∩ NOT lumen + finomito szabalyok (parameterek: thrombus_params.json).
        CSAK a NEM jovahagyott es NEM kezzel szerkesztett szeleteket szamolja ujra: a jovahagyott / kezi szeletek thrombusat (es maszkjat)
        az automatikus predikcio SOHA nem irja felul. A lumen/fal maszkot nem modositja; nem jovahagy semmit."""
        if self.volume is None or not self.thrombus_enabled or self.volume.aae is None:
            return
        labels = self._current_labels_volume()
        if not (labels == TC.WALL).any():
            return
        P = self.thrombus_params
        todo = [z for z in range(self.volume.depth) if not self._is_approved(z) and not self._is_edited(z)]
        try:
            self.setCursor(Qt.CursorShape.WaitCursor)
            cand, rep = TC.compute_candidate(self.volume.aae == 3, labels, P, slices=todo)
        except Exception as exc:
            self.unsetCursor()
            print(f"[label_maker] thrombus pre-label hiba: {exc}")
            if not silent:
                self._error("Thrombus pre-label hiba", str(exc))
            return
        self.unsetCursor()
        self._ensure_thrombus()
        assert self.volume.thrombus is not None
        before = {}
        for z in todo:
            if self.volume.thrombus[z].any() or cand[z].any():
                before[z] = self.volume.thrombus[z].copy()
        for z in todo:
            self.volume.thrombus[z] = cand[z]
        changed = [z for z in before if not np.array_equal(before[z], self.volume.thrombus[z])]
        if changed:
            self.undo_stack.append(
                {
                    "type": "thrombus_init",
                    "slices": changed,
                    "t_before": {z: before[z] for z in changed},
                    "t_after": {z: self.volume.thrombus[z].copy() for z in changed},
                }
            )
            self.redo_stack.clear()
            self._update_history_actions()
        self.thrombus_report = rep
        self._thrombus_initialized = True
        self._autosave_timer.start()
        self.refresh()

    def _save_thrombus_meta(self, d: Path) -> None:
        """thrombus_meta.json: ON/OFF allapot + a pre-label konfiguracioja (a thrombus_mask.npy-t a ReviewState.save_session irja, csak ON eseten)."""
        try:
            import json as _json

            doc = {
                "enabled": bool(self.thrombus_enabled),
                "status": "A thrombus-reteg AUTOMATIKUS pre-label + kezi javitasok; csak a reviewed szeletek tekinthetok jovahagyottnak. NEM ground truth.",
                "params": self.thrombus_params.to_dict(),
                "aae_dir": str(self.volume.aae_dir) if (self.volume is not None and self.volume.aae_dir) else None,
                "aae_meta": {
                    k: ((self.volume.aae_meta or {}).get(k) if self.volume is not None else None)
                    for k in ("model", "checkpoint", "input_series_key", "created", "aae_labels_md5")
                },
                "label_priority_on_save": "lumen > plaque > thrombus > wall (kombinalt terkep: lumen 1, wall 2, plaque 3, thrombus 4); a periaortic kulon, atfedhet reteg",
            }
            (Path(d) / TC.THROMBUS_META).write_text(
                _json.dumps(doc, indent=1, ensure_ascii=False, default=str), encoding="utf-8"
            )
        except Exception as exc:
            print(f"[label_maker] thrombus-meta mentesi hiba: {exc}")

    # ------------------------------------------------------------------
    # Tartos jovahagyas (reviewed) + munkamenet
    # ------------------------------------------------------------------
    def _is_approved(self, index: int) -> bool:
        return self.review is not None and self.review.is_reviewed(int(index))

    def _badge_for(self, z: int) -> str | None:
        return "Reviewed" if self._is_approved(z) else None

    def _update_review_ui(self) -> None:
        if not hasattr(self, "review_button"):
            return
        has = self.volume is not None and self.review is not None
        self.review_button.setEnabled(has)
        if not has:
            self.review_count_label.setText("")
            self.review_button.setChecked(False)
            return
        ok = self._is_approved(self.slice_index)
        self.review_button.blockSignals(True)
        self.review_button.setChecked(ok)
        self.review_button.blockSignals(False)
        self.review_button.setText("Reviewed ✓" if ok else "Reviewed")
        n_rev = int(self.review.reviewed.sum())
        self.review_count_label.setText(f"Reviewed slices: {n_rev} / {self.volume.depth}")
        self._update_column_headers()

    def _update_column_headers(self) -> None:
        """X-1 / X / X+1 fejlecek: a reviewed jelolas a megfelelo szelet mellett; follow-mode jelzes az X+1-en."""
        if len(self.column_headers) < 3:
            return
        for col, name in enumerate(("X-1", "X", "X+1")):
            z = self.slice_index + col - 1
            text = name
            style = ""
            if col == 2 and self.follow_next_slice:
                text = "Follow-mode: ON"
                style = "QLabel { color: #ffd84f; font-weight: 600; }"
            if self.volume is not None and self._is_approved(z):
                text += "   ✓ Reviewed"
                if not style:
                    style = "QLabel { color: #5fd38a; font-weight: 600; }"
            self.column_headers[col].setText(text)
            self.column_headers[col].setStyleSheet(style)

    def _auto_approve_edits(self, slices) -> list[int]:
        """UJ szerkesztes (ecset / masolas / plaque-init): a szelet automatikusan reviewed lesz (v1 viselkedes),
        a mar jovahagyott szelet jovahagyva MARAD (csak az idobelyeg frissul). Visszaadja az ITT ujonnan jovahagyott szeleteket."""
        newly: list[int] = []
        if self.review is None or self.volume is None or self.volume.manual_mask is None:
            return newly
        for z in slices:
            z = int(z)
            if self.review.register_edit(z, self._review_content(z)):
                newly.append(z)
        self._autosave_timer.start()
        return newly

    def _note_edits(self, slices) -> None:
        """Undo/redo utan: csak idobelyeg + kesleltetett autosave (a jovahagyast NEM valtoztatja)."""
        if self.review is None or self.volume is None or self.volume.manual_mask is None:
            return
        for z in slices:
            z = int(z)
            self.review.note_edit(z, self._review_content(z))
        self._autosave_timer.start()

    def toggle_reviewed(self) -> None:
        """A jelenlegi szelet jovahagyasa / KIFEJEZETT visszavonasa. Ez az EGYETLEN felhasznaloi modja a reviewed valtoztatasanak."""
        if self.volume is None or self.review is None:
            return
        z = self.slice_index
        if self._is_approved(z):
            answer = QMessageBox.question(
                self,
                "Jóváhagyás visszavonása",
                f"A(z) {z + 1}. szelet jóváhagyását (reviewed) visszavonod?\nA maszk tartalma megmarad, csak a jóváhagyás törlődik.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                self._update_review_ui()
                return
            self.review.unapprove(z)
            self._flush_autosave()
            self.refresh()
            self.statusBar().showMessage(f"Szelet {z + 1}: jóváhagyás visszavonva.")
            return
        content = (
            self.volume.manual_mask[z]
            if (self._is_edited(z) and self.volume.manual_mask is not None)
            else _safe_slice(self._edit_base_volume(), z)
        )
        if content is None or not np.any(content):
            answer = QMessageBox.question(
                self,
                "Üres maszk jóváhagyása",
                f"A(z) {z + 1}. szelet jóváhagyandó maszkja ÜRES (nincs rajta lumen/fal/plaque).\n"
                "Ha nincs modell betöltve és nincs GT, a szelet üresként kerülne a referencia-adatba.\nBiztosan jóváhagyod?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                self._update_review_ui()
                return
        self._approve_slice(z)
        self._flush_autosave()
        self.refresh()
        self.statusBar().showMessage(f"Szelet {z + 1}: JÓVÁHAGYVA (reviewed). Mentve a munkamenetbe.")

    def _approve_slice(self, z: int) -> None:
        """Jovahagyas: a MEGJELENITETT annotacio befagyasztasa a munka-maszkba (ha meg nem szerkesztett), majd approve."""
        assert self.volume is not None and self.review is not None
        self._ensure_manual_slice(z)
        assert self.volume.manual_mask is not None
        if not self._is_edited(z):
            shown = _safe_slice(
                self._edit_base_volume(), z
            )  # ugyanaz a forras, ahonnan a szerkesztes indulna (predikcio / GT)
            self.volume.manual_mask[z] = (
                np.zeros_like(self.volume.manual_mask[z], dtype=np.uint8)
                if shown is None
                else shown.astype(np.uint8, copy=True)
            )
        self.review.approve(z, self._review_content(z))

    def approve_all_edited(self) -> None:
        if self.volume is None or self.review is None:
            return
        todo = self.review.edited_not_reviewed()
        if not todo:
            self.statusBar().showMessage("Nincs szerkesztett, meg nem jovahagyott szelet.")
            return
        answer = QMessageBox.question(
            self,
            "Összes szerkesztett szelet jóváhagyása",
            f"{len(todo)} szerkesztett, még nem jóváhagyott szeletet hagysz jóvá (reviewed).\n"
            "Csak akkor folytasd, ha mindegyiket ténylegesen átnézted.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        for z in todo:
            self._approve_slice(z)
        self._flush_autosave()
        self.refresh()
        self.statusBar().showMessage(f"{len(todo)} szelet jóváhagyva.")

    def _restore_session(self) -> str:
        """Image megnyitasakor: a mentett munkamenet (maszk + review) visszatoltese, ha ehhez a kephez tartozik."""
        if self.volume is None or self.review is None:
            return ""
        try:
            dirs, st, mask, msg, layers = LMR.find_session_ex(
                self.volume.image_path, self.volume.image.shape, self.review.image_fp
            )
        except Exception as exc:
            return f"munkamenet-keresesi hiba: {exc}"
        self.session_dirs = dirs
        if st is not None:
            st.case_id, st.image_name = self.review.case_id, self.review.image_name
            st.image_shape, st.image_fp = self.review.image_shape, self.review.image_fp
            self.review = st
            self.volume.edited_slices = st.edited
            if mask is not None:
                self.volume.manual_mask = mask.astype(np.uint8, copy=True)
            else:
                self.volume.manual_mask = None
            self.session_dir_used = dirs[0]
            if layers.get("periaortic") is not None:  # a mentett periaortic-reteg (regi mentesben nincs: ures reteg)
                self.volume.periaortic = (np.asarray(layers["periaortic"]) > 0).astype(np.uint8)
            if self.volume.manual_mask is None and st.edited.any():
                self._ensure_manual_slice(0)
            self._session_thrombus_flag = None
            try:  # a mentett ON/OFF allapot (thrombus_meta.json)
                import json as _json

                mp = Path(dirs[0]) / TC.THROMBUS_META
                if mp.exists():
                    f = _json.loads(mp.read_text(encoding="utf-8")).get("enabled")
                    self._session_thrombus_flag = None if f is None else bool(f)
            except Exception:
                self._session_thrombus_flag = None
            th = (
                layers.get("thrombus")
                if layers.get("thrombus") is not None
                else TC.load_layer(dirs[0], self.volume.image.shape)
            )
            if (
                th is not None
            ):  # a mentett thrombus-reteg MINDIG visszatoltodik (kezi javitasok; OFF eseten csak a kezi szeletek latszanak)
                self.volume.thrombus = th
                self._thrombus_initialized = True
        if msg:
            print(f"[label_maker] {msg}")
        return msg

    def save_session(self, silent: bool = False) -> bool:
        """Munkamenet-mentes (NEM export): maszk + review_status.json + reviewed_slices.txt a session-mappaba, atomikusan."""
        if self.volume is None or self.review is None:
            if not silent:
                self._error("Nothing to save", "Load an image volume before saving.")
            return False
        if not (
            self.review.edited.any() or self.review.reviewed.any() or self.review.events
        ):  # az automatikus pre-label ONMAGABAN nem hoz letre munkamenetet (csak tenyleges szerkesztes / jovahagyas / kapcsolo-valtas)
            if not silent:
                self.statusBar().showMessage("Nincs mit menteni (nincs szerkesztett / jóváhagyott szelet).")
            return False
        self._autosave_timer.stop()
        dirs = self.session_dirs or LMR.resolve_session_dir(self.volume.image_path, self.review.image_fp)
        last_exc: Exception | None = None
        for d in dirs:
            try:
                self.review.save_session(
                    d, self.volume.manual_mask, thrombus=self._thrombus_for_save(), periaortic=self.volume.periaortic
                )
                self._save_thrombus_meta(d)
                self.session_dir_used = d
                self.session_dirs = [d] + [x for x in dirs if x != d]
                self._set_save_state(True, str(d))
                self._update_review_ui()
                if not silent:
                    self.statusBar().showMessage(
                        f"Munkamenet mentve: {d}  |  jóváhagyott: {int(self.review.reviewed.sum())}, szerkesztett: {int(self.review.edited.sum())}"
                    )
                return True
            except OSError as exc:
                last_exc = exc
        self._set_save_state(False, str(last_exc))
        self._retry_timer.start()  # sikertelen mentes: 10 mp mulva ujra (a modositas nem vesz el, amig a program fut)
        if not silent:
            self._error("Save failed", f"A munkamenet nem menthető: {last_exc}")
        else:
            print(f"[label_maker] autosave hiba: {last_exc}")
        return False

    def _flush_autosave(self) -> bool:
        """Kesleltetett mentes azonnali elvegzese. Visszaad: True, ha nincs mit menteni VAGY a mentes sikerult; False, ha a mentes SIKERTELEN."""
        if self.volume is not None and self.review is not None:
            ok = self.save_session(silent=True)
            if not ok and not self._save_failed:
                return True  # nincs mit menteni (nem hiba)
            return ok
        return True

    def _set_save_state(self, ok: bool, detail: str = "") -> None:
        """Allapotsor-jelzes a mentes allapotarol: sikeres mentes = halvany 'Mentve', sikertelen = feltuno figyelmeztetes."""
        self._save_failed = not ok
        self._last_save_detail = detail
        if hasattr(self, "_save_state_label"):
            if ok:
                self._retry_timer.stop()
                self._save_state_label.setText(f"Mentve ✓ {time.strftime('%H:%M:%S')}")
                self._save_state_label.setStyleSheet("QLabel { color: #8fbf8f; }")
                self._save_state_label.setToolTip(f"Automatikus munkamenet-mentes: {detail}")
            else:
                self._save_state_label.setText("⚠ A mentés sikertelen — újrapróbálom")
                self._save_state_label.setStyleSheet("QLabel { color: #ffb347; font-weight: 600; }")
                self._save_state_label.setToolTip(f"A munkamenet nem menthető: {detail}")

    def _can_leave_current(self) -> bool:
        """CELZOTT vedelem: kilepes / kepvaltas elott egyetlen megerosites, de CSAK ha a legutobbi mentes sikertelen volt (egyebkent a mukodo
        automatikus mentes miatt nincs felesleges ablak)."""
        if self.volume is None or self.review is None:
            return True
        ok = self._flush_autosave()
        if ok:
            return True
        answer = QMessageBox.question(
            self,
            "A mentés sikertelen",
            f"A munkamenet mentése nem sikerült:\n{self._last_save_detail}\n\nHa most továbblépsz, a legutóbbi módosítások elveszhetnek.\nBiztosan továbblépsz?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        return answer == QMessageBox.StandardButton.Yes

    def closeEvent(self, event) -> None:  # noqa: ANN001
        if not self._can_leave_current():
            event.ignore()
            return
        super().closeEvent(event)

    def load_annotation(self) -> None:
        """Korabban mentett maszk betoltese. Session-formatum (review_status.json) eseten a jovahagyasok is visszajonnek;
        regi (v1) manual_mask.npy eseten a szeletek 'szerkesztettkent' jonnek be, NEM jovahagyottkent."""
        if self.volume is None or self.review is None:
            self._error("Load image first", "Először tölts be egy képet.")
            return
        start = str(self.session_dir_used or (self.volume.image_path.parent if self.volume.image_path else Path.cwd()))
        path, _ = QFileDialog.getOpenFileName(self, "Load saved mask", start, "NumPy files (*.npy)")
        if not path:
            return
        try:
            self.import_annotation(Path(path))
        except Exception as exc:
            self._error("Load failed", str(exc))

    def import_annotation(self, path: Path) -> str:
        assert self.volume is not None and self.review is not None
        mask = _ensure_zyx(np.load(path, allow_pickle=False), "mask").astype(np.uint8)
        _check_shape(mask, self.volume.image, "saved mask")
        import json as _json

        status = None
        for cand in (path.with_name(LMR.STATUS_NAME), path.with_name(path.stem + "_review_status.json")):
            if cand.exists():
                try:
                    status = _json.loads(cand.read_text(encoding="utf-8"))
                    break
                except Exception:
                    status = None
        keep = self.review
        if status is not None and status.get("format") == LMR.STATUS_FORMAT:
            if status.get("image_fingerprint_sha1") not in ("", None, keep.image_fp) or list(
                status.get("image_shape") or []
            ) not in ([], list(self.volume.image.shape)):
                raise ValueError("A mentett review-status MÁS képhez tartozik (shape/ujjlenyomat) - nem töltöm be.")
            st = LMR.ReviewState.from_dict(status, self.volume.depth)
            st.source = "session_import"
            msg = f"Betöltve (session-formátum): {int(st.reviewed.sum())} jóváhagyott szelet."
        else:
            txt = path.with_name(path.stem + "_reviewed_slices.txt")
            st = LMR.import_legacy_mask(mask, txt if txt.exists() else None, self.volume.depth)
            msg = f"Betöltve (régi formátum): {int(st.reviewed.sum())} módosított szelet reviewed-ként."
        st.case_id, st.image_name, st.image_shape, st.image_fp = (
            keep.case_id,
            keep.image_name,
            keep.image_shape,
            keep.image_fp,
        )
        self.review = st
        self.volume.edited_slices = st.edited
        base = np.zeros(self.volume.image.shape, dtype=np.uint8)
        idx = st.edited_indices()
        if idx:
            base[idx] = mask[idx]
        self.volume.manual_mask = base
        th_msg = ""
        if (
            True
        ):  # a mentett thrombus-reteg visszatoltese (a kezzel szerkesztett szeletekre) — a kapcsolotol fuggetlenul
            for cand in (path.with_name(path.stem + "_thrombus.npy"), path.with_name(TC.THROMBUS_NAME)):
                if cand.exists():
                    try:
                        th = _ensure_zyx(np.load(cand, allow_pickle=False), "thrombus")
                        _check_shape(th, self.volume.image, "thrombus")
                        self._ensure_thrombus()
                        assert self.volume.thrombus is not None
                        self.volume.thrombus[:] = 0
                        if idx:
                            self.volume.thrombus[idx] = (th[idx] > 0).astype(np.uint8)
                            LO.enforce_nesting(base, self.volume.thrombus)  # a thrombus a fal-regio resze
                        self._thrombus_initialized = False
                        th_msg = f"  |  thrombus betoltve ({cand.name})"
                        break
                    except Exception as exc:
                        th_msg = f"  |  thrombus nem toltheto ({exc})"
        pa_msg = ""  # periaortic: regi (haromcimkes) mentesben nincs -> ures reteg (semmi mas nem valtozik)
        self.volume.periaortic = None
        for cand in (path.with_name(path.stem + "_periaortic.npy"), path.with_name(LMR.PERIAORTIC_NAME)):
            if cand.exists():
                try:
                    pa = _ensure_zyx(np.load(cand, allow_pickle=False), "periaortic")
                    _check_shape(pa, self.volume.image, "periaortic")
                    self._ensure_periaortic()
                    if idx:
                        self.volume.periaortic[idx] = (pa[idx] > 0).astype(np.uint8)
                    pa_msg = f"  |  periaortic betöltve ({cand.name})"
                    break
                except Exception as exc:
                    pa_msg = f"  |  periaortic nem tölthető ({exc})"
        th_msg += pa_msg
        self._clear_history()
        self._maybe_run_thrombus_prelabel(
            force=True
        )  # a nem jovahagyott szeleteken a pre-label (a jovahagyottakat nem irja felul)
        self._flush_autosave()
        self.refresh()
        self.statusBar().showMessage(msg + th_msg)
        return msg + th_msg

    def export_reviewed_only(self) -> None:
        """KIZAROLAG a reviewed szeletek exportja referencia-GT-kent (kulon funkcio a munkamenet-mentestol)."""
        if self.volume is None or self.review is None or self.volume.manual_mask is None:
            self._error("Nincs mit exportálni", "Nincs jóváhagyott (reviewed) szelet.")
            return
        if not self.review.reviewed.any():
            self._error(
                "Nincs jóváhagyott szelet",
                "Egyetlen szelet sincs reviewed állapotban - nincs mit exportálni.\n"
                "Jelöld meg a szeleteket a 'Mark slice reviewed' gombbal (Ctrl+R).",
            )
            return
        self._flush_autosave()
        start = str(self.session_dir_used.parent if self.session_dir_used else Path.cwd())
        folder = QFileDialog.getExistingDirectory(self, "Export reviewed-only GT: célmappa", start)
        if not folder:
            return
        try:
            summary = self.export_reviewed_to(Path(folder))
        except Exception as exc:
            self._error("Export failed", str(exc))
            return
        QMessageBox.information(
            self,
            "Reviewed-only export kész",
            f"{summary['n_reviewed']} jóváhagyott szelet exportálva ({summary['depth']} szeletből).\n"
            f"Mappa: {summary['out_dir']}\n\n"
            f"Jóváhagyás után módosított szelet: {summary['n_modified_since_approval']}\n"
            f"Szerkesztett, de NEM exportált (nem jóváhagyott) szelet: {len(summary['unreviewed_edited_slices_not_exported'])}",
        )

    def export_reviewed_to(self, folder: Path) -> dict:
        assert self.volume is not None and self.review is not None and self.volume.manual_mask is not None
        return LMR.export_reviewed_only(
            self.review,
            self.volume.manual_mask,
            folder,
            self.review.case_id,
            label_legend={
                0: "background",
                1: "lumen",
                2: "wall_thrombus",
                3: "plaque",
                5: "periaortic (kulon 0/1 reteg: *_periaortic.npy; nem resze a cimketerkepnek)",
                4: "thrombus (kulon reteg, a fal-regioba agyazott; csak a *_labels_with_thrombus.npy-ban)",
            },
            thrombus=(self._effective_thrombus_volume() if self._thrombus_any() else None),
            periaortic=(self.volume.periaortic if self.volume.periaortic is not None else None),
        )

    def _edited_indices(self) -> list[int]:
        """A manualisan modositott (reviewed) szeletek 0-alapu indexei."""
        if self.review is not None:
            return self.review.reviewed_indices()
        if self.volume is None or self.volume.edited_slices is None:
            return []
        return [int(z) for z in np.where(self.volume.edited_slices)[0]]

    def save_as(self) -> None:
        """Ctrl+S: a regi 'Save As' ablak (fajlnev + hely). A hatter-munkamenet is mentodik."""
        self._flush_autosave()
        self.save_manual_mask()

    def save_manual_mask(self) -> None:
        if self.volume is None:
            self._error("Nothing to save", "Load an image volume before saving annotations.")
            return

        reviewed = self._edited_indices()
        full_mode = self.save_unreviewed_gt_checkbox.isChecked()  # bekapcsolva: teljes kotet (a tobbin GT)

        if not reviewed and not full_mode:
            self._error(
                "Nincs reviewed szelet",
                "Egyetlen szeletet sem módosítottál / jóváhagytál (nincs reviewed szelet),\nígy nincs mit menteni.",
            )
            return

        if full_mode:
            # REGI viselkedes: teljes kotet, az erintetlen szeleteken GT/predikcio
            try:
                annotation = self._annotation_volume()
            except ValueError as exc:
                self._error("Save failed", str(exc))
                return
        else:
            # UJ ALAP: CSAK a reviewed (modositott) szeletek maszkja; a tobbi 0 (ures)
            assert self.volume.manual_mask is not None
            annotation = np.zeros_like(self.volume.manual_mask, dtype=np.uint8)
            for z in reviewed:
                annotation[z] = self.volume.manual_mask[z]

        default_name = "manual_mask.npy"
        if self.volume.image_path is not None:
            default_name = str(self.volume.image_path.with_name("manual_mask.npy"))

        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save manual mask",
            default_name,
            "NumPy files (*.npy)",
        )
        if not path:
            return
        out_path = Path(path)
        if out_path.suffix.lower() != ".npy":
            out_path = out_path.with_suffix(".npy")
        try:
            np.save(out_path, annotation.astype(np.uint8))
            if self._thrombus_any():  # a thrombus KULON fajlba (a lumen/fal maszk valtozatlan)
                th_eff = self._effective_thrombus_volume()
                th_out = np.zeros_like(th_eff) if not full_mode else th_eff.copy()
                if not full_mode:
                    for z in reviewed:
                        th_out[z] = th_eff[z]
                np.save(out_path.with_name(out_path.stem + "_thrombus.npy"), th_out.astype(np.uint8))
            if (
                self.volume.periaortic is not None and self.volume.periaortic.any()
            ):  # a periaortic KULON fajlba (a lumen/fal maszk valtozatlan)
                pa_out = self.volume.periaortic.copy() if full_mode else np.zeros_like(self.volume.periaortic)
                if not full_mode:
                    for z in reviewed:
                        pa_out[z] = self.volume.periaortic[z]
                np.save(out_path.with_name(out_path.stem + "_periaortic.npy"), (pa_out > 0).astype(np.uint8))
            txt_path = self._write_reviewed_txt(out_path, reviewed, int(annotation.shape[0]), full_mode)
            if self.review is not None:  # a mentett maszk melle a review-status is
                import json as _json

                status = self.review.to_dict(self.volume.manual_mask)
                out_path.with_name(out_path.stem + "_review_status.json").write_text(
                    _json.dumps(status, indent=1, ensure_ascii=False), encoding="utf-8"
                )
        except Exception as exc:
            self._error("Save failed", str(exc))
            return
        mode = "teljes kötet (GT a többin)" if full_mode else "csak reviewed szeletek"
        self.statusBar().showMessage(
            f"Mentve [{mode}]: {out_path.name}  |  {len(reviewed)} reviewed szelet  ->  {txt_path.name}"
        )

    def _write_reviewed_txt(self, out_path: Path, reviewed: list[int], z_total: int, full_mode: bool) -> Path:
        """A modositott (reviewed) szeletek szeletszamait egy ember-olvashato .txt-be irja a maszk melle."""
        txt_path = out_path.with_name(out_path.stem + "_reviewed_slices.txt")
        approved = self.review.reviewed_indices() if self.review is not None else []
        lines = [
            "# Reviewed (jovahagyott / manualisan modositott) szeletek",
            f"# mask fajl: {out_path.name}",
            f"# mentes modja: {'teljes kotet (GT a tobbin)' if full_mode else 'csak reviewed szeletek'}",
            f"# darab: {len(reviewed)} / {z_total} szelet",
            "# oszlopok: slice_index_0based, gui_slice_1based",
        ]
        lines += [f"{z}, {z + 1}" for z in reviewed]
        txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return txt_path

    def paste_active_label(self, direction: int) -> None:
        """Ctrl+V (kovetkezo szelet, direction=+1) / Ctrl+Shift+V (elozo szelet, direction=-1): az AKTIV cimke (lumen / wall / thrombus / periaortic) maszkjat
        a jelenlegi szeletrol a szomszedos szeletre masolja. A cel azonos cimkeju regi pixelei torlodnek, a forras pixelei rakerulnek (az aktiv cimke
        felulirja a masikat). A tobbi cimke a celszeleten ott marad, ahol nem fedi az uj. Undo-zhato; a celszelet szerkesztett / jovahagyott lesz
        (mint az ecsetnel). Follow-mode nem szukseges."""
        if self.volume is None:
            return
        label = int(self.annotation_class)
        src = self.slice_index
        dst = src + (1 if direction >= 0 else -1)
        if not (0 <= dst < self.volume.depth):
            self.statusBar().showMessage(
                "Nincs " + ("következő" if dst > src else "előző") + " szelet, ahová másolni lehetne."
            )
            return
        name = LO.NAMES.get(label, "label")
        src_mask = self._current_label_slice(src)
        if src_mask is None:
            self.statusBar().showMessage("Nincs forrás-maszk a másoláshoz.")
            return
        src_mask = src_mask.astype(np.uint8, copy=True)
        src_thr = (
            self.volume.thrombus[src].copy()
            if (self.volume.thrombus is not None and self._thrombus_shown(src))
            else (np.zeros_like(src_mask) if self.volume.thrombus is not None else None)
        )
        was_edited = self._is_edited(dst)
        if not was_edited and not self.thrombus_enabled and self.volume.thrombus is not None:
            self.volume.thrombus[dst] = 0  # OFF: a celszelet rejtett automatikus jeloltje nem resze az annotacionak
        self._ensure_manual_slice(dst)
        assert self.volume.manual_mask is not None and self.volume.edited_slices is not None
        if not was_edited:  # a szerkesztes alapja a megjelenitett (predikcio / GT) tartalom, mint a begin_stroke-nal
            base = _safe_slice(self._edit_base_volume(), dst)
            self.volume.manual_mask[dst] = (
                np.zeros_like(self.volume.manual_mask[dst]) if base is None else base.astype(np.uint8, copy=True)
            )
        if label == 4 or self.volume.thrombus is not None:
            self._ensure_thrombus()
        assert label != 4 or self.volume.thrombus is not None
        if label == 5 or self.volume.periaortic is not None:
            self._ensure_periaortic()
        before = self.volume.manual_mask[dst].copy()
        before_th = self._thrombus_slice_copy(dst)
        before_pa = self._periaortic_slice_copy(dst)
        dst_thr = self.volume.thrombus[dst] if self.volume.thrombus is not None else None
        src_peri = self.volume.periaortic[src].copy() if self.volume.periaortic is not None else None
        dst_peri = self.volume.periaortic[dst] if self.volume.periaortic is not None else None
        n = LO.paste_label(
            src_mask, src_thr, self.volume.manual_mask[dst], dst_thr, label, src_peri=src_peri, dst_peri=dst_peri
        )
        self.volume.edited_slices[dst] = True
        auto = self._auto_approve_edits([dst])
        self.undo_stack.append(
            {
                "slices": [dst],
                "before": {dst: before},
                "after": {dst: self.volume.manual_mask[dst].copy()},
                "auto_approved": auto,
                "before_edited": {dst: was_edited},
                "after_edited": {dst: True},
                "t_before": {dst: before_th},
                "t_after": {dst: self._thrombus_slice_copy(dst)},
                "p_before": {dst: before_pa},
                "p_after": {dst: self._periaortic_slice_copy(dst)},
            }
        )
        self.redo_stack.clear()
        self._update_history_actions()
        self.refresh()
        self.statusBar().showMessage(
            f"{name.capitalize()}: a(z) {src + 1}. szelet maszkja átmásolva a(z) {dst + 1}. szeletre ({n} pixel). Undo: Ctrl+Z."
        )

    def set_slice(self, index: int) -> None:
        if self.volume is None:
            return
        index = max(0, min(int(index), self.volume.depth - 1))
        if index == self.slice_index and self.slice_slider.value() == index:
            return
        self.slice_index = index
        self._sync_slice_controls()
        self.refresh()

    def _sync_slice_controls(self) -> None:
        self.slice_slider.blockSignals(True)
        self.slice_spin.blockSignals(True)
        self.slice_slider.setValue(self.slice_index)
        self.slice_spin.setValue(self.slice_index)
        self.slice_slider.blockSignals(False)
        self.slice_spin.blockSignals(False)

    def refresh(self) -> None:
        if self.volume is None:
            for panel in self.panels:
                panel.set_array(None)
            return

        self.slice_label.setText(f"Slice: {self.slice_index + 1} / {self.volume.depth}")
        self._update_review_ui()
        columns = [self.slice_index - 1, self.slice_index, self.slice_index + 1]
        window = self._native_window()  # CT-ablak a kep sajat egysegeiben (None -> auto)

        for col, z in enumerate(columns):
            image_slice = _safe_slice(self.volume.image, z)
            gt_slice = _safe_slice(self.volume.gt, z) if self.volume.gt is not None else None
            pred_slice = self._annotation_slice(z) if self.middle_row_overlay_visible else None
            badge = self._badge_for(z)

            self.panels[col].set_array(
                _gray_rgba(
                    image_slice,
                    brightness=self.brightness,
                    contrast=self.contrast,
                    window=window,
                )
            )
            self.panels[3 + col].set_array(
                self._with_periaortic(
                    self._with_thrombus(
                        _overlay_rgba(
                            image_slice,
                            pred_slice,
                            alpha_by_class=self.class_overlay_alpha,
                            brightness=self.brightness,
                            contrast=self.contrast,
                            window=window,
                        ),
                        z,
                        visible=pred_slice is not None,
                    ),
                    z,
                    visible=pred_slice is not None,
                ),
                badge=badge,
            )
            self.panels[6 + col].set_array(
                _overlay_rgba(
                    image_slice,
                    gt_slice,
                    alpha_by_class=self.class_overlay_alpha,
                    brightness=self.brightness,
                    contrast=self.contrast,
                    window=window,
                )
            )

    def apply_brush(self, x: int, y: int) -> None:
        """Ecset az AKTIV cimkevel (lumen / wall / thrombus): Draw = az aktiv cimke felulirja a masikat a rajzolt teruleten, Erase = csak az aktiv cimke
        torlodik (label_ops.paint). Egyik cimke sem akadalyozza a masik kezi javitasat."""
        if self.volume is None:
            return
        label = int(self.annotation_class)
        targets = self._edit_target_slices()
        for z in targets:
            self._ensure_manual_slice(z)
        assert self.volume.manual_mask is not None
        assert self.volume.edited_slices is not None
        if label == 4:
            self._ensure_thrombus()
        if label == 5:
            self._ensure_periaortic()
        self._stroke_painted = True
        draw = self.edit_mode == "draw"
        rr = int(self.brush_radius)
        yy, xx = np.ogrid[-rr : rr + 1, -rr : rr + 1]
        disk = (xx * xx + yy * yy) <= rr * rr
        for z in targets:
            mask = self.volume.manual_mask[z]
            thr = self.volume.thrombus[z] if self.volume.thrombus is not None else None
            peri = self.volume.periaortic[z] if self.volume.periaortic is not None else None
            y0, y1 = max(0, y - rr), min(mask.shape[0], y + rr + 1)
            x0, x1 = max(0, x - rr), min(mask.shape[1], x + rr + 1)
            dy0, dx0 = y0 - (y - rr), x0 - (x - rr)
            region = disk[dy0 : dy0 + (y1 - y0), dx0 : dx0 + (x1 - x0)]
            LO.paint(
                mask[y0:y1, x0:x1],
                None if thr is None else thr[y0:y1, x0:x1],
                region,
                label,
                draw,
                peri=None if peri is None else peri[y0:y1, x0:x1],
            )
            self.volume.edited_slices[z] = True
        self.refresh()
        self.statusBar().showMessage(
            f"Edited slice {self.slice_index + 1}"
            f"{' and next' if len(targets) > 1 else ''}: {self.edit_mode}, {LO.NAMES.get(label, label)}, radius {rr}px"
        )

    def _set_edit_mode(self, mode: str) -> None:
        self.edit_mode = mode
        self.draw_button.setChecked(mode == "draw")
        self.erase_button.setChecked(mode == "erase")
        self._update_brush_cursor()
        self.statusBar().showMessage(f"Mode: {mode}")

    def toggle_edit_mode(self) -> None:
        self._set_edit_mode("erase" if self.edit_mode == "draw" else "draw")

    def _set_brush_radius(self, radius: int) -> None:
        self.brush_radius = int(radius)
        for panel in self.panels:
            panel.set_brush_radius(self.brush_radius)

    def _set_annotation_class(self, class_id: int) -> None:
        self.annotation_class = int(class_id)
        self.class_one_button.setChecked(self.annotation_class == 1)
        self.class_two_button.setChecked(self.annotation_class == 2)
        if hasattr(self, "class_four_button"):
            self.class_four_button.setChecked(self.annotation_class == 4)
        if hasattr(self, "class_five_button"):
            self.class_five_button.setChecked(self.annotation_class == 5)
        names = {1: "Lumen", 2: "Wall", 4: "Thrombus", 5: "Periaortic"}
        self._update_brush_cursor()
        self.statusBar().showMessage(f"Class: {self.annotation_class} ({names.get(self.annotation_class, '?')})")

    def _update_brush_cursor(self) -> None:
        """Az ecsetkurzor az aktiv cimke szinet es a Draw / Erase modot mutatja (csak megjelenites)."""
        if not hasattr(self, "panels") or len(self.panels) < 5:
            return
        colors = {1: (30, 220, 120), 2: (235, 80, 70), 3: (255, 215, 0), 4: (200, 80, 255), 5: (40, 170, 255)}
        r, g, b = colors.get(int(self.annotation_class), (255, 255, 255))
        self.panels[4].set_brush_style(QColor(r, g, b), self.edit_mode == "erase")

    def toggle_annotation_class(self) -> None:
        self._set_annotation_class({1: 2, 2: 1}.get(self.annotation_class, 1))  # Q: lumen <-> wall

    def set_class_from_mask(self, mask_bool: np.ndarray, class_id: int, slices=None) -> None:
        """BOVITESI PONT: egy logikai maszkbol beir egy osztalyt (pl. 3=plaque) a manual_mask-ba, es a
        szeleteket 'reviewed'-re allitja. Igy kesobb EGYSZERUEN bekotheto az automatikus / semi-automatikus
        plaque-elojeloles (pl. calcified-plaque HU-kuszob a wall-regioban, vagy egy plaque-modell kimenete):
        a radiologus utana kezzel korrigalhatja. A meglevo lumen/wall workflow-t nem erinti.
        FIGYELEM: HU-alapu (pl. calcium) elojeloleshez NYERS-HU kep kell (a normalizalt [0,1] kepen a calcium telitett)."""
        if self.volume is None:
            return
        self._ensure_manual_slice(0)
        assert self.volume.manual_mask is not None and self.volume.edited_slices is not None
        mb = mask_bool.astype(bool)
        self.volume.manual_mask[mb] = np.uint8(class_id)
        zsel = range(self.volume.depth) if slices is None else slices
        for z in zsel:
            if mb[z].any():
                self.volume.edited_slices[z] = True
        self._auto_approve_edits([int(z) for z in zsel if mb[z].any()])
        self.refresh()

    def toggle_follow_next_slice(self) -> None:
        self.follow_next_slice = not self.follow_next_slice
        self._update_follow_indicator()
        state = "on" if self.follow_next_slice else "off"
        self.statusBar().showMessage(f"Follow next slice: {state}")

    def _update_follow_indicator(self) -> None:
        if len(self.column_headers) < 3:
            return
        self._update_column_headers()
        follow_panel_style = "QLabel { background: #111; color: #d7d7d7; border: 2px solid rgba(255, 216, 79, 150); }"
        normal_panel_style = "QLabel { background: #111; color: #d7d7d7; border: 1px solid #333; }"
        for idx in (2, 5, 8):
            if idx < len(self.panels):
                self.panels[idx].setStyleSheet(follow_panel_style if self.follow_next_slice else normal_panel_style)

    def _set_global_overlay_alpha(self, value: int) -> None:
        alpha = max(0.0, min(float(value) / 100.0, 1.0))
        self.global_overlay_alpha = alpha
        self.class_overlay_alpha[1] = alpha
        self.class_overlay_alpha[2] = alpha

        self.lumen_overlay_slider.blockSignals(True)
        self.wall_overlay_slider.blockSignals(True)
        self.lumen_overlay_slider.setValue(value)
        self.wall_overlay_slider.setValue(value)
        self.lumen_overlay_slider.blockSignals(False)
        self.wall_overlay_slider.blockSignals(False)

        self.refresh()
        self.statusBar().showMessage(f"Overlay opacity: {value}%")

    def _set_class_overlay_alpha(self, class_id: int, value: int) -> None:
        self.class_overlay_alpha[class_id] = max(0.0, min(float(value) / 100.0, 1.0))
        self.refresh()
        name = {1: "Lumen", 2: "Wall", 3: "Plaque", 4: "Thrombus"}.get(class_id, "Class")
        self.statusBar().showMessage(f"{name} opacity: {value}%")

    def _set_brightness(self, value: int) -> None:
        self.brightness = int(value)
        self.refresh()
        self.statusBar().showMessage(f"Brightness: {value}")

    def _set_contrast(self, value: int) -> None:
        self.contrast = int(value)
        self.refresh()
        self.statusBar().showMessage(f"Contrast: {value}%")

    def reset_display_adjustments(self) -> None:
        self.brightness_slider.blockSignals(True)
        self.contrast_slider.blockSignals(True)
        self.brightness_slider.setValue(0)
        self.contrast_slider.setValue(100)
        self.brightness_slider.blockSignals(False)
        self.contrast_slider.blockSignals(False)
        self.brightness = 0
        self.contrast = 100
        self.refresh()
        self.statusBar().showMessage("Brightness and contrast reset.")

    # ---- CT windowing (CSAK megjelenites) ----
    def _read_image_meta(self) -> dict | None:
        """Opcionalis sidecar metadata a kep mellett (egyertelmu domain-jelzeshez). Kulcsok:
        image_domain: 'hu'|'normalized', clip_hu:[lo,hi]. Fajlnevek: <stem>.meta.json / image_meta.json / meta.json."""
        if self.volume is None or self.volume.image_path is None:
            return None
        p = self.volume.image_path
        for cand in (
            p.with_suffix(".meta.json"),
            p.with_name(p.stem + "_meta.json"),
            p.with_name("image_meta.json"),
            p.with_name("meta.json"),
        ):
            try:
                if cand.exists():
                    import json as _json

                    return _json.loads(cand.read_text(encoding="utf-8"))
            except Exception:
                pass
        return None

    def _detect_image_domain(self) -> None:
        """Betolteskor: a kep nyers HU vagy normalizalt [0,1]. Sorrend: (1) sidecar metadata, (2) auto-detektalas.
        A HU/model-input/maszkok NEM valtoznak; ez csak a windowinget es a plaque-init elerhetoseget vezerli."""
        if self.volume is None:
            return
        self._img_is_hu = False
        meta = self._read_image_meta()
        if meta is not None:
            clip = meta.get("clip_hu")
            if isinstance(clip, (list, tuple)) and len(clip) == 2:
                self._hu_clip = (float(clip[0]), float(clip[1]))
            dom = str(meta.get("image_domain", "")).lower()
            if dom in ("hu", "raw_hu", "raw"):
                self._img_is_hu = True
                self._update_plaque_availability()
                return
            if dom in ("normalized", "norm", "01", "[0,1]"):
                self._img_is_hu = False
                self._update_plaque_availability()
                return
        data = self.volume.image
        finite = np.isfinite(data)
        if finite.any():
            mn = float(np.min(data[finite]))
            mx = float(np.max(data[finite]))
            self._img_is_hu = (mn < -20.0) or (mx > 3.0)  # normalizalt ~[0,1]; kulonben HU
        self._update_plaque_availability()

    def _update_plaque_availability(self) -> None:
        """A HU-alapu plaque-init csak raw HU kepen ertelmezett -> a vezerlok tiltasa/engedelyezese + jelzes."""
        if not hasattr(self, "init_plaque_button"):
            return
        enabled = bool(self._img_is_hu)
        for w in (self.init_plaque_button, self.plaque_lo_spin, self.plaque_hi_spin, self.plaque_cc_spin):
            w.setEnabled(enabled)
        if self.volume is not None:
            kind = "raw HU" if enabled else "normalizált [0,1] (plaque-init letiltva)"
            self.statusBar().showMessage(f"Kép típusa: {kind}")

    def _native_window(self) -> tuple[float, float] | None:
        """A WL/WW (HU) atszamitasa a kep SAJAT egysegeire. Auto -> None (percentilis auto-ablak).
        Normalizalt kepnel a HU-t a training-clip [-160,440]-en at kepezzuk vissza (a clip-en kivul telitett)."""
        if self.window_preset == "Auto":
            return None
        lo = self.win_center - self.win_width / 2.0
        hi = self.win_center + self.win_width / 2.0
        if not self._img_is_hu:
            c_lo, c_hi = self._hu_clip
            span = max(c_hi - c_lo, 1e-6)
            lo = (lo - c_lo) / span
            hi = (hi - c_lo) / span
        return (lo, hi)

    def _apply_window_preset(self, name: str) -> None:
        self.window_preset = name
        if name in WINDOW_PRESETS:
            self.win_center, self.win_width = WINDOW_PRESETS[name]
        self._sync_window_controls()
        self.refresh()
        if name == "Auto":
            self.statusBar().showMessage("CT window: Auto (percentile 1-99)")
        else:
            note = ""
            if not self._img_is_hu and name != "Manual":
                lo, hi = self.win_center - self.win_width / 2.0, self.win_center + self.win_width / 2.0
                if lo < self._hu_clip[0] or hi > self._hu_clip[1]:
                    note = (
                        f"  — FIGYELEM: a kep normalizalt (HU-clip {self._hu_clip[0]:.0f}..{self._hu_clip[1]:.0f}); a clipen kivuli HU-tartomany "
                        "nem latszik, a kontraszt ezert elnyomott lehet"
                    )
            self.statusBar().showMessage(
                f"CT window: {name}  (WL {self.win_center:.0f} / WW {self.win_width:.0f} HU){note}"
            )

    def _set_win_center(self, value: float) -> None:
        self.win_center = float(value)
        self._to_manual_window()

    def _set_win_width(self, value: float) -> None:
        self.win_width = max(1.0, float(value))
        self._to_manual_window()

    def _to_manual_window(self) -> None:
        """WL/WW kezi allitasa -> 'Manual' preset (nem Auto), majd ujrarajzol."""
        if self.window_preset == "Auto":
            self.window_preset = "Manual"
        if hasattr(self, "window_combo"):
            self.window_combo.blockSignals(True)
            self.window_combo.setCurrentText(self.window_preset)
            self.window_combo.blockSignals(False)
        self.refresh()
        self.statusBar().showMessage(f"CT window: WL {self.win_center:.0f} / WW {self.win_width:.0f} HU")

    def _sync_window_controls(self) -> None:
        if not hasattr(self, "wl_spin"):
            return
        for w in (self.wl_spin, self.ww_spin, self.window_combo):
            w.blockSignals(True)
        self.wl_spin.setValue(self.win_center)
        self.ww_spin.setValue(self.win_width)
        self.window_combo.setCurrentText(self.window_preset)
        for w in (self.wl_spin, self.ww_spin, self.window_combo):
            w.blockSignals(False)
        auto = (
            self.window_preset == "Auto"
        )  # Auto: szeletenkenti percentilis-ablak, a WL/WW nem ervenyesul -> a mezok szurkek
        for w in (self.wl_spin, self.ww_spin):
            w.setEnabled(not auto)
            w.setToolTip(
                "Auto ablaknal a WL/WW nem ervenyesul (szeletenkenti 1-99 percentilis); valassz presetet vagy Manual-t."
                if auto
                else ""
            )

    def toggle_middle_row_source(self) -> None:
        self.middle_row_uses_gt = self.apply_gt_button.isChecked()
        if self.middle_row_uses_gt and (self.volume is None or self.volume.gt is None):
            self.statusBar().showMessage("Middle row source: GT selected, but no GT is loaded.")
        else:
            source = "GT" if self.middle_row_uses_gt else "model prediction"
            self.statusBar().showMessage(f"Middle row source: {source}")
        self.refresh()

    def toggle_middle_row_overlay(self) -> None:
        self.middle_row_overlay_visible = not self.middle_row_overlay_visible
        state = "on" if self.middle_row_overlay_visible else "off"
        self.refresh()
        self.statusBar().showMessage(f"Middle row overlay: {state}")

    def set_zoom_from_wheel(
        self,
        delta: int,
        focus: tuple[float, float] | None = None,
        ctrl_zoom: bool = False,
        shift_pan: bool = False,
    ) -> None:
        if self.w_key_down:
            step = 1 if delta > 0 else -1
            next_radius = max(
                self.brush_spin.minimum(),
                min(self.brush_spin.maximum(), self.brush_radius + step),
            )
            self.brush_spin.setValue(next_radius)
            self.statusBar().showMessage(f"Brush: {self.brush_radius}px")
            return
        if not ctrl_zoom:
            if self.zoom_factor > 1.0:
                self.pan_zoom_from_wheel(delta, horizontal=shift_pan)
            return

        step = 1.15 if delta > 0 else 1 / 1.15
        self.zoom_factor = max(1.0, min(8.0, self.zoom_factor * step))
        if focus is not None:
            blend = 0.35
            self.zoom_center = (
                (1.0 - blend) * self.zoom_center[0] + blend * focus[0],
                (1.0 - blend) * self.zoom_center[1] + blend * focus[1],
            )
        elif self.zoom_factor <= 1.0:
            self.zoom_center = (0.5, 0.5)
        for panel in self.panels:
            panel.set_zoom(self.zoom_factor, self.zoom_center)
        self.statusBar().showMessage(f"Zoom: {self.zoom_factor:.2f}x")

    def pan_zoom_from_wheel(self, delta: int, horizontal: bool = False) -> None:
        direction = -1 if delta > 0 else 1
        step = 0.08 / max(self.zoom_factor, 1.0)
        x, y = self.zoom_center
        if horizontal:
            x = max(0.0, min(1.0, x + direction * step))
        else:
            y = max(0.0, min(1.0, y + direction * step))
        self.zoom_center = (x, y)
        for panel in self.panels:
            panel.set_zoom_center(self.zoom_center)
        axis = "x" if horizontal else "y"
        self.statusBar().showMessage(f"Pan {axis}: {self.zoom_center[0]:.2f}, {self.zoom_center[1]:.2f}")

    def begin_stroke(self) -> None:
        if self.volume is None:
            return
        self._stroke_painted = False
        self._stroke_slices = self._edit_target_slices()
        self._stroke_before_masks = {}
        self._stroke_before_edited = {}
        self._stroke_before_thrombus = {}
        self._stroke_before_periaortic = {}
        for z in self._stroke_slices:
            was_reviewed = self._is_edited(z)
            if not was_reviewed and not self.thrombus_enabled and self.volume.thrombus is not None:
                self.volume.thrombus[z] = (
                    0  # OFF: a (rejtett) automatikus jelolt nem resze az annotacionak -> ne valjon lathatova kezi szeletkent
                )
            self._ensure_manual_slice(z)
            assert self.volume.manual_mask is not None
            if not was_reviewed:
                source_slice = _safe_slice(self._edit_base_volume(), z)
                if source_slice is not None:
                    self.volume.manual_mask[z] = source_slice.astype(np.uint8, copy=True)
            self._stroke_before_masks[z] = self.volume.manual_mask[z].copy()
            self._stroke_before_edited[z] = was_reviewed
            self._stroke_before_thrombus[z] = self._thrombus_slice_copy(z)
            self._stroke_before_periaortic[z] = self._periaortic_slice_copy(z)
        assert self.volume.manual_mask is not None

    def end_stroke(self) -> None:
        if self.volume is None or self.volume.manual_mask is None:
            self._stroke_before_masks = {}
            self._stroke_before_thrombus = {}
            self._stroke_before_periaortic = {}
            self._stroke_slices = []
            return
        if not self._stroke_slices or not self._stroke_before_masks:
            return
        after_masks = {z: self.volume.manual_mask[z].copy() for z in self._stroke_slices}
        after_th = {z: self._thrombus_slice_copy(z) for z in self._stroke_slices}
        after_pa = {z: self._periaortic_slice_copy(z) for z in self._stroke_slices}
        changed = any(
            not np.array_equal(self._stroke_before_masks[z], after_masks[z])
            or not np.array_equal(self._stroke_before_thrombus.get(z, after_th[z]), after_th[z])
            or not np.array_equal(self._stroke_before_periaortic.get(z, after_pa[z]), after_pa[z])
            for z in self._stroke_slices
        )
        painted = self._stroke_painted  # a radiologus belerajzolt (akkor is reviewed, ha a maszk nem valtozott)
        auto: list[int] = []
        if changed or painted:
            auto = self._auto_approve_edits(self._stroke_slices.copy())
        if changed or auto:
            self.undo_stack.append(
                {
                    "auto_approved": auto,
                    "slices": self._stroke_slices.copy(),
                    "before": {z: self._stroke_before_masks[z].copy() for z in self._stroke_slices},
                    "after": after_masks,
                    "before_edited": self._stroke_before_edited.copy(),
                    "after_edited": {z: self._is_edited(z) for z in self._stroke_slices},
                    "t_before": {
                        z: self._stroke_before_thrombus.get(z, after_th[z]).copy() for z in self._stroke_slices
                    },
                    "t_after": after_th,
                    "p_before": {
                        z: self._stroke_before_periaortic.get(z, after_pa[z]).copy() for z in self._stroke_slices
                    },
                    "p_after": after_pa,
                }
            )
            self.redo_stack.clear()
            self._update_history_actions()
        self._stroke_before_masks = {}
        self._stroke_before_edited = {}
        self._stroke_before_thrombus = {}
        self._stroke_before_periaortic = {}
        self._stroke_slices = []
        self._stroke_painted = False
        if auto:
            self.refresh()  # a Reviewed jelolo/fejlec azonnal frissuljon

    def undo(self) -> None:
        if self.volume is None or not self.undo_stack:
            return
        item = self.undo_stack.pop()
        if item.get("type") == "thrombus_init":  # csak a thrombus-reteg valtozott (jelolt-szamitas / torles)
            self._restore_thrombus_slices([int(z) for z in item["slices"]], item["t_before"])
            self.redo_stack.append(item)
            self._update_history_actions()
            self._autosave_timer.start()
            self.refresh()
            return
        if self.volume.manual_mask is None:
            self.undo_stack.append(item)
            return
        slices = [int(z) for z in item.get("slices", [item.get("slice", self.slice_index)])]  # type: ignore[union-attr]
        before = item["before"]
        before_edited = item["before_edited"]
        for z in slices:
            self.volume.manual_mask[z] = before[z] if isinstance(before, dict) else before  # type: ignore[index]
            if self.volume.edited_slices is not None:
                self.volume.edited_slices[z] = (
                    bool(before_edited[z]) if isinstance(before_edited, dict) else bool(before_edited)
                ) or self._is_approved(z)  # jovahagyott szelet sosem lesz 'nem szerkesztett'
        if "t_before" in item:
            self._restore_thrombus_slices(slices, item["t_before"])
        if "p_before" in item:
            self._restore_periaortic_slices(slices, item["p_before"])
        self._note_edits(slices)
        for z in item.get("auto_approved", []):  # csak az ADOTT szerkesztes altal automatikusan jovahagyottak
            if self.review is not None:
                self.review.unapprove_auto(int(z))
        self.redo_stack.append(item)
        self.slice_index = slices[0]
        self._sync_slice_controls()
        self._update_history_actions()
        self.refresh()

    def redo(self) -> None:
        if self.volume is None or not self.redo_stack:
            return
        item = self.redo_stack.pop()
        if item.get("type") == "thrombus_init":
            self._restore_thrombus_slices([int(z) for z in item["slices"]], item["t_after"])
            self.undo_stack.append(item)
            self._update_history_actions()
            self._autosave_timer.start()
            self.refresh()
            return
        if self.volume.manual_mask is None:
            self.redo_stack.append(item)
            return
        slices = [int(z) for z in item.get("slices", [item.get("slice", self.slice_index)])]  # type: ignore[union-attr]
        after = item["after"]
        after_edited = item["after_edited"]
        for z in slices:
            self.volume.manual_mask[z] = after[z] if isinstance(after, dict) else after  # type: ignore[index]
            if self.volume.edited_slices is not None:
                self.volume.edited_slices[z] = (
                    bool(after_edited[z]) if isinstance(after_edited, dict) else bool(after_edited)
                ) or self._is_approved(z)
        if "t_after" in item:
            self._restore_thrombus_slices(slices, item["t_after"])
        if "p_after" in item:
            self._restore_periaortic_slices(slices, item["p_after"])
        self._note_edits(slices)
        for z in item.get("auto_approved", []):
            if self.review is not None and self.volume is not None and self.volume.manual_mask is not None:
                self.review.register_edit(int(z), self._review_content(int(z)))
        self.undo_stack.append(item)
        self.slice_index = slices[0]
        self._sync_slice_controls()
        self._update_history_actions()
        self.refresh()

    def _clear_history(self) -> None:
        self.undo_stack.clear()
        self.redo_stack.clear()
        self._stroke_before_masks = {}
        self._stroke_before_edited = {}
        self._stroke_before_thrombus = {}
        self._stroke_before_periaortic = {}
        self._stroke_slices = []
        self._update_history_actions()

    def _update_history_actions(self) -> None:
        if hasattr(self, "undo_action"):
            self.undo_action.setEnabled(bool(self.undo_stack))
        if hasattr(self, "redo_action"):
            self.redo_action.setEnabled(bool(self.redo_stack))

    def _init_manual_tracking(self) -> None:
        if self.volume is None:
            return
        self.volume.manual_mask = None
        ip = self.volume.image_path
        fp = LMR.volume_fingerprint(self.volume.image)
        self.review = LMR.ReviewState(
            self.volume.depth,
            case_id=(ip.parent.name if ip is not None else ""),
            image_name=(ip.name if ip is not None else ""),
            image_shape=self.volume.image.shape,
            image_fp=fp,
        )
        self.volume.edited_slices = self.review.edited  # ugyanaz a tomb: az edited allapot egyetlen forrasa
        self.session_dirs = []
        self.session_dir_used = None

    def _ensure_manual_slice(self, index: int) -> None:
        if self.volume is None:
            return
        if self.volume.manual_mask is None:
            base = self._edit_base_volume()
            if base is None:
                base = np.zeros(self.volume.image.shape, dtype=np.uint8)
            self.volume.manual_mask = base.astype(np.uint8, copy=True)
        if self.volume.edited_slices is None:
            self.volume.edited_slices = np.zeros(self.volume.depth, dtype=bool)

    def _edit_target_slices(self) -> list[int]:
        if self.volume is None:
            return []
        targets = [self.slice_index]
        next_slice = self.slice_index + 1
        if self.follow_next_slice and next_slice < self.volume.depth:
            targets.append(next_slice)
        return targets

    def _annotation_slice(self, index: int) -> np.ndarray | None:
        if self.volume is None:
            return None
        if self._is_edited(index) and self.volume.manual_mask is not None:
            return _safe_slice(self.volume.manual_mask, index)
        source = self._middle_source_volume()
        return _safe_slice(source, index)

    def _middle_source_volume(self) -> np.ndarray | None:
        if self.volume is None:
            return None
        if self.middle_row_uses_gt:
            return self.volume.gt
        return self.volume.prediction

    def _edit_base_volume(self) -> np.ndarray | None:
        """A manuális szerkesztés / mentés alap-kötete.

        Sorrend: ha GT-módban vagyunk és van GT → GT; különben, ha van BETÖLTÖTT modell
        nem-üres predikcióval → predikció; különben, ha van GT → GT (ne üres predikcióra
        rajzoljunk/mentsünk); végül a nyers predikció (esetleg None).
        Így follow mode-nál a következő szelet is a valódi GT-ből indul, nem nulláról,
        és a mentésben sem marad üres.
        """
        if self.volume is None:
            return None
        if self.middle_row_uses_gt and self.volume.gt is not None:
            return self.volume.gt
        pred = self.volume.prediction
        has_model = self.prediction_adapter.model_path is not None
        if has_model and pred is not None and int(pred.sum()) > 0:
            return pred
        if self.volume.gt is not None:
            return self.volume.gt
        return pred

    def _annotation_volume(self) -> np.ndarray:
        assert self.volume is not None
        if self.save_unreviewed_gt_checkbox.isChecked():
            if self.volume.gt is None:
                raise ValueError("GT fallback is selected, but no GT mask is loaded.")
            base = self.volume.gt.astype(np.uint8, copy=True)
        else:
            fallback = self._edit_base_volume()  # nincs érdemi predikció -> GT, ne nulla
            if fallback is None:
                base = np.zeros(self.volume.image.shape, dtype=np.uint8)
            else:
                base = fallback.astype(np.uint8, copy=True)
        if self.volume.manual_mask is not None and self.review is not None and self.review.reviewed.any():
            base[self.review.reviewed] = self.volume.manual_mask[self.review.reviewed]
        return base

    def _is_edited(self, index: int) -> bool:
        if self.volume is None or self.volume.edited_slices is None:
            return False
        if index < 0 or index >= self.volume.edited_slices.shape[0]:
            return False
        return bool(self.volume.edited_slices[index])

    def _configure_slice_controls(self) -> None:
        assert self.volume is not None
        max_slice = self.volume.depth - 1
        self.slice_slider.setEnabled(True)
        self.slice_slider.setRange(0, max_slice)
        self.slice_slider.setValue(self.slice_index)
        self.slice_spin.setEnabled(True)
        self.slice_spin.setRange(0, max_slice)
        self.slice_spin.setValue(self.slice_index)

    def _choose_file(self, title: str, file_filter: str) -> Path | None:
        path, _ = QFileDialog.getOpenFileName(self, title, str(Path.cwd()), file_filter)
        return Path(path) if path else None

    def _error(self, title: str, detail: str) -> None:
        QMessageBox.critical(self, title, detail)
        self.statusBar().showMessage(f"{title}: {detail}")


def _ensure_zyx(arr: np.ndarray, name: str) -> np.ndarray:
    if arr.ndim == 2:
        arr = arr[None, ...]
    if arr.ndim != 3:
        raise ValueError(f"{name} must be 2D or 3D, got shape {arr.shape}.")
    return np.asarray(arr)


def _check_shape(arr: np.ndarray, image: np.ndarray, name: str) -> None:
    if arr.shape != image.shape:
        raise ValueError(f"{name} shape {arr.shape} does not match image shape {image.shape}.")


def _try_neighbor_mask(image_path: Path, image_shape: tuple[int, ...]) -> np.ndarray | None:
    candidates = [
        image_path.with_name("segmentation_labels.npy"),
        image_path.with_name("lumen_mask.npy"),
        image_path.with_name("outer_vessel_mask.npy"),
        image_path.with_name("mask.npy"),
        image_path.with_name("gt.npy"),
    ]
    for candidate in candidates:
        if candidate.exists():
            try:
                mask = _ensure_zyx(np.load(candidate, allow_pickle=False), candidate.name).astype(np.uint8)
                return mask if mask.shape == image_shape else None
            except Exception:
                return None
    return None


def _safe_slice(arr: np.ndarray | None, index: int) -> np.ndarray | None:
    if arr is None or index < 0 or index >= arr.shape[0]:
        return None
    return arr[index]


def _normalize_to_uint8(
    image: np.ndarray | None,
    brightness: int = 0,
    contrast: int = 100,
    window: tuple[float, float] | None = None,
) -> np.ndarray:
    """CT -> uint8 megjelenites. `window`=(lo,hi) a kep SAJAT egysegeiben (HU vagy normalizalt) explicit
    ablakolashoz; ha None, a korabbi percentilis (1-99) auto-ablak. CSAK a megjelenitest erinti."""
    if image is None:
        return np.zeros((1, 1), dtype=np.uint8)
    data = image.astype(np.float32, copy=False)
    finite = np.isfinite(data)
    if not finite.any():
        return np.zeros(data.shape, dtype=np.uint8)
    if window is not None:
        lo, hi = float(window[0]), float(window[1])
    else:
        lo, hi = np.percentile(data[finite], [1, 99])
    if hi <= lo:
        lo = float(np.min(data[finite]))
        hi = float(np.max(data[finite]))
    if hi <= lo:
        return np.zeros(data.shape, dtype=np.uint8)
    scaled = (np.clip(data, lo, hi) - lo) / (hi - lo)
    contrast_scale = max(float(contrast), 1.0) / 100.0
    brightness_shift = float(brightness) / 100.0
    scaled = np.clip((scaled - 0.5) * contrast_scale + 0.5 + brightness_shift, 0.0, 1.0)
    return (scaled * 255).astype(np.uint8)


def _gray_rgba(
    image: np.ndarray | None,
    brightness: int = 0,
    contrast: int = 100,
    window: tuple[float, float] | None = None,
) -> np.ndarray:
    gray = _normalize_to_uint8(image, brightness=brightness, contrast=contrast, window=window)
    rgba = np.zeros((*gray.shape, 4), dtype=np.uint8)
    rgba[..., 0] = gray
    rgba[..., 1] = gray
    rgba[..., 2] = gray
    rgba[..., 3] = 255
    return rgba


def _overlay_rgba(
    image: np.ndarray | None,
    mask: np.ndarray | None,
    alpha_by_class: dict[int, float],
    brightness: int = 0,
    contrast: int = 100,
    window: tuple[float, float] | None = None,
) -> np.ndarray:
    rgba = _gray_rgba(image, brightness=brightness, contrast=contrast, window=window)
    if mask is None:
        return rgba

    mask_int = mask.astype(np.uint8, copy=False)
    colors = {
        1: np.array([30, 220, 120], dtype=np.uint8),  # lumen  - zold
        2: np.array([235, 80, 70], dtype=np.uint8),  # wall   - piros
        3: np.array([255, 215, 0], dtype=np.uint8),  # plaque - arany/sarga
    }
    for label, color in colors.items():
        pixels = mask_int == label
        if pixels.any():
            alpha = max(0.0, min(float(alpha_by_class.get(label, 0.42)), 1.0))
            base = rgba[pixels, :3].astype(np.float32)
            rgba[pixels, :3] = ((1.0 - alpha) * base + alpha * color).astype(np.uint8)

    foreground = (mask_int > 0) & ~np.isin(mask_int, list(colors))
    if foreground.any():
        alpha = max(0.0, min(float(alpha_by_class.get(0, 0.42)), 1.0))
        color = np.array([255, 0, 255], dtype=np.uint8)  # ismeretlen cimke (>3) - magenta
        base = rgba[foreground, :3].astype(np.float32)
        rgba[foreground, :3] = ((1.0 - alpha) * base + alpha * color).astype(np.uint8)
    return rgba


def generate_plaque_candidate(
    image: np.ndarray,
    context: dict,
    method: str = "hu_threshold",
    hu_lo: float = 350.0,
    hu_hi: float = 3000.0,
    min_cc: int = 3,
) -> np.ndarray:
    """MODULARIS plaque-candidate generator (bool [Z,H,W]). Jelenleg 'hu_threshold'; a `method` es a `context`
    (region/lumen/is_hu/hu_clip) interfesz keszen all a KESOBBI bovitesekhez (VNCa/material-specific, deep learning,
    multi-channel PCCT) — csak uj `method`-agat kell hozzaadni, a hivo (GUI) valtozatlan marad.

    Elvek: (1) csak a vessel/wall regioban keres; (2) a lument KIZARJA; (3) raw HU alapu magas-attenuacio;
    (4) opcionalis connected-component tisztitas (scipy, ha elerheto — kulonben kihagyva)."""
    region = np.asarray(context.get("region")).astype(bool)  # hol keressen (fal/thrombus regio)
    lumen = context.get("lumen")
    lumen = np.zeros_like(region) if lumen is None else np.asarray(lumen).astype(bool)

    if method != "hu_threshold":
        raise NotImplementedError(
            f"plaque method '{method}' meg nincs implementalva. Ide kotheto kesobb: VNCa/material-specific "
            f"vagy deep-learning plaque-predikcio (a fuggveny szignaturaja valtozatlan maradhat)."
        )

    hu = image.astype(np.float32, copy=False)
    cand = region & (~lumen) & (hu >= float(hu_lo)) & (hu <= float(hu_hi))  # (2) lumen sosem

    if min_cc and int(min_cc) > 1:  # (4) kis komponensek szeletenkenti kiszurese
        try:
            from scipy import ndimage as _nd

            for z in range(cand.shape[0]):
                if not cand[z].any():
                    continue
                lab, n = _nd.label(cand[z])
                if n <= 1:
                    continue
                sizes = np.bincount(lab.ravel())
                keep = np.where(sizes >= int(min_cc))[0]
                keep = keep[keep != 0]
                cand[z] = np.isin(lab, keep)
        except Exception:
            pass  # scipy nelkul: nincs CC-szures (a jelolt igy is mukodik)
    return cand


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PySide6 mask label-maker skeleton.")
    parser.add_argument("--image", type=Path, default=None, help="Optional image .npy to open at startup.")
    parser.add_argument("--gt", type=Path, default=None, help="Optional GT mask .npy to open at startup.")
    parser.add_argument("--model", type=Path, default=None, help="Optional model checkpoint to open at startup.")
    parser.add_argument(
        "--thrombus-params",
        type=Path,
        default=None,
        help="Thrombus-jelolt kuszobok (JSON; lasd thrombus_candidate.ThrombusParams).",
    )
    parser.add_argument(
        "--version", action="store_true", help="Build-info kiirasa (forras-hash, build ideje) es kilepes."
    )
    parser.add_argument(
        "--verify-case",
        type=Path,
        default=None,
        help="Fej nelkuli atadas-ellenorzes egy esetmappara (a mappat csak olvassa; ideiglenes masolaton dolgozik).",
    )
    parser.add_argument(
        "--no-roundtrip",
        action="store_true",
        help="--verify-case: a mentes/visszatoltes korkoros ellenorzes kihagyasa.",
    )
    parser.add_argument(
        "--selftest",
        action="store_true",
        help="Fejnelkuli onteszt (review-perzisztencia + reviewed-only export) a --image eset MASOLATAN.",
    )
    return parser.parse_args()


def main() -> int:
    for _stream in (sys.stdout, sys.stderr):  # konzol-kodolasi hiba ne torje meg a programot
        try:
            if _stream is not None:
                _stream.reconfigure(errors="replace")
        except Exception:
            pass
    args = parse_args()
    if args.version:
        import json as _json

        base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
        info = base / "build_info.json"
        print(
            info.read_text(encoding="utf-8")
            if info.exists()
            else _json.dumps({"build_info": "nincs (forrasbol futtatva)"})
        )
        return 0
    if args.verify_case is not None:
        import os
        import json as _json

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        os.environ.setdefault("QT_QPA_FONTDIR", os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "Fonts"))
        if args.model is None and getattr(sys, "frozen", False):
            cand = Path(sys.executable).resolve().parent.parent / "model" / "best_model.pt"
            args.model = cand if cand.exists() else None
        app = QApplication(sys.argv)
        import label_maker_verify

        res = label_maker_verify.run(
            sys.modules[__name__], args.verify_case, args.model, roundtrip=not args.no_roundtrip
        )
        print("VERIFY_JSON " + _json.dumps(res, default=str))
        return 0 if res.get("ok") else 1
    if args.selftest:
        import os

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        os.environ.setdefault(
            "QT_QPA_FONTDIR", os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "Fonts")
        )  # offscreen: valodi (Windows) betutipus -> a elrendezes-tesztek reálisak
        if args.image is None:
            print("--selftest: --image <image.npy> kell", file=sys.stderr)
            return 2
        app = QApplication(sys.argv)
        import label_maker_selftest

        return 0 if label_maker_selftest.run(sys.modules[__name__], args.image, args.model) else 1
    app = QApplication(sys.argv)
    if args.model is None and getattr(
        sys, "frozen", False
    ):  # kiadas: <release>/app/LabelMaker.exe -> <release>/model/best_model.pt (relativ)
        cand = Path(sys.executable).resolve().parent.parent / "model" / "best_model.pt"
        if cand.exists():
            args.model = cand
    window = LabelMakerWindow()
    if args.thrombus_params is not None:
        try:
            window.thrombus_params = TC.ThrombusParams.from_json(args.thrombus_params)
        except Exception as exc:
            window._error("Thrombus-paraméterek", str(exc))

    if args.image is not None:
        try:
            window.open_image_path(args.image, args.gt)
        except Exception as exc:
            window._error("Startup load failed", str(exc))

    if args.model is not None:
        window.prediction_adapter.load(args.model)
        window._set_model_label(args.model)

    if window.volume is not None and args.model is not None:
        window.run_prediction(silent=False)
        window.refresh()

    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
