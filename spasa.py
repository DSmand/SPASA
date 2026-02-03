#!/usr/bin/env python3
"""
spatial_sound_tool.py — Main GUI application.

Run:
    pip install PyQt5 numpy scipy matplotlib
    python spatial_sound_tool.py

The app provides:
  • A 2-D floor-plan canvas where you place rooms (rectangles)
  • Click-to-draw a sound-source path across rooms
  • Per-room material selection (standard + experimental)
  • Parametric controls: room size, ceiling height, source speed, air conditions
  • Optional external impulse-response import with mix control
  • One-click render + WAV export
"""

import sys, os, math, json
import numpy as np

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QSlider, QComboBox, QFileDialog, QSizePolicy,
    QGroupBox, QGridLayout, QSpinBox, QDoubleSpinBox, QScrollArea,
    QFrame, QTabWidget, QMessageBox, QProgressDialog
)
from PyQt5.QtGui   import QPainter, QPen, QColor, QBrush, QFont, QPixmap, QImage
from PyQt5.QtCore  import Qt, QRect, QPoint, QTimer, pyqtSignal, QThread

# ---------------------------------------------------------------------------
# Bring in our engine & export
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from acoustics_engine import SpatialProcessor, Room, MATERIALS, FREQ_BANDS
from wav_export        import export_wav


# ---------------------------------------------------------------------------
# COLOUR PALETTE
# ---------------------------------------------------------------------------
DARK_BG      = QColor(28, 30, 35)
CARD_BG      = QColor(38, 41, 48)
CARD_BORDER  = QColor(55, 58, 66)
ACCENT       = QColor(80, 180, 220)
ACCENT_DIM   = QColor(60, 130, 165)
TEXT_MAIN    = QColor(230, 232, 237)
TEXT_DIM     = QColor(140, 145, 155)
WARN_COLOR   = QColor(230, 160, 60)
OK_COLOR     = QColor(80, 200, 140)
DANGER       = QColor(220, 80, 80)

# Room colours (cycled)
ROOM_PALETTE = [
    QColor(60,100,140,100), QColor(100,60,140,100),
    QColor(60,140,100,100), QColor(140,120,60,100),
    QColor(140,60,100,100), QColor(80,140,140,100),
]

# Material category tags
EXPERIMENTAL_MATERIALS = {"grass","foliage","flesh","water_surface","soil_earth","snow","bark_wood","rubber"}


# ---------------------------------------------------------------------------
# WORKER THREAD  – keeps GUI responsive during heavy processing
# ---------------------------------------------------------------------------
class ProcessWorker(QThread):
    progress = pyqtSignal(float)
    finished = pyqtSignal(object)   # numpy array
    error    = pyqtSignal(str)

    def __init__(self, processor: SpatialProcessor):
        super().__init__()
        self.processor = processor

    def run(self):
        try:
            result = self.processor.process(progress_callback=lambda p: self.progress.emit(p))
            self.finished.emit(result)
        except Exception as e:
            self.error.emit(str(e))


# ---------------------------------------------------------------------------
# FLOOR-PLAN CANVAS  – interactive 2-D editor
# ---------------------------------------------------------------------------
class FloorPlanCanvas(QWidget):
    """
    Modes:
      'select'   – default, click room to select
      'add_room' – drag to create a new room rectangle
      'draw_path'– click waypoints; double-click or press Enter to finish
      'move_room'– drag selected room
    """
    room_changed = pyqtSignal()   # any structural change

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(700, 500)
        self.setFocusPolicy(Qt.StrongFocus)

        self.rooms            = []     # list of Room
        self.path_points      = []     # list of (x,y) in world coords
        self.selected_room    = None   # Room or None
        self.mode             = 'select'

        # Drag state
        self._drag_start      = None
        self._drag_rect_start = None
        self._dragging_room   = None

        # View transform: world → pixel
        self.origin_x         = 30.0   # pixel offset
        self.origin_y         = 30.0
        self.scale            = 40.0   # pixels per metre

    # -- coordinate helpers -------------------------------------------------
    def world_to_px(self, wx, wy):
        return (self.origin_x + wx*self.scale, self.origin_y + wy*self.scale)

    def px_to_world(self, px, py):
        return ((px - self.origin_x)/self.scale, (py - self.origin_y)/self.scale)

    # -- mode setters -------------------------------------------------------
    def set_mode(self, mode):
        self.mode = mode
        if mode == 'draw_path':
            self.path_points = []
        self.update()

    def finish_path(self):
        """Called when user presses Enter or the Finish button."""
        if len(self.path_points) >= 2:
            self.mode = 'select'
            self.room_changed.emit()
        self.update()

    def clear_path(self):
        self.path_points = []
        self.mode = 'select'
        self.update()
        self.room_changed.emit()

    def delete_selected_room(self):
        if self.selected_room and self.selected_room in self.rooms:
            self.rooms.remove(self.selected_room)
            self.selected_room = None
            self.update()
            self.room_changed.emit()

    # -- mouse events -------------------------------------------------------
    def mousePressEvent(self, e):
        px, py = e.x(), e.y()
        wx, wy = self.px_to_world(px, py)

        if self.mode == 'add_room':
            self._drag_rect_start = (wx, wy)

        elif self.mode == 'draw_path':
            self.path_points.append((wx, wy))
            self.update()

        elif self.mode in ('select', 'move_room'):
            # Check click on existing room
            hit = None
            for r in reversed(self.rooms):
                if r.contains(wx, wy):
                    hit = r
                    break
            self.selected_room = hit
            if hit and self.mode == 'move_room':
                self._dragging_room   = hit
                self._drag_start      = (wx - hit.x, wy - hit.y)
            self.update()
            self.room_changed.emit()   # notify panel of new selection

    def mouseMoveEvent(self, e):
        if self.mode == 'add_room' and self._drag_rect_start:
            self.update()   # rubber-band
        elif self._dragging_room and self._drag_start:
            wx, wy = self.px_to_world(e.x(), e.y())
            self._dragging_room.x = wx - self._drag_start[0]
            self._dragging_room.y = wy - self._drag_start[1]
            self.update()

    def mouseReleaseEvent(self, e):
        if self.mode == 'add_room' and self._drag_rect_start:
            wx, wy = self.px_to_world(e.x(), e.y())
            sx, sy = self._drag_rect_start
            x1, y1 = min(sx, wx), min(sy, wy)
            x2, y2 = max(sx, wx), max(sy, wy)
            w, h   = x2-x1, y2-y1
            if w > 0.5 and h > 0.5:   # minimum 0.5 m
                room = Room(x1, y1, w, h, depth_3d=3.0, material="concrete",
                            name=f"Room {len(self.rooms)+1}")
                self.rooms.append(room)
                self.selected_room = room
                self.room_changed.emit()
            self._drag_rect_start = None
            self.update()

        if self._dragging_room:
            self._dragging_room = None
            self._drag_start    = None
            self.room_changed.emit()

    def mouseDoubleClickEvent(self, e):
        if self.mode == 'draw_path':
            self.finish_path()

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_Return or e.key() == Qt.Key_Enter:
            if self.mode == 'draw_path':
                self.finish_path()
        elif e.key() == Qt.Key_Delete or e.key() == Qt.Key_Backspace:
            if self.mode == 'select':
                self.delete_selected_room()
        super().keyPressEvent(e)

    # -- painting -----------------------------------------------------------
    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)

        # Background
        p.fillRect(self.rect(), DARK_BG)

        # Grid
        p.setPen(QPen(QColor(50,53,60), 1))
        step_px = self.scale   # 1 metre grid
        x = self.origin_x % step_px
        while x < self.width():
            p.drawLine(int(x), 0, int(x), self.height())
            x += step_px
        y = self.origin_y % step_px
        while y < self.height():
            p.drawLine(0, int(y), self.width(), int(y))
            y += step_px

        # Axis labels (metres)
        p.setFont(QFont("Monospace", 8))
        p.setPen(TEXT_DIM)
        for m in range(0, 30):
            px_x = self.origin_x + m * self.scale
            if 0 < px_x < self.width():
                p.drawText(int(px_x)+2, int(self.origin_y)-4, str(m))
            px_y = self.origin_y + m * self.scale
            if 0 < px_y < self.height():
                p.drawText(int(self.origin_x)-18, int(px_y)+4, str(m))

        # Rooms
        for i, room in enumerate(self.rooms):
            col = ROOM_PALETTE[i % len(ROOM_PALETTE)]
            x1, y1 = self.world_to_px(room.x, room.y)
            x2, y2 = self.world_to_px(room.x + room.width, room.y + room.height)
            rect   = QRect(int(x1), int(y1), int(x2-x1), int(y2-y1))

            # Fill
            p.fillRect(rect, col)

            # Border
            is_sel = (room is self.selected_room)
            pen_col = ACCENT if is_sel else CARD_BORDER
            p.setPen(QPen(pen_col, 2.5 if is_sel else 1.5))
            p.drawRect(rect)

            # Label
            p.setFont(QFont("Sans", 9, QFont.Bold))
            p.setPen(TEXT_MAIN)
            p.drawText(rect.adjusted(4,4,-4,-4), Qt.AlignTop | Qt.AlignLeft, room.name)
            p.setFont(QFont("Sans", 7))
            p.setPen(TEXT_DIM)
            mat_label = room.material
            if room.material in EXPERIMENTAL_MATERIALS:
                mat_label += " ★"
            info = f"{room.width:.1f}×{room.height:.1f}×{room.depth_3d:.1f} m  |  {mat_label}"
            p.drawText(rect.adjusted(4,16,-4,-4), Qt.AlignTop | Qt.AlignLeft, info)

        # Rubber-band for room creation
        if self.mode == 'add_room' and self._drag_rect_start:
            # (drawn on next mouseMoveEvent repaint – handled via update())
            pass

        # Path
        if len(self.path_points) >= 1:
            pts_px = [self.world_to_px(x, y) for x,y in self.path_points]

            # Line segments
            if len(pts_px) >= 2:
                p.setPen(QPen(ACCENT, 2.5, Qt.SolidLine))
                for i in range(len(pts_px)-1):
                    p.drawLine(int(pts_px[i][0]), int(pts_px[i][1]),
                               int(pts_px[i+1][0]), int(pts_px[i+1][1]))

            # Waypoint dots + arrows
            for i, (px, py) in enumerate(pts_px):
                if i == 0:
                    col = OK_COLOR
                    size = 10
                elif i == len(pts_px)-1 and self.mode != 'draw_path':
                    col = DANGER
                    size = 10
                else:
                    col = ACCENT
                    size = 7
                p.setPen(QPen(Qt.black, 1.5))
                p.setBrush(QBrush(col))
                p.drawEllipse(int(px - size/2), int(py - size/2), size, size)

                # Index label
                p.setFont(QFont("Sans", 7, QFont.Bold))
                p.setPen(TEXT_MAIN)
                p.drawText(int(px + size/2 + 3), int(py - 2), str(i+1))

            # Drawing-mode cursor hint
            if self.mode == 'draw_path':
                p.setFont(QFont("Sans", 9))
                p.setPen(WARN_COLOR)
                p.drawText(10, self.height()-15,
                           "Drawing path — click to add waypoints, Enter or dbl-click to finish")

        # Mode hint (top-right)
        hints = {
            'add_room':  'Drag to draw a room',
            'move_room': 'Drag a room to move it',
            'draw_path': 'Click waypoints — Enter to finish',
            'select':    'Select / Delete rooms',
        }
        p.setFont(QFont("Sans", 8, QFont.Bold))
        p.setPen(ACCENT)
        p.drawText(self.width()-180, 18, hints.get(self.mode, ''))

        p.end()


# ---------------------------------------------------------------------------
# SIDE-PANEL  – controls for the selected room
# ---------------------------------------------------------------------------
class RoomPanel(QWidget):
    changed = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._room = None
        self._building = False
        self._build_ui()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8,8,8,8)
        layout.setSpacing(6)

        # Material combo
        layout.addWidget(self._label("Material"))
        self.mat_combo = QComboBox()
        self.mat_combo.setStyleSheet(COMBO_STYLE)
        for key in MATERIALS:
            label = key
            if key in EXPERIMENTAL_MATERIALS:
                label += "  ★ experimental"
            self.mat_combo.addItem(label, key)
        self.mat_combo.currentIndexChanged.connect(self._on_change)
        layout.addWidget(self.mat_combo)

        # Dimensions
        layout.addWidget(self._label("Width (m)"))
        self.width_spin = self._make_dspin(0.5, 50, 0.5, 5.0)
        layout.addWidget(self.width_spin)

        layout.addWidget(self._label("Depth (m)"))
        self.depth_spin = self._make_dspin(0.5, 50, 0.5, 4.0)
        layout.addWidget(self.depth_spin)

        layout.addWidget(self._label("Ceiling Height (m)"))
        self.ceil_spin = self._make_dspin(1.5, 20, 0.25, 3.0)
        layout.addWidget(self.ceil_spin)

        layout.addStretch()

    def _label(self, txt):
        l = QLabel(txt)
        l.setStyleSheet(f"color: {TEXT_DIM.name()}; font-size: 11px;")
        return l

    def _make_dspin(self, lo, hi, step, val):
        s = QDoubleSpinBox()
        s.setRange(lo, hi)
        s.setSingleStep(step)
        s.setValue(val)
        s.setDecimals(2)
        s.setStyleSheet(SPIN_STYLE)
        s.valueChanged.connect(self._on_change)
        return s

    def set_room(self, room):
        self._room     = room
        self._building = True
        if room:
            # Find material index
            keys = list(MATERIALS.keys())
            idx  = keys.index(room.material) if room.material in keys else 0
            self.mat_combo.setCurrentIndex(idx)
            self.width_spin.setValue(room.width)
            self.depth_spin.setValue(room.height)
            self.ceil_spin.setValue(room.depth_3d)
            # Re-enable all widgets
            for w in (self.mat_combo, self.width_spin, self.depth_spin, self.ceil_spin):
                w.setEnabled(True)
        else:
            # Nothing selected — disable controls so edits can't fire into the void
            for w in (self.mat_combo, self.width_spin, self.depth_spin, self.ceil_spin):
                w.setEnabled(False)
        self._building = False

    def _on_change(self):
        if self._building or self._room is None:
            return
        keys = list(MATERIALS.keys())
        self._room.material  = keys[self.mat_combo.currentIndex()]
        self._room.width     = self.width_spin.value()
        self._room.height    = self.depth_spin.value()
        self._room.depth_3d  = self.ceil_spin.value()
        self.changed.emit()


# ---------------------------------------------------------------------------
# SHARED STYLESHEETS
# ---------------------------------------------------------------------------
COMBO_STYLE = """
    QComboBox {
        background: #222528; color: #e6e8ed;
        border: 1px solid #373a42; border-radius: 4px;
        padding: 4px 8px; font-size: 12px;
    }
    QComboBox:hover { border-color: #50bce8; }
    QComboBox::drop-down { border: none; }
    QComboBox QAbstractItemView {
        background: #1e2023; color: #e6e8ed;
        border: 1px solid #50bce8; selection-background-color: #2a4a5e;
    }
"""
SPIN_STYLE = """
    QDoubleSpinBox, QSpinBox {
        background: #222528; color: #e6e8ed;
        border: 1px solid #373a42; border-radius: 4px;
        padding: 3px 6px; font-size: 12px;
    }
    QDoubleSpinBox:hover, QSpinBox:hover { border-color: #50bce8; }
    QDoubleSpinBox::up-button, QSpinBox::up-button,
    QDoubleSpinBox::down-button, QSpinBox::down-button {
        background: #2a2d33; border: none; width: 16px;
    }
"""
BTN_STYLE_PRIMARY = """
    QPushButton {
        background: #50bce8; color: #111;
        border: none; border-radius: 5px;
        padding: 7px 16px; font-size: 12px; font-weight: bold;
    }
    QPushButton:hover  { background: #6ccce8; }
    QPushButton:pressed{ background: #3ca8d0; }
    QPushButton:disabled{ background: #3a3d44; color: #666; }
"""
BTN_STYLE_SECONDARY = """
    QPushButton {
        background: #2a2d33; color: #e6e8ed;
        border: 1px solid #373a42; border-radius: 5px;
        padding: 6px 14px; font-size: 11px;
    }
    QPushButton:hover  { border-color: #50bce8; color: #50bce8; }
    QPushButton:pressed{ background: #222528; }
"""
BTN_STYLE_DANGER = """
    QPushButton {
        background: #3a2525; color: #dc5050;
        border: 1px solid #5a3535; border-radius: 5px;
        padding: 6px 14px; font-size: 11px;
    }
    QPushButton:hover  { background: #4a2a2a; border-color: #dc5050; }
"""
SLIDER_STYLE = """
    QSlider::groove:h {
        height: 4px; background: #2a2d33; border-radius: 2px;
    }
    QSlider::handle:h {
        background: #50bce8; width: 14px; margin: -5px 0;
        border-radius: 7px;
    }
    QSlider::sub-page:h { background: #3a6a80; border-radius: 2px; }
"""
GROUP_STYLE = """
    QGroupBox {
        background: #262941; border: 1px solid #373a42;
        border-radius: 6px; margin-top: 12px;
        font-size: 12px; font-weight: bold; color: #8c919b;
    }
    QGroupBox::title { subcontrol-origin: margin; padding: 0 6px; top: -6px; }
"""


# ---------------------------------------------------------------------------
# MAIN WINDOW
# ---------------------------------------------------------------------------
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.processor = SpatialProcessor()
        self.output_audio = None
        self.setWindowTitle("SPASA - patial Sound Tool")
        self.setMinimumSize(1200, 780)
        self.setStyleSheet(f"QMainWindow {{ background: {DARK_BG.name()}; }}")

        self._build_ui()
        self._connect_signals()

    # -- UI construction ----------------------------------------------------
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        top_layout = QVBoxLayout(central)
        top_layout.setContentsMargins(0,0,0,0)
        top_layout.setSpacing(0)

        # ── Title bar ─────────────────────────────────────────────────────
        title_bar = QWidget()
        title_bar.setStyleSheet(f"background: {CARD_BG.name()}; border-bottom: 1px solid {CARD_BORDER.name()};")
        title_bar.setFixedHeight(48)
        tb_layout = QHBoxLayout(title_bar)
        tb_layout.setContentsMargins(16,0,16,0)

        title_lbl = QLabel("◆ SPASA - SPATIAL SOUND TOOL")
        title_lbl.setStyleSheet(f"color: {ACCENT.name()}; font-size: 15px; font-weight: bold; letter-spacing: 2px;")
        tb_layout.addWidget(title_lbl)

        ver_lbl = QLabel("v 0.1 — Parametric Spatial Audio Research")
        ver_lbl.setStyleSheet(f"color: {TEXT_DIM.name()}; font-size: 10px;")
        tb_layout.addWidget(ver_lbl, stretch=1)

        # File ops
        for txt, slot in [("New", self.new_project), ("Open", self.open_project), ("Save", self.save_project)]:
            btn = QPushButton(txt)
            btn.setStyleSheet(BTN_STYLE_SECONDARY)
            btn.clicked.connect(slot)
            tb_layout.addWidget(btn)

        top_layout.addWidget(title_bar)

        # ── Body: left toolbar | canvas | right panel ─────────────────────
        body = QWidget()
        body_layout = QHBoxLayout(body)
        body_layout.setContentsMargins(0,0,0,0)
        body_layout.setSpacing(0)

        # --- Left toolbar --------------------------------------------------
        left_tb = QWidget()
        left_tb.setFixedWidth(195)
        left_tb.setStyleSheet(f"background: {CARD_BG.name()}; border-right: 1px solid {CARD_BORDER.name()};")
        left_layout = QVBoxLayout(left_tb)
        left_layout.setContentsMargins(10,12,10,12)
        left_layout.setSpacing(4)

        # Section: Editing tools
        left_layout.addWidget(self._section_label("EDITING TOOLS"))

        self.btn_add_room = QPushButton("＋ Add Room")
        self.btn_add_room.setStyleSheet(BTN_STYLE_PRIMARY)
        self.btn_add_room.setCheckable(True)
        self.btn_add_room.clicked.connect(self._toggle_add_room)
        left_layout.addWidget(self.btn_add_room)

        self.btn_move_room = QPushButton("⤢  Move Room")
        self.btn_move_room.setStyleSheet(BTN_STYLE_SECONDARY)
        self.btn_move_room.setCheckable(True)
        self.btn_move_room.clicked.connect(self._toggle_move_room)
        left_layout.addWidget(self.btn_move_room)

        self.btn_del_room = QPushButton("✕  Delete Selected")
        self.btn_del_room.setStyleSheet(BTN_STYLE_DANGER)
        self.btn_del_room.clicked.connect(self._delete_room)
        left_layout.addWidget(self.btn_del_room)

        left_layout.addSpacing(8)
        left_layout.addWidget(self._section_label("PATH"))

        self.btn_draw_path = QPushButton("✎  Draw Path")
        self.btn_draw_path.setStyleSheet(BTN_STYLE_PRIMARY)
        self.btn_draw_path.setCheckable(True)
        self.btn_draw_path.clicked.connect(self._toggle_draw_path)
        left_layout.addWidget(self.btn_draw_path)

        self.btn_finish_path = QPushButton("✓  Finish Path")
        self.btn_finish_path.setStyleSheet(BTN_STYLE_SECONDARY)
        self.btn_finish_path.setEnabled(False)
        self.btn_finish_path.clicked.connect(self._finish_path)
        left_layout.addWidget(self.btn_finish_path)

        self.btn_clear_path = QPushButton("⟳  Clear Path")
        self.btn_clear_path.setStyleSheet(BTN_STYLE_SECONDARY)
        self.btn_clear_path.clicked.connect(self._clear_path)
        left_layout.addWidget(self.btn_clear_path)

        # --- Source audio --------------------------------------------------
        left_layout.addSpacing(10)
        left_layout.addWidget(self._section_label("SOURCE AUDIO"))

        self.btn_load_src = QPushButton("📂  Load Source WAV")
        self.btn_load_src.setStyleSheet(BTN_STYLE_SECONDARY)
        self.btn_load_src.clicked.connect(self._load_source)
        left_layout.addWidget(self.btn_load_src)

        self.src_label = QLabel("No file loaded")
        self.src_label.setStyleSheet(f"color: {TEXT_DIM.name()}; font-size: 10px;")
        self.src_label.setWordWrap(True)
        left_layout.addWidget(self.src_label)

        # --- Impulse Response ----------------------------------------------
        left_layout.addSpacing(10)
        left_layout.addWidget(self._section_label("IMPULSE RESPONSE"))

        self.btn_load_ir = QPushButton("📂  Load IR WAV")
        self.btn_load_ir.setStyleSheet(BTN_STYLE_SECONDARY)
        self.btn_load_ir.clicked.connect(self._load_ir)
        left_layout.addWidget(self.btn_load_ir)

        self.ir_label = QLabel("No IR loaded")
        self.ir_label.setStyleSheet(f"color: {TEXT_DIM.name()}; font-size: 10px;")
        self.ir_label.setWordWrap(True)
        left_layout.addWidget(self.ir_label)

        self.chk_use_ir = QPushButton("☐  Use External IR")
        self.chk_use_ir.setStyleSheet(BTN_STYLE_SECONDARY)
        self.chk_use_ir.setCheckable(True)
        self.chk_use_ir.clicked.connect(self._toggle_ir)
        left_layout.addWidget(self.chk_use_ir)

        left_layout.addWidget(self._label_small("IR Mix (synth ↔ ext)"))
        self.ir_mix_slider = QSlider(Qt.Horizontal)
        self.ir_mix_slider.setRange(0, 100)
        self.ir_mix_slider.setValue(50)
        self.ir_mix_slider.setStyleSheet(SLIDER_STYLE)
        self.ir_mix_slider.valueChanged.connect(self._update_ir_mix)
        left_layout.addWidget(self.ir_mix_slider)

        left_layout.addStretch()
        body_layout.addWidget(left_tb)

        # --- Canvas --------------------------------------------------------
        self.canvas = FloorPlanCanvas()
        body_layout.addWidget(self.canvas, stretch=1)

        # --- Right panel ---------------------------------------------------
        right_panel = QWidget()
        right_panel.setFixedWidth(240)
        right_panel.setStyleSheet(f"background: {CARD_BG.name()}; border-left: 1px solid {CARD_BORDER.name()};")
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(10,12,10,12)
        right_layout.setSpacing(4)

        # Room properties
        right_layout.addWidget(self._section_label("SELECTED ROOM"))
        self.room_panel = RoomPanel()
        right_layout.addWidget(self.room_panel)

        # Global params
        right_layout.addSpacing(8)
        right_layout.addWidget(self._section_label("GLOBAL PARAMS"))

        right_layout.addWidget(self._label_small("Source Speed (m/s)"))
        self.speed_spin = QDoubleSpinBox()
        self.speed_spin.setRange(0.1, 50.0)
        self.speed_spin.setSingleStep(0.5)
        self.speed_spin.setValue(2.0)
        self.speed_spin.setDecimals(2)
        self.speed_spin.setStyleSheet(SPIN_STYLE)
        right_layout.addWidget(self.speed_spin)

        right_layout.addWidget(self._label_small("Air Temperature (°C)"))
        self.temp_spin = QDoubleSpinBox()
        self.temp_spin.setRange(-30, 60)
        self.temp_spin.setSingleStep(1)
        self.temp_spin.setValue(20)
        self.temp_spin.setDecimals(1)
        self.temp_spin.setStyleSheet(SPIN_STYLE)
        right_layout.addWidget(self.temp_spin)

        right_layout.addWidget(self._label_small("Air Humidity (%)"))
        self.humid_spin = QDoubleSpinBox()
        self.humid_spin.setRange(5, 100)
        self.humid_spin.setSingleStep(5)
        self.humid_spin.setValue(50)
        self.humid_spin.setDecimals(0)
        self.humid_spin.setStyleSheet(SPIN_STYLE)
        right_layout.addWidget(self.humid_spin)

        right_layout.addWidget(self._label_small("Max Reflections"))
        self.refl_spin = QSpinBox()
        self.refl_spin.setRange(10, 300)
        self.refl_spin.setSingleStep(10)
        self.refl_spin.setValue(60)
        self.refl_spin.setStyleSheet(SPIN_STYLE)
        right_layout.addWidget(self.refl_spin)

        # Render & Export
        right_layout.addSpacing(16)
        right_layout.addWidget(self._section_label("RENDER & EXPORT"))

        self.btn_render = QPushButton("▶  Render")
        self.btn_render.setStyleSheet(BTN_STYLE_PRIMARY)
        self.btn_render.clicked.connect(self._render)
        right_layout.addWidget(self.btn_render)

        self.btn_export = QPushButton("💾  Export WAV")
        self.btn_export.setStyleSheet(BTN_STYLE_SECONDARY)
        self.btn_export.setEnabled(False)
        self.btn_export.clicked.connect(self._export)
        right_layout.addWidget(self.btn_export)

        self.render_status = QLabel("")
        self.render_status.setStyleSheet(f"color: {OK_COLOR.name()}; font-size: 10px; font-weight: bold;")
        self.render_status.setAlignment(Qt.AlignCenter)
        right_layout.addWidget(self.render_status)

        right_layout.addStretch()
        body_layout.addWidget(right_panel)

        top_layout.addWidget(body, stretch=1)

        # ── Bottom status bar ─────────────────────────────────────────────
        status_bar = QWidget()
        status_bar.setFixedHeight(28)
        status_bar.setStyleSheet(f"background: {CARD_BG.name()}; border-top: 1px solid {CARD_BORDER.name()};")
        sb_layout = QHBoxLayout(status_bar)
        sb_layout.setContentsMargins(16,0,16,0)
        self.status_lbl = QLabel("Ready")
        self.status_lbl.setStyleSheet(f"color: {TEXT_DIM.name()}; font-size: 10px;")
        sb_layout.addWidget(self.status_lbl)

        self.info_lbl = QLabel("")
        self.info_lbl.setStyleSheet(f"color: {TEXT_DIM.name()}; font-size: 10px;")
        self.info_lbl.setAlignment(Qt.AlignRight)
        sb_layout.addWidget(self.info_lbl, stretch=1)
        top_layout.addWidget(status_bar)

    # -- helpers ------------------------------------------------------------
    def _section_label(self, txt):
        l = QLabel(txt)
        l.setStyleSheet(f"color: {ACCENT_DIM.name()}; font-size: 10px; font-weight: bold; "
                        f"letter-spacing: 1px; margin-top: 4px; "
                        f"border-bottom: 1px solid {CARD_BORDER.name()}; padding-bottom: 3px;")
        return l

    def _label_small(self, txt):
        l = QLabel(txt)
        l.setStyleSheet(f"color: {TEXT_DIM.name()}; font-size: 10px; margin-top: 2px;")
        return l

    # -- signal connections -------------------------------------------------
    def _connect_signals(self):
        self.canvas.room_changed.connect(self._sync_from_canvas)
        self.room_panel.changed.connect(self._sync_to_canvas)

    # -- sync canvas ↔ processor --------------------------------------------
    def _sync_from_canvas(self):
        self.processor.rooms = self.canvas.rooms
        self.processor.path  = self.canvas.path_points
        # Always update room panel — pass None to clear it when nothing selected
        self.room_panel.set_room(self.canvas.selected_room)
        self._update_status()

    def _sync_to_canvas(self):
        self.canvas.update()
        self._update_status()

    def _update_status(self):
        n_rooms = len(self.canvas.rooms)
        n_pts   = len(self.canvas.path_points)
        has_src = self.processor.source_audio is not None
        self.status_lbl.setText(f"Rooms: {n_rooms}   |   Path points: {n_pts}   |   Source: {'loaded' if has_src else 'none'}")

    # -- toolbar button handlers --------------------------------------------
    def _deselect_all_tools(self):
        self.btn_add_room.setChecked(False)
        self.btn_move_room.setChecked(False)
        self.btn_draw_path.setChecked(False)
        self.btn_finish_path.setEnabled(False)
        self.canvas.set_mode('select')

    def _toggle_add_room(self, checked):
        if checked:
            self.btn_move_room.setChecked(False)
            self.btn_draw_path.setChecked(False)
            self.btn_finish_path.setEnabled(False)
            self.canvas.set_mode('add_room')
        else:
            self.canvas.set_mode('select')

    def _toggle_move_room(self, checked):
        if checked:
            self.btn_add_room.setChecked(False)
            self.btn_draw_path.setChecked(False)
            self.btn_finish_path.setEnabled(False)
            self.canvas.set_mode('move_room')
        else:
            self.canvas.set_mode('select')

    def _toggle_draw_path(self, checked):
        if checked:
            self.btn_add_room.setChecked(False)
            self.btn_move_room.setChecked(False)
            self.btn_finish_path.setEnabled(True)
            self.canvas.set_mode('draw_path')
        else:
            self.btn_finish_path.setEnabled(False)
            self.canvas.set_mode('select')

    def _finish_path(self):
        self.canvas.finish_path()
        self.btn_draw_path.setChecked(False)
        self.btn_finish_path.setEnabled(False)
        self._sync_from_canvas()

    def _clear_path(self):
        self.canvas.clear_path()
        self.btn_draw_path.setChecked(False)
        self.btn_finish_path.setEnabled(False)
        self._sync_from_canvas()

    def _delete_room(self):
        self.canvas.delete_selected_room()
        self._sync_from_canvas()

    # -- file I/O -----------------------------------------------------------
    def _load_source(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load Source Audio", "",
                                              "WAV Files (*.wav);;All Files (*)")
        if path:
            try:
                self.processor.load_audio(path)
                self.processor._source_path = path
                self.src_label.setText(os.path.basename(path))
                self.src_label.setStyleSheet(f"color: {OK_COLOR.name()}; font-size: 10px;")
                self._update_status()
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Could not load audio:\n{e}")

    def _load_ir(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load Impulse Response", "",
                                              "WAV Files (*.wav);;All Files (*)")
        if path:
            try:
                self.processor.load_impulse_response(path)
                self.processor._ir_path = path
                self.ir_label.setText(os.path.basename(path))
                self.ir_label.setStyleSheet(f"color: {OK_COLOR.name()}; font-size: 10px;")
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Could not load IR:\n{e}")

    def _toggle_ir(self, checked):
        self.processor.use_external_ir = checked
        self.chk_use_ir.setText("☑  Use External IR" if checked else "☐  Use External IR")

    def _update_ir_mix(self, val):
        self.processor.ir_mix = val / 100.0

    # -- project save / load ------------------------------------------------
    def new_project(self):
        self.canvas.rooms.clear()
        self.canvas.path_points.clear()
        self.canvas.selected_room = None
        self.processor = SpatialProcessor()
        self.output_audio = None
        self.btn_export.setEnabled(False)
        self.render_status.setText("")
        self.src_label.setText("No file loaded")
        self.src_label.setStyleSheet(f"color: {TEXT_DIM.name()}; font-size: 10px;")
        self.ir_label.setText("No IR loaded")
        self.ir_label.setStyleSheet(f"color: {TEXT_DIM.name()}; font-size: 10px;")
        self.canvas.update()
        self._update_status()

    def save_project(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save Project", "",
                                              "Spatial Sound Project (*.ssp);;All Files (*)")
        if path:
            self.processor.rooms = self.canvas.rooms
            self.processor.path  = self.canvas.path_points
            self.processor.speed = self.speed_spin.value()
            self.processor.air_temp    = self.temp_spin.value()
            self.processor.air_humidity = self.humid_spin.value()
            self.processor.max_reflections = self.refl_spin.value()
            self.processor.save_project(path)
            self.render_status.setText("Project saved.")
            self.render_status.setStyleSheet(f"color: {OK_COLOR.name()}; font-size: 10px; font-weight: bold;")

    def open_project(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open Project", "",
                                              "Spatial Sound Project (*.ssp);;All Files (*)")
        if path:
            try:
                self.processor.load_project(path)
                self.canvas.rooms       = self.processor.rooms
                self.canvas.path_points = self.processor.path
                self.speed_spin.setValue(self.processor.speed)
                self.temp_spin.setValue(self.processor.air_temp)
                self.humid_spin.setValue(self.processor.air_humidity)
                self.refl_spin.setValue(self.processor.max_reflections)
                self.canvas.update()
                self._update_status()
                self.render_status.setText("Project loaded.")
                self.render_status.setStyleSheet(f"color: {OK_COLOR.name()}; font-size: 10px; font-weight: bold;")
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Could not open project:\n{e}")

    # -- render & export ----------------------------------------------------
    def _render(self):
        # Validate
        if self.processor.source_audio is None:
            QMessageBox.warning(self, "No Source", "Please load a source WAV file first.")
            return
        if len(self.canvas.path_points) < 2:
            QMessageBox.warning(self, "No Path", "Please draw a path with at least 2 waypoints.")
            return

        # Sync params
        self.processor.rooms            = self.canvas.rooms
        self.processor.path             = self.canvas.path_points
        self.processor.speed            = self.speed_spin.value()
        self.processor.air_temp         = self.temp_spin.value()
        self.processor.air_humidity     = self.humid_spin.value()
        self.processor.max_reflections  = self.refl_spin.value()

        self.btn_render.setEnabled(False)
        self.render_status.setText("Rendering…")
        self.render_status.setStyleSheet(f"color: {WARN_COLOR.name()}; font-size: 10px; font-weight: bold;")

        # Progress dialog
        self.progress_dlg = QProgressDialog("Rendering spatial audio…", "Cancel", 0, 100, self)
        self.progress_dlg.setWindowModality(Qt.WindowModal)
        self.progress_dlg.setMinimumDuration(200)
        self.progress_dlg.show()

        self.worker = ProcessWorker(self.processor)
        self.worker.progress.connect(self._on_progress)
        self.worker.finished.connect(self._on_render_done)
        self.worker.error.connect(self._on_render_error)
        self.worker.start()

    def _on_progress(self, val):
        if hasattr(self, 'progress_dlg') and self.progress_dlg:
            self.progress_dlg.setValue(int(val * 100))

    def _on_render_done(self, result):
        self.output_audio = result
        self.progress_dlg.close()
        self.btn_render.setEnabled(True)
        self.btn_export.setEnabled(True)
        dur = len(result) / self.processor.sample_rate
        self.render_status.setText(f"✓ Rendered — {dur:.2f}s")
        self.render_status.setStyleSheet(f"color: {OK_COLOR.name()}; font-size: 10px; font-weight: bold;")

    def _on_render_error(self, msg):
        self.progress_dlg.close()
        self.btn_render.setEnabled(True)
        self.render_status.setText("✕ Error")
        self.render_status.setStyleSheet(f"color: {DANGER.name()}; font-size: 10px; font-weight: bold;")
        QMessageBox.critical(self, "Render Error", msg)

    def _export(self):
        if self.output_audio is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export WAV", "output.wav",
                                              "WAV Files (*.wav);;All Files (*)")
        if path:
            try:
                export_wav(self.output_audio, path, self.processor.sample_rate)
                self.render_status.setText(f"✓ Exported: {os.path.basename(path)}")
                self.render_status.setStyleSheet(f"color: {OK_COLOR.name()}; font-size: 10px; font-weight: bold;")
            except Exception as e:
                QMessageBox.critical(self, "Export Error", str(e))


# ---------------------------------------------------------------------------
# ENTRY POINT
# ---------------------------------------------------------------------------
def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()