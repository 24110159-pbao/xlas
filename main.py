
"""Giao diện chính PyQt5 3 cột & đa luồng (Camera thời gian thực + Xử lý DIP/SVM theo sự kiện)."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QFormLayout, QGridLayout,
    QGroupBox, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
    QMainWindow, QPushButton, QSlider, QTextEdit, QVBoxLayout, QWidget,QButtonGroup, QRadioButton,
)

from board import (
    DrawingCanvas, EMAFilter, FPSCounter, GestureState,
    HandTracker, WebcamCapture, blend_canvas_bitwise,
    draw_hand_landmarks,
)
from config import (
    DEFAULT_BRUSH_SIZE, MAX_BRUSH_SIZE, MAX_JUMP_PX, MIN_BRUSH_SIZE,
    MODES, STROKE_COLORS,
)
from dip_features import (
    CharacterComparator, DIPParams, JapaneseDictionary,
    extract_features, run_dip_pipeline,
)
from model import Prediction, SVMPredictor
from practice import PracticeDialog
from quiz import QuizDialog

def to_pixmap(img: np.ndarray, w: int, h: int) -> QPixmap:
    rgb = cv2.cvtColor(
        img, cv2.COLOR_GRAY2RGB if img.ndim == 2 else cv2.COLOR_BGR2RGB
    )
    ih, iw, ch = rgb.shape
    qimg = QImage(rgb.data, iw, ih, ch * iw, QImage.Format_RGB888).copy()
    return QPixmap.fromImage(qimg).scaled(
        w, h, Qt.KeepAspectRatio, Qt.SmoothTransformation
    )


# ==================== 1. CAMERA & VẼ ẢO ====================

class CameraWorker(QThread):
    frame_ready = pyqtSignal(np.ndarray, str, float, int)
    error_occurred = pyqtSignal(str)
    ok_confirmed = pyqtSignal()
    recognition_requested = pyqtSignal()
    clear_requested = pyqtSignal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._running = False
        self.canvas = DrawingCanvas()
        self.ema = EMAFilter()
        self._jumps = 0
        self._prev_state = GestureState.NO_HAND
        self.enable_eraser = True
        self._ok_since = None
        self._ok_fired = False
        self._clear_fired = False

    def _smooth(self, point):
        if self.ema.distance(*point) > MAX_JUMP_PX:
            self._jumps += 1
            if self._jumps < 3:          # nhiễu 1-2 frame: bỏ qua
                return None
            self.canvas.end_stroke()     # tay đã sang chỗ khác: nét mới
            self.ema.reset()
        self._jumps = 0
        return self.ema.update(*point)

    def stop(self) -> None:
        self._running = False
        self.wait(2000)

    def reset_tracking(self) -> None:
        self.ema.reset()
        self._prev_state = GestureState.NO_HAND
        self._ok_since = None
        self._ok_fired = False

    def run(self) -> None:
        self._running = True
        cam = WebcamCapture()
        fps_c = FPSCounter()
        tracker: Optional[HandTracker] = None

        try:
            cam.open()
            tracker = HandTracker(enable_eraser=self.enable_eraser)

            while self._running:
                ok, frame = cam.read()

                if not ok or frame is None:
                    self.error_occurred.emit(
                        "Không đọc được khung hình từ webcam."
                    )
                    break

                tracker.enable_eraser = self.enable_eraser
                hand = tracker.detect(frame)
                cursor = None

                state = hand.state if hand else GestureState.NO_HAND
                raw_state = hand.raw_state if hand else GestureState.NO_HAND

                if state == GestureState.CLEAR:
                    if not self._clear_fired:
                        self._clear_fired = True
                        self.clear_requested.emit()
                else:
                    self._clear_fired = False

                if (
                    state == GestureState.FIST
                    and self._prev_state != GestureState.FIST
                ):
                    self.recognition_requested.emit()

                if state != self._prev_state:
                    self.canvas.end_stroke()
                    if GestureState.ERASING in (state, self._prev_state):
                        self.ema.reset()

                if state in (
                    GestureState.NO_HAND, GestureState.STOP,
                    GestureState.OK, GestureState.FIST, GestureState.CLEAR,
                ):
                    self.ema.reset()
                    self.canvas.end_stroke()

                elif raw_state != state:
                    # Nhiễu hoặc mất tay thoáng qua: giữ nguyên nét và bộ lọc
                    pass

                elif state == GestureState.DRAWING:
                    cursor = self._smooth(hand.index_tip_px)
                    if cursor:
                        self.canvas.add_point(*cursor, "draw")

                elif state == GestureState.ERASING:
                    cursor = self._smooth(hand.thumb_tip_px)
                    if cursor:
                        self.canvas.add_point(*cursor, "erase")

                elif state == GestureState.MOVING:
                    cursor = self._smooth(hand.index_tip_px)

                self._prev_state = state

                if state == GestureState.OK:
                    if self._ok_since is None:
                        self._ok_since = time.monotonic()
                    elif (
                        not self._ok_fired
                        and time.monotonic() - self._ok_since >= 2
                    ):
                        self._ok_fired = True
                        self.ok_confirmed.emit()
                else:
                    self._ok_since = None
                    self._ok_fired = False

                blended = blend_canvas_bitwise(
                    frame, self.canvas.get_display_image(cursor, state)
                )
                if hand is not None and hand.landmarks_px:
                    draw_hand_landmarks(blended, hand)

                self.frame_ready.emit(
                    blended, state.value,
                    float(fps_c.tick()), int(self.canvas.stroke_count)
                )

        except (FileNotFoundError, RuntimeError) as exc:
            self.error_occurred.emit(str(exc))
        finally:
            if tracker is not None:
                tracker.close()
            cam.release()


# ==================== 2. XỬ LÝ DIP / SVM ====================

class ProcessingWorker(QThread):
    done = pyqtSignal(dict)
    error_occurred = pyqtSignal(str)

    def __init__(
        self,
        raw_img: np.ndarray,
        mode: str,
        params: DIPParams,
        predictor: SVMPredictor,
        dictionary: JapaneseDictionary,
        selected_char: Optional[str] = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.raw_img = raw_img.copy()
        self.mode = mode
        self.params = params
        self.predictor = predictor
        self.dictionary = dictionary
        self.selected_char = selected_char

    def run(self) -> None:
        try:
            dip = run_dip_pipeline(self.raw_img, self.params)
            feat = extract_features(dip.normalized, visualize=True)
            preds: List[Prediction] = []
            warning = ""

            try:
                preds = self.predictor.predict(
                    self.mode, feat.vector, top_k=100
                )
            except FileNotFoundError as exc:
                warning = str(exc)

            chosen = self.selected_char or (
                preds[0].char if preds else None
            )
            entry = self.dictionary.lookup(chosen) if chosen else None

            self.done.emit({
                "dip": dip,
                "feat": feat,
                "preds": preds,
                "chosen": chosen,
                "entry": entry,
                "warning": warning,
            })

        except Exception as exc:
            self.error_occurred.emit(str(exc))


# ==================== 3. DIP INSPECTOR ====================


# ==================== 3. DIP INSPECTOR ====================

class DIPInspector(QWidget):
    def __init__(self) -> None:
        super().__init__()

        root = QVBoxLayout(self)
        root.setContentsMargins(4, 4, 4, 4)
        root.setSpacing(8)

        # ===== 1. DIP INSPECTOR =====
        grid_box = QGroupBox(
            "DIP Inspector – Các bước xử lý ảnh & HOG"
        )

        grid = QGridLayout(grid_box)
        grid.setContentsMargins(10, 18, 10, 10)
        grid.setHorizontalSpacing(15)
        grid.setVerticalSpacing(5)

        self.img_labels: dict[str, QLabel] = {}

        items = [
            ("binary", "Otsu"),
            ("normalized", "Chuẩn hóa 64×64"),
            ("hog", "HOG Map"),
        ]

        for col, (key, title) in enumerate(items):

            # Ảnh
            lbl = QLabel()
            lbl.setFixedSize(124, 124)
            lbl.setAlignment(Qt.AlignCenter)
            lbl.setStyleSheet("""
                background-color: #111;
                border: 1px solid #444;
            """)

            # Chú thích
            cap = QLabel(title)
            cap.setAlignment(Qt.AlignHCenter | Qt.AlignTop)
            cap.setFixedHeight(25)
            cap.setStyleSheet("""
                font-size: 11px;
                color: black;
                padding-top: 3px;
            """)

            # Đưa ảnh và chú thích vào cùng một cột
            grid.addWidget(
                lbl, 0, col,
                alignment=Qt.AlignHCenter | Qt.AlignTop
            )

            grid.addWidget(
                cap, 1, col,
                alignment=Qt.AlignHCenter | Qt.AlignTop
            )

            self.img_labels[key] = lbl

        grid.setRowStretch(2, 1)

        # Giới hạn chiều cao khung DIP
        grid_box.setMaximumHeight(205)
        grid_box.setMinimumHeight(190)

        root.addWidget(grid_box, 0)

        # ===== 2. PROJECTION HISTOGRAM =====
        hist_box = QGroupBox(
            "Projection Histogram (Ngang / Dọc)"
        )

        hl = QVBoxLayout(hist_box)
        hl.setContentsMargins(8, 12, 8, 8)

        self.fig = Figure(
            figsize=(4.2, 3.5),
            facecolor="#FFFFFF"
        )

        self.plot_canvas = FigureCanvas(self.fig)

        self.ax_h = self.fig.add_subplot(1, 2, 1)
        self.ax_v = self.fig.add_subplot(1, 2, 2)

        hl.addWidget(self.plot_canvas)

        # Cho biểu đồ sử dụng toàn bộ không gian còn lại
        root.addWidget(hist_box, 1)

    def current_params(self) -> DIPParams:
        return DIPParams()

    def update_view(self, dip, feat) -> None:

        # Cập nhật ba ảnh xử lý
        for k, img in dip.steps().items():
            self.img_labels[k].setPixmap(
                to_pixmap(img, 124, 124)
            )

        self.img_labels["hog"].setPixmap(
            to_pixmap(feat.hog_image, 124, 124)
        )

        # Cập nhật biểu đồ
        for ax, title in (
            (self.ax_h, "Chiếu ngang"),
            (self.ax_v, "Chiếu dọc"),
        ):
            ax.clear()
            ax.set_facecolor("#F8FAFD")
            ax.set_title(
                title,
                color="#245B91",
                fontsize=10,
                fontweight="bold"
            )
            ax.tick_params(
                colors="#53677F",
                labelsize=8
            )

            for spine in ax.spines.values():
                spine.set_color("#DCE5F0")
        # Histogram ngang
        self.ax_h.barh(
            np.arange(len(feat.proj_h)),
            feat.proj_h,
            color="#34d399"
        )

        self.ax_h.invert_yaxis()

        # Histogram dọc
        self.ax_v.bar(
            np.arange(len(feat.proj_v)),
            feat.proj_v,
            color="#60a5fa"
        )

        self.fig.tight_layout(pad=1.0)
        self.plot_canvas.draw_idle()



# ==================== 4. MAIN WINDOW ====================

class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(
            "Ứng dụng học tiếng nhật cơ bản"
        )
        self.resize(1500, 840)

        self.predictor = SVMPredictor()
        self.comparator = CharacterComparator()
        self.dictionary = JapaneseDictionary()

        self.cached_raw: Optional[np.ndarray] = None
        self.last_preds: List[Prediction] = []
        self.proc_worker: Optional[ProcessingWorker] = None

        self.chosen: Optional[str] = None
        self.rec_mode: Optional[str] = None

        self._build_ui()

        self.cam = CameraWorker(parent=self)
        self.cam.frame_ready.connect(self._on_frame)
        self.cam.error_occurred.connect(
            lambda msg: self.warn_lbl.setText(f"[Lỗi] {msg}")
        )
        self.cam.ok_confirmed.connect(self._on_confirm)
        self.cam.recognition_requested.connect(self._on_recognize)
        self.cam.clear_requested.connect(self._on_clear)
        self.cam.start()

    def _open_practice(self) -> None:
        self._open_child(lambda: PracticeDialog(
            self.cam, self.comparator, self._snapshot,
            self.mode_cb.currentData(), self))

    def _open_quiz(self) -> None:
        self._open_child(lambda: QuizDialog(
            self.cam, self.comparator, self.predictor, self.dictionary,
            self._snapshot, self.mode_cb.currentData(), self))

    def _open_child(self, make_dialog) -> None:
        # Tạm ngắt để nắm tay / OK không kích hoạt form chính
        self.cam.recognition_requested.disconnect(self._on_recognize)
        self.cam.ok_confirmed.disconnect(self._on_confirm)
        self.cam.clear_requested.disconnect(self._on_clear)
        self._on_clear()
        try:
            dlg = make_dialog()
            self.hide()
            dlg.exec_()
            dlg.deleteLater()
        finally:
            self.cam.recognition_requested.connect(self._on_recognize)
            self.cam.ok_confirmed.connect(self._on_confirm)
            self.cam.clear_requested.connect(self._on_clear)
            self._on_clear()
            self.show()

    def _build_ui(self) -> None:
        central = QWidget()
        central.setStyleSheet("""
            /* Toàn bộ cửa sổ */
            QMainWindow, QWidget {
                background-color: #F4F7FB;
                color: #26364A;
                font-family: "Segoe UI";
                font-size: 10pt;
            }

            /* Tiêu đề nhóm */
            QGroupBox {
                background-color: #FFFFFF;
                border: 1px solid #DCE5F0;
                border-radius: 9px;
                margin-top: 13px;
                padding: 12px 7px 7px 7px;
                font-weight: bold;
                color: #245B91;
            }

            QGroupBox::title {
                subcontrol-origin: margin;
                left: 12px;
                padding: 0 5px;
                background-color: #F4F7FB;
            }

            /* Tiêu đề ứng dụng */
            QLabel {
                color: #26364A;
            }

            /* ComboBox */
            QComboBox {
                background-color: #FFFFFF;
                border: 1px solid #CBD8E8;
                border-radius: 5px;
                padding: 5px 8px;
                min-height: 23px;
            }

            QComboBox:hover {
                border: 1px solid #5595D6;
            }

            QComboBox QAbstractItemView {
                background-color: white;
                color: #26364A;
                selection-background-color: #DCEBFA;
                selection-color: #245B91;
            }

            /* Nút bấm */
            QPushButton {
                background-color: #E7EFF8;
                color: #245B91;
                border: 1px solid #C9D9EB;
                border-radius: 6px;
                padding: 6px 12px;
            }

            QPushButton:hover {
                background-color: #D6E7F8;
                border-color: #5595D6;
            }

            QPushButton:pressed {
                background-color: #BDD8F3;
            }

            /* Danh sách kết quả */
            QListWidget {
                background-color: #FFFFFF;
                border: 1px solid #D6E0EC;
                border-radius: 5px;
                padding: 3px;
                outline: none;
            }

            QListWidget::item {
                padding: 5px;
                border-radius: 3px;
            }

            QListWidget::item:selected {
                background-color: #DCEBFA;
                color: #245B91;
            }

            QListWidget::item:hover {
                background-color: #EEF5FC;
            }

            /* TextEdit */
            QTextEdit {
                background-color: #FFFFFF;
                color: #26364A;
                border: 1px solid #D6E0EC;
                border-radius: 5px;
                padding: 7px;
                selection-background-color: #BBD9F7;
            }

            /* Slider */
            QSlider::groove:horizontal {
                height: 5px;
                background: #DCE5F0;
                border-radius: 2px;
            }

            QSlider::handle:horizontal {
                background: #3978C5;
                width: 14px;
                margin: -5px 0;
                border-radius: 7px;
            }

            QSlider::handle:horizontal:hover {
                background: #245B91;
            }

            /* Checkbox và Radio */
            QCheckBox, QRadioButton {
                spacing: 6px;
                color: #34465C;
            }

            /* Scrollbar */
            QScrollBar:vertical {
                background: #F4F7FB;
                width: 10px;
                margin: 0;
            }

            QScrollBar::handle:vertical {
                background: #C4D3E4;
                border-radius: 5px;
                min-height: 25px;
            }

            QScrollBar::handle:vertical:hover {
                background: #8EADCE;
            }

            QScrollBar::add-line:vertical,
            QScrollBar::sub-line:vertical {
                height: 0px;
            }
        """)
        self.setCentralWidget(central)
        
        main_layout = QVBoxLayout(central)

        # Tiêu đề chung toàn màn hình
        title_lbl = QLabel("ỨNG DỤNG HỌC TIẾNG NHẬT CƠ BẢN")
        title_lbl.setAlignment(Qt.AlignCenter)
        title_lbl.setStyleSheet("""
            font-size: 26px;
            font-weight: bold;
            color: black;
            padding: 12px;
        """)

        main_layout.addWidget(title_lbl)

        # Khu vực giao diện 3 cột
        root = QHBoxLayout()
        main_layout.addLayout(root)

        # Cột trái
        left = QVBoxLayout()
        cam_box = QGroupBox("Webcam & Bảng vẽ ảo (Bitwise)")
        cl = QVBoxLayout(cam_box)

        self.video_lbl = QLabel("Đang mở webcam...")
        self.video_lbl.setFixedSize(480, 360)
        self.video_lbl.setAlignment(Qt.AlignCenter)
        self.video_lbl.setStyleSheet(
            "background:#111; border:1px solid #444; color:#aaa;"
        )
        cl.addWidget(self.video_lbl)

        info = QHBoxLayout()
        self.state_lbl = QLabel("NO HAND")
        self.fps_lbl = QLabel("FPS: 0.0")
        self.stroke_lbl = QLabel("Nét: 0")

        for w in (self.state_lbl, self.fps_lbl, self.stroke_lbl):
            info.addWidget(w)
        cl.addLayout(info)
        left.addWidget(cam_box)

        ctrl_box = QGroupBox("Điều khiển")
        fl = QFormLayout(ctrl_box)

        self.mode_cb = QComboBox()
        for k, meta in MODES.items():
            self.mode_cb.addItem(meta["label"], userData=k)

        self.color_cb = QComboBox()
        for name, bgr in STROKE_COLORS.items():
            self.color_cb.addItem(name, userData=bgr)

        self.color_cb.currentIndexChanged.connect(
            lambda: self.cam.canvas.set_color(
                self.color_cb.currentData()
            )
        )

        self.size_sl = QSlider(Qt.Horizontal)
        self.size_sl.setRange(MIN_BRUSH_SIZE, MAX_BRUSH_SIZE)
        self.size_sl.setValue(DEFAULT_BRUSH_SIZE)
        self.size_sl.valueChanged.connect(
            lambda v: self.cam.canvas.set_brush_size(v)
        )

        self.eraser_ck = QCheckBox("Bật tẩy (ngón cái)")
        self.eraser_ck.setChecked(True)
        self.eraser_ck.toggled.connect(
            lambda c: setattr(self.cam, "enable_eraser", c)
        )

        fl.addRow("Chế độ:", self.mode_cb)
        fl.addRow("Màu nét:", self.color_cb)
        fl.addRow("Độ dày:", self.size_sl)
        fl.addRow("", self.eraser_ck)

        # Chế độ viết
        self.table_mode_group = QButtonGroup(self)

        self.air_radio = QRadioButton("✋ Viết trên không")
        self.table_radio = QRadioButton("✏️ Viết trên bàn")

        self.air_radio.setChecked(True)

        self.table_mode_group.addButton(self.air_radio, 0)
        self.table_mode_group.addButton(self.table_radio, 1)

        mode_layout = QHBoxLayout()
        mode_layout.addWidget(self.air_radio)
        mode_layout.addWidget(self.table_radio)

        fl.addRow("Chế độ viết:", mode_layout)

        self.table_mode_group.idClicked.connect(
            self._on_writing_mode_changed
        )

        self.table_mode = False
        btns = QHBoxLayout()

        b_undo = QPushButton("Undo")
        b_undo.clicked.connect(lambda: self.cam.canvas.undo())

        b_clear = QPushButton("Clear")
        b_clear.clicked.connect(self._on_clear)

        b_rec = QPushButton("Nhận dạng")
        b_rec.setStyleSheet(
            "font-weight:bold; background:#2563eb; "
            "color:white; padding:6px;"
        )
        b_rec.clicked.connect(self._on_recognize)

        for b in (b_undo, b_clear, b_rec):
            btns.addWidget(b)

        fl.addRow(btns)

        b_practice = QPushButton("📝 Luyện viết")
        b_practice.clicked.connect(self._open_practice)
        fl.addRow(b_practice)

        b_quiz = QPushButton("🎯 Kiểm tra")
        b_quiz.clicked.connect(self._open_quiz)

        study = QHBoxLayout()
        study.addWidget(b_practice)
        study.addWidget(b_quiz)
        fl.addRow(study)

        left.addWidget(ctrl_box)

        member_box = QGroupBox("THÀNH VIÊN THỰC HIỆN")
        member_layout = QVBoxLayout(member_box)

        members = QLabel(
            "1. Nguyễn Lê Phi Bảo\n"
            "2. Bùi Quý Dương\n"
            "3. Trịnh Văn Phú Hào"
        )

        members.setAlignment(Qt.AlignCenter)
        members.setStyleSheet("""
            font-size: 14px;
            color: black;
            padding: 10px;
        """)

        member_layout.addWidget(members)
        left.addWidget(member_box)
        left.addStretch()

        # Cột giữa
        self.inspector = DIPInspector()

        # Cột phải
        right = QVBoxLayout()

        result_box = QGroupBox("Kết quả nhận dạng thống nhất")
        rl = QVBoxLayout(result_box)

        self.result_lbl = QLabel("Chưa nhận dạng")
        self.result_lbl.setAlignment(Qt.AlignCenter)
        self.result_lbl.setMinimumHeight(54)
        self.result_lbl.setStyleSheet("""
            font-size: 23px;
            font-weight: bold;
            background-color: #DDF3E8;
            color: #08764D;
            border: 1px solid #B9E5D0;
            border-radius: 8px;
            padding: 8px;
        """)
        rl.addWidget(self.result_lbl)

        self.cand_list = QListWidget()
        self.cand_list.setMaximumHeight(130)
        self.cand_list.itemClicked.connect(
            lambda it: self._run_proc(it.data(Qt.UserRole))
        )
        rl.addWidget(self.cand_list)

        right.addWidget(result_box)

        self.warn_lbl = QLabel("")
        self.warn_lbl.setWordWrap(True)
        self.warn_lbl.setStyleSheet(
            "color:#f59e0b; font-size:11px;"
        )
        right.addWidget(self.warn_lbl)

        dict_box = QGroupBox("Từ điển")
        dl = QVBoxLayout(dict_box)
        self.dict_box = QTextEdit()
        self.dict_box.setReadOnly(True)
        self.dict_box.setMinimumHeight(180)
        dl.addWidget(self.dict_box)
        right.addWidget(dict_box)

        # Văn bản đầu ra
        text_box = QGroupBox("Văn bản (giơ tay OK để ghi)")
        tl = QVBoxLayout(text_box)
        self.text_out = QTextEdit()
        self.text_out.setMaximumHeight(120)
        self.text_out.setStyleSheet("font-size:20px;")
        tl.addWidget(self.text_out)
        right.addWidget(text_box)

        root.addLayout(left, 3)
        root.addWidget(self.inspector, 4)
        root.addLayout(right, 3)

        root.setSpacing(10)

    # ==================== XỬ LÝ SỰ KIỆN ====================

    def _on_frame(
        self, img: np.ndarray, state: str, fps: float, count: int
    ) -> None:
        self.video_lbl.setPixmap(to_pixmap(img, 480, 360))
        self.state_lbl.setText(state)
        self.fps_lbl.setText(f"FPS: {fps:.1f}")
        self.stroke_lbl.setText(f"Nét: {count}")

    def _on_clear(self) -> None:
        self.cam.canvas.clear()
        self.cam.reset_tracking()
        self.cached_raw = None
        self.warn_lbl.setText("")
        self.chosen = None
        self.cand_list.clear()
        self.result_lbl.setText("Chưa nhận dạng")

    def _on_writing_mode_changed(self, mode_id: int) -> None:

        self.table_mode = mode_id == 1

        if self.table_mode:
            self.size_sl.setValue(DEFAULT_BRUSH_SIZE)
            self.warn_lbl.setText(
                "Đã chuyển sang chế độ viết trên bàn."
            )
        else:
            self.size_sl.setValue(DEFAULT_BRUSH_SIZE)
            self.warn_lbl.setText(
                "Đã chuyển sang chế độ viết trên không."
            )

        self._on_clear()

    def _snapshot(self) -> Optional[np.ndarray]:

        snap = self.cam.canvas.get_raw_snapshot()

        if snap is not None and self.table_mode:
            snap = cv2.flip(snap, 0)

        return snap

    def _on_recognize(self) -> None:
        snap = self._snapshot()

        if snap is None:
            self.warn_lbl.setText("Bảng vẽ đang trống.")
            return

        self.cached_raw = snap
        self.chosen = None
        self.rec_mode = self.mode_cb.currentData()
        self._run_proc(None)

    def _run_proc(self, chosen: Optional[str]) -> None:
        if (
            self.cached_raw is None
            or (self.proc_worker and self.proc_worker.isRunning())
        ):
            return

        self.proc_worker = ProcessingWorker(
            self.cached_raw,
            self.rec_mode,
            self.inspector.current_params(),
            self.predictor,
            self.dictionary,
            chosen,
            parent=self,
        )
        self.proc_worker.done.connect(self._on_result)
        self.proc_worker.error_occurred.connect(
            lambda m: self.warn_lbl.setText(f"[Lỗi] {m}")
        )
        self.proc_worker.start()

    def _on_result(self, res: dict) -> None:
        self.inspector.update_view(res["dip"], res["feat"])
        self.warn_lbl.setText(res["warning"])
        self.last_preds = res["preds"]

        self.chosen = res["chosen"]
        self.cand_list.clear()

        for p in res["preds"]:
            item = QListWidgetItem(
                f"{p.char}   {p.probability * 100:.1f}%"
            )
            item.setData(Qt.UserRole, p.char)
            self.cand_list.addItem(item)

            if p.char == self.chosen:
                self.cand_list.setCurrentItem(item)
                self.result_lbl.setText(
                    f"{p.char}  —  {p.probability * 100:.1f}%"
                )

        if not res["preds"]:
            self.result_lbl.setText("Không nhận dạng được")

        if res["entry"]:
            e = res["entry"]
            lines = [
                f"Ký tự: {e.char} ({e.category})",
                f"Romaji: {e.romaji}",
            ]

            if e.han_viet:
                lines.append(f"Hán Việt: {e.han_viet}")
            if e.meaning_vi:
                lines.append(f"Nghĩa: {e.meaning_vi}")
            if e.onyomi:
                lines.append(f"Onyomi: {e.onyomi}")
            if e.kunyomi:
                lines.append(f"Kunyomi: {e.kunyomi}")
            if e.strokes:
                lines.append(f"Số nét: {e.strokes}")
            if e.radical:
                lines.append(f"Bộ thủ: {e.radical}")
            if e.examples:
                lines.append("Ví dụ: " + " | ".join(e.examples))

            self.dict_box.setPlainText("\n".join(lines))
        else:
            self.dict_box.clear()

    # ==================== XÁC NHẬN & LƯU MẪU ====================

    def _on_confirm(self) -> None:
        snap = self._snapshot()

        if snap is None:
            return

        if (
            self.chosen is None
            or self.cached_raw is None
            or not np.array_equal(snap, self.cached_raw)
        ):
            self.warn_lbl.setText(
                "Hãy bấm Nhận dạng trước khi ra dấu OK."
            )
            return

        char = self.chosen
        self._save_sample(char)

        self.text_out.setPlainText(
            self.text_out.toPlainText() + char
        )

        self._on_clear()
        self.warn_lbl.setText(
            f"Đã ghi '{char}' và lưu mẫu để học."
        )

    def _save_sample(self, char: str) -> None:
        folder = Path(MODES[self.rec_mode]["dataset_dir"]) / char
        folder.mkdir(parents=True, exist_ok=True)

        ok, buf = cv2.imencode(".png", self.cached_raw)
        if ok:
            (folder / f"user_{time.time_ns()}.png").write_bytes(
                buf.tobytes()
            )

    # ==================== ĐÓNG ỨNG DỤNG ====================

    def closeEvent(self, event) -> None:
        self.cam.stop()

        if self.proc_worker and self.proc_worker.isRunning():
            self.proc_worker.wait(1500)

        super().closeEvent(event)


def main() -> None:
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()