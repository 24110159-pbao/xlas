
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
    QMainWindow, QPushButton, QSlider, QTextEdit, QVBoxLayout, QWidget,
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

                if state != self._prev_state:
                    self.canvas.end_stroke()
                    if GestureState.ERASING in (state, self._prev_state):
                        self.ema.reset()

                if state in (GestureState.NO_HAND, GestureState.STOP, GestureState.OK):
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
                        and time.monotonic() - self._ok_since >= 0.6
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
        comparator: CharacterComparator,
        dictionary: JapaneseDictionary,
        selected_char: Optional[str] = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.raw_img = raw_img.copy()
        self.mode = mode
        self.params = params
        self.predictor = predictor
        self.comparator = comparator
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
            cmp_res = (
                self.comparator.compare(dip.normalized, chosen)
                if chosen else None
            )
            entry = self.dictionary.lookup(chosen) if chosen else None

            self.done.emit({
                "dip": dip,
                "feat": feat,
                "preds": preds,
                "chosen": chosen,
                "cmp": cmp_res,
                "entry": entry,
                "warning": warning,
            })

        except Exception as exc:
            self.error_occurred.emit(str(exc))


# ==================== 3. DIP INSPECTOR ====================

class DIPInspector(QWidget):
    def __init__(self) -> None:
        super().__init__()
        root = QVBoxLayout(self)
        root.setContentsMargins(4, 4, 4, 4)

        grid_box = QGroupBox("DIP Inspector – Các bước xử lý ảnh & HOG")
        grid = QGridLayout(grid_box)
        self.img_labels: dict[str, QLabel] = {}

        items = [
            ("binary", "1. Otsu", 0, 0),
            ("normalized", "2. Chuẩn hóa 64×64", 0, 1),
            ("hog", "3. HOG Map", 0, 2),
        ]

        for key, title, r, c in items:
            cell = QVBoxLayout()
            lbl = QLabel()
            lbl.setFixedSize(124, 124)
            lbl.setAlignment(Qt.AlignCenter)
            lbl.setStyleSheet("background:#111; border:1px solid #444;")
            cap = QLabel(title)
            cap.setAlignment(Qt.AlignCenter)
            cap.setStyleSheet("font-size:11px;")
            cell.addWidget(lbl)
            cell.addWidget(cap)
            grid.addLayout(cell, r, c)
            self.img_labels[key] = lbl

        root.addWidget(grid_box)

        hist_box = QGroupBox("Projection Histogram (Ngang / Dọc)")
        hl = QVBoxLayout(hist_box)
        self.fig = Figure(figsize=(4.2, 1.8), facecolor="#1e1e1e")
        self.plot_canvas = FigureCanvas(self.fig)
        self.ax_h = self.fig.add_subplot(1, 2, 1)
        self.ax_v = self.fig.add_subplot(1, 2, 2)
        hl.addWidget(self.plot_canvas)
        root.addWidget(hist_box)


    def current_params(self) -> DIPParams:
        return DIPParams()

    def update_view(self, dip, feat) -> None:
        for k, img in dip.steps().items():
            self.img_labels[k].setPixmap(to_pixmap(img, 124, 124))

        self.img_labels["hog"].setPixmap(
            to_pixmap(feat.hog_image, 124, 124)
        )

        for ax, title in (
            (self.ax_h, "Chiếu ngang"),
            (self.ax_v, "Chiếu dọc"),
        ):
            ax.clear()
            ax.set_facecolor("#141414")
            ax.set_title(title, color="#ddd", fontsize=9)
            ax.tick_params(colors="#aaa", labelsize=7)

        self.ax_h.barh(
            np.arange(len(feat.proj_h)), feat.proj_h, color="#34d399"
        )
        self.ax_h.invert_yaxis()
        self.ax_v.bar(
            np.arange(len(feat.proj_v)), feat.proj_v, color="#60a5fa"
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
        self.cam.start()

    def _build_ui(self) -> None:
        central = QWidget()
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

        self.table_ck = QCheckBox("Viết trên bàn (lật canvas)")
        self.table_ck.toggled.connect(self._on_table_mode)
        fl.addRow("", self.table_ck)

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
        self.result_lbl.setStyleSheet(
            "font-size:22px; font-weight:bold; background:#064e3b; "
            "color:white; border-radius:6px;"
        )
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

        cmp_box = QGroupBox(
            "Đối chiếu chữ chuẩn (AND / XOR / Overlay & IoU)"
        )
        cml = QVBoxLayout(cmp_box)
        row = QHBoxLayout()

        self.tmpl_lbl = self._small_box("Chuẩn")
        self.and_lbl = self._small_box("AND")
        self.xor_lbl = self._small_box("XOR")
        self.ov_lbl = self._small_box("Overlay")

        for w in (
            self.tmpl_lbl, self.and_lbl,
            self.xor_lbl, self.ov_lbl,
        ):
            row.addWidget(w)

        cml.addLayout(row)

        self.iou_lbl = QLabel(
            "IoU: -- | Xanh lá: trùng • Đỏ: thừa • Xanh dương: thiếu"
        )
        self.iou_lbl.setStyleSheet("font-size:11px;")
        cml.addWidget(self.iou_lbl)
        right.addWidget(cmp_box)

        dict_box = QGroupBox("Từ điển offline (japanese_dict.json)")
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

    def _small_box(self, text: str) -> QLabel:
        l = QLabel(text)
        l.setFixedSize(94, 94)
        l.setAlignment(Qt.AlignCenter)
        l.setStyleSheet(
            "background:#111; border:1px solid #444; "
            "font-size:10px; color:#888;"
        )
        return l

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

    def _on_table_mode(self, on: bool) -> None:
        # Nét mảnh hơn để chữ nhỏ không bị dính
        self.size_sl.setValue(5 if on else DEFAULT_BRUSH_SIZE)
        self._on_clear()

    def _snapshot(self) -> Optional[np.ndarray]:
        snap = self.cam.canvas.get_raw_snapshot()
        if snap is not None and self.table_ck.isChecked():
            snap = cv2.flip(snap, 0)  # camera đối diện người viết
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
            self.comparator,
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

        if res["cmp"]:
            c = res["cmp"]
            self.tmpl_lbl.setPixmap(
                to_pixmap(c.template_img, 94, 94)
            )
            self.and_lbl.setPixmap(to_pixmap(c.and_img, 94, 94))
            self.xor_lbl.setPixmap(to_pixmap(c.xor_img, 94, 94))
            self.ov_lbl.setPixmap(
                to_pixmap(c.overlay_bgr, 94, 94)
            )
            self.iou_lbl.setText(
                f"Ký tự: {c.char} | IoU: {c.iou * 100:.1f}% "
                f"| Font: {c.font_name}"
            )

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