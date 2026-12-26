"""Chế độ luyện viết: chọn chữ -> xem chữ gốc -> viết trước webcam -> chấm điểm % giống."""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageDraw
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (
    QComboBox, QDialog, QGridLayout, QGroupBox, QHBoxLayout, QLabel,
    QPushButton, QScrollArea, QVBoxLayout, QWidget,
)

from config import MODES
from dip_features import run_dip_pipeline
from make_dataset import get_chars

# Sai số tính bằng pixel trên ảnh chuẩn hóa 64x64
FREE_PX = 1.5    # lệch trong khoảng này được trọn điểm
MAX_PX = 6.0     # lệch từ đây trở lên không được điểm
PASS_SCORE = {"kanji_n5": 75}   # kanji nhiều nét dễ trùng nhau nên chấm chặt hơn
DEFAULT_PASS = 70


def _closeness(src: np.ndarray, dst: np.ndarray) -> float:
    """Trung bình độ gần (0..1) từ mỗi điểm xương của src tới xương của dst."""
    dist = cv2.distanceTransform(cv2.bitwise_not(dst), cv2.DIST_L2, 5)
    d = dist[src > 0]
    return float(np.clip((MAX_PX - d) / (MAX_PX - FREE_PX), 0, 1).mean())


def similarity_score(user_norm: np.ndarray, tmpl_norm: np.ndarray) -> float:
    """% giống nhau giữa hai ảnh đã chuẩn hóa (0..100)."""
    u = cv2.ximgproc.thinning(user_norm)
    t = cv2.ximgproc.thinning(tmpl_norm)
    if not u.any() or not t.any():
        return 0.0
    precision = _closeness(u, t)   # thấp khi vẽ thừa / lệch
    recall = _closeness(t, u)      # thấp khi vẽ thiếu
    if precision + recall == 0:
        return 0.0
    return 100.0 * 2 * precision * recall / (precision + recall)


def _pixmap(img: np.ndarray, w: int, h: int) -> QPixmap:
    rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB if img.ndim == 2 else cv2.COLOR_BGR2RGB)
    ih, iw = rgb.shape[:2]
    qimg = QImage(rgb.data, iw, ih, 3 * iw, QImage.Format_RGB888).copy()
    return QPixmap.fromImage(qimg).scaled(w, h, Qt.KeepAspectRatio, Qt.SmoothTransformation)


def _button(text: str, slot) -> QPushButton:
    b = QPushButton(text)
    b.setAutoDefault(False)
    b.clicked.connect(lambda _=False: slot())
    return b


class PracticeDialog(QDialog):
    """Dùng chung CameraWorker của cửa sổ chính (webcam chỉ mở được một lần)."""

    def __init__(self, cam, comparator, snapshot_fn, mode: str, parent=None) -> None:
        super().__init__(parent)
        self.cam = cam
        self.comparator = comparator
        self.snapshot_fn = snapshot_fn
        self.chars = ""
        self.char = None
        self.best: dict[str, float] = {}
        self.char_buttons: dict[str, QPushButton] = {}

        self.setWindowTitle("Luyện viết chữ Nhật")
        self.resize(1040, 760)
        self._build_ui()

        self.cam.frame_ready.connect(self._on_frame)
        self.cam.recognition_requested.connect(self._score)   # nắm tay = chấm điểm
        self.cam.ok_confirmed.connect(self._next_char)        # dấu OK = chữ tiếp theo
        self.cam.clear_requested.connect(self._retry)         # 🤙 = viết lại

        i = self.mode_cb.findData(mode)
        self.mode_cb.setCurrentIndex(max(i, 0))
        self._load_chars()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        top = QHBoxLayout()

        # Trái: webcam
        cam_box = QGroupBox("Bạn viết")
        cl = QVBoxLayout(cam_box)
        self.video_lbl = QLabel("Đang chờ webcam...")
        self.video_lbl.setFixedSize(560, 420)
        self.video_lbl.setAlignment(Qt.AlignCenter)
        self.video_lbl.setStyleSheet("background:#111; color:#aaa;")
        cl.addWidget(self.video_lbl)
        top.addWidget(cam_box)

        # Phải: chữ gốc
        ref_box = QGroupBox("Chữ gốc")
        rl = QVBoxLayout(ref_box)
        self.ref_lbl = QLabel()
        self.ref_lbl.setFixedSize(360, 360)
        self.ref_lbl.setAlignment(Qt.AlignCenter)
        self.ref_lbl.setStyleSheet("background:#111;")
        rl.addWidget(self.ref_lbl, alignment=Qt.AlignCenter)
        self.score_lbl = QLabel()
        self.score_lbl.setAlignment(Qt.AlignCenter)
        self.score_lbl.setWordWrap(True)
        self.score_lbl.setStyleSheet("font-size:22px; font-weight:bold;")
        rl.addWidget(self.score_lbl)
        top.addWidget(ref_box)
        root.addLayout(top)

        # Nút điều khiển
        ctrl = QHBoxLayout()
        self.mode_cb = QComboBox()
        for key, meta in MODES.items():
            self.mode_cb.addItem(meta["label"], userData=key)
        self.mode_cb.currentIndexChanged.connect(lambda _: self._load_chars())
        ctrl.addWidget(self.mode_cb)
        for text, slot in (
            ("Chấm điểm (nắm tay)", self._score),
            ("Undo", lambda: self.cam.canvas.undo()),
            ("Viết lại", self._retry),
            ("Chữ tiếp (OK)", self._next_char),
        ):
            ctrl.addWidget(_button(text, slot))
        root.addLayout(ctrl)

        # Bảng chọn chữ
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        root.addWidget(self.scroll)

    def _load_chars(self) -> None:
        self.chars = get_chars(self.mode_cb.currentData())
        holder = QWidget()
        grid = QGridLayout(holder)
        grid.setSpacing(4)
        self.char_buttons = {}
        for i, ch in enumerate(self.chars):
            b = _button(ch, lambda c=ch: self._select(c))
            b.setMinimumSize(48, 40)
            self.char_buttons[ch] = b
            grid.addWidget(b, i // 15, i % 15)
            self._paint_button(ch)
        self.scroll.setWidget(holder)
        self._select(self.chars[0])

    def _pass_score(self) -> int:
        return PASS_SCORE.get(self.mode_cb.currentData(), DEFAULT_PASS)

    def _paint_button(self, ch: str) -> None:
        color = ""
        if ch in self.best:
            color = "background:#bbf7d0;" if self.best[ch] >= self._pass_score() else "background:#fde68a;"
        border = "border:3px solid #2563eb;" if ch == self.char else "border:1px solid #C9D9EB;"
        self.char_buttons[ch].setStyleSheet(f"font-size:20px; {color} {border}")

    def _select(self, ch: str) -> None:
        old, self.char = self.char, ch
        for c in (old, ch):
            if c in self.char_buttons:
                self._paint_button(c)

        img = Image.new("L", (256, 256), 0)
        ImageDraw.Draw(img).text((128, 128), ch, fill=255, font=self.comparator._font, anchor="mm")
        self.ref_lbl.setPixmap(_pixmap(np.array(img), 360, 360))
        self._retry()

    def _retry(self) -> None:
        self.cam.canvas.clear()
        self.cam.reset_tracking()
        best = f" (cao nhất: {self.best[self.char]:.0f}%)" if self.char in self.best else ""
        self.score_lbl.setText(f"Hãy viết chữ {self.char}{best}")

    def _next_char(self) -> None:
        i = self.chars.find(self.char)
        self._select(self.chars[(i + 1) % len(self.chars)])

    def _score(self) -> None:
        snap = self.snapshot_fn()
        if snap is None:
            self.score_lbl.setText("Bảng vẽ đang trống.")
            return

        user = run_dip_pipeline(snap).normalized
        res = self.comparator.compare(user, self.char)
        score = similarity_score(user, res.template_img)

        self.best[self.char] = max(score, self.best.get(self.char, 0.0))
        self._paint_button(self.char)
        verdict = "Đạt 🎉" if score >= self._pass_score() else "Thử lại nhé"
        self.score_lbl.setText(
            f"Giống {score:.0f}% — {verdict}\nXanh lá: trùng • Đỏ: thừa • Xanh dương: thiếu"
        )
        overlay = cv2.resize(res.overlay_bgr, (360, 360), interpolation=cv2.INTER_NEAREST)
        self.ref_lbl.setPixmap(_pixmap(overlay, 360, 360))

    def _on_frame(self, img, state: str, fps: float, count: int) -> None:
        self.video_lbl.setPixmap(_pixmap(img, 560, 420))

    def done(self, result: int) -> None:
        self.cam.frame_ready.disconnect(self._on_frame)
        self.cam.recognition_requested.disconnect(self._score)
        self.cam.ok_confirmed.disconnect(self._next_char)
        self.cam.clear_requested.disconnect(self._retry)
        super().done(result)
