"""Bảng vẽ ảo: Webcam, đo FPS thực, MediaPipe 21 landmarks, EMA, cử chỉ và Bitwise canvas."""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from config import (
    BOARD_HEIGHT,
    BOARD_WIDTH,
    CAMERA_INDEX,
    DEFAULT_BRUSH_SIZE,
    EMA_SMOOTHING,
    ERASER_MULTIPLIER,
    HAND_MODEL_PATH,
    MAX_BRUSH_SIZE,
    MIN_BRUSH_SIZE,
    MIN_HAND_DETECTION_CONFIDENCE,
    MIN_HAND_PRESENCE_CONFIDENCE,
    MIN_POINT_DISTANCE_PX,
    MIN_TRACKING_CONFIDENCE,
    NUM_HANDS,
)

HAND_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)


class GestureState(str, Enum):
    OK = "OK"
    NO_HAND = "NO HAND"
    DRAWING = "DRAWING"
    MOVING = "MOVING"
    ERASING = "ERASING"
    STOP = "STOP"


class FPSCounter:
    """Đo FPS thực tế toàn vòng lặp bằng time.perf_counter()."""

    def __init__(self, smoothing: float = 0.9) -> None:
        self.smoothing = smoothing
        self._last: Optional[float] = None
        self._fps: float = 0.0

    def tick(self) -> float:
        now = time.perf_counter()
        if self._last is None:
            self._last = now
            return self._fps
        dt = max(now - self._last, 1e-6)
        self._last = now
        inst = 1.0 / dt
        self._fps = inst if self._fps == 0.0 else self.smoothing * self._fps + (1.0 - self.smoothing) * inst
        return self._fps


class EMAFilter:
    """Làm mượt tọa độ con trỏ bằng EMA, hỗ trợ reset() khi mất tay hoặc đổi cử chỉ. Công thức St =aSt-1 + (1-a)*Xt"""

    def __init__(self, smoothing: float = EMA_SMOOTHING) -> None:
        self.smoothing = smoothing
        self._sx: Optional[float] = None
        self._sy: Optional[float] = None

    def update(self, x: float, y: float) -> Tuple[int, int]:
        if self._sx is None or self._sy is None:
            self._sx, self._sy = float(x), float(y)
        else:
            a = self.smoothing
            self._sx = a * self._sx + (1.0 - a) * float(x)
            self._sy = a * self._sy + (1.0 - a) * float(y)
        return int(round(self._sx)), int(round(self._sy))

    def reset(self) -> None:
        self._sx = None
        self._sy = None


def fingers_up(landmarks: Sequence, handedness: str) -> List[bool]:
    """Kiểm tra ngón tay giơ [cái, trỏ, giữa, áp út, út] dựa trên vị trí landmarks."""
    res = [landmarks[4].x < landmarks[3].x if handedness == "Right" else landmarks[4].x > landmarks[3].x]
    for tip, pip in ((8, 5), (12, 9), (16, 13), (20, 17)):
        res.append(landmarks[tip].y < landmarks[pip].y)
    return res


def classify_gesture(fingers: Sequence[bool], enable_eraser: bool = True) -> GestureState:
    thumb_up, index_up, middle_up = bool(fingers[0]), bool(fingers[1]), bool(fingers[2])
    if index_up and not middle_up:
        return GestureState.DRAWING
    if index_up and middle_up:
        return GestureState.MOVING
    if enable_eraser and thumb_up and not index_up and not middle_up:
        return GestureState.ERASING
    return GestureState.STOP

def is_ok_sign(pts, fingers) -> bool:
    """Đầu ngón cái chạm đầu ngón trỏ, ba ngón còn lại giơ lên."""
    palm = math.dist(pts[0], pts[9])
    return math.dist(pts[4], pts[8]) < 0.35 * palm and all(fingers[2:5])

def _resize_cover(frame: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    h, w = frame.shape[:2]
    if w == target_w and h == target_h:
        return frame
    tr, sr = target_w / target_h, w / h
    if sr > tr:
        nw = int(round(h * tr))
        frame = frame[:, (w - nw) // 2 : (w - nw) // 2 + nw]
    elif sr < tr:
        nh = int(round(w / tr))
        frame = frame[(h - nh) // 2 : (h - nh) // 2 + nh, :]
    return cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_LINEAR)


class WebcamCapture:
    """Đọc webcam an toàn, lật gương và giữ đúng tỉ lệ khung hình."""

    def __init__(self, index: int = CAMERA_INDEX, width: int = BOARD_WIDTH, height: int = BOARD_HEIGHT) -> None:
        self.index = index
        self.width = width
        self.height = height
        self._cap: Optional[cv2.VideoCapture] = None

    def open(self) -> None:
        cap = cv2.VideoCapture(self.index)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Không thể mở webcam (index={self.index}).")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._cap = cap

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        if self._cap is None or not self._cap.isOpened():
            return False, None
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return False, None
        return True, _resize_cover(cv2.flip(frame, 1), self.width, self.height)

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


@dataclass
class HandResult:
    landmarks_px: List[Tuple[int, int]]
    state: GestureState
    index_tip_px: Tuple[int, int]
    thumb_tip_px: Tuple[int, int]


def draw_hand_landmarks(frame: np.ndarray, hand: HandResult) -> None:
    for s, e in HAND_CONNECTIONS:
        cv2.line(frame, hand.landmarks_px[s], hand.landmarks_px[e], (180, 180, 0), 1, cv2.LINE_AA)
    for pt in hand.landmarks_px:
        cv2.circle(frame, pt, 3, (0, 255, 255), -1)


class HandTracker:
    """MediaPipe Hand Landmarker (VIDEO mode) với timestamp tăng nghiêm ngặt."""

    def __init__(self, model_path: Path | str = HAND_MODEL_PATH, enable_eraser: bool = True) -> None:
        path = Path(model_path).resolve()
        if not path.exists():
            raise FileNotFoundError(f"Không tìm thấy model MediaPipe: {path}")
        self.enable_eraser = enable_eraser
        self._start = time.monotonic()
        self._last_ts = -1

        opts = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=NUM_HANDS,
            min_hand_detection_confidence=MIN_HAND_DETECTION_CONFIDENCE,
            min_hand_presence_confidence=MIN_HAND_PRESENCE_CONFIDENCE,
            min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
        )
        self._detector = vision.HandLandmarker.create_from_options(opts)

    def detect(self, frame_bgr: np.ndarray) -> Optional[HandResult]:
        if self._detector is None:
            return None
        ts = int((time.monotonic() - self._start) * 1000)
        if ts <= self._last_ts:
            ts = self._last_ts + 1
        self._last_ts = ts

        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        res = self._detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
        if not res.hand_landmarks:
            return None

        lms = res.hand_landmarks[0]
        handedness = res.handedness[0][0].category_name if (res.handedness and res.handedness[0]) else "Right"
        pts = [(int(np.clip(round(lm.x * (w - 1)), 0, w - 1)), int(np.clip(round(lm.y * (h - 1)), 0, h - 1))) for lm in lms]
        fingers = fingers_up(lms, handedness)
        if is_ok_sign(pts, fingers):
            state = GestureState.OK
        else:
            state = classify_gesture(fingers, enable_eraser=self.enable_eraser)
        return HandResult(landmarks_px=pts, state=state, index_tip_px=pts[8], thumb_tip_px=pts[4])

    def close(self) -> None:
        if self._detector is not None:
            self._detector.close()
            self._detector = None


@dataclass
class Stroke:
    kind: str  # "draw" | "erase"
    color_bgr: Tuple[int, int, int]
    thickness: int
    points: List[Tuple[int, int]] = field(default_factory=list)


def blend_canvas_bitwise(frame_bgr: np.ndarray, canvas_bgr: np.ndarray) -> np.ndarray:
    """Ghép bảng vẽ ảo lên ảnh webcam bằng phép toán OpenCV Bitwise."""
    gray = cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
    bg = cv2.bitwise_and(frame_bgr, frame_bgr, mask=cv2.bitwise_not(mask))
    fg = cv2.bitwise_and(canvas_bgr, canvas_bgr, mask=mask)
    return cv2.bitwise_or(bg, fg)


class DrawingCanvas:
    """Quản lý lịch sử nét vẽ (Undo/Clear), tách canvas hiển thị và ảnh gốc sạch (trắng/đen)."""

    def __init__(self, width: int = BOARD_WIDTH, height: int = BOARD_HEIGHT) -> None:
        self.width = width
        self.height = height
        self._brush = DEFAULT_BRUSH_SIZE
        self._color: Tuple[int, int, int] = (255, 255, 255)
        self._strokes: List[Stroke] = []
        self._active: Optional[Stroke] = None
        self._display = np.zeros((height, width, 3), dtype=np.uint8)
        self._raw = np.zeros((height, width, 3), dtype=np.uint8)
        self._lock = threading.Lock()

    @property
    def stroke_count(self) -> int:
        with self._lock:
            return len(self._strokes) + (1 if self._active else 0)

    def set_brush_size(self, size: int) -> None:
        with self._lock:
            self._brush = max(MIN_BRUSH_SIZE, min(MAX_BRUSH_SIZE, int(size)))

    def set_color(self, bgr: Tuple[int, int, int]) -> None:
        with self._lock:
            self._color = (int(bgr[0]), int(bgr[1]), int(bgr[2]))

    def _paint(self, s: Stroke, p1: Tuple[int, int], p2: Optional[Tuple[int, int]] = None) -> None:
        disp_c = s.color_bgr if s.kind == "draw" else (0, 0, 0)
        raw_c = (255, 255, 255) if s.kind == "draw" else (0, 0, 0)
        if p2 is None:
            r = max(1, s.thickness // 2)
            cv2.circle(self._display, p1, r, disp_c, -1, cv2.LINE_AA)
            cv2.circle(self._raw, p1, r, raw_c, -1, cv2.LINE_AA)
        else:
            cv2.line(self._display, p1, p2, disp_c, s.thickness, cv2.LINE_AA)
            cv2.line(self._raw, p1, p2, raw_c, s.thickness, cv2.LINE_AA)

    def _redraw(self) -> None:
        self._display.fill(0)
        self._raw.fill(0)
        for s in self._strokes:
            if not s.points:
                continue
            self._paint(s, s.points[0])
            for i in range(1, len(s.points)):
                self._paint(s, s.points[i - 1], s.points[i])

    def add_point(self, x: int, y: int, kind: str = "draw") -> None:
        pt = (max(0, min(self.width - 1, int(x))), max(0, min(self.height - 1, int(y))))
        with self._lock:
            if self._active is None or self._active.kind != kind:
                if self._active is not None:
                    self._strokes.append(self._active)
                thick = self._brush if kind == "draw" else self._brush * ERASER_MULTIPLIER
                self._active = Stroke(kind=kind, color_bgr=self._color, thickness=thick, points=[pt])
                self._paint(self._active, pt)
                return
            last = self._active.points[-1]
            if math.hypot(pt[0] - last[0], pt[1] - last[1]) < MIN_POINT_DISTANCE_PX:
                return
            self._active.points.append(pt)
            self._paint(self._active, last, pt)

    def end_stroke(self) -> None:
        with self._lock:
            if self._active is not None:
                self._strokes.append(self._active)
                self._active = None

    def undo(self) -> bool:
        with self._lock:
            if self._active is not None:
                self._active = None
            elif self._strokes:
                self._strokes.pop()
            else:
                return False
            self._redraw()
            return True

    def clear(self) -> None:
        with self._lock:
            self._active = None
            self._strokes.clear()
            self._display.fill(0)
            self._raw.fill(0)

    def get_raw_snapshot(self) -> Optional[np.ndarray]:
        with self._lock:
            return self._raw.copy() if np.any(self._raw > 0) else None

    def get_display_image(self, cursor: Optional[Tuple[int, int]] = None, state: Optional[GestureState] = None) -> np.ndarray:
        with self._lock:
            out = self._display.copy()
            brush = self._brush
        if cursor is not None and state in (GestureState.DRAWING, GestureState.MOVING, GestureState.ERASING):
            color = {GestureState.DRAWING: (0, 255, 0), GestureState.MOVING: (255, 140, 0), GestureState.ERASING: (0, 0, 255)}[state]
            radius = max(5, (brush * ERASER_MULTIPLIER if state == GestureState.ERASING else brush) // 2)
            cv2.circle(out, cursor, radius, color, 2, cv2.LINE_AA)
        return out
