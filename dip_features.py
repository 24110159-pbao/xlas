"""Xử lý ảnh số (DIP), trích xuất đặc trưng (HOG/Hu/Projection), đối chiếu Klee One và từ điển offline."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from config import DICT_PATH, FONT_CANDIDATES, NORMALIZED_SIZE


# ==================== 1. XỬ LÝ ẢNH SỐ (DIP PIPELINE) ====================

@dataclass
class DIPParams:
    min_contour_area: int = 15
    padding_ratio: float = 0.14
    output_size: int = NORMALIZED_SIZE

@dataclass
class DIPResult:
    gray: np.ndarray
    binary: np.ndarray
    union_contour: np.ndarray
    normalized: np.ndarray

    def steps(self) -> Dict[str, np.ndarray]:
        return {
            "gray": self.gray,
            "binary": self.binary,
            "union_contour": self.union_contour,
            "normalized": self.normalized,
        }


def _odd(n: int) -> int:
    val = max(1, int(n))
    return val if val % 2 == 1 else val + 1


def normalize_64x64(binary_img: np.ndarray, size: int = NORMALIZED_SIZE, padding_ratio: float = 0.14) -> np.ndarray:
    """Đưa về khung vuông size x size giữ tỉ lệ và căn trọng tâm bằng Image Moments."""
    ys, xs = np.where(binary_img > 0)
    if len(xs) == 0:
        return np.zeros((size, size), dtype=np.uint8)

    crop = binary_img[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    ch, cw = crop.shape[:2]
    usable = max(8, int(round(size * (1.0 - 2.0 * padding_ratio))))
    scale = usable / float(max(ch, cw))
    nw, nh = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))

    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
    canvas = np.zeros((size, size), dtype=np.uint8)
    canvas[(size - nh) // 2 : (size - nh) // 2 + nh, (size - nw) // 2 : (size - nw) // 2 + nw] = resized

    m = cv2.moments(canvas, binaryImage=True)
    if m["m00"] > 0:
        dx = (size / 2.0) - (m["m10"] / m["m00"])
        dy = (size / 2.0) - (m["m01"] / m["m00"])
        canvas = cv2.warpAffine(canvas, np.float32([[1, 0, dx], [0, 1, dy]]), (size, size), borderValue=0)

    _, out = cv2.threshold(canvas, 64, 255, cv2.THRESH_BINARY)
    return out

def run_dip_pipeline(image: np.ndarray, params: Optional[DIPParams] = None) -> DIPResult:
    """Grayscale -> Otsu -> Union Contour -> 64x64."""
    p = params or DIPParams()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()

    binary = np.zeros_like(gray) if np.max(gray) == np.min(gray) else cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )[1]

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid = [c for c in contours if cv2.contourArea(c) >= p.min_contour_area]
    vis = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)

    if valid:
        mask = np.zeros_like(binary)
        cv2.drawContours(mask, valid, -1, 255, cv2.FILLED)
        boxes = [cv2.boundingRect(c) for c in valid]

        for x, y, w, h in boxes:
            cv2.rectangle(vis, (x, y), (x+w, y+h), (255, 180, 0), 1)

        ux, uy = min(b[0] for b in boxes), min(b[1] for b in boxes)
        uw = max(b[0]+b[2] for b in boxes) - ux
        uh = max(b[1]+b[3] for b in boxes) - uy

        cv2.rectangle(vis, (ux, uy), (ux+uw, uy+uh), (0, 255, 0), 2)
        cleaned = cv2.bitwise_and(binary, mask)
        normalized = normalize_64x64(cleaned[uy:uy+uh, ux:ux+uw], p.output_size, p.padding_ratio)
    else:
        normalized = np.zeros((p.output_size, p.output_size), dtype=np.uint8)

    return DIPResult(gray, binary, vis, normalized)


# ==================== 2. TRÍCH XUẤT ĐẶC TRƯNG ====================

@dataclass
class FeatureResult:
    vector: np.ndarray
    hog_image: np.ndarray
    proj_h: np.ndarray
    proj_v: np.ndarray


_HOG_DESC = cv2.HOGDescriptor(
    _winSize=(64, 64),
    _blockSize=(16, 16),
    _blockStride=(8, 8),
    _cellSize=(8, 8),
    _nbins=9,
)


def _draw_hog_map(img: np.ndarray, cell_size: int = 8, nbins: int = 9) -> np.ndarray:
    """Vẽ bản đồ hướng gradient (HOG) theo từng cell bằng OpenCV + NumPy."""
    f = img.astype(np.float32)
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=1)
    mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    ang = ang % 180.0

    h, w = img.shape[:2]
    scale = 2
    canvas = np.zeros((h * scale, w * scale), dtype=np.float32)
    half = (cell_size * scale) * 0.45
    bin_width = 180.0 / nbins

    for cy in range(0, h, cell_size):
        for cx in range(0, w, cell_size):
            c_mag = mag[cy : cy + cell_size, cx : cx + cell_size]
            c_ang = ang[cy : cy + cell_size, cx : cx + cell_size]
            hist, _ = np.histogram(c_ang, bins=nbins, range=(0.0, 180.0), weights=c_mag)
            center_x = (cx + cell_size / 2.0) * scale
            center_y = (cy + cell_size / 2.0) * scale
            for b in range(nbins):
                strength = float(hist[b])
                if strength <= 0:
                    continue
                rad = np.deg2rad((b + 0.5) * bin_width + 90.0)
                dx = np.cos(rad) * half
                dy = np.sin(rad) * half
                p1 = (int(round(center_x - dx)), int(round(center_y - dy)))
                p2 = (int(round(center_x + dx)), int(round(center_y + dy)))
                cv2.line(canvas, p1, p2, strength, 1, cv2.LINE_AA)

    max_v = float(canvas.max())
    vis = (canvas / max_v * 255.0).astype(np.uint8) if max_v > 0 else np.zeros_like(canvas, dtype=np.uint8)
    return cv2.resize(vis, (w, h), interpolation=cv2.INTER_AREA)


def extract_features(normalized_img: np.ndarray, visualize: bool = True) -> FeatureResult:
    """Kết hợp HOG OpenCV (1764) + Hu Moments (7) + Projection Histogram (64+64) = 1899 chiều."""
    img = normalized_img if normalized_img.ndim == 2 else cv2.cvtColor(normalized_img, cv2.COLOR_BGR2GRAY)
    hog_input = img if img.shape == (64, 64) else cv2.resize(img, (64, 64), interpolation=cv2.INTER_AREA)

    hog_vec = _HOG_DESC.compute(hog_input).flatten().astype(np.float32)
    hog_u8 = _draw_hog_map(hog_input) if visualize else np.zeros_like(hog_input, dtype=np.uint8)

    hu_raw = cv2.HuMoments(cv2.moments(img, binaryImage=True)).flatten()
    hu_vec = np.array(
        [-np.sign(v) * np.log10(abs(v) + 1e-12) if v != 0 else 0.0 for v in hu_raw],
        dtype=np.float32,
    )

    bin_f = (img > 0).astype(np.float32)
    proj_h, proj_v = bin_f.mean(axis=1), bin_f.mean(axis=0)
    vector = np.concatenate([hog_vec, hu_vec, proj_h, proj_v]).astype(np.float32)
    return FeatureResult(vector=vector, hog_image=hog_u8, proj_h=proj_h, proj_v=proj_v)


# ==================== 3. ĐỐI CHIẾU CHỮ CHUẨN (KLEE ONE) ====================

@dataclass
class ComparisonResult:
    char: str
    font_name: str
    template_img: np.ndarray
    and_img: np.ndarray
    xor_img: np.ndarray
    overlay_bgr: np.ndarray
    iou: float


class CharacterComparator:
    """Render chữ chuẩn bằng Pillow (ưu tiên Klee One) và đối chiếu Bitwise AND/XOR + IoU."""

    def __init__(self, size: int = NORMALIZED_SIZE) -> None:
        self.size = size
        font_path = next((p for p in FONT_CANDIDATES if Path(p).exists()), None)
        self.font_name = font_path.name if font_path else "Default"
        self._font = ImageFont.truetype(str(font_path), size=190) if font_path else ImageFont.load_default()

    def render_standard(self, char: str) -> np.ndarray:
        sz = 256
        pil_img = Image.new("L", (sz, sz), color=0)
        draw = ImageDraw.Draw(pil_img)
        bbox = draw.textbbox((0, 0), char, font=self._font)
        x = (sz - (bbox[2] - bbox[0])) // 2 - bbox[0]
        y = (sz - (bbox[3] - bbox[1])) // 2 - bbox[1]
        draw.text((x, y), char, fill=255, font=self._font)
        _, binary = cv2.threshold(np.array(pil_img, dtype=np.uint8), 64, 255, cv2.THRESH_BINARY)
        return normalize_64x64(binary, size=self.size)

    def compare(self, user_normalized: np.ndarray, char: str) -> ComparisonResult:
        user_bin = np.where(user_normalized > 0, 255, 0).astype(np.uint8)
        tmpl_bin = self.render_standard(char)
        and_img = cv2.bitwise_and(user_bin, tmpl_bin)
        xor_img = cv2.bitwise_xor(user_bin, tmpl_bin)
        union_area = int(np.count_nonzero(cv2.bitwise_or(user_bin, tmpl_bin)))
        iou = float(np.count_nonzero(and_img) / union_area) if union_area > 0 else 0.0

        overlay = np.zeros((self.size, self.size, 3), dtype=np.uint8)
        overlay[cv2.bitwise_and(tmpl_bin, cv2.bitwise_not(user_bin)) > 0] = (255, 140, 0)  # Thiếu (xanh dương)
        overlay[cv2.bitwise_and(user_bin, cv2.bitwise_not(tmpl_bin)) > 0] = (0, 0, 255)      # Thừa (đỏ)
        overlay[and_img > 0] = (0, 255, 0)                                                   # Trùng (xanh lá)
        return ComparisonResult(char, self.font_name, tmpl_bin, and_img, xor_img, overlay, iou)


# ==================== 4. TỪ ĐIỂN OFFLINE ====================

@dataclass
class DictEntry:
    char: str
    category: str = ""
    romaji: str = ""
    han_viet: str = ""
    meaning_vi: str = ""
    onyomi: str = ""
    kunyomi: str = ""
    strokes: int = 0
    radical: str = ""
    examples: List[str] = field(default_factory=list)


class JapaneseDictionary:
    def __init__(self, dict_path: Path | str = DICT_PATH) -> None:
        self._entries: Dict[str, DictEntry] = {}
        p = Path(dict_path)
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            for ch, info in data.items():
                self._entries[ch] = DictEntry(
                    char=ch,
                    category=str(info.get("category", "")),
                    romaji=str(info.get("romaji", "")),
                    han_viet=str(info.get("han_viet", "")),
                    meaning_vi=str(info.get("meaning_vi", "")),
                    onyomi=str(info.get("onyomi", "")),
                    kunyomi=str(info.get("kunyomi", "")),
                    strokes=int(info.get("strokes", 0)),
                    radical=str(info.get("radical", "")),
                    examples=list(info.get("examples", [])),
                )

    def __len__(self) -> int:
        return len(self._entries)

    def lookup(self, char: str) -> Optional[DictEntry]:
        return self._entries.get(char)
