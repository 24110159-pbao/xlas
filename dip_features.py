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
    padding_ratio: float = 0.12
    output_size: int = NORMALIZED_SIZE

@dataclass
class DIPResult:
    binary: np.ndarray
    normalized: np.ndarray

    def steps(self):
        return {"binary": self.binary, "normalized": self.normalized}


def normalize_64x64(binary_img, size=NORMALIZED_SIZE, padding_ratio=0.12, stroke=4):
    ys, xs = np.where(binary_img > 0)
    if len(xs) == 0:
        return np.zeros((size, size), np.uint8)
    crop = binary_img[ys.min():ys.max()+1, xs.min():xs.max()+1]
    h, w = crop.shape
    s = size * (1 - 2 * padding_ratio) / max(h, w)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))

    k, S = 4, size * 4                      # xử lý ở 256x256 cho nét mượt
    r = cv2.resize(crop, (nw*k, nh*k), interpolation=cv2.INTER_LINEAR)
    _, r = cv2.threshold(r, 127, 255, cv2.THRESH_BINARY)
    canvas = np.zeros((S, S), np.uint8)
    y0, x0 = (S - nh*k) // 2, (S - nw*k) // 2
    canvas[y0:y0+nh*k, x0:x0+nw*k] = r

    sk = cv2.ximgproc.thinning(canvas)      # làm mảnh về xương
    sk = cv2.dilate(sk, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (stroke*k+1,)*2))

    m = cv2.moments(sk, binaryImage=True)   # căn trọng tâm, không để mất nét
    bx, by, bw, bh = cv2.boundingRect(sk)
    dx = float(np.clip(S/2 - m["m10"]/m["m00"], -bx, S-bx-bw))
    dy = float(np.clip(S/2 - m["m01"]/m["m00"], -by, S-by-bh))
    sk = cv2.warpAffine(sk, np.float32([[1, 0, dx], [0, 1, dy]]), (S, S))

    out = cv2.resize(sk, (size, size), interpolation=cv2.INTER_AREA)
    return cv2.threshold(out, 96, 255, cv2.THRESH_BINARY)[1]

def run_dip_pipeline(image, params=None):
    p = params or DIPParams()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    if gray.max() == gray.min():
        binary = np.zeros_like(gray)
    else:
        binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    return DIPResult(binary, normalize_64x64(binary, p.output_size, p.padding_ratio))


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
