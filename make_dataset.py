"""Sinh dữ liệu huấn luyện từ font tiếng Nhật (không cần ảnh ETL).

Đặt file này cạnh model.py, rồi chạy:
    python make_dataset.py --mode hiragana
    python model.py --mode hiragana
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from config import DICT_PATH, FONT_CANDIDATES, MODES

HIRAGANA = "あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわをん"
KATAKANA = "アイウエオカキクケコサシスセソタチツテトナニヌネノハヒフヘホマミムメモヤユヨラリルレロワヲン"
KANJI_N5 = (
    "一二三四五六七八九十百千万円日月火水木金土曜年時分半今先毎週間午前後"
    "上下左右中外東西南北人男女子父母友私名本学校生見聞読書話言語行来帰"
    "食飲買休出入立会車駅道店社国大小高安新古長多少白雨天気山川花魚電何"
)

WINDOWS_FONTS = [
    "msgothic.ttc", "msmincho.ttc", "meiryo.ttc", "YuGothR.ttc", "YuGothB.ttc",
    "yumin.ttf", "UDDigiKyokashoN-R.ttc", "BIZ-UDGothicR.ttc", "BIZ-UDMinchoM.ttc",
]


def get_chars(mode: str) -> str:
    if mode == "hiragana":
        return HIRAGANA
    if mode == "katakana":
        return KATAKANA
    # Kanji: ưu tiên các chữ có trong từ điển của bạn
    p = Path(DICT_PATH)
    if p.exists():
        keys = json.loads(p.read_text(encoding="utf-8")).keys()
        chars = "".join(k for k in keys if len(k) == 1 and "\u4e00" <= k <= "\u9fff")
        if chars:
            return chars
    return KANJI_N5


def has_glyph(font: ImageFont.FreeTypeFont, char: str) -> bool:
    """Loại font không có chữ Nhật (chỉ vẽ ra ô vuông hoặc để trống)."""
    mask = font.getmask(char)
    missing = font.getmask("\U0010FFFD")
    return mask.getbbox() is not None and (mask.size != missing.size or bytes(mask) != bytes(missing))


def find_fonts() -> list:
    paths = [Path(p) for p in FONT_CANDIDATES]
    paths += [Path("C:/Windows/Fonts") / n for n in WINDOWS_FONTS]
    local = Path(__file__).resolve().parent / "fonts"  # bỏ thêm font viết tay vào đây
    if local.is_dir():
        paths += [p for p in local.iterdir() if p.suffix.lower() in {".ttf", ".otf", ".ttc"}]

    fonts, seen = [], set()
    for p in paths:
        key = p.name.lower()
        if key in seen or not p.exists():
            continue
        font = ImageFont.truetype(str(p), size=190)
        if has_glyph(font, "あ") and has_glyph(font, "日"):
            fonts.append((p.name, font))
            seen.add(key)
    return fonts


def render(char: str, font: ImageFont.FreeTypeFont) -> np.ndarray:
    img = Image.new("L", (320, 320), 0)
    ImageDraw.Draw(img).text((160, 160), char, fill=255, font=font, anchor="mm")
    return np.array(img)


def distort(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Làm méo nét chữ cho giống viết tay: xoay, nghiêng, uốn cong, đổi độ dày."""
    h, w = img.shape
    mat = cv2.getRotationMatrix2D((w / 2, h / 2), float(rng.uniform(-10, 10)), float(rng.uniform(0.85, 1.05)))
    mat[0, 1] += float(rng.uniform(-0.15, 0.15))
    mat[0, 2] -= (mat[0, 1] * h) / 2
    out = cv2.warpAffine(img, mat, (w, h))

    # Elastic distortion
    dx, dy = (
        cv2.GaussianBlur(rng.uniform(-1, 1, (h, w)).astype(np.float32), (0, 0), 18) for _ in range(2)
    )
    amp = float(rng.uniform(3, 9))
    dx *= amp / (dx.std() + 1e-6)
    dy *= amp / (dy.std() + 1e-6)
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    out = cv2.remap(out, xs + dx, ys + dy, cv2.INTER_LINEAR)

    k = int(rng.choice([1, 3, 5, 7, 9, 11]))
    if k > 1:
        out = cv2.dilate(out, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["hiragana", "katakana", "kanji_n5", "all"], default="all")
    parser.add_argument("--samples", type=int, default=60, help="số ảnh mỗi ký tự")
    args = parser.parse_args()

    fonts = find_fonts()
    if not fonts:
        raise SystemExit("Không tìm thấy font tiếng Nhật. Tải Klee One và đặt vào thư mục 'fonts'.")
    print("Font dùng:", ", ".join(name for name, _ in fonts))

    rng = np.random.default_rng(42)
    modes = list(MODES) if args.mode == "all" else [args.mode]
    for mode in modes:
        root = Path(MODES[mode]["dataset_dir"])
        chars = get_chars(mode)
        for char in chars:
            usable = [f for _, f in fonts if has_glyph(f, char)]
            if not usable:
                print("Bỏ qua (không font nào có):", char)
                continue
            folder = root / char  # tên thư mục chính là nhãn
            folder.mkdir(parents=True, exist_ok=True)
            for i in range(args.samples):
                img = distort(render(char, usable[i % len(usable)]), rng)
                # cv2.imwrite lỗi với đường dẫn Unicode trên Windows nên dùng imencode
                ok, buf = cv2.imencode(".png", img)
                if ok:
                    (folder / f"syn_{i:03d}.png").write_bytes(buf.tobytes())
        print(f"{mode}: {len(chars)} ký tự x {args.samples} ảnh -> {root}")


if __name__ == "__main__":
    main()
