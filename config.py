"""Cấu hình tập trung cho hệ thống bảng vẽ ảo viết và tra cứu ký tự tiếng Nhật."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"
FONT_DIR = BASE_DIR / "assets" / "fonts"
OUTPUT_DIR = BASE_DIR / "outputs"

# Model MediaPipe Hand Landmarker (giữ tại thư mục gốc để tương thích projectck.py)
HAND_MODEL_PATH = BASE_DIR / "models" / "hand_landmarker.task"
# Từ điển offline
DICT_PATH = DATA_DIR / "japanese_dict.json"

# Thứ tự ưu tiên font tiếng Nhật (ưu tiên Klee One theo đề cương)
FONT_CANDIDATES = [
    FONT_DIR / "KleeOne-Regular.ttf",
    FONT_DIR / "KleeOne-SemiBold.ttf",
    Path(r"C:\Windows\Fonts\KleeOne-Regular.ttf"),
    Path(r"C:\Windows\Fonts\yumin.ttf"),
    Path(r"C:\Windows\Fonts\NotoSerifJP-VF.ttf"),
    Path(r"C:\Windows\Fonts\meiryo.ttc"),
    Path(r"C:\Windows\Fonts\YuGothM.ttc"),
    Path(r"C:\Windows\Fonts\msgothic.ttc"),
]

# Ba chế độ nhận dạng độc lập
MODES = {
    "hiragana": {
        "label": "Hiragana (46)",
        "model_path": MODEL_DIR / "svm_hiragana.joblib",
        "dataset_dir": DATA_DIR / "etl" / "hiragana",
    },
    "katakana": {
        "label": "Katakana (46)",
        "model_path": MODEL_DIR / "svm_katakana.joblib",
        "dataset_dir": DATA_DIR / "etl" / "katakana",
    },
    "kanji_n5": {
        "label": "Kanji N5 (80)",
        "model_path": MODEL_DIR / "svm_kanji_n5.joblib",
        "dataset_dir": DATA_DIR / "etl" / "kanji_n5",
    },
}

HIRAGANA_CHARS = list("あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわをん")
KATAKANA_CHARS = list("アイウエオカキクケコサシスセソタチツテトナニヌネノハヒフヘホマミムメモヤユヨラリルレロワヲン")
KANJI_N5_CHARS = list(
    "一二三四五六七八九十"
    "百千万円年月日時分今"
    "火水木金土山川田空雨"
    "人男女子父母友先生学"
    "校本名語国駅車電道門"
    "上下左右中外大小長高"
    "目耳口手足力心花草林"
    "見聞食飲読書話行来出"
)

# Camera & bảng vẽ ảo (1:1 kích thước hiển thị và tọa độ vẽ)
CAMERA_INDEX = 0
BOARD_WIDTH = 640
BOARD_HEIGHT = 480

# MediaPipe Hand Landmarker (giữ nguyên thông số từ projectck.py)
NUM_HANDS = 1
MIN_HAND_DETECTION_CONFIDENCE = 0.8
MIN_HAND_PRESENCE_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE = 0.5

# EMA làm mượt tọa độ
EMA_SMOOTHING = 0.7
MIN_POINT_DISTANCE_PX = 2.0

# Cọ vẽ & bảng màu hiển thị (BGR cho OpenCV)
DEFAULT_BRUSH_SIZE = 10
MIN_BRUSH_SIZE = 2
MAX_BRUSH_SIZE = 32
ERASER_MULTIPLIER = 4

STROKE_COLORS = {
    "Trắng": (255, 255, 255),
    "Xanh lá": (0, 255, 0),
    "Cyan": (255, 255, 0),
    "Vàng": (0, 255, 255),
    "Cam": (0, 165, 255),
    "Đỏ": (0, 0, 255),
}
DEFAULT_COLOR_NAME = "Trắng"

# Chuẩn hóa ảnh cho nhận dạng & so sánh
NORMALIZED_SIZE = 64
TOP_K = 3
PCA_VARIANCE_RATIO = 0.95
