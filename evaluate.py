"""Đánh giá nhanh độ trễ và độ chính xác của mô hình đã huấn luyện.

Chạy từ thư mục dự án:
    python evaluate.py --mode hiragana
    python evaluate.py --mode hiragana --runs 50 --real-dir data/handwritten_test/hiragana

Thư mục ảnh viết tay cần có cấu trúc <real-dir>/<ký tự>/<ảnh>.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import joblib
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from config import MODES
from dip_features import DIPParams, extract_features, run_dip_pipeline

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}


def image_files(root: Path) -> List[Path]:
    return sorted(
        path for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def read_grayscale(path: Path) -> Optional[np.ndarray]:
    data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if image is not None and float(np.mean(image)) > 127.0:
        image = cv2.bitwise_not(image)
    return image


def load_model(path: Path) -> Tuple[object, Dict]:
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy mô hình: {path}")
    artifact = joblib.load(path)
    if not isinstance(artifact, dict) or "pipeline" not in artifact:
        raise ValueError(f"File mô hình không đúng định dạng được hỗ trợ: {path}")
    return artifact["pipeline"], artifact


def benchmark(pipeline, sample: np.ndarray, runs: int) -> Dict[str, float]:
    params = DIPParams()

    def process() -> Tuple[float, float, float, float]:
        start = time.perf_counter()
        dip = run_dip_pipeline(sample, params)
        dip_ms = (time.perf_counter() - start) * 1000.0

        start = time.perf_counter()
        features = extract_features(dip.normalized, visualize=False)
        feature_ms = (time.perf_counter() - start) * 1000.0

        start = time.perf_counter()
        pipeline.predict_proba(features.vector.reshape(1, -1))
        model_ms = (time.perf_counter() - start) * 1000.0
        return dip_ms, feature_ms, model_ms, dip_ms + feature_ms + model_ms

    for _ in range(3):
        process()

    measurements = np.asarray([process() for _ in range(runs)], dtype=np.float64)
    means = measurements.mean(axis=0)
    return {
        "dip_ms": float(means[0]),
        "features_ms": float(means[1]),
        "model_ms": float(means[2]),
        "total_ms": float(means[3]),
        "fps": float(1000.0 / means[3]) if means[3] > 0 else 0.0,
        "median_ms": float(np.median(measurements[:, 3])),
    }


def evaluate_real_set(pipeline, root: Path) -> Tuple[int, Optional[float], Optional[float]]:
    if not root.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục ảnh viết tay: {root}")

    true_labels: List[str] = []
    predicted_labels: List[str] = []
    for class_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        for path in image_files(class_dir):
            image = read_grayscale(path)
            if image is None:
                continue
            normalized = run_dip_pipeline(image, DIPParams()).normalized
            features = extract_features(normalized, visualize=False)
            prediction = pipeline.predict(features.vector.reshape(1, -1))[0]
            true_labels.append(class_dir.name)
            predicted_labels.append(str(prediction))

    if not true_labels:
        return 0, None, None
    return (
        len(true_labels),
        float(accuracy_score(true_labels, predicted_labels)),
        float(f1_score(true_labels, predicted_labels, average="macro", zero_division=0)),
    )


def evaluate_mode(mode: str, runs: int, real_dir: Optional[Path]) -> None:
    meta = MODES[mode]
    model_path = Path(meta["model_path"])
    dataset_dir = Path(meta["dataset_dir"])
    pipeline, artifact = load_model(model_path)

    etl_files = image_files(dataset_dir) if dataset_dir.is_dir() else []
    if not etl_files:
        raise FileNotFoundError(f"Không tìm thấy ảnh ETL trong: {dataset_dir}")

    sample = read_grayscale(etl_files[0])
    if sample is None:
        raise ValueError(f"Không đọc được ảnh mẫu: {etl_files[0]}")

    timings = benchmark(pipeline, sample, runs)
    class_count = sum(path.is_dir() for path in dataset_dir.iterdir())

    print(f"\n=== {meta['label']} ===")
    print(f"ETL: {len(etl_files)} ảnh, {class_count} lớp")
    if "test_accuracy" in artifact:
        print(f"Accuracy ETL test (lưu từ lần huấn luyện): {artifact['test_accuracy'] * 100:.2f}%")
    else:
        print("Accuracy ETL test: không có trong file model")
    if "val_accuracy" in artifact:
        print(f"Accuracy validation (lưu từ lần huấn luyện): {artifact['val_accuracy'] * 100:.2f}%")

    print(f"Độ trễ trung bình ({runs} lần, bỏ 3 lần khởi động):")
    print(f"  DIP (Otsu + contour + chuẩn hóa): {timings['dip_ms']:.3f} ms")
    print(f"  Trích xuất HOG/Hu/Projection:     {timings['features_ms']:.3f} ms")
    print(f"  Dự đoán SVM:                      {timings['model_ms']:.3f} ms")
    print(f"  Tổng xử lý ảnh + nhận dạng:       {timings['total_ms']:.3f} ms")
    print(f"  Median tổng:                      {timings['median_ms']:.3f} ms")
    print(f"  FPS nhận dạng ước tính:            {timings['fps']:.2f}")
    print("  (Không bao gồm webcam, giao diện và thời gian nạp model.)")

    if real_dir is not None:
        count, accuracy, macro_f1 = evaluate_real_set(pipeline, real_dir)
        print(f"Tập viết tay: {count} ảnh")
        if accuracy is None or macro_f1 is None:
            print("  Chưa có ảnh hợp lệ để đánh giá.")
        else:
            print(f"  Accuracy: {accuracy * 100:.2f}%")
            print(f"  Macro-F1: {macro_f1 * 100:.2f}%")


def main() -> None:
    parser = argparse.ArgumentParser(description="Đo nhanh độ trễ và kết quả đánh giá SVM")
    parser.add_argument("--mode", choices=[*MODES, "all"], default="hiragana")
    parser.add_argument("--runs", type=int, default=30, help="số lần đo độ trễ")
    parser.add_argument(
        "--real-dir",
        type=Path,
        help="tập ảnh viết tay có thư mục con theo nhãn ký tự",
    )
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs phải lớn hơn 0")
    if args.mode == "all" and args.real_dir is not None:
        parser.error("--real-dir chỉ dùng khi đánh giá một --mode cụ thể")

    modes = list(MODES) if args.mode == "all" else [args.mode]
    for mode in modes:
        evaluate_mode(mode, args.runs, args.real_dir)


if __name__ == "__main__":
    main()
