"""Mô hình SVM RBF (StandardScaler -> PCA 95% -> SVC) – dùng để dự đoán Top 3 và huấn luyện từ ETL."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from config import MODES, NORMALIZED_SIZE, PCA_VARIANCE_RATIO, TOP_K
from dip_features import DIPParams, extract_features, normalize_64x64, run_dip_pipeline


@dataclass
class Prediction:
    char: str
    probability: float


class SVMPredictor:
    """Nạp và quản lý 3 mô hình SVM độc lập cho Hiragana, Katakana, Kanji N5."""

    def __init__(self) -> None:
        self._cache: Dict[str, dict] = {}

    def predict(self, mode: str, feature_vector: np.ndarray, top_k: int = TOP_K) -> List[Prediction]:
        path = Path(MODES[mode]["model_path"])
        if mode not in self._cache:
            if not path.exists():
                raise FileNotFoundError(
                    f"Chưa có mô hình '{path.name}'. Đặt ảnh ETL vào '{MODES[mode]['dataset_dir']}' "
                    f"rồi chạy: python model.py --mode {mode}"
                )
            self._cache[mode] = joblib.load(path)

        pipe = self._cache[mode]["pipeline"]
        probs = pipe.predict_proba(np.asarray(feature_vector, dtype=np.float32).reshape(1, -1))[0]
        top_idx = np.argsort(probs)[::-1][: min(top_k, len(pipe.classes_))]
        return [Prediction(str(pipe.classes_[i]), float(probs[i])) for i in top_idx]


def _augment(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Biến đổi hình học nhẹ (CHỈ áp dụng cho tập Train)."""
    h, w = img.shape[:2]
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), float(rng.uniform(-8, 8)), float(rng.uniform(0.92, 1.08)))
    mat[0, 2] += float(rng.uniform(-3, 3))
    mat[1, 2] += float(rng.uniform(-3, 3))
    warped = cv2.warpAffine(img, mat, (w, h), borderValue=0)

    op = int(rng.integers(0, 3))
    if op == 1:
        warped = cv2.dilate(warped, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    elif op == 2:
        warped = cv2.erode(warped, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

    _, binary = cv2.threshold(warped, 64, 255, cv2.THRESH_BINARY)
    return normalize_64x64(binary, size=w)


def _load_dataset(dataset_dir: Path) -> Tuple[List[np.ndarray], List[str]]:
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục dataset: {dataset_dir}")

    exts = {".png", ".jpg", ".jpeg", ".bmp"}
    params = DIPParams(min_contour_area=5, output_size=NORMALIZED_SIZE)
    images, labels = [], []

    for cdir in sorted(p for p in dataset_dir.iterdir() if p.is_dir()):
        for f in sorted(p for p in cdir.iterdir() if p.suffix.lower() in exts):
            raw = cv2.imdecode(np.frombuffer(f.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
            if raw is None:
                continue
            if float(np.mean(raw)) > 127.0:
                raw = cv2.bitwise_not(raw)
            norm = run_dip_pipeline(raw, params).normalized
            if np.count_nonzero(norm) > 0:
                images.append(norm)
                labels.append(cdir.name)

    if not images:
        raise ValueError(f"Không có ảnh hợp lệ trong {dataset_dir}")
    return images, labels


def train_mode(mode: str, dataset_dir: Path, output_path: Path, augment_factor: int = 2, svm_c: float = 10.0) -> dict:
    """Chia Train/Val/Test = 70/15/15, augment CHỈ tập Train, huấn luyện & lưu joblib."""
    images, labels = _load_dataset(dataset_dir)
    y_all = np.array(labels)
    idx = np.arange(len(images))

    strat1 = y_all if min(np.bincount(np.unique(y_all, return_inverse=True)[1])) >= 3 else None
    i_tr, i_tmp, _, y_tmp = train_test_split(idx, y_all, test_size=0.30, random_state=42, stratify=strat1)
    strat2 = y_tmp if min(np.bincount(np.unique(y_tmp, return_inverse=True)[1])) >= 2 else None
    i_va, i_te, y_va, y_te = train_test_split(i_tmp, y_tmp, test_size=0.50, random_state=42, stratify=strat2)

    rng = np.random.default_rng(42)
    tr_imgs, tr_lbls = [], []
    for i in i_tr:
        base, lbl = images[int(i)], str(y_all[int(i)])
        tr_imgs.append(base)
        tr_lbls.append(lbl)
        for _ in range(max(0, augment_factor)):
            aug = _augment(base, rng)
            if np.count_nonzero(aug) > 0:
                tr_imgs.append(aug)
                tr_lbls.append(lbl)

    X_tr = np.vstack([extract_features(im, visualize=False).vector for im in tr_imgs]).astype(np.float32)
    X_va = np.vstack([extract_features(images[int(i)], visualize=False).vector for i in i_va]).astype(np.float32)
    X_te = np.vstack([extract_features(images[int(i)], visualize=False).vector for i in i_te]).astype(np.float32)

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=PCA_VARIANCE_RATIO, random_state=42)),
        ("svm", SVC(kernel="rbf", C=svm_c, gamma="scale", probability=True, random_state=42)),
    ])
    pipe.fit(X_tr, np.array(tr_lbls))

    val_acc = float(accuracy_score(y_va, pipe.predict(X_va)))
    test_acc = float(accuracy_score(y_te, pipe.predict(X_te)))
    n_pca = int(pipe.named_steps["pca"].n_components_)

    # Đánh giá xong thì train lại trên toàn bộ dữ liệu
    pipe.fit(np.vstack([X_tr, X_va, X_te]), np.concatenate([tr_lbls, y_va, y_te]))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"mode": mode, "pipeline": pipe, "val_accuracy": val_acc, "test_accuracy": test_acc}, output_path)
    return {
        "mode": mode,
        "classes": len(set(labels)),
        "train": (len(i_tr), len(tr_imgs)),
        "val": len(i_va),
        "test": len(i_te),
        "pca": n_pca,
        "val_acc": val_acc,
        "test_acc": test_acc,
        "path": str(output_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Huấn luyện SVM RBF cho 3 chế độ ký tự tiếng Nhật")
    parser.add_argument("--mode", choices=["hiragana", "katakana", "kanji_n5", "all"], default="all")
    parser.add_argument("--augment", type=int, default=2)
    parser.add_argument("--c", type=float, default=10.0)
    args = parser.parse_args()

    targets = list(MODES.keys()) if args.mode == "all" else [args.mode]
    for m in targets:
        meta = MODES[m]
        print(f"\n=== Huấn luyện {meta['label']} từ {meta['dataset_dir']} ===")
        r = train_mode(m, meta["dataset_dir"], meta["model_path"], augment_factor=args.augment, svm_c=args.c)
        print(
            f"Xong: {r['classes']} lớp | Train {r['train'][0]}->{r['train'][1]} | "
            f"Val {r['val']} ({r['val_acc']*100:.2f}%) | Test {r['test']} ({r['test_acc']*100:.2f}%) | "
            f"PCA={r['pca']} -> {r['path']}"
        )


if __name__ == "__main__":
    main()
