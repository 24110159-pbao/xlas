"""Chế độ kiểm tra: hiện thông tin từ điển (giấu chữ) -> người dùng tự viết -> chấm điểm."""

from __future__ import annotations

import json
import random
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QComboBox, QDialog, QGroupBox, QHBoxLayout, QLabel, QTextEdit, QVBoxLayout,
)

from config import MODES
from dip_features import extract_features, run_dip_pipeline
from make_dataset import HIRAGANA, KATAKANA, get_chars
from practice import DEFAULT_PASS, PASS_SCORE, _button, _pixmap, similarity_score

HISTORY_PATH = Path(__file__).resolve().parent / "quiz_history.json"
TOP_N = 3  # SVM phải xếp đúng chữ trong top này

_ROMAJI = (
    "a i u e o ka ki ku ke ko sa shi su se so ta chi tsu te to na ni nu ne no "
    "ha hi fu he ho ma mi mu me mo ya yu yo ra ri ru re ro wa wo n"
).split()
KANA_ROMAJI = {**dict(zip(HIRAGANA, _ROMAJI)), **dict(zip(KATAKANA, _ROMAJI))}


class QuizDialog(QDialog):
    def __init__(self, cam, comparator, predictor, dictionary, snapshot_fn,
                 mode: str, parent=None) -> None:
        super().__init__(parent)
        self.cam = cam
        self.comparator = comparator
        self.predictor = predictor
        self.dictionary = dictionary
        self.snapshot_fn = snapshot_fn

        self.phase = "idle"          # idle -> answer -> result -> ... -> end
        self.questions: list[str] = []
        self.results: list[tuple[str, float, bool]] = []
        self.index = 0
        self.quiz_mode = mode

        self.setWindowTitle("Kiểm tra viết chữ Nhật")
        self.resize(1040, 700)
        self._build_ui()
        self.mode_cb.setCurrentIndex(max(self.mode_cb.findData(mode), 0))
        self._set_phase("idle")

        self.cam.frame_ready.connect(self._on_frame)
        self.cam.recognition_requested.connect(self._submit)  # nắm tay = nộp
        self.cam.ok_confirmed.connect(self._next)             # dấu OK = câu tiếp
        self.cam.clear_requested.connect(self._clear_canvas)  # 🤙 = viết lại

    # ---------- Giao diện ----------
    def _build_ui(self) -> None:
        root = QVBoxLayout(self)

        setup = QHBoxLayout()
        self.mode_cb = QComboBox()
        for key, meta in MODES.items():
            self.mode_cb.addItem(meta["label"], userData=key)
        self.count_cb = QComboBox()
        for n in (5, 10, 20):
            self.count_cb.addItem(f"{n} câu", userData=n)
        self.start_btn = _button("Bắt đầu", self._start)
        for w in (self.mode_cb, self.count_cb, self.start_btn):
            setup.addWidget(w)
        setup.addStretch()
        root.addLayout(setup)

        body = QHBoxLayout()
        cam_box = QGroupBox("Bạn viết")
        cl = QVBoxLayout(cam_box)
        self.video_lbl = QLabel("Đang chờ webcam...")
        self.video_lbl.setFixedSize(560, 420)
        self.video_lbl.setAlignment(Qt.AlignCenter)
        self.video_lbl.setStyleSheet("background:#111; color:#aaa;")
        cl.addWidget(self.video_lbl)
        body.addWidget(cam_box)

        q_box = QGroupBox("Đề bài")
        ql = QVBoxLayout(q_box)
        self.title_lbl = QLabel()
        self.title_lbl.setWordWrap(True)
        self.title_lbl.setStyleSheet("font-size:20px; font-weight:bold;")
        self.info_box = QTextEdit()
        self.info_box.setReadOnly(True)
        self.info_box.setStyleSheet("font-size:17px;")
        self.answer_lbl = QLabel()
        self.answer_lbl.setFixedSize(220, 220)
        self.answer_lbl.setStyleSheet("background:#111;")
        ql.addWidget(self.title_lbl)
        ql.addWidget(self.info_box)
        ql.addWidget(self.answer_lbl, alignment=Qt.AlignCenter)
        body.addWidget(q_box)
        root.addLayout(body)

        ctrl = QHBoxLayout()
        self.submit_btn = _button("Nộp (nắm tay)", self._submit)
        self.undo_btn = _button("Undo", lambda: self.cam.canvas.undo())
        self.clear_btn = _button("Viết lại", self._clear_canvas)
        self.next_btn = _button("Câu tiếp (OK)", self._next)
        self.retry_btn = _button("Thi lại câu sai", self._retry_wrong)
        for w in (self.submit_btn, self.undo_btn, self.clear_btn,
                  self.next_btn, self.retry_btn):
            ctrl.addWidget(w)
        root.addLayout(ctrl)

    def _set_phase(self, phase: str) -> None:
        self.phase = phase
        for b in (self.submit_btn, self.undo_btn, self.clear_btn):
            b.setEnabled(phase == "answer")
        self.next_btn.setEnabled(phase == "result")
        self.retry_btn.setEnabled(
            phase == "end" and any(not ok for _, _, ok in self.results)
        )
        if phase == "idle":
            self.title_lbl.setText("Chọn bộ chữ, số câu rồi bấm Bắt đầu")
            self.answer_lbl.hide()

    def _clear_canvas(self) -> None:
        self.cam.canvas.clear()
        self.cam.reset_tracking()

    # ---------- Luồng làm bài ----------
    def _start(self) -> None:
        mode = self.mode_cb.currentData()
        pool = list(get_chars(mode))
        if mode == "kanji_n5":  # kanji cần có nghĩa/Hán Việt mới ra đề được
            pool = [c for c in pool if self._has_clue(c)]
        if not pool:
            self.title_lbl.setText("Từ điển chưa có dữ liệu để ra đề cho bộ chữ này.")
            return
        n = min(self.count_cb.currentData(), len(pool))
        self._begin(mode, random.sample(pool, n))

    def _has_clue(self, char: str) -> bool:
        e = self.dictionary.lookup(char)
        return bool(e and (e.han_viet or e.meaning_vi))

    def _retry_wrong(self) -> None:
        wrong = [c for c, _, ok in self.results if not ok]
        random.shuffle(wrong)
        self._begin(self.quiz_mode, wrong)

    def _begin(self, mode: str, questions: list[str]) -> None:
        self.quiz_mode, self.questions = mode, questions
        self.results, self.index = [], 0
        self._show_question()

    def _show_question(self) -> None:
        char = self.questions[self.index]
        label = MODES[self.quiz_mode]["label"]
        e = self.dictionary.lookup(char)
        head = f"Câu {self.index + 1}/{len(self.questions)}: "

        if self.quiz_mode == "kanji_n5":
            title = head + "viết chữ Kanji có nghĩa sau"
            fields = [("Hán Việt", e.han_viet), ("Nghĩa", e.meaning_vi),
                      ("Onyomi", e.onyomi), ("Kunyomi", e.kunyomi),
                      ("Số nét", e.strokes)]
            # che chữ đáp án nếu lỡ xuất hiện trong dữ liệu từ điển
            info = "\n".join(f"{k}: {str(v).replace(char, '?')}" for k, v in fields if v)
        else:
            title = head + f"viết chữ {label}"
            info = f"Romaji: {KANA_ROMAJI[char]}"

        self.title_lbl.setText(title)
        self.info_box.setPlainText(info)
        self.answer_lbl.hide()
        self._clear_canvas()
        self._set_phase("answer")

    def _svm_check(self, normalized: np.ndarray, char: str):
        """True/False nếu SVM chấm được, None nếu không có model cho chữ này."""
        try:
            vec = extract_features(normalized, visualize=False).vector
            preds = self.predictor.predict(self.quiz_mode, vec, top_k=1000)
        except Exception:  # chưa train hoặc model không khớp đặc trưng
            return None
        ranked = [p.char for p in preds]
        return char in ranked[:TOP_N] if char in ranked else None

    def _submit(self) -> None:
        if self.phase != "answer":
            return
        snap = self.snapshot_fn()
        if snap is None:
            self.title_lbl.setText(f"Câu {self.index + 1}: bảng vẽ đang trống, hãy viết rồi nộp.")
            return

        char = self.questions[self.index]
        user = run_dip_pipeline(snap).normalized
        res = self.comparator.compare(user, char)
        score = similarity_score(user, res.template_img)
        svm_ok = self._svm_check(user, char)
        passed = score >= PASS_SCORE.get(self.quiz_mode, DEFAULT_PASS) and svm_ok is not False
        self.results.append((char, score, passed))

        verdict = "✅ Đúng" if passed else "❌ Sai"
        self.title_lbl.setText(f"{verdict} — đáp án: {char} — giống {score:.0f}%")
        self.info_box.setPlainText(self._full_info(char, svm_ok))
        self._show_answer(char, res.overlay_bgr)
        self._set_phase("result")

    def _full_info(self, char: str, svm_ok) -> str:
        lines = []
        if svm_ok is None:
            lines.append("(Không có model SVM cho chữ này, chỉ chấm theo hình dạng)")
        elif not svm_ok:
            lines.append(f"SVM không xếp chữ này trong top {TOP_N}.")
        if char in KANA_ROMAJI:
            lines.append(f"Romaji: {KANA_ROMAJI[char]}")
        e = self.dictionary.lookup(char)
        if e:
            for k, v in (("Hán Việt", e.han_viet), ("Nghĩa", e.meaning_vi),
                         ("Onyomi", e.onyomi), ("Kunyomi", e.kunyomi),
                         ("Số nét", e.strokes), ("Bộ thủ", e.radical),
                         ("Ví dụ", " | ".join(e.examples))):
                if v:
                    lines.append(f"{k}: {v}")
        lines.append("Xanh lá: trùng • Đỏ: thừa • Xanh dương: thiếu")
        return "\n".join(lines)

    def _show_answer(self, char: str, overlay: np.ndarray) -> None:
        img = Image.new("L", (256, 256), 0)
        ImageDraw.Draw(img).text((128, 128), char, fill=255,
                                 font=self.comparator._font, anchor="mm")
        ref = cv2.cvtColor(np.array(img), cv2.COLOR_GRAY2BGR)
        ov = cv2.resize(overlay, (256, 256), interpolation=cv2.INTER_NEAREST)
        gap = np.full((256, 8, 3), 90, np.uint8)
        self.answer_lbl.setFixedSize(380, 188)
        self.answer_lbl.setPixmap(_pixmap(np.hstack([ref, gap, ov]), 380, 188))
        self.answer_lbl.show()

    def _next(self) -> None:
        if self.phase != "result":
            return
        self.index += 1
        if self.index < len(self.questions):
            self._show_question()
        else:
            self._finish()

    def _finish(self) -> None:
        total = len(self.results)
        right = sum(ok for _, _, ok in self.results)
        self.title_lbl.setText(f"Kết quả: đúng {right}/{total} câu ({100 * right / total:.0f}%)")
        self.info_box.setPlainText("\n".join(
            f"{'✅' if ok else '❌'}  {c}   {s:.0f}%" for c, s, ok in self.results
        ))
        self.answer_lbl.hide()
        self._clear_canvas()
        self._set_phase("end")
        self._save_history(right, total)

    def _save_history(self, right: int, total: int) -> None:
        try:
            history = (json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
                       if HISTORY_PATH.exists() else [])
            history.append({
                "time": datetime.now().isoformat(timespec="seconds"),
                "mode": self.quiz_mode, "correct": right, "total": total,
                "answers": [{"char": c, "score": round(s, 1), "ok": bool(ok)}
                            for c, s, ok in self.results],
            })
            HISTORY_PATH.write_text(
                json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
        except (OSError, ValueError, AttributeError) as exc:
            self.info_box.append(f"\nKhông lưu được lịch sử: {exc}")

    def _on_frame(self, img, state: str, fps: float, count: int) -> None:
        self.video_lbl.setPixmap(_pixmap(img, 560, 420))

    def done(self, result: int) -> None:
        self.cam.frame_ready.disconnect(self._on_frame)
        self.cam.recognition_requested.disconnect(self._submit)
        self.cam.ok_confirmed.disconnect(self._next)
        self.cam.clear_requested.disconnect(self._clear_canvas)
        super().done(result)
