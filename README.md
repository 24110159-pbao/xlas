# Bảng vẽ ảo nhận dạng chữ tiếng Nhật

Viết chữ tiếng Nhật trong không khí trước webcam, sau đó nhận dạng và tra từ điển offline.

## Chức năng
- Vẽ, di chuyển và tẩy bằng cử chỉ tay (MediaPipe)
- Nhận dạng Hiragana, Katakana và Kanji N5 (HOG + Hu Moments + Projection, SVM)
- Chọn chữ đúng trong danh sách dự đoán và lưu làm mẫu học
- Ghi chữ vào ô văn bản bằng cử chỉ OK
- Đối chiếu với chữ chuẩn (AND, XOR, IoU) và tra từ điển

## Công nghệ
Python, OpenCV, MediaPipe, scikit-learn, PyQt5, Matplotlib, Pillow

## Cài đặt
```
pip install -r requirements.txt
python main.py
```
Yêu cầu máy có webcam.

## Cử chỉ tay
| Cử chỉ | Chức năng |
|---|---|
| Giơ ngón trỏ, gập ngón giữa | Vẽ |
| Giơ ngón trỏ và ngón giữa | Di chuyển |
| Giơ ngón cái, gập ngón trỏ và giữa | Tẩy |
| Giơ ngón cái và ngón út, gập ba ngón giữa | Xóa bảng vẽ |
| Chạm ngón cái vào ngón trỏ, giơ ba ngón còn lại | OK: ghi chữ |

## Cách dùng
1. Chọn chế độ chữ và viết một ký tự.
2. Bấm **Nhận dạng**.
3. Chọn chữ đúng trong danh sách nếu dự đoán sai.
4. Giơ tay OK để ghi chữ và lưu mẫu.

## Xử lý ảnh
Grayscale → Threshold → Union Contour → Chuẩn hóa 64×64 → Trích đặc trưng

## Train mô hình
Chạy trong PowerShell tại thư mục project. Mỗi chế độ sinh dữ liệu trước rồi mới train.

```powershell
# Hiragana
python make_dataset.py --mode hiragana
python model.py --mode hiragana

# Katakana
python make_dataset.py --mode katakana
python model.py --mode katakana

# Kanji N5
python make_dataset.py --mode kanji_n5
python model.py --mode kanji_n5
```
Khởi động lại app sau khi train.

## Cấu trúc thư mục
```
├── main.py           # Giao diện
├── board.py          # Webcam, cử chỉ, bảng vẽ
├── dip_features.py   # Xử lý ảnh, đặc trưng, từ điển
├── model.py          # Train và dự đoán SVM
├── make_dataset.py   # Sinh dữ liệu từ font
├── config.py         # Cấu hình
├── data/             # Từ điển và dataset
└── models/           # Model đã train
```
