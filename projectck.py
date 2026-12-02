
import cv2
import mediapipe as mp
import numpy as np
import time

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# =================================
# 1. KHOI TAO MEDIAPIPE
# =================================

MODEL_PATH = "hand_landmarker.task"

base_options = python.BaseOptions(
    model_asset_path=MODEL_PATH
)

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.6,
    min_hand_presence_confidence=0.6,
    min_tracking_confidence=0.6
)

detector = vision.HandLandmarker.create_from_options(
    options
)

# =================================
# 2. KHOI TAO CAMERA
# =================================

cap = cv2.VideoCapture(0)

WIDTH = 640
HEIGHT = 480

canvas = np.zeros(
    (HEIGHT, WIDTH, 3),
    dtype=np.uint8
)

prev_x, prev_y = None, None
brush_size = 6

start_time = time.monotonic()

# =================================
# 3. KIEM TRA NGON TAY
# =================================

def fingers_up(landmarks):

    fingers = []

    # Ngon cai: so sanh truc X
    fingers.append(
        landmarks[4].x < landmarks[3].x
    )

    # 4 ngon con lai
    tips = [8, 12, 16, 20]
    pips = [6, 10, 14, 18]

    for tip, pip in zip(tips, pips):
        fingers.append(
            landmarks[tip].y < landmarks[pip].y
        )

    return fingers


# =================================
# 4. VONG LAP CHINH
# =================================

while cap.isOpened():

    success, frame = cap.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)
    frame = cv2.resize(frame, (WIDTH, HEIGHT))

    # Chuyen BGR sang RGB
    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    # Tao MediaPipe Image
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    timestamp_ms = int(
        (time.monotonic() - start_time) * 1000
    )

    # Nhan dien ban tay
    result = detector.detect_for_video(
        mp_image,
        timestamp_ms
    )

    status = "NO HAND"

    # =================================
    # 5. XU LY LANDMARK
    # =================================

    if result.hand_landmarks:

        for landmarks in result.hand_landmarks:

            # Lay toa do dau ngon tro
            index_x = int(
                landmarks[8].x * WIDTH
            )

            index_y = int(
                landmarks[8].y * HEIGHT
            )

            fingers = fingers_up(landmarks)

            index_up = fingers[1]
            middle_up = fingers[2]

            # Ve diem moc ban tay
            for lm in landmarks:

                px = int(lm.x * WIDTH)
                py = int(lm.y * HEIGHT)

                cv2.circle(
                    frame,
                    (px, py),
                    3,
                    (0, 255, 255),
                    -1
                )

            # =================================
            # 6. CHE DO VE
            # =================================

            if index_up and not middle_up:

                status = "DRAWING"
                

                cv2.circle(
                    frame,
                    (index_x, index_y),
                    10,
                    (0, 255, 0),
                    -1
                )

                if prev_x is not None:

                    cv2.line(
                        canvas,
                        (prev_x, prev_y),
                        (index_x, index_y),
                        (255, 255, 255),
                        brush_size
                    )

                prev_x = index_x
                prev_y = index_y

            # =================================
            # 7. CHE DO DI CHUYEN
            # =================================

            elif index_up and middle_up:

                status = "MOVING"

                prev_x = None
                prev_y = None

                cv2.circle(
                    frame,
                    (index_x, index_y),
                    10,
                    (255, 0, 0),
                    -1
                )

            else:

                status = "STOP"

                prev_x = None
                prev_y = None

    else:

        prev_x = None
        prev_y = None

    # =================================
    # 8. HIEN THI
    # =================================

    cv2.putText(
        frame,
        status,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.putText(
        canvas,
        "VIRTUAL BOARD",
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2
    )

    # Tạo bản sao bảng vẽ để hiển thị
    display_canvas = canvas.copy()

    # Hiển thị chấm đỏ tại vị trí ngón trỏ
    if result.hand_landmarks and status in ["DRAWING", "MOVING"]:

        cv2.circle(
            display_canvas,
            (index_x, index_y),
            8,
            (0, 0, 255),
            -1
        )

    # Tạo bản sao bảng vẽ để hiển thị
    display_canvas = canvas.copy()

    # Hiển thị chấm đỏ tại vị trí ngón trỏ
    if result.hand_landmarks and status in ["DRAWING", "MOVING"]:

        cv2.circle(
            display_canvas,
            (index_x, index_y),
            8,
            (0, 0, 255),
            -1
        )

    # Ghép camera và bảng vẽ
    combined = np.hstack((frame, display_canvas))

    cv2.imshow(
        "Japanese Virtual Writing Board",
        combined
    )

    # =================================
    # 9. PHIM DIEU KHIEN
    # =================================

    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break

    elif key == ord('c'):

        canvas = np.zeros(
            (HEIGHT, WIDTH, 3),
            dtype=np.uint8
        )

# =================================
# 10. GIAI PHONG
# =================================

cap.release()
detector.close()
cv2.destroyAllWindows()
