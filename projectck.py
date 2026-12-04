
import cv2
import mediapipe as mp
import numpy as np
import time

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

#khơi tạo hand landmarker

MODEL_PATH = "hand_landmarker.task"

base_options = python.BaseOptions(
    model_asset_path=MODEL_PATH
)

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.8,#Ngưỡng độ tin cậy tối thiểu khi phát hiện bàn tay
    min_hand_presence_confidence=0.5,#Ngưỡng độ tin cậy tối thiểu để xác định bàn tay thực sự hiện diện trong khung hình
    min_tracking_confidence=0.5#Ngưỡng độ tin cậy tối thiểu khi theo dõi bàn tay giữa các khung hình.
)

detector = vision.HandLandmarker.create_from_options(
    options
)

#khởi tạo camera

cap = cv2.VideoCapture(0)

WIDTH = 750
HEIGHT = 640

canvas = np.zeros(
    (HEIGHT, WIDTH, 3),
    dtype=np.uint8
)

prev_x, prev_y = None, None
brush_size = 4

start_time = time.monotonic()

SMOOTHING = 0.7
smooth_x = None
smooth_y = None
def smooth_position(x, y):
    global smooth_x, smooth_y
    if smooth_x is None:
        smooth_x = x
        smooth_y = y
    else:
        smooth_x = (
            SMOOTHING * smooth_x
            + (1 - SMOOTHING) * x
        )
        smooth_y = (
            SMOOTHING * smooth_y
            + (1 - SMOOTHING) * y
        )

    return int(smooth_x), int(smooth_y)

#kiểm tra ngón tay nào đang giơ lên
def fingers_up(landmarks, handedness):

    fingers = []

    if handedness == "Right":
        fingers.append(
            landmarks[4].x < landmarks[3].x
        )
    else:
        fingers.append(
            landmarks[4].x > landmarks[3].x
        )

    tips = [8, 12, 16, 20]
    pips = [6, 10, 14, 18]

    for tip, pip in zip(tips, pips):
        fingers.append(
            landmarks[tip].y < landmarks[pip].y
        )

    return fingers


#vong lặp chính để xử lý video từ camera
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
    prev_time = time.perf_counter()

    #xử lý kết quả nhận diện bàn tay

    if result.hand_landmarks:

        for landmarks in result.hand_landmarks:

            # Lay toa do dau ngon tro
            index_x, index_y = smooth_position(
                int(landmarks[8].x * WIDTH),
                int(landmarks[8].y * HEIGHT)
            )


            handedness = result.handedness[0][0].category_name

            fingers = fingers_up(
                landmarks,
                handedness
            )

            thumb_up = fingers[0]
            index_up = fingers[1]
            middle_up = fingers[2]

            # Ve diem vàng trên ban tay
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

            #chế độ vẽ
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

            #chế độ di chuyển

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

            elif thumb_up and not index_up and not middle_up:

                status = "ERASING"

                cv2.circle(
                    frame,
                    (index_x, index_y),
                    10,
                    (0, 0, 255),
                    -1
                )

                if prev_x is not None:

                    cv2.line(
                        canvas,
                        (prev_x, prev_y),
                        (index_x, index_y),
                        (0, 0, 0),
                        brush_size * 6
                    )

                prev_x = index_x
                prev_y = index_y

            else:

                status = "STOP"

                prev_x = None
                prev_y = None

            #kiếm tra và hiển thị FPS
            current_time = time.perf_counter()

            fps = 1 / max(
                current_time - prev_time,
                1e-6
            )

            prev_time = current_time

            cv2.putText(
                frame,
                f"FPS: {int(fps)}",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 0),
                2
            )

    else:

        prev_x = None
        prev_y = None

    #hiển thị trạng thái và bảng vẽ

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

    #hiển thị chấm đỏ tại vị trí xóa 
    if result.hand_landmarks and status in ["ERASING"]:

        cv2.circle(
            display_canvas,
            (index_x, index_y),
            10,
            (0, 0, 255),
            -1
        )

    # Cắt bỏ 100px phía dưới và 50px bên phải của khung hình camera
    display_frame = frame[0 : HEIGHT - 100, 0 : WIDTH - 50]
    cropped_canvas = display_canvas[0 : HEIGHT - 100, :WIDTH - 50]

    # Ghép camera đã cắt và bảng vẽ
    combined = np.hstack((display_frame, cropped_canvas))

    cv2.imshow(
        "Japanese Virtual Writing Board",
        combined
    )

    #phím tắt để thoát hoặc xóa bảng vẽ

    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break

    elif key == ord('c'):

        canvas = np.zeros(
            (HEIGHT, WIDTH, 3),
            dtype=np.uint8
        )

#giải phóng tài nguyên

cap.release()
detector.close()
cv2.destroyAllWindows()
