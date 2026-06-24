import os
import urllib.request
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

# ── Model file (auto-downloaded on first run) ──────────────────────────────
_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)
_MODEL_PATH = os.path.join(os.path.dirname(__file__), "face_landmarker.task")

def _ensure_model():
    if not os.path.exists(_MODEL_PATH):
        print("Downloading face_landmarker.task model (~4 MB)...")
        urllib.request.urlretrieve(_MODEL_URL, _MODEL_PATH)
        print(">> Model downloaded")

# ── Cached detectors ───────────────────────────────────────────────────────
_detector_static = None   # for prepare_data (IMAGE mode)
_detector_video  = None   # for test/web   (VIDEO mode)

def _get_detector(static_image_mode: bool):
    global _detector_static, _detector_video
    _ensure_model()

    if static_image_mode:
        if _detector_static is None:
            opts = vision.FaceLandmarkerOptions(
                base_options=mp_tasks.BaseOptions(model_asset_path=_MODEL_PATH),
                running_mode=vision.RunningMode.IMAGE,
                num_faces=1,
                min_face_detection_confidence=0.5,
                min_face_presence_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            _detector_static = vision.FaceLandmarker.create_from_options(opts)
        return _detector_static
    else:
        if _detector_video is None:
            opts = vision.FaceLandmarkerOptions(
                base_options=mp_tasks.BaseOptions(model_asset_path=_MODEL_PATH),
                running_mode=vision.RunningMode.VIDEO,
                num_faces=1,
                min_face_detection_confidence=0.5,
                min_face_presence_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            _detector_video = vision.FaceLandmarker.create_from_options(opts)
        return _detector_video


# ── Drawing helper (works without mp.solutions) ────────────────────────────
_FACE_OVAL_CONNECTIONS = [
    (10,338),(338,297),(297,332),(332,284),(284,251),(251,389),(389,356),
    (356,454),(454,323),(323,361),(361,288),(288,397),(397,365),(365,379),
    (379,378),(378,400),(400,377),(377,152),(152,148),(148,176),(176,149),
    (149,150),(150,136),(136,172),(172,58),(58,132),(132,93),(93,234),
    (234,127),(127,162),(162,21),(21,54),(54,103),(103,67),(67,109),(109,10),
]

def _draw_landmarks(image, landmarks):
    h, w = image.shape[:2]
    for start, end in _FACE_OVAL_CONNECTIONS:
        x1 = int(landmarks[start].x * w)
        y1 = int(landmarks[start].y * h)
        x2 = int(landmarks[end].x * w)
        y2 = int(landmarks[end].y * h)
        cv2.line(image, (x1, y1), (x2, y2), (0, 255, 200), 1)
    for lm in landmarks:
        cx, cy = int(lm.x * w), int(lm.y * h)
        cv2.circle(image, (cx, cy), 1, (0, 200, 255), -1)


# ── Public API ─────────────────────────────────────────────────────────────
import time
_frame_timestamp_ms = 0  # monotonic counter for VIDEO mode

def get_face_landmarks(image, draw=False, static_image_mode=True):
    global _frame_timestamp_ms

    detector = _get_detector(static_image_mode)

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    if static_image_mode:
        result = detector.detect(mp_image)
    else:
        _frame_timestamp_ms = int(time.time() * 1000)  # real wall-clock ms
        result = detector.detect_for_video(mp_image, _frame_timestamp_ms)

    image_landmarks = []

    if result.face_landmarks:
        landmarks = result.face_landmarks[0]   # first face

        if draw:
            _draw_landmarks(image, landmarks)

        xs = [lm.x for lm in landmarks]
        ys = [lm.y for lm in landmarks]
        zs = [lm.z for lm in landmarks]
        min_x, min_y, min_z = min(xs), min(ys), min(zs)

        for x, y, z in zip(xs, ys, zs):
            image_landmarks.append(x - min_x)
            image_landmarks.append(y - min_y)
            image_landmarks.append(z - min_z)

    return image_landmarks