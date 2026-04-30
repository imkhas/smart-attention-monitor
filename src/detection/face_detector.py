"""
Face & eye landmark detection.

MediaPipe compatibility:
  - 0.10+  → uses the new mediapipe.tasks API (FaceLandmarker)
  - 0.9.x  → uses the legacy mp.solutions.face_mesh API
  - absent → falls back to OpenCV Haar cascade (no EAR, gaze only)
"""
import cv2
import numpy as np
from dataclasses import dataclass
from typing import Optional, List, Tuple

# ── Detect MediaPipe version & available API ────────────────────────
_MP_AVAILABLE    = False
_MP_USE_TASKS    = False   # True = new Tasks API (0.10+)
_MP_USE_LEGACY   = False   # True = old mp.solutions API (0.9.x)

try:
    import mediapipe as mp
    _MP_AVAILABLE = True
    # New Tasks API landed in 0.10
    try:
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision
        _MP_USE_TASKS = True
    except ImportError:
        # Older build — try legacy solutions
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
            _MP_USE_LEGACY = True
except ImportError:
    pass


@dataclass
class FaceData:
    landmarks: Optional[np.ndarray]   # (N, 2) pixel coords — None for Haar path
    left_ear:  float                   # Eye Aspect Ratio, left eye
    right_ear: float                   # Eye Aspect Ratio, right eye
    gaze_offset: Tuple[float, float]   # (dx, dy) pixels from frame centre
    face_detected: bool


class FaceDetector:
    # 6-point EAR landmark indices (same for both API versions)
    _LEFT_EYE  = [362, 385, 387, 263, 373, 380]
    _RIGHT_EYE = [33,  160, 158, 133, 153, 144]

    def __init__(self):
        self._detector = None

        if _MP_USE_TASKS:
            self._init_tasks()
        elif _MP_USE_LEGACY:
            self._init_legacy()
        else:
            # Pure OpenCV fallback
            self._cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            )

    # ── Initialisation helpers ──────────────────────────────────────
    def _init_tasks(self):
        """MediaPipe 0.10+ Tasks API — downloads model on first run."""
        import urllib.request, os
        model_path = "face_landmarker.task"
        if not os.path.exists(model_path):
            url = (
                "https://storage.googleapis.com/mediapipe-models/"
                "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
            )
            print(f"[FaceDetector] Downloading MediaPipe model → {model_path}")
            urllib.request.urlretrieve(url, model_path)

        BaseOptions   = mp_python.BaseOptions
        FaceLandmarker = mp_vision.FaceLandmarker
        FaceLandmarkerOptions = mp_vision.FaceLandmarkerOptions
        VisionRunningMode = mp_vision.RunningMode

        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=VisionRunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self._detector = FaceLandmarker.create_from_options(options)
        self._frame_ts = 0  # millisecond timestamp counter for VIDEO mode

    def _init_legacy(self):
        """MediaPipe 0.9.x legacy solutions API."""
        self._detector = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    # ── Public interface ────────────────────────────────────────────
    def process(self, frame: np.ndarray) -> FaceData:
        if _MP_USE_TASKS:
            return self._process_tasks(frame)
        if _MP_USE_LEGACY:
            return self._process_legacy(frame)
        return self._process_haar(frame)

    # ── Tasks API path (0.10+) ──────────────────────────────────────
    def _process_tasks(self, frame: np.ndarray) -> FaceData:
        import mediapipe as mp
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        self._frame_ts += 33   # ~30 fps; just needs to be monotonically increasing
        result = self._detector.detect_for_video(mp_image, self._frame_ts)

        if not result.face_landmarks:
            return FaceData(None, 0.0, 0.0, (0.0, 0.0), False)

        h, w = frame.shape[:2]
        lm  = result.face_landmarks[0]
        pts = np.array([[p.x * w, p.y * h] for p in lm], dtype=np.float32)

        return self._build_face_data(pts, w, h)

    # ── Legacy solutions path (0.9.x) ──────────────────────────────
    def _process_legacy(self, frame: np.ndarray) -> FaceData:
        rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self._detector.process(rgb)

        if not results.multi_face_landmarks:
            return FaceData(None, 0.0, 0.0, (0.0, 0.0), False)

        h, w = frame.shape[:2]
        lm   = results.multi_face_landmarks[0].landmark
        pts  = np.array([[p.x * w, p.y * h] for p in lm], dtype=np.float32)

        return self._build_face_data(pts, w, h)

    # ── Shared landmark → FaceData conversion ──────────────────────
    def _build_face_data(self, pts: np.ndarray, w: int, h: int) -> FaceData:
        left_ear  = self._ear(pts, self._LEFT_EYE)
        right_ear = self._ear(pts, self._RIGHT_EYE)
        gaze      = (pts[1][0] - w / 2, pts[1][1] - h / 2)  # nose tip offset
        return FaceData(pts, left_ear, right_ear, gaze, True)

    @staticmethod
    def _ear(pts: np.ndarray, indices: List[int]) -> float:
        """Eye Aspect Ratio — Soukupová & Čech 2016."""
        p  = pts[indices]
        v1 = np.linalg.norm(p[1] - p[5])
        v2 = np.linalg.norm(p[2] - p[4])
        h  = np.linalg.norm(p[0] - p[3])
        return (v1 + v2) / (2.0 * h + 1e-6)

    # ── Haar fallback ───────────────────────────────────────────────
    def _process_haar(self, frame: np.ndarray) -> FaceData:
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self._cascade.detectMultiScale(gray, 1.1, 5, minSize=(80, 80))
        if len(faces) == 0:
            return FaceData(None, 0.0, 0.0, (0.0, 0.0), False)
        x, y, fw, fh = faces[0]
        cx = x + fw / 2 - frame.shape[1] / 2
        cy = y + fh / 2 - frame.shape[0] / 2
        return FaceData(None, 0.3, 0.3, (cx, cy), True)

    def release(self):
        if self._detector is not None:
            self._detector.close()