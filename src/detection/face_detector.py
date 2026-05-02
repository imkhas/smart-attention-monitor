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
        gaze      = self._gaze_score(pts)
        return FaceData(pts, left_ear, right_ear, gaze, True)

    @staticmethod
    def _gaze_score(pts: np.ndarray) -> Tuple[float, float]:
        """
        Returns (horizontal_score, vertical_score) where each value is a
        normalised ratio in roughly [-1, +1].

        Strategy — two independent signals combined:

        1. HEAD YAW  (how much the head is turned left/right)
           Use the horizontal asymmetry of the nose bridge vs face width.
           Landmarks: nose tip (1), left face edge (234), right face edge (454).
           ratio = (nose_x - left_x) / (right_x - left_x)  → 0.5 = centre
           score = (ratio - 0.5) * 2  →  0 = straight, ±1 = fully turned

        2. HEAD PITCH (looking up/down)
           Use nose tip Y relative to the eye-midpoint → chin midpoint span.

        These are robust to MediaPipe landmark count (478 with refine, 468 without).
        Iris landmarks (473-477) are only used when available (refine_landmarks=True).
        """
        n = len(pts)

        # ── Head yaw via face-width normalised nose position ──────────
        nose     = pts[1]
        # Use outer eye corners as reliable horizontal anchors
        left_corner  = pts[263] if n > 263 else pts[33]   # left eye outer corner
        right_corner = pts[33]  if n > 33  else pts[263]  # right eye outer corner

        # Left/right face edges
        left_edge  = pts[234] if n > 234 else left_corner
        right_edge = pts[454] if n > 454 else right_corner

        face_w = right_edge[0] - left_edge[0]
        if face_w < 1:
            yaw_score = 0.0
        else:
            ratio     = (nose[0] - left_edge[0]) / face_w   # 0–1, 0.5 = centre
            yaw_score = (ratio - 0.5) * 2.0                  # −1 … +1

        # ── Head pitch via nose Y between eye-midpoint and chin ───────
        left_eye_pt  = pts[159] if n > 159 else pts[33]
        right_eye_pt = pts[386] if n > 386 else pts[263]
        eye_mid_y    = (left_eye_pt[1] + right_eye_pt[1]) / 2
        chin         = pts[152] if n > 152 else nose
        face_h       = chin[1] - eye_mid_y
        if face_h < 1:
            pitch_score = 0.0
        else:
            pitch_score = ((nose[1] - eye_mid_y) / face_h - 0.5) * 2.0

        # ── Optional: iris offset ratio (only with refine_landmarks) ──
        iris_score = 0.0
        if n >= 478:
            # Left iris centre = avg of landmarks 473-476
            # Left eye corners: inner=362, outer=263
            l_iris_x   = pts[473:477, 0].mean()
            l_inner_x  = pts[362][0]
            l_outer_x  = pts[263][0]
            l_eye_w    = abs(l_outer_x - l_inner_x)
            if l_eye_w > 1:
                l_ratio = (l_iris_x - min(l_inner_x, l_outer_x)) / l_eye_w
                iris_score = (l_ratio - 0.5) * 2.0   # −1=left, +1=right

        # Combine: weight head yaw heavily, add iris for fine-grained
        combined_x = yaw_score * 0.7 + iris_score * 0.3
        combined_y = pitch_score

        return (combined_x, combined_y)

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