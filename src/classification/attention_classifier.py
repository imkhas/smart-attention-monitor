"""
Rule-based attention state classifier with sliding-window smoothing.
Outputs one of: "focused" | "distracted" | "absent"
"""
from collections import deque
from config.settings import (
    EYE_CLOSED_THRESHOLD,
    GAZE_DEVIATION_MAX,
    FACE_ABSENT_FRAMES,
    SMOOTHING_WINDOW,
)
from src.detection.face_detector import FaceData


class AttentionClassifier:

    def __init__(self):
        self._history: deque = deque(maxlen=SMOOTHING_WINDOW)
        self._absent_count   = 0

    def classify(self, face: FaceData) -> str:
        raw = self._raw_classify(face)
        self._history.append(raw)
        return self._smooth()

    # ── single-frame classification ─────────────────────────────────
    def _raw_classify(self, face: FaceData) -> str:
        if not face.face_detected:
            self._absent_count += 1
            if self._absent_count >= FACE_ABSENT_FRAMES:
                return "absent"
            # Avoid flickering on a single missed detection
            return self._history[-1] if self._history else "absent"

        self._absent_count = 0
        avg_ear   = (face.left_ear + face.right_ear) / 2
        gaze_dist = (face.gaze_offset[0] ** 2 + face.gaze_offset[1] ** 2) ** 0.5

        if avg_ear < EYE_CLOSED_THRESHOLD:
            return "distracted"
        if gaze_dist > GAZE_DEVIATION_MAX:
            return "distracted"
        return "focused"

    # ── majority vote over recent window ────────────────────────────
    def _smooth(self) -> str:
        if not self._history:
            return "absent"
        return max(set(self._history), key=self._history.count)

    @property
    def current_state(self) -> str:
        return self._smooth()