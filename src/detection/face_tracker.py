"""
Optimization #2 — CSRT face tracker.

Between full detections, the tracker follows the bounding box cheaply
instead of running the full MediaPipe/Haar detector every frame.
Falls back to KCF if CSRT is unavailable (older OpenCV builds).
"""
import cv2
import numpy as np
from typing import Optional, Tuple

# bbox type: (x, y, w, h) in pixels
BBox = Tuple[int, int, int, int]


def _make_tracker():
    """Create the best available OpenCV tracker."""
    if hasattr(cv2, "TrackerCSRT_create"):
        return cv2.TrackerCSRT_create()
    if hasattr(cv2, "TrackerKCF_create"):
        return cv2.TrackerKCF_create()
    return None


class FaceTracker:
    """
    Wraps an OpenCV single-object tracker.

    Usage:
        tracker.init(frame, bbox)   # call after a fresh detection
        bbox = tracker.update(frame)  # call every frame; returns None if lost
    """

    def __init__(self):
        self._tracker = None
        self._active  = False

    def init(self, frame: np.ndarray, bbox: BBox):
        """Seed tracker from a freshly detected bounding box."""
        self._tracker = _make_tracker()
        if self._tracker is None:
            return  # no tracker available — caller falls back to detection
        self._tracker.init(frame, bbox)
        self._active = True

    def update(self, frame: np.ndarray) -> Optional[BBox]:
        """
        Track for one frame.
        Returns updated (x, y, w, h) or None if tracking is lost / unavailable.
        """
        if not self._active or self._tracker is None:
            return None
        ok, box = self._tracker.update(frame)
        if not ok:
            self._active = False
            return None
        x, y, w, h = (int(v) for v in box)
        return (x, y, w, h)

    def reset(self):
        self._active = False
        self._tracker = None

    @property
    def is_active(self) -> bool:
        return self._active


def landmarks_to_bbox(pts: np.ndarray, pad: float = 0.15) -> Optional[BBox]:
    """
    Convert a (N, 2) landmark array to a padded bounding box.
    Returns (x, y, w, h) suitable for cv2 tracker init.
    """
    if pts is None or len(pts) == 0:
        return None
    x_min, y_min = pts.min(axis=0).astype(int)
    x_max, y_max = pts.max(axis=0).astype(int)
    w = x_max - x_min
    h = y_max - y_min
    pad_x = int(w * pad)
    pad_y = int(h * pad)
    return (max(0, x_min - pad_x), max(0, y_min - pad_y),
            w + 2 * pad_x, h + 2 * pad_y)