"""Unit tests for AttentionClassifier — run with: python -m pytest tests/ -v"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.detection.face_detector import FaceData
from src.classification.attention_classifier import AttentionClassifier


def make_face(**kwargs) -> FaceData:
    defaults = dict(
        landmarks=None, left_ear=0.35, right_ear=0.35,
        gaze_offset=(0.0, 0.0), face_detected=True,
    )
    defaults.update(kwargs)
    return FaceData(**defaults)


def test_focused():
    clf = AttentionClassifier()
    result = None
    for _ in range(15):
        result = clf.classify(make_face())
    assert result == "focused"


def test_distracted_when_eyes_closed():
    clf = AttentionClassifier()
    result = None
    for _ in range(15):
        result = clf.classify(make_face(left_ear=0.1, right_ear=0.1))
    assert result == "distracted"


def test_distracted_when_gaze_deviated():
    clf = AttentionClassifier()
    result = None
    for _ in range(15):
        result = clf.classify(make_face(gaze_offset=(50.0, 0.0)))
    assert result == "distracted"


def test_absent_after_no_face():
    clf = AttentionClassifier()
    result = None
    for _ in range(25):
        result = clf.classify(make_face(face_detected=False))
    assert result == "absent"