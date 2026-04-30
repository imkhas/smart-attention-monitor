"""
Smart Attention Monitoring System — entry point
Run: python main.py
"""
import cv2
import time
import logging
from config.settings import CAMERA_INDEX, TARGET_FPS, STATUS_COLORS
from src.detection.face_detector import FaceDetector
from src.classification.attention_classifier import AttentionClassifier
from src.iot.cloud_sender import CloudSender

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

FRAME_DELAY = 1.0 / TARGET_FPS


def overlay(frame, status: str, fps: float):
    color = STATUS_COLORS.get(status, (255, 255, 255))
    h, w = frame.shape[:2]

    # Status badge
    cv2.rectangle(frame, (10, 10), (260, 60), (20, 20, 20), -1)
    cv2.putText(frame, f"Status: {status.upper()}", (20, 44),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)

    # FPS counter
    cv2.putText(frame, f"FPS: {fps:.1f}", (w - 110, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1, cv2.LINE_AA)

    # Status border
    thickness = 4
    cv2.rectangle(frame, (thickness, thickness),
                  (w - thickness, h - thickness), color, thickness)


def run():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        logger.error(f"Cannot open camera {CAMERA_INDEX}")
        return

    detector    = FaceDetector()
    classifier  = AttentionClassifier()
    sender      = CloudSender()

    prev_time = time.time()
    logger.info("Attention monitor started. Press Q to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            logger.warning("Empty frame — skipping")
            continue

        face_data   = detector.process(frame)
        status      = classifier.classify(face_data)
        sender.send_if_changed(status)

        now = time.time()
        fps = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now

        overlay(frame, status, fps)
        cv2.imshow("Smart Attention Monitor", frame)

        elapsed = time.time() - now
        wait_ms = max(1, int((FRAME_DELAY - elapsed) * 1000))
        if cv2.waitKey(wait_ms) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    detector.release()
    logger.info("Monitor stopped.")


if __name__ == "__main__":
    run()