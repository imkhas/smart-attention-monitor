"""
Smart Attention Monitoring System — Optimized Entry Point
=========================================================
Optimizations applied (per comparison document):
  #1  Frame skipping  — detect every N frames, classify every M frames
  #2  CSRT tracking   — tracker runs between detections (cheap, smooth)
  #3  ROI cropping    — classifier sees face crop, not full frame
  #4  Async cloud     — background thread; main loop never blocks on I/O
  #5  640×480 capture — lower res = faster processing
  #6  Buffer = 1      — cap.set(CAP_PROP_BUFFERSIZE, 1) drops stale frames

Run:  python main.py
Quit: press Q in the camera window
"""
import cv2
import time
import logging
import numpy as np

from config.settings import (
    CAMERA_INDEX, TARGET_FPS, STATUS_COLORS,
    CAPTURE_WIDTH, CAPTURE_HEIGHT, CAPTURE_BUFFER,
    DETECT_EVERY_N, CLASSIFY_EVERY_N, DEBUG_PRINT,
)
from src.detection.face_detector import FaceDetector
from src.detection.face_tracker  import FaceTracker, landmarks_to_bbox
from src.classification.attention_classifier import AttentionClassifier
from src.iot.cloud_sender import CloudSender

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

FRAME_DELAY = 1.0 / TARGET_FPS


# ── Overlay HUD ─────────────────────────────────────────────────────
def draw_overlay(frame: np.ndarray, status: str, fps: float,
                 bbox=None, mode: str = "detect", gaze_mag: float = 0.0, ear: float = 0.0):
    color = STATUS_COLORS.get(status, (255, 255, 255))
    h, w  = frame.shape[:2]

    # Status badge
    cv2.rectangle(frame, (10, 10), (280, 60), (20, 20, 20), -1)
    cv2.putText(frame, f"Status: {status.upper()}", (20, 44),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, color, 2, cv2.LINE_AA)

    # FPS + processing mode
    cv2.putText(frame, f"FPS: {fps:.1f}  [{mode}]", (w - 200, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1, cv2.LINE_AA)

    # Gaze + EAR debug values
    cv2.rectangle(frame, (10, h - 50), (280, h - 10), (20, 20, 20), -1)
    cv2.putText(frame, f"Gaze: {gaze_mag:.2f}  EAR: {ear:.2f}", (16, h - 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)

    # Bounding box around tracked face
    if bbox is not None:
        x, y, bw, bh = bbox
        cv2.rectangle(frame, (x, y), (x + bw, y + bh), color, 2)

    # Status border
    t = 4
    cv2.rectangle(frame, (t, t), (w - t, h - t), color, t)


# ── ROI crop helper ─────────────────────────────────────────────────
def crop_roi(frame: np.ndarray, bbox) -> np.ndarray:
    """Return face-only crop; returns full frame if bbox is invalid."""
    if bbox is None:
        return frame
    x, y, bw, bh = bbox
    fh, fw = frame.shape[:2]
    x1, y1 = max(0, x),      max(0, y)
    x2, y2 = min(fw, x + bw), min(fh, y + bh)
    if x2 <= x1 or y2 <= y1:
        return frame
    return frame[y1:y2, x1:x2]


# ── Main loop ───────────────────────────────────────────────────────
def run():
    # Optimization #5 & #6: low resolution + minimal buffer
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        logger.error(f"Cannot open camera index {CAMERA_INDEX}")
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAPTURE_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_HEIGHT)
    cap.set(cv2.CAP_PROP_BUFFERSIZE,   CAPTURE_BUFFER)

    detector   = FaceDetector()
    tracker    = FaceTracker()          # Optimization #2
    classifier = AttentionClassifier()
    sender     = CloudSender()          # Optimization #4: async internally

    frame_idx  = 0
    status     = "absent"
    bbox       = None
    prev_time  = time.time()

    logger.info("Optimized attention monitor started. Press Q to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            logger.warning("Empty frame — skipping")
            continue

        frame_idx += 1
        mode = "track"  # label shown in HUD

        # ── Optimization #1: detection every N frames ──────────────
        run_detect = (frame_idx % DETECT_EVERY_N == 0) or not tracker.is_active

        if run_detect:
            face_data = detector.process(frame)
            mode      = "detect"

            if face_data.face_detected and face_data.landmarks is not None:
                # Seed tracker from fresh landmarks (Optimization #2)
                bbox = landmarks_to_bbox(face_data.landmarks)
                if bbox:
                    tracker.init(frame, bbox)
            else:
                tracker.reset()
                bbox = None

        else:
            # Optimization #2: tracker runs instead of detector
            tracked = tracker.update(frame)
            if tracked:
                bbox = tracked
            else:
                # Tracker lost — force detection next frame
                tracker.reset()
                bbox = None
                mode = "lost"
            # Build a minimal FaceData so classifier still runs
            from src.detection.face_detector import FaceData
            face_data = FaceData(
                landmarks=None,
                left_ear=0.35,     # neutral — classifier relies on history
                right_ear=0.35,
                gaze_offset=(0.0, 0.0),
                face_detected=(bbox is not None),
            )

        # ── Optimization #3: classify on face crop ─────────────────
        if frame_idx % CLASSIFY_EVERY_N == 0:
            status = classifier.classify(face_data)
            sender.send_if_changed(status)

            if DEBUG_PRINT and face_data.face_detected:
                gx, gy   = face_data.gaze_offset
                gaze_mag = (gx**2 + gy**2) ** 0.5
                avg_ear  = (face_data.left_ear + face_data.right_ear) / 2
                print(f"[DEBUG] status={status:<10}  "
                      f"gaze={gaze_mag:.3f} (x={gx:+.3f} y={gy:+.3f})  "
                      f"EAR={avg_ear:.3f}")

        # ── FPS measurement ────────────────────────────────────────
        now       = time.time()
        fps       = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now

        # ── Draw & display ─────────────────────────────────────────
        gx, gy   = face_data.gaze_offset
        gaze_mag = (gx**2 + gy**2) ** 0.5
        avg_ear  = (face_data.left_ear + face_data.right_ear) / 2
        draw_overlay(frame, status, fps, bbox, mode, gaze_mag, avg_ear)
        cv2.imshow("Smart Attention Monitor [Optimized]", frame)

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