import os
from dotenv import load_dotenv

load_dotenv()

# ── Camera ──────────────────────────────────────────────────────────
CAMERA_INDEX       = int(os.getenv("CAMERA_INDEX", 0))
TARGET_FPS         = int(os.getenv("PROCESSING_FPS", 30))
CAPTURE_WIDTH      = 640    # Optimization #6: fixed low resolution
CAPTURE_HEIGHT     = 480
CAPTURE_BUFFER     = 1      # Optimization #6: drop stale frames

# ── Frame skipping (Optimization #1) ────────────────────────────────
DETECT_EVERY_N     = 4      # run face detection every N frames
CLASSIFY_EVERY_N   = 2      # run classifier every N frames

# ── Classification thresholds ───────────────────────────────────────
EYE_CLOSED_THRESHOLD = 0.22   # EAR below this → eyes closed (lowered slightly)

# Gaze is now a NORMALISED score 0.0–1.0 (not pixels).
# 0.0 = looking straight, 1.0 = fully turned away.
# 0.35 means ~35% deviation triggers distracted — tune this if needed:
#   too many false positives → raise to 0.45
#   not sensitive enough    → lower to 0.25
GAZE_DEVIATION_MAX   = 0.35

FACE_ABSENT_FRAMES   = 20     # consecutive no-face frames → absent

# ── Debug mode (prints raw gaze/EAR values to terminal) ─────────────
DEBUG_PRINT = True            # set False to silence terminal output

# ── Smoothing (majority vote window) ────────────────────────────────
SMOOTHING_WINDOW = int(os.getenv("SMOOTHING_WINDOW", 10))

# ── IoT / cloud ──────────────────────────────────────────────────────
FIREBASE_PROJECT_ID    = os.getenv("FIREBASE_PROJECT_ID")
FIREBASE_DATABASE_URL  = os.getenv("FIREBASE_DATABASE_URL")
FIREBASE_KEY_PATH      = os.getenv("FIREBASE_SERVICE_ACCOUNT_KEY", "config/serviceAccountKey.json")
THINGSPEAK_API_KEY     = os.getenv("THINGSPEAK_API_KEY")
THINGSPEAK_CHANNEL_ID  = os.getenv("THINGSPEAK_CHANNEL_ID")

# ── Status display colours (BGR for OpenCV) ──────────────────────────
STATUS_COLORS = {
    "focused":    (50, 200, 50),
    "distracted": (0, 165, 255),
    "absent":     (50, 50, 220),
}