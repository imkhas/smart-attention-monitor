import os
from dotenv import load_dotenv

load_dotenv()

# Camera
CAMERA_INDEX = int(os.getenv("CAMERA_INDEX", 0))
TARGET_FPS   = int(os.getenv("PROCESSING_FPS", 15))

# Classification thresholds
EYE_CLOSED_THRESHOLD = 0.25   # EAR below this → eyes closed
GAZE_DEVIATION_MAX   = 30     # pixels from frame centre; beyond this → distracted
FACE_ABSENT_FRAMES   = 20     # consecutive frames without face → absent

# Smoothing (majority vote window)
SMOOTHING_WINDOW = int(os.getenv("SMOOTHING_WINDOW", 10))

# IoT / cloud
FIREBASE_PROJECT_ID    = os.getenv("FIREBASE_PROJECT_ID")
FIREBASE_DATABASE_URL  = os.getenv("FIREBASE_DATABASE_URL")
FIREBASE_KEY_PATH      = os.getenv("FIREBASE_SERVICE_ACCOUNT_KEY", "config/serviceAccountKey.json")
THINGSPEAK_API_KEY     = os.getenv("THINGSPEAK_API_KEY")
THINGSPEAK_CHANNEL_ID  = os.getenv("THINGSPEAK_CHANNEL_ID")

# Status display colours (BGR for OpenCV)
STATUS_COLORS = {
    "focused":    (50, 200, 50),
    "distracted": (0, 165, 255),
    "absent":     (50, 50, 220),
}