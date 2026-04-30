"""
IoT communication layer.
Sends JSON payload to Firebase Realtime Database and/or ThingSpeak.
Payload format: { "status": "focused", "timestamp": "...", "session": "abc12345" }
"""
import json
import time
import uuid
import logging
import requests
from datetime import datetime, timezone
from config.settings import (
    FIREBASE_DATABASE_URL,
    FIREBASE_KEY_PATH,
    THINGSPEAK_API_KEY,
)

logger     = logging.getLogger(__name__)
SESSION_ID = str(uuid.uuid4())[:8]

STATUS_TO_FIELD = {"focused": 1, "distracted": 2, "absent": 3}


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


# ── Firebase sender ─────────────────────────────────────────────────
class FirebaseSender:
    def __init__(self):
        try:
            import firebase_admin
            from firebase_admin import credentials, db
            cred = credentials.Certificate(FIREBASE_KEY_PATH)
            firebase_admin.initialize_app(cred, {"databaseURL": FIREBASE_DATABASE_URL})
            self._db = db
            self._ok = True
        except Exception as e:
            logger.warning(f"Firebase unavailable: {e}")
            self._ok = False

    def send(self, status: str):
        if not self._ok:
            return
        try:
            ref = self._db.reference(f"sessions/{SESSION_ID}/latest")
            ref.set({"status": status, "timestamp": _timestamp()})
        except Exception as e:
            logger.error(f"Firebase send error: {e}")


# ── ThingSpeak sender ───────────────────────────────────────────────
class ThingSpeakSender:
    _URL = "https://api.thingspeak.com/update"

    def send(self, status: str):
        if not THINGSPEAK_API_KEY:
            return
        field = STATUS_TO_FIELD.get(status, 3)
        try:
            requests.post(
                self._URL,
                data={"api_key": THINGSPEAK_API_KEY, f"field{field}": 1},
                timeout=3,
            )
        except Exception as e:
            logger.error(f"ThingSpeak send error: {e}")


# ── Unified sender ──────────────────────────────────────────────────
class CloudSender:
    """Tries Firebase, then ThingSpeak. Rate-limits sends by status change."""

    def __init__(self):
        self._fb         = FirebaseSender()
        self._ts         = ThingSpeakSender()
        self._last_sent  = ""
        self._last_time  = 0.0

    def send_if_changed(self, status: str, min_interval: float = 1.0):
        now = time.time()
        if status == self._last_sent and (now - self._last_time) < min_interval:
            return
        payload = {"status": status, "timestamp": _timestamp(), "session": SESSION_ID}
        logger.info(f"IoT → {json.dumps(payload)}")
        self._fb.send(status)
        self._ts.send(status)
        self._last_sent = status
        self._last_time = now