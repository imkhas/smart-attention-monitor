"""
IoT communication layer — Optimization #5: Async cloud sending.

All network I/O happens in a background thread via a queue.
The main loop never blocks waiting for HTTP responses.

Payload format: { "status": "focused", "timestamp": "...", "session": "abc12345" }
"""
import json
import time
import uuid
import queue
import logging
import threading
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
            self._db.reference(f"sessions/{SESSION_ID}/latest").set(
                {"status": status, "timestamp": _timestamp()}
            )
        except Exception as e:
            logger.error(f"Firebase error: {e}")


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
            logger.error(f"ThingSpeak error: {e}")


# ── Async wrapper ───────────────────────────────────────────────────
class CloudSender:
    """
    Puts status updates onto a queue; a daemon thread drains it.
    The main video loop is NEVER blocked by network I/O.
    """

    def __init__(self):
        self._fb        = FirebaseSender()
        self._ts_sender = ThingSpeakSender()
        self._queue: queue.Queue = queue.Queue(maxsize=10)
        self._last_sent = ""
        self._last_time = 0.0

        # Background worker thread
        self._worker = threading.Thread(target=self._drain, daemon=True)
        self._worker.start()

    # ── Called from main loop (non-blocking) ────────────────────────
    def send_if_changed(self, status: str, min_interval: float = 1.0):
        now = time.time()
        if status == self._last_sent and (now - self._last_time) < min_interval:
            return
        self._last_sent = status
        self._last_time = now
        payload = {"status": status, "timestamp": _timestamp(), "session": SESSION_ID}
        try:
            self._queue.put_nowait(payload)
            logger.debug(f"Queued → {json.dumps(payload)}")
        except queue.Full:
            logger.warning("Cloud queue full — dropping update")

    # ── Background thread ────────────────────────────────────────────
    def _drain(self):
        while True:
            payload = self._queue.get()
            status  = payload["status"]
            logger.info(f"IoT → {json.dumps(payload)}")
            self._fb.send(status)
            self._ts_sender.send(status)
            self._queue.task_done()