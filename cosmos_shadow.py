"""
Cosmos SHADOW hook (Zayed, 2026-11-25) - one-day test of Cosmos-Reason2-8B running beside live CCTV inference.

The owner wants to know whether this GB10 can run Cosmos while CCTV inference keeps running. Load chosen: ALARMS ONLY -
every fall / fight / sleeping alarm, and every camera_01 sleeping-shadow candidate, is handed to the Cosmos worker
(cosmos_worker.py, compose profile "cosmos") for an independent verdict.

SHADOW ONLY. Nothing here can change an alarm: notify() is called after the event has been handed to the sender, it
never raises, never blocks the caller for more than a frame resize, and the verdict goes only to files under
runtime/cosmos_shadow/ (written by the worker). No alarm is created, suppressed, closed or changed; no notification.

TURN IT OFF (any of):
  * COSMOS_SHADOW_ENABLED=0 in docker-compose.yml + recreate zayed-inference  - the hook is fully inert;
  * touch runtime/cosmos_shadow/off                                           - stops within 10 s, no restart;
  * stop the worker (docker compose --profile cosmos stop)                    - posts fail fast and are dropped.
"""
import base64
import json
import os
import queue
import threading
import time

ENABLED = os.getenv("COSMOS_SHADOW_ENABLED", "0").strip() == "1"
URL = os.getenv("COSMOS_SHADOW_URL", "http://cosmos-worker:8090").rstrip("/")
OFF_FILE = os.getenv("COSMOS_SHADOW_OFF_FILE", "/app/runtime/cosmos_shadow/off")
POST_TIMEOUT = float(os.getenv("COSMOS_SHADOW_POST_TIMEOUT", "2.0"))
EVENT_ID_WAIT = 10.0           # the outbox assigns event_id asynchronously; wait this long for it on the worker thread
OFF_CHECK_SECONDS = 10.0
FRAME_WIDTH = 1296
QUEUE_SIZE = 4

# event type -> question family asked of Cosmos (the validated prompts in cosmos_worker.py)
FAMILIES = {"fall_detected": "fall", "violence_detected": "fight", "SLEEPING_DETECTED": "sleep"}

_q = queue.Queue(maxsize=QUEUE_SIZE)
_thread = None
_lock = threading.Lock()
_off = {"checked": 0.0, "off": False}
stats = {"queued": 0, "dropped": 0, "posted": 0, "post_errors": 0, "skipped_off": 0}
_last_log = [0.0]


def _log(msg):
    now = time.time()
    if now - _last_log[0] >= 60.0:
        _last_log[0] = now
        print(f"[COSMOS-SHADOW] {msg} {json.dumps(stats)}", flush=True)


def _switched_off():
    now = time.monotonic()
    if now - _off["checked"] >= OFF_CHECK_SECONDS:
        _off["checked"] = now
        try:
            _off["off"] = os.path.exists(OFF_FILE)
        except Exception:                                  # noqa: BLE001
            _off["off"] = False
    return _off["off"]


def _small(frame):
    """1296-px copy of the frame (cv2 resize allocates, so the caller's frame is never held)."""
    if frame is None:
        return None
    import cv2
    h, w = frame.shape[:2]
    if w <= FRAME_WIDTH:
        return frame.copy()
    return cv2.resize(frame, (FRAME_WIDTH, int(round(h * FRAME_WIDTH / w))), interpolation=cv2.INTER_LINEAR)


def _ensure_thread():
    global _thread
    with _lock:
        if _thread is None or not _thread.is_alive():
            _thread = threading.Thread(target=_run, name="cosmos-shadow", daemon=True)
            _thread.start()


def _run():
    import cv2
    import requests
    session = requests.Session()
    while True:
        job = _q.get()
        try:
            event, small, extra = job
            deadline = time.time() + EVENT_ID_WAIT
            while not event.get("event_id") and time.time() < deadline and extra.get("kind") == "alarm":
                time.sleep(0.25)
            payload = {**extra, "event_id": event.get("event_id") or extra.get("fallback_id"),
                       "event_type": event.get("event_type"), "camera_id": event.get("camera_id"),
                       "timestamp": event.get("timestamp"), "bbox": event.get("bbox"),
                       "frame_width": event.get("frame_width"), "frame_height": event.get("frame_height"),
                       "metadata": event.get("metadata") or {}}
            if small is not None:
                ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 90])
                if ok:
                    payload["frame_jpeg_b64"] = base64.b64encode(buf.tobytes()).decode()
                    payload["frame_scale"] = small.shape[1] / float(event.get("frame_width") or small.shape[1])
            r = session.post(f"{URL}/alarm", data=json.dumps(payload, default=str),
                             headers={"Content-Type": "application/json"}, timeout=POST_TIMEOUT)
            stats["posted"] += 1
            if r.status_code >= 300:
                stats["post_errors"] += 1
                _log(f"worker answered {r.status_code}")
        except Exception as exc:                           # noqa: BLE001 - never kill the thread
            stats["post_errors"] += 1
            _log(f"post failed (contained): {type(exc).__name__}: {str(exc)[:120]}")


def notify(kind, event, frame=None, observed_at=None):
    """Hand one alarm (kind "alarm": an event dict as built by events.build_event) or one sleeping-shadow record
    (kind "sleep_shadow": a dict with camera_id, event_type, bbox, ...) to the Cosmos worker. Never raises."""
    try:
        if not ENABLED:
            return False
        if FAMILIES.get(event.get("event_type")) is None:
            return False
        if _switched_off():
            stats["skipped_off"] += 1
            return False
        small = _small(frame)
        extra = {"kind": kind, "family": FAMILIES[event["event_type"]], "observed_at": observed_at,
                 "hooked_at": time.time(),
                 "fallback_id": f"COS-{event.get('camera_id')}-{int((observed_at or time.time()) * 1000)}"}
        try:
            _q.put_nowait((event, small, extra))
            stats["queued"] += 1
        except queue.Full:
            stats["dropped"] += 1
            _log("queue full - dropped")
            return False
        _ensure_thread()
        return True
    except Exception as exc:                               # noqa: BLE001 - the alarm path must never see this
        stats["post_errors"] += 1
        _log(f"notify failed (contained): {type(exc).__name__}: {str(exc)[:120]}")
        return False


if ENABLED:
    print(f"[COSMOS-SHADOW] enabled -> {URL} (off file {OFF_FILE}); shadow only, never changes an alarm", flush=True)
