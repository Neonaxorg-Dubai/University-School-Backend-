"""
Cosmos ALARM GATE (Zayed, 2026-11-29).

Owner, 29 Nov: "run cosmos with this lean 4 method, and control the alert reach the dashboard and channel with cosmos
decision, so never reach the false to our system".

A fall / fight / sleeping alarm is HELD here instead of being sent. Cosmos-Reason2 (cosmos-worker POST /verify, lean4:
the alarm frame + 3 live frames 4 s apart, verdict only) is asked the validated question for that family:

    Cosmos confirms (fall "yes", fight "fight"/"assault", sleep "yes")  -> the alarm is sent exactly as before
                                                                           (+ metadata["cosmos_gate"]), ~15-30 s late
    Cosmos rejects  (fall "no",  fight "none",            sleep "no")   -> NOT sent: no event, no alarm, no e-mail /
                                                                           Telegram. Recorded in runtime/cosmos_gate/
                                                                           decisions.jsonl (+ the frames Cosmos saw)
    "unsure"                                                            -> COSMOS_GATE_ON_UNSURE (pass | block)
    no answer (worker down, model down, brake, timeout, error)          -> COSMOS_GATE_ON_ERROR  (pass | block)

Every other event type (unattended object, tamper, occupancy, face, ...) never comes here and is sent as before.

TURN IT OFF (alarms flow straight to the dashboard again, nothing held):
  * touch runtime/cosmos_gate/off                       - within 10 s, no restart;
  * COSMOS_GATE_ENABLED=0 + recreate zayed-inference    - the gate is fully inert.

Never raises into the alarm path: any internal fault falls back to COSMOS_GATE_ON_ERROR for that alarm.
"""
import base64
import json
import os
import threading
import time

ENABLED = os.getenv("COSMOS_GATE_ENABLED", "0").strip() == "1"
URL = os.getenv("COSMOS_GATE_URL", os.getenv("COSMOS_SHADOW_URL", "http://cosmos-worker:8090")).rstrip("/")
OFF_FILE = os.getenv("COSMOS_GATE_OFF_FILE", "/app/runtime/cosmos_gate/off")
OUT_DIR = os.getenv("COSMOS_GATE_DIR", "/app/runtime/cosmos_gate")
TIMEOUT = float(os.getenv("COSMOS_GATE_TIMEOUT", "90"))
ON_ERROR = os.getenv("COSMOS_GATE_ON_ERROR", "pass").strip().lower()       # pass | block
ON_UNSURE = os.getenv("COSMOS_GATE_ON_UNSURE", "pass").strip().lower()     # pass | block
MAX_HELD = int(os.getenv("COSMOS_GATE_MAX_HELD", "8"))
OFF_CHECK_SECONDS = 10.0
FRAME_WIDTH = 1296

FAMILIES = {"fall_detected": "fall", "violence_detected": "fight", "SLEEPING_DETECTED": "sleep"}
TYPES = {t.strip() for t in os.getenv("COSMOS_GATE_TYPES", ",".join(FAMILIES)).split(",") if t.strip() in FAMILIES}
CONFIRM = {"fall": {"yes"}, "fight": {"fight", "assault"}, "sleep": {"yes"}}
REJECT = {"fall": {"no"}, "fight": {"none"}, "sleep": {"no"}}

stats = {"held": 0, "passed": 0, "blocked": 0, "unverified_passed": 0, "unverified_blocked": 0, "errors": 0}
_lock = threading.Lock()
_held = [0]
_off = {"checked": 0.0, "off": False}


def _switched_off():
    now = time.monotonic()
    if now - _off["checked"] >= OFF_CHECK_SECONDS:
        _off["checked"] = now
        try:
            _off["off"] = os.path.exists(OFF_FILE)
        except Exception:                                  # noqa: BLE001
            _off["off"] = False
    return _off["off"]


def applies(event):
    """True when this event would be held for a Cosmos decision right now."""
    try:
        return ENABLED and event.get("event_type") in TYPES and not _switched_off()
    except Exception:                                      # noqa: BLE001
        return False


def decide(family, reply):
    """(decision "pass" | "block", reason) for one /verify reply (None = no reply)."""
    answer = (reply or {}).get("answer")
    if answer in CONFIRM.get(family, ()):
        return "pass", f"cosmos: {answer}"
    if answer in REJECT.get(family, ()):
        return "block", f"cosmos: {answer}"
    if answer == "unsure":
        return ("block" if ON_UNSURE == "block" else "pass"), "cosmos: unsure"
    why = (reply or {}).get("reason") or (reply or {}).get("status") or "no reply"
    return ("block" if ON_ERROR == "block" else "pass"), f"no verdict ({why})"


def _small(frame):
    if frame is None:
        return None
    import cv2
    h, w = frame.shape[:2]
    if w <= FRAME_WIDTH:
        return frame.copy()
    return cv2.resize(frame, (FRAME_WIDTH, int(round(h * FRAME_WIDTH / w))), interpolation=cv2.INTER_LINEAR)


def _record(rec):
    try:
        os.makedirs(OUT_DIR, exist_ok=True)
        rec = {"written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **rec}
        with _lock, open(os.path.join(OUT_DIR, "decisions.jsonl"), "a") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")
    except Exception as exc:                               # noqa: BLE001
        print(f"[COSMOS-GATE] could not write decision: {type(exc).__name__}: {exc}", flush=True)


def _ask(payload, post=None):
    import requests
    post = post or requests.post
    try:
        r = post(f"{URL}/verify", data=json.dumps(payload, default=str), headers={"Content-Type": "application/json"},
                 timeout=(3, TIMEOUT))
        if r.status_code >= 300:
            return {"status": f"http_{r.status_code}", "answer": None}
        return r.json()
    except Exception as exc:                               # noqa: BLE001
        return {"status": "unreachable", "answer": None, "reason": f"{type(exc).__name__}: {str(exc)[:160]}"}


def _work(gate_id, event, small, deliver, observed_at, held_at, post=None):
    family = FAMILIES[event["event_type"]]
    reply, decision, reason = None, None, None
    try:
        payload = {"event_id": gate_id, "kind": "gate", "family": family, "event_type": event.get("event_type"),
                   "camera_id": event.get("camera_id"), "timestamp": event.get("timestamp"), "bbox": event.get("bbox"),
                   "frame_width": event.get("frame_width"), "frame_height": event.get("frame_height"),
                   "observed_at": observed_at, "hooked_at": held_at, "metadata": event.get("metadata") or {}}
        if small is not None:
            import cv2
            ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if ok:
                payload["frame_jpeg_b64"] = base64.b64encode(buf.tobytes()).decode()
                payload["frame_scale"] = small.shape[1] / float(event.get("frame_width") or small.shape[1])
        reply = _ask(payload, post=post)
        decision, reason = decide(family, reply)
    except Exception as exc:                               # noqa: BLE001
        stats["errors"] += 1
        decision, reason = ("block" if ON_ERROR == "block" else "pass"), f"gate error ({type(exc).__name__}: {exc})"[:300]
    held_s = round(time.time() - held_at, 1)
    verified = (reply or {}).get("answer") not in (None, "unsure")
    key = ("passed" if decision == "pass" else "blocked") if verified else (
        "unverified_passed" if decision == "pass" else "unverified_blocked")
    stats[key] += 1
    rec = {"gate_id": gate_id, "event_type": event.get("event_type"), "camera_id": event.get("camera_id"),
           "timestamp": event.get("timestamp"), "observed_at": observed_at, "held_s": held_s, "decision": decision,
           "reason": reason, "answer": (reply or {}).get("answer"), "cosmos": reply, "on_error": ON_ERROR,
           "on_unsure": ON_UNSURE}
    if decision == "pass":
        try:
            meta = event.setdefault("metadata", {})
            if isinstance(meta, dict):
                meta["cosmos_gate"] = {"decision": "pass", "verified": verified, "answer": (reply or {}).get("answer"),
                                       "gate_id": gate_id, "held_s": held_s}
            rec["delivered"] = deliver()
        except Exception as exc:                           # noqa: BLE001
            stats["errors"] += 1
            rec["delivered"] = f"deliver failed: {type(exc).__name__}: {exc}"[:300]
    else:
        rec["event"] = event                                # kept so a wrongly blocked alarm can be reviewed / re-sent
    _record(rec)
    with _lock:
        _held[0] -= 1
    print(f"[COSMOS-GATE] {event.get('event_type')} {event.get('camera_id')} -> {decision.upper()} ({reason}) "
          f"held {held_s} s  {json.dumps(stats)}", flush=True)


def take(event, frame, observed_at, deliver, post=None):
    """Hold this alarm for a Cosmos decision. Returns True when the gate owns it (it will call deliver() itself if the
    alarm passes), False when the caller must send it now. Never raises."""
    try:
        if not applies(event):
            return False
        small = _small(frame)                               # copy now: the caller drops its frame right after this call
        with _lock:
            if _held[0] >= MAX_HELD:
                full = True
            else:
                full = False
                _held[0] += 1
        held_at = time.time()
        gate_id = f"GATE-{event.get('camera_id')}-{int((observed_at or held_at) * 1000)}"
        if full:
            if ON_ERROR == "block":
                stats["unverified_blocked"] += 1
                _record({"gate_id": gate_id, "event_type": event.get("event_type"), "camera_id": event.get("camera_id"),
                         "timestamp": event.get("timestamp"), "decision": "block", "reason": "too many alarms held",
                         "event": event})
                return True
            stats["unverified_passed"] += 1
            return False
        stats["held"] += 1
        try:
            threading.Thread(target=_work, args=(gate_id, event, small, deliver, observed_at, held_at, post),
                             name="cosmos-gate", daemon=True).start()
        except Exception:                                   # noqa: BLE001
            with _lock:
                _held[0] -= 1
            raise
        return True
    except Exception as exc:                               # noqa: BLE001
        stats["errors"] += 1
        print(f"[COSMOS-GATE] take failed (alarm sent unverified): {type(exc).__name__}: {exc}", flush=True)
        return False


if ENABLED:
    print(f"[COSMOS-GATE] enabled -> {URL}/verify for {sorted(TYPES)}; on error {ON_ERROR}, on unsure {ON_UNSURE}; "
          f"off file {OFF_FILE}", flush=True)
