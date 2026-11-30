"""
Re-send an alarm the Cosmos gate BLOCKED (Zayed, 2026-11-29).

Owner, 29 Nov: "yes build the re-send tool for blocked alerts".

The gate (cosmos_gate.py) keeps every blocked fall / fight / sleeping alarm in runtime/cosmos_gate/decisions.jsonl with
the full event, and the frames Cosmos judged in runtime/cosmos_shadow/frames/<gate id>/ (f01.jpg = the alarm frame).
When a person looks at those frames and decides Cosmos was WRONG, this tool sends that alarm on exactly as if Cosmos had
confirmed it: one Event + Alarm on the dashboard, and the e-mail / Telegram notifications of the classroom's flows.

  * The alarm keeps its REAL time (when it happened), not the time it is re-sent.
  * The still is cut from the alarm frame Cosmos saw (1296 px wide, half the camera resolution), with the same overlay
    as a normal alarm. No frames (e.g. "too many alarms held") -> it is sent without a picture.
  * metadata["cosmos_gate"] says what Cosmos answered and that a person re-sent it (resent_at, note).
  * One gate id always gets the SAME event id, and the dashboard ingest is idempotent on event_id, so re-sending the
    same alarm twice can never create a second alarm. Each re-send is logged in runtime/cosmos_gate/resent.jsonl.
  * Delivery goes through the live inference process's durable outbox (runtime/outbox/events.sqlite3), the same path
    every alarm takes; this tool waits until the dashboard has accepted it.

Run it INSIDE zayed-inference (host wrapper: tools/cosmos_gate_resend.sh):

    tools/cosmos_gate_resend.sh list                      # blocked alarms, newest first (--all: include re-sent ones)
    tools/cosmos_gate_resend.sh show GATE-camera_02-...   # everything recorded for one, and where its pictures are
    tools/cosmos_gate_resend.sh send GATE-camera_02-... --note "real fight, checked by <name>"
    tools/cosmos_gate_resend.sh send GATE-... --dry-run   # build it and write the still, send nothing
    tools/cosmos_gate_resend.sh review                    # one picture per blocked alarm (today) to check by eye
"""
import argparse
import copy
import hashlib
import json
import os
import sqlite3
import sys
import time
from datetime import datetime, timedelta, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

GATE_DIR = os.getenv("COSMOS_GATE_DIR", os.path.join(ROOT, "runtime", "cosmos_gate"))
SHADOW_DIR = os.getenv("COSMOS_SHADOW_DIR", os.path.join(ROOT, "runtime", "cosmos_shadow"))
CAMERAS_CACHE = os.getenv("CAMERA_CONFIG_CACHE", os.path.join(ROOT, "runtime", "cameras.cache.json"))
HOST_ROOT = "zayed_ai_inferencing"            # how the owner sees ROOT on the host, for printed picture paths
DUBAI = timezone(timedelta(hours=4))
LABELS = {"fall_detected": "Fall", "violence_detected": "Fight", "SLEEPING_DETECTED": "Sleeping"}


class ResendError(Exception):
    pass


# ------------------------------------------------------------------------------------------------ records
def load_decisions(gate_dir=GATE_DIR):
    path = os.path.join(gate_dir, "decisions.jsonl")
    rows = []
    if os.path.exists(path):
        with open(path) as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        rows.append(json.loads(line))
                    except ValueError:
                        pass
    return rows


def load_resent(gate_dir=GATE_DIR):
    path = os.path.join(gate_dir, "resent.jsonl")
    done = {}
    if os.path.exists(path):
        with open(path) as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if r.get("outcome") in ("delivered", "queued"):
                    done[r["gate_id"]] = r
    return done


def find_blocked(gate_id, gate_dir=GATE_DIR):
    rows = [r for r in load_decisions(gate_dir) if r.get("gate_id") == gate_id]
    if not rows:
        raise ResendError(f"no gate decision with id {gate_id} in {gate_dir}/decisions.jsonl")
    rec = rows[-1]
    if rec.get("decision") != "block":
        raise ResendError(f"{gate_id} was not blocked (decision: {rec.get('decision')}) - it already reached the "
                          f"dashboard")
    if not isinstance(rec.get("event"), dict):
        raise ResendError(f"{gate_id} has no saved event to send")
    return rec


def event_id_for(gate_id):
    """The same gate id always gives the same event id -> the dashboard can never hold two copies."""
    return "ZEV-" + hashlib.sha1(f"cosmos-gate-resend:{gate_id}".encode()).hexdigest()[:16].upper()


def observed(rec):
    """Epoch seconds of the alarm (observed_at, else its ISO timestamp), 0 if unknown."""
    try:
        return float(rec["observed_at"])
    except Exception:                                      # noqa: BLE001
        try:
            return datetime.fromisoformat(rec["timestamp"]).timestamp()
        except Exception:                                  # noqa: BLE001
            return 0.0


def when(rec):
    t = observed(rec)
    return datetime.fromtimestamp(t, DUBAI) if t else None


def frames_dir(rec, shadow_dir=SHADOW_DIR):
    rel = (rec.get("cosmos") or {}).get("frames_dir")
    return os.path.join(shadow_dir, rel) if rel else None


def host_path(path):
    return path.replace(ROOT, HOST_ROOT, 1) if path else path


def classroom_for(camera_id, cache=CAMERAS_CACHE):
    try:
        with open(cache) as fh:
            for cam in json.load(fh).get("cameras", []):
                if cam.get("camera_id") == camera_id:
                    return (cam.get("classroom") or {}).get("classroom_id") or ""
    except Exception:                                      # noqa: BLE001
        pass
    return ""


# ------------------------------------------------------------------------------------------------ building
def evidence_still(rec, shadow_dir=SHADOW_DIR):
    """(jpeg, width, height) cut from the alarm frame Cosmos saw, or (None, why)."""
    fdir = frames_dir(rec, shadow_dir)
    first = os.path.join(fdir, "f01.jpg") if fdir else None
    if not first or not os.path.exists(first):
        return None, "no frames were kept for this alarm"
    import cv2
    import numpy as np
    import evidence
    event = rec["event"]
    img = cv2.imdecode(np.fromfile(first, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None, f"could not read {host_path(first)}"
    scale = img.shape[1] / float(event.get("frame_width") or img.shape[1])
    bbox = [int(round(v * scale)) for v in (event.get("bbox") or [])]
    if len(bbox) != 4:
        return None, "the alarm has no box"
    crop = evidence.crop_bbox(img, bbox, overlay=(event.get("event_type"), event.get("metadata") or {}, None))
    if crop is None:
        return None, "the box is too small in the half-size frame"
    return crop, None


def build_event(rec, note="", now=None):
    event = copy.deepcopy(rec["event"])
    now = now or time.time()
    event["event_id"] = event_id_for(rec["gate_id"])
    event.setdefault("track_id", "")
    event.setdefault("confidence", 1.0)
    meta = event.setdefault("metadata", {})
    meta.pop("evidence", None)
    meta["cosmos_gate"] = {"decision": "block", "verified": rec.get("answer") not in (None, "unsure"),
                           "answer": rec.get("answer"), "reason": rec.get("reason"), "gate_id": rec["gate_id"],
                           "held_s": rec.get("held_s"), "resent": True,
                           "resent_at": datetime.fromtimestamp(now, timezone.utc).isoformat(timespec="seconds"),
                           "note": (note or "")[:300]}
    return event


def attach_still(event, still, store, observed_at):
    """Upload the still exactly as evidence.EvidencePipeline._process does and reference it from the event."""
    import uuid
    import evidence
    jpeg, width, height = still
    uid = uuid.uuid4().hex[:12]
    key = evidence.build_storage_key(event["camera_id"], event.get("track_id") or "", observed_at, uid)
    store.put(key, jpeg)
    event["metadata"]["evidence"] = {"uid": uid, "type": "crop", "storage_key": key, "backend": store.name,
                                     "mime_type": "image/jpeg", "width": width, "height": height, "bytes": len(jpeg)}
    return key


# ------------------------------------------------------------------------------------------------ sending
def make_sender():
    """The live outbox, WITHOUT starting a delivery thread: the running zayed-inference process delivers the row."""
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):     # importing events prints the live gate / shadow banners
        import dashboard
        import events
        import outbox
    events.set_classroom_resolver(classroom_for)
    return outbox.OutboxEventSender(dashboard.DASHBOARD_URL, dashboard.DASHBOARD_TOKEN, enrich=events.zayed_enrich,
                                    log=lambda m: None)


def wait_delivered(sender, event_id, wait):
    """'delivered' once the outbox row is gone (the dashboard answered 201 or 'duplicate'), 'rejected: ...' for a dead
    letter, 'queued' if still pending after `wait` s (it stays durable and is retried)."""
    end = time.time() + wait
    db = sqlite3.connect(sender.path, timeout=30)
    try:
        while True:
            row = db.execute("SELECT state, last_error FROM outbox WHERE event_id=?", (event_id,)).fetchone()
            if row is None:
                return "delivered", ""
            if row[0] == "dead":
                return "rejected", row[1] or ""
            if time.time() >= end:
                return "queued", row[1] or ""
            time.sleep(0.5)
    finally:
        db.close()


def clear_dead_letter(sender, event_id):
    """A previous attempt the dashboard REJECTED stays in the outbox as a dead letter with this event id, and the outbox
    ignores a second insert of the same id - so drop that one row first, letting a new attempt really be made."""
    db = sqlite3.connect(sender.path, timeout=30)
    try:
        db.execute("DELETE FROM outbox WHERE event_id=? AND state='dead'", (event_id,))
        db.commit()
    finally:
        db.close()


def log_resend(gate_dir, row):
    os.makedirs(gate_dir, exist_ok=True)
    with open(os.path.join(gate_dir, "resent.jsonl"), "a") as fh:
        fh.write(json.dumps(row, default=str) + "\n")


def resend(gate_id, note="", force=False, dry_run=False, gate_dir=GATE_DIR, shadow_dir=SHADOW_DIR, sender=None,
           store=None, wait=30.0, out=print):
    rec = find_blocked(gate_id, gate_dir)
    previous = load_resent(gate_dir).get(gate_id)
    if previous and not force:
        raise ResendError(f"{gate_id} was already re-sent at {previous.get('resent_at')} as {previous.get('event_id')} "
                          f"({previous.get('outcome')}). Use --force to queue it again (the dashboard still keeps "
                          f"one copy only).")
    event = build_event(rec, note)
    still, why = evidence_still(rec, shadow_dir)
    observed_at = observed(rec) or time.time()
    row = {"gate_id": gate_id, "event_id": event["event_id"], "event_type": event.get("event_type"),
           "camera_id": event.get("camera_id"), "timestamp": event.get("timestamp"),
           "resent_at": event["metadata"]["cosmos_gate"]["resent_at"], "note": note, "cosmos_answer": rec.get("answer")}
    if dry_run:
        preview = None
        if still is not None:
            preview = os.path.join(gate_dir, "resend_preview", f"{gate_id}.jpg")
            os.makedirs(os.path.dirname(preview), exist_ok=True)
            with open(preview, "wb") as fh:
                fh.write(still[0])
        out(json.dumps(event, indent=1, default=str))
        out(f"DRY RUN - nothing sent. Still: {host_path(preview) if preview else 'none (' + str(why) + ')'}")
        return dict(row, outcome="dry_run", still=preview)
    if still is not None:
        try:
            if store is None:
                import evidence
                store = evidence.make_store()
            row["evidence_key"] = attach_still(event, still, store, observed_at)
        except Exception as exc:                           # noqa: BLE001 - the alarm still goes, without a picture
            event["metadata"].pop("evidence", None)
            why = f"picture upload failed: {type(exc).__name__}: {exc}"[:200]
    if why:
        row["no_picture"] = why
        out(f"note: sent without a picture - {why}")
    sender = sender or make_sender()
    clear_dead_letter(sender, event["event_id"])
    sender.submit(event, notable=True)
    outcome, detail = wait_delivered(sender, event["event_id"], wait) if wait else ("queued", "")
    row.update(outcome=outcome, detail=detail)
    log_resend(gate_dir, row)
    return row


# ------------------------------------------------------------------------------------------------ review sheet
def frame_times(gate_id, shadow_dir=SHADOW_DIR):
    """Seconds of each frame relative to the LAST one, from the worker's verdict record (None if not found)."""
    path = os.path.join(shadow_dir, "verdicts.jsonl")
    found = None
    if os.path.exists(path):
        with open(path) as fh:
            for line in fh:
                if gate_id in line:
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue
                    if r.get("event_id") == gate_id and r.get("frame_t_rel"):
                        found = r["frame_t_rel"]
    return found


def review_sheet(rec, out_dir, shadow_dir=SHADOW_DIR):
    """One JPEG per blocked alarm for a person to judge: the 4 frames Cosmos saw with the alarm box drawn on each
    (top), and the boxed area of each frame enlarged (bottom). Returns the path, or None when no frames were kept."""
    import cv2
    import numpy as np
    fdir = frames_dir(rec, shadow_dir)
    if not fdir or not os.path.isdir(fdir):
        return None
    names = sorted(f for f in os.listdir(fdir) if f.endswith(".jpg"))
    frames = [cv2.imdecode(np.fromfile(os.path.join(fdir, n), dtype=np.uint8), cv2.IMREAD_COLOR) for n in names]
    frames = [f for f in frames if f is not None][:4]
    if not frames:
        return None
    event = rec.get("event") or {}
    scale = frames[0].shape[1] / float(event.get("frame_width") or frames[0].shape[1])
    box = [int(round(v * scale)) for v in (event.get("bbox") or [])]
    times = frame_times(rec["gate_id"], shadow_dir) or []
    if len(times) == len(frames):
        times = [t - times[0] for t in times]
    else:
        times = [None] * len(frames)
    W = 960
    tiles, zooms = [], []
    for i, f in enumerate(frames):
        h, w = f.shape[:2]
        z = None
        if len(box) == 4:
            x1, y1, x2, y2 = box
            pw, ph = int((x2 - x1) * 0.35), int((y2 - y1) * 0.35)
            cx1, cy1, cx2, cy2 = max(0, x1 - pw), max(0, y1 - ph), min(w, x2 + pw), min(h, y2 + ph)
            if cx2 > cx1 and cy2 > cy1:
                z = f[cy1:cy2, cx1:cx2].copy()
                cv2.rectangle(z, (x1 - cx1, y1 - cy1), (x2 - cx1, y2 - cy1), (0, 0, 255), 2)
            f = f.copy()
            cv2.rectangle(f, (x1, y1), (x2, y2), (0, 0, 255), 3)
        t = f.copy() if f.shape[1] == W else cv2.resize(f, (W, int(round(h * W / w))))
        label = ("ALARM frame" if i == 0 else f"frame {i + 1}") + (
            f"  +{times[i]:.0f} s" if times[i] is not None and i else "")
        cv2.rectangle(t, (0, 0), (W, 34), (0, 0, 0), -1)
        cv2.putText(t, label, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        tiles.append(t)
        zooms.append(z)
    while len(tiles) < 4:
        tiles.append(np.zeros_like(tiles[0]))
        zooms.append(None)
    th = tiles[0].shape[0]
    grid = np.vstack([np.hstack(tiles[:2]), np.hstack([cv2.resize(x, (W, th)) for x in tiles[2:4]])])
    ZW, ZH = grid.shape[1] // 4, 540
    strip = []
    for i, z in enumerate(zooms):
        cell = np.zeros((ZH, ZW, 3), np.uint8)
        if z is not None and z.size:
            k = min(ZW / z.shape[1], (ZH - 34) / z.shape[0])
            zz = cv2.resize(z, (max(1, int(z.shape[1] * k)), max(1, int(z.shape[0] * k))), interpolation=cv2.INTER_CUBIC)
            y0, x0 = 34 + (ZH - 34 - zz.shape[0]) // 2, (ZW - zz.shape[1]) // 2
            cell[y0:y0 + zz.shape[0], x0:x0 + zz.shape[1]] = zz
        cv2.putText(cell, ("ALARM" if i == 0 else f"frame {i + 1}") + " - close-up", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        strip.append(cell)
    t = when(rec)
    head = np.zeros((60, grid.shape[1], 3), np.uint8)
    title = (f"{LABELS.get(rec.get('event_type'), rec.get('event_type'))} alarm  {rec.get('camera_id')}  "
             f"{t:%a %d %b %H:%M:%S} Dubai   Cosmos: {rec.get('answer')} -> {str(rec.get('decision')).upper()}   "
             f"{rec['gate_id']}" if t else rec["gate_id"])
    cv2.putText(head, title, (12, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    sheet = np.vstack([head, grid, np.hstack(strip)])
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{t:%Y%m%d_%H%M%S}_{rec.get('camera_id')}_{rec['gate_id']}.jpg" if t
                        else f"{rec['gate_id']}.jpg")
    cv2.imwrite(path, sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return path


# ------------------------------------------------------------------------------------------------ CLI
def line(rec, resent):
    t = when(rec)
    r = resent.get(rec.get("gate_id"))
    return (f"{t:%a %d %b %H:%M:%S}" if t else "?" * 19) + (
        f"  {rec.get('camera_id', '?'):9}  {LABELS.get(rec.get('event_type'), rec.get('event_type')):8}  "
        f"cosmos: {str(rec.get('answer') or '-'):6}  {rec.get('gate_id')}"
        + (f"  RE-SENT {r.get('resent_at')}" if r else ""))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Re-send an alarm the Cosmos gate blocked.")
    ap.add_argument("--dir", default=GATE_DIR, help="gate record folder (default: the live one)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("list", help="blocked alarms, newest first")
    p.add_argument("--all", action="store_true", help="also show the ones already re-sent")
    p.add_argument("--days", type=float, default=7.0)
    p = sub.add_parser("show", help="everything recorded for one blocked alarm")
    p.add_argument("gate_id")
    p = sub.add_parser("review", help="make one picture per blocked alarm to check by eye (runtime/cosmos_gate/review/)")
    p.add_argument("gate_id", nargs="*", help="default: every blocked alarm of the last --days")
    p.add_argument("--days", type=float, default=1.0)
    p = sub.add_parser("send", help="send a blocked alarm to the dashboard, e-mail and Telegram")
    p.add_argument("gate_id", nargs="+")
    p.add_argument("--note", default="", help="why it is re-sent / who checked it (stored on the alarm)")
    p.add_argument("--yes", action="store_true", help="do not ask for confirmation")
    p.add_argument("--force", action="store_true", help="queue again even if already re-sent")
    p.add_argument("--dry-run", action="store_true", help="build it and write the still, send nothing")
    a = ap.parse_args(argv)

    if a.cmd == "list":
        resent = load_resent(a.dir)
        since = time.time() - a.days * 86400
        rows = [r for r in load_decisions(a.dir) if r.get("decision") == "block"
                and observed(r) >= since and (a.all or r.get("gate_id") not in resent)]
        if not rows:
            print(f"no blocked alarms in the last {a.days:g} days" + ("" if a.all else " that are not re-sent yet"))
            return 0
        for r in sorted(rows, key=observed, reverse=True):
            print(line(r, resent))
        print(f"\n{len(rows)} blocked. Pictures: {host_path(SHADOW_DIR)}/frames/<gate id>/  (f01.jpg = alarm frame)")
        return 0

    if a.cmd == "review":
        out_dir = os.path.join(a.dir, "review")
        if a.gate_id:
            recs = []
            for g in a.gate_id:
                try:
                    recs.append(find_blocked(g, a.dir))
                except ResendError as exc:
                    print(exc)
        else:
            since = time.time() - a.days * 86400
            recs = [r for r in load_decisions(a.dir) if r.get("decision") == "block" and observed(r) >= since]
        made = 0
        for r in sorted(recs, key=observed):
            path = review_sheet(r, out_dir)
            print(f"{line(r, {})}\n    -> {host_path(path) if path else 'no pictures kept'}")
            made += bool(path)
        print(f"\n{made} review picture(s) in {host_path(out_dir)}/ - open them in VS Code (or any image viewer). "
              f"Red box = the person the detector flagged. If one is a real alarm: send <gate id> --note \"...\"")
        return 0

    if a.cmd == "show":
        try:
            rec = find_blocked(a.gate_id, a.dir)
        except ResendError as exc:
            print(exc)
            return 1
        print(line(rec, load_resent(a.dir)))
        print(f"reason: {rec.get('reason')}   held {rec.get('held_s')} s")
        fdir = frames_dir(rec)
        if fdir and os.path.isdir(fdir):
            print(f"pictures Cosmos saw: {host_path(fdir)}/  " + " ".join(sorted(os.listdir(fdir))))
        else:
            print("pictures: none kept")
        print("event: " + json.dumps(rec.get("event"), default=str))
        return 0

    status = 0
    for gate_id in a.gate_id:
        try:
            rec = find_blocked(gate_id, a.dir)
            print(line(rec, load_resent(a.dir)))
            if not (a.yes or a.dry_run):
                answer = input("Send this alarm to the dashboard, e-mail and Telegram? [y/N] ").strip().lower()
                if answer not in ("y", "yes"):
                    print("not sent")
                    continue
            r = resend(gate_id, note=a.note, force=a.force, dry_run=a.dry_run, gate_dir=a.dir)
            if r["outcome"] == "delivered":
                print(f"DELIVERED as {r['event_id']} - it is on the dashboard now (alarm time {r['timestamp']})")
            elif r["outcome"] == "queued":
                print(f"QUEUED as {r['event_id']} - not yet accepted by the dashboard; the outbox keeps retrying "
                      f"({r.get('detail') or 'is zayed-inference running?'})")
            elif r["outcome"] == "rejected":
                print(f"REJECTED by the dashboard: {r.get('detail')}")
                status = 1
        except ResendError as exc:
            print(f"{gate_id}: {exc}")
            status = 1
    return status


if __name__ == "__main__":
    sys.exit(main())
