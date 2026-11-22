"""
Sleeping in class (Zayed) - SLEEPING_DETECTED.

Pose, not boxes: a seated student's box barely changes between sitting up and slumping over the
desk. Every SLEEP_SAMPLE_SECONDS per armed camera one frame is handed to a worker thread, which
runs the SHARED YOLO26L-pose @960 runtime (pose_l960_runtime: the same engine and frame cache
Fall uses, so a frame both need is inferred once) and matches skeletons to the pipeline's person
tracks by IoU. Nothing here runs on the inference thread except a time check and a queue put.

One sample is HEAD-DOWN when, from COCO-17 keypoints:
  * both shoulders are confident (>= KPT_CONF) and at least MIN_SHOULDER_PX apart, and
  * the highest confident head point (nose / eyes / ears) rises less than HEAD_DROP_RATIO
    (0: at or below) shoulder-widths above the shoulder line (upright, the head sits ~0.5-0.9 widths above it,
    less on a steep ceiling camera), or - no head point confident, the face buried in the arms -
    the top of the person's box rises less than that above the shoulders.
A track is SLEEPING when, over the last SLEEP_SECONDS, at least SLEEP_MIN_SAMPLES samples could
be judged, at least HEAD_DOWN_FRACTION of them were head-down, and the box centre stayed within
STILL_FRACTION of the box height (still: not writing, not reaching). One event per track per
SLEEP_COOLDOWN_SECONDS, with the student's crop as evidence.

HEURISTIC - pending validation on the real C101 cameras. The expected false positive is a student
reading with the head bowed low for minutes, which is why SLEEP_SECONDS is long.
"""
import os
import queue
import threading
import time
from collections import deque

import numpy as np

SLEEP_FEATURE = "sleeping_detection"
EVENT_TYPE = "SLEEPING_DETECTED"

SLEEP_SAMPLE_SECONDS = float(os.getenv("SLEEP_SAMPLE_SECONDS", "2.0"))
# ZAYED 2026-11-16 - "a cleaner wiping a desk is not asleep". These four defaults are the strictest
# set ever measured, not a guess. The 6-Oct demo values (20 s, head-drop 0.25, rise 0.35, still 0.50)
# were live and raised a SLEEPING alarm on a standing cleaner (cam02 18:42 Dubai): his head stayed
# 0.18-0.31 shoulder-widths ABOVE the shoulder line, he was bent for under 20 s and moved 0.345.
# Re-scored on the 2.5 camera-hours of C102 class footage from 2026-11-14 (60,187 logged samples,
# 81 reviewed false alarms, 0 sleepers):
#     demo values          82 alarms        60 s, drop .25,  still .15   33
#     demo + still .15     78               60 s, drop 0.00, still .20    6  <- these defaults
# The 6 left are students typing, on a phone or writing with the head bowed BELOW the shoulders:
# head height cannot tell those from sleep at this camera angle - see the report.
# ZAYED 2026-11-17 - owner: "increase the sleeping seconds to 120s from 60s". 16 alarms on camera_02 in
# 2 h of class (09:42-11:52 Dubai), every one a student on a phone or laptop. Same re-score, same footage:
#     60 s -> 6 alarms     90 s -> 3     120 s -> 3     180 s -> 2
# 120 s halves them; it does not remove phone users who stay bowed for two minutes (a hands check is
# being validated separately). Cost: a doze shorter than ~110 s is never reported.
SLEEP_SECONDS = float(os.getenv("SLEEP_SECONDS", "120"))
SLEEP_MIN_SAMPLES = int(os.getenv("SLEEP_MIN_SAMPLES", "10"))
HEAD_DOWN_FRACTION = float(os.getenv("SLEEP_HEAD_DOWN_FRACTION", "0.8"))
# HEAD-DOWN means the highest confident head point is AT OR BELOW the shoulder line (rise < 0).
# A bowed but awake head (laptop, phone, writing, wiping a desk) rises 0.1-0.4 widths above it;
# the real head-on-desk sleepers measured in October rose -0.31 to -0.01.
HEAD_DROP_RATIO = float(os.getenv("SLEEP_HEAD_DROP_RATIO", "0.0"))
MIN_SLEEP_RISE = float(os.getenv("SLEEP_MIN_RISE", "0.0"))
# STILL_FRACTION: max centroid displacement over the window, as a fraction of box height. October's
# real sleepers moved 0.055-0.185, so 0.20 keeps them; 0.5 let a student standing up and a cleaner
# wiping (0.345) through. 0.15 would save one alarm in 2.5 h and lose the 0.185 sleeper.
STILL_FRACTION = float(os.getenv("SLEEP_STILL_FRACTION", "0.20"))
SLEEP_COOLDOWN_SECONDS = float(os.getenv("SLEEP_COOLDOWN_SECONDS", "600"))
KPT_CONF = float(os.getenv("SLEEP_KPT_CONF", "0.4"))
MIN_SHOULDER_PX = float(os.getenv("SLEEP_MIN_SHOULDER_PX", "12"))
# ZAYED 2026-11-21 (fix/sleeping-false-alarms) - FACE-HIDDEN FALLBACK. When no head point reaches KPT_CONF
# the live rule used the TOP OF THE BOX as the head. For a student slumped forward with the face in the arms
# the top of the box is the upper BACK, which sits above the shoulder line, so the sample was judged UPRIGHT -
# the opposite of the truth. Measured on the 19 Nov genuine back-row sleeper (camera_01, owner recording
# back_sleeping/, 23-152 s): 26 of 65 samples had no head point >= KPT_CONF; the box top gave rise +0.21..+0.47
# (upright) while the head points the model placed (conf 0.1-0.4) sat below the shoulders (rise -0.18..-0.02).
# Head-down fraction 38/65 = 58 % < 80 %, so the live rule never raised for him; with this fallback 64/65.
# (Pose source for these numbers: the production weights on CPU, development only - see the validation folder.)
# Now the head points the model DID place, at >= HEAD_FALLBACK_CONF, are used before the box top.
# 0 restores the previous behaviour exactly.
HEAD_FALLBACK_CONF = float(os.getenv("SLEEP_HEAD_FALLBACK_CONF", "0.10"))
# A low-confidence point is uncertain, so it must sit clearly BELOW the shoulder line, not on it: margin in
# shoulder widths. Without it (0) the fallback re-raised a known false alarm (17 Nov 11:41 camera_02, a student
# whose face-hidden head points sat at -0.00..-0.04). 0.03-0.05 kept every genuine gain on the 19 Nov footage,
# 0.08 lost one. FITTED ON FEW CASES with development (CPU) poses - confirm on the production engine.
HEAD_FALLBACK_MARGIN = float(os.getenv("SLEEP_HEAD_FALLBACK_MARGIN", "0.05"))
RULE_REVISION = "zayed-sleep-fallback-chain-2026-11-22"
# MATCH_IOU: minimum IoU between main tracker bbox and pose model bbox to associate them.
# Raised from 0.3 to 0.45 to prevent wrong associations when detector and pose model
# detect different nearby people. At 0.3, two people standing close can be mismatched.
MATCH_IOU = float(os.getenv("SLEEP_MATCH_IOU", "0.45"))
# POSE_KEYPOINT_IOU: minimum fraction of pose keypoints (head/shoulders) that must fall
# inside the tracker bbox to validate a match. Prevents bbox-only matches on wrong person.
POSE_KEYPOINT_IOU = float(os.getenv("SLEEP_POSE_KPT_IOU", "0.3"))
SLEEP_DEBUG = os.getenv("SLEEP_DEBUG", "0") == "1"
QUEUE_SIZE = 6
TRACK_FORGET_SECONDS = 120.0
# IoU threshold for pose-box continuity tracker (lower than MATCH_IOU so
# we keep track even when a student shifts slightly between samples).
POSE_TRACK_IOU = float(os.getenv("SLEEP_POSE_TRACK_IOU", "0.20"))
# Time window to reconcile pose tracker IDs with main tracker IDs (seconds).
# When main detector re-detects a person previously only seen by pose model,
# we can link the POSE_* ID to the main tracker ID within this window.
POSE_RECONCILE_SECONDS = float(os.getenv("SLEEP_POSE_RECONCILE_SECONDS", "10.0"))
# ZAYED 2026-11-22 (fix/sleeping-false-alarms) - IDENTITY FOR THE SLEEPING RULE. "track" (the live behaviour) follows
# the person detector's tracks; a head-down sleeper at the back of the room drops below the camera's person
# confidence (0.45) for most of his sleep (19 Nov camera_01 back row: no person box in 47 of 65 samples, 8 track ids),
# so no track ever covers the 108 s the rule needs - while the pose model found him in 66 of 66 samples.
# "chain": every skeleton of the sampled frame is followed by its own box (IoU >= SLEEP_CHAIN_IOU with the
# identity's last box, seen within SLEEP_CHAIN_GAP s); the detector track id is still reported when one matches
# (face naming on the dashboard), the chain id otherwise. Validated on the production engine in
# ops/cctv_sleeping_closure_2026-11-22 (back sleeper recovered 3/3 phases; no new alarm on camera_01 negatives).
IDENTITY = os.getenv("SLEEP_IDENTITY", "chain").strip().lower()
CHAIN_IOU = float(os.getenv("SLEEP_CHAIN_IOU", "0.30"))
CHAIN_GAP = float(os.getenv("SLEEP_CHAIN_GAP", "10.0"))

NOSE, L_EYE, R_EYE, L_EAR, R_EAR, L_SHOULDER, R_SHOULDER = 0, 1, 2, 3, 4, 5, 6
HEAD_POINTS = (NOSE, L_EYE, R_EYE, L_EAR, R_EAR)


def head_down(kpts, confs, bbox):
    """(True|False|None, detail) for one skeleton. None = cannot be judged from this view.

    Supports single-shoulder detection: when a student sleeps with their head on
    a desk, one shoulder is often buried under the body and its keypoint confidence
    drops below KPT_CONF. We accept a single visible shoulder (using bbox width as
    the reference scale) so sleeping frames are still judged rather than discarded.

    Priority:
      1. Both shoulders confident  → inter-shoulder distance as scale
      2. One shoulder confident    → that shoulder's y; bbox_w * 0.5 as scale
      3. Neither confident         → return None (cannot judge)
    """
    ls_ok = confs[L_SHOULDER] >= KPT_CONF
    rs_ok = confs[R_SHOULDER] >= KPT_CONF
    bbox_w = max(1.0, float(bbox[2] - bbox[0]))

    if ls_ok and rs_ok:
        # Normal case: both shoulders visible
        sy = (kpts[L_SHOULDER][1] + kpts[R_SHOULDER][1]) / 2.0
        width = abs(kpts[L_SHOULDER][0] - kpts[R_SHOULDER][0])
        overhead_fallback = False
        single_shoulder = False
        if width < MIN_SHOULDER_PX:
            width = bbox_w * 0.5
            overhead_fallback = True
    elif ls_ok:
        # Right shoulder occluded (e.g. student leaning right onto desk)
        sy = kpts[L_SHOULDER][1]
        width = bbox_w * 0.5
        overhead_fallback = True
        single_shoulder = "left_only"
    elif rs_ok:
        # Left shoulder occluded (most common: student leaning left/forward onto desk)
        sy = kpts[R_SHOULDER][1]
        width = bbox_w * 0.5
        overhead_fallback = True
        single_shoulder = "right_only"
    else:
        return None, {"reason": "shoulders_not_visible",
                      "ls_conf": round(float(confs[L_SHOULDER]), 2),
                      "rs_conf": round(float(confs[R_SHOULDER]), 2)}

    head = [i for i in HEAD_POINTS if confs[i] >= KPT_CONF]
    detail_base = {
        "overhead_fallback": overhead_fallback,
        "single_shoulder": single_shoulder if (ls_ok ^ rs_ok) else False,
        "ls_conf": round(float(confs[L_SHOULDER]), 2),
        "rs_conf": round(float(confs[R_SHOULDER]), 2),
    }
    if head:
        rise = (sy - min(kpts[i][1] for i in head)) / width
        # Require rise < HEAD_DROP_RATIO (stricter threshold for desk-level cameras)
        # Also require rise < MIN_SLEEP_RISE to filter normal sitting (rise=0.5-0.7)
        is_down = rise < HEAD_DROP_RATIO and rise < MIN_SLEEP_RISE
        return is_down, {"head_rise": round(float(rise), 2), **detail_base}
    # No head keypoint confident - face buried in the arms. Use the head points the model still placed at low
    # confidence (the highest of them, the conservative choice); only when there are none, the top of the box.
    if HEAD_FALLBACK_CONF > 0:
        low = [i for i in HEAD_POINTS if confs[i] >= HEAD_FALLBACK_CONF]
        if low:
            rise = (sy - min(kpts[i][1] for i in low)) / width
            is_down = rise < HEAD_DROP_RATIO - HEAD_FALLBACK_MARGIN and rise < MIN_SLEEP_RISE
            return is_down, {"head_rise": round(float(rise), 2), "face_hidden": True,
                             "head_low_confidence": True, **detail_base}
    rise = (sy - bbox[1]) / width
    is_down = rise < HEAD_DROP_RATIO and rise < MIN_SLEEP_RISE
    return is_down, {"head_rise": round(float(rise), 2),
                      "face_hidden": True, **detail_base}


def _iou(a, b):
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0
def match_skeletons(tracks, boxes, kxy, kcf):
    """[(track_id, bbox)] x pose boxes -> [(track_id, bbox, kpts, confs)], one skeleton per track."""
    out, used = [], set()
    for track_id, bbox in tracks:
        best, best_iou = None, MATCH_IOU
        for i, box in enumerate(boxes):
            if i in used:
                continue
            iou = _iou(bbox, box)
            if iou >= best_iou:
                best, best_iou = i, iou
        if best is not None:
            used.add(best)
            out.append((track_id, bbox, kxy[best], kcf[best]))
    return out


class SleepFinding:
    def __init__(self, camera_id, track_id, bbox, frame, frame_width, frame_height, observed_at,
                 samples, down_fraction, movement, span):
        self.camera_id = camera_id
        self.track_id = track_id
        self.bbox = [int(v) for v in bbox]
        self.frame = frame
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.observed_at = observed_at
        self.samples = samples
        self.down_fraction = down_fraction
        self.movement = movement
        self.span = span

    def scope(self):
        return f"sleep:{self.track_id}"

    def metadata(self):
        return {"track_id": self.track_id, "samples": self.samples,
                "head_down_fraction": round(self.down_fraction, 2),
                "movement_fraction": round(self.movement, 3), "duration_seconds": round(self.span, 1),
                "method": "pose_head_at_shoulder_level_and_still", "rule_revision": RULE_REVISION,
                "identity": IDENTITY, **({"chain_id": self.chain_id} if getattr(self, "chain_id", None) else {}),
                "semantic_note": "head down and still for a sustained period - posture heuristic, not proof of sleep"}


class SleepTracker:
    """Pure decision state - no threads, no model - so it is testable on synthetic samples."""

    def __init__(self):
        self._samples = {}       # (camera, track) -> deque[(t, down|None, cx, cy, h)]
        self._last_event = {}
        self._last_seen = {}

    def observe(self, camera_id, track_id, bbox, down, now):
        key = (camera_id, track_id)
        cx, cy = (bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0
        samples = self._samples.setdefault(key, deque())
        samples.append((now, down, cx, cy, max(1.0, bbox[3] - bbox[1])))
        self._last_seen[key] = now
        while samples and now - samples[0][0] > SLEEP_SECONDS:
            samples.popleft()
        return self._decide(key, samples, now)

    def _decide(self, key, samples, now):
        if not samples or now - samples[0][0] < SLEEP_SECONDS * 0.9:
            if SLEEP_DEBUG:
                span = now - samples[0][0] if samples else 0
                need = SLEEP_SECONDS * 0.9
                print(f"[SLEEP-DECIDE] {key}  BLOCK: window too short  "
                      f"span={span:.1f}s / need={need:.1f}s")
            return None                                   # not observed long enough yet
        judged = [s for s in samples if s[1] is not None]
        if len(judged) < SLEEP_MIN_SAMPLES:
            if SLEEP_DEBUG:
                print(f"[SLEEP-DECIDE] {key}  BLOCK: too few samples  "
                      f"judged={len(judged)} / need={SLEEP_MIN_SAMPLES}")
            return None
        down = sum(1 for s in judged if s[1]) / len(judged)
        if down < HEAD_DOWN_FRACTION:
            if SLEEP_DEBUG:
                print(f"[SLEEP-DECIDE] {key}  BLOCK: head-down frac too low  "
                      f"frac={down:.2f} / need={HEAD_DOWN_FRACTION}")
            return None
        cx = np.median([s[2] for s in samples])
        cy = np.median([s[3] for s in samples])
        h = float(np.median([s[4] for s in samples]))
        movement = max(float(np.hypot(s[2] - cx, s[3] - cy)) for s in samples) / h
        if movement > STILL_FRACTION:
            if SLEEP_DEBUG:
                print(f"[SLEEP-DECIDE] {key}  BLOCK: too much movement  "
                      f"movement={movement:.3f} / limit={STILL_FRACTION}")
            return None
        last = self._last_event.get(key)
        if last is not None and now - last < SLEEP_COOLDOWN_SECONDS:
            if SLEEP_DEBUG:
                print(f"[SLEEP-DECIDE] {key}  BLOCK: cooldown  "
                      f"elapsed={now-last:.0f}s / cooldown={SLEEP_COOLDOWN_SECONDS:.0f}s")
            return None
        self._last_event[key] = now
        span = samples[-1][0] - samples[0][0]
        samples.clear()
        if SLEEP_DEBUG:
            print(f"[SLEEP-DECIDE] {key}  *** SLEEPING TRIGGERED ***  "
                  f"down={down:.2f}  movement={movement:.3f}  span={span:.1f}s")
        return {"samples": len(judged), "down_fraction": down, "movement": movement, "span": span}

    def forget_camera(self, camera_id):
        for store in (self._samples, self._last_event, self._last_seen):
            for key in [k for k in store if k[0] == camera_id]:
                del store[key]

    def prune(self, now):
        for key in [k for k, t in self._last_seen.items() if now - t > TRACK_FORGET_SECONDS]:
            self._last_seen.pop(key, None)
            self._samples.pop(key, None)
        for key in [k for k, t in self._last_event.items() if now - t > SLEEP_COOLDOWN_SECONDS]:
            del self._last_event[key]


class SleepingAdapter:
    """submit() on the inference thread (cheap), pose + decisions on one worker, flush() back."""

    def __init__(self, pose=None, log=print):
        if pose is None:
            import pose_l960_runtime
            pose = pose_l960_runtime.shared_l960
        self._pose = pose
        self._log = log
        self._enabled = frozenset()
        self._lock = threading.Lock()
        self._next_sample = {}
        self._queue = queue.Queue(maxsize=QUEUE_SIZE)
        self._results = queue.Queue(maxsize=64)
        self._tracker = SleepTracker()
        self._chains = {}            # IDENTITY "chain": camera -> [{id, box, last}]
        self._chain_seq = 0
        self._stop = threading.Event()
        self._thread = None
        self._acquired = False
        self.submitted = self.dropped = self.processed = self.errors = self.raised = self.no_pose = 0
        self.judged = self.head_down_samples = 0

    def set_enabled_cameras(self, camera_ids):
        wanted = frozenset(camera_ids or ())
        with self._lock:
            self._enabled = wanted
        if wanted and not self._acquired:
            self._pose.acquire()
            self._acquired = True
        if wanted and (self._thread is None or not self._thread.is_alive()):
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name="sleeping", daemon=True)
            self._thread.start()

    def submit(self, camera_id, frame, tracks, observed_at, frame_id, frame_width, frame_height, simulated_now=None):
        if camera_id not in self._enabled or not tracks:
            return False
        now = simulated_now if simulated_now is not None else time.monotonic()
        if now < self._next_sample.get(camera_id, 0.0):
            return False
        self._next_sample[camera_id] = now + SLEEP_SAMPLE_SECONDS
        item = (camera_id, frame, [(t.track_id, list(t.bbox)) for t in tracks], observed_at, frame_id,
                frame_width, frame_height)
        try:
            self._queue.put_nowait(item)
            self.submitted += 1
            return True
        except queue.Full:
            self.dropped += 1
            return False

    def _run(self):
        while not self._stop.is_set():
            try:
                item = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                self._process(*item)
            except Exception as exc:                      # noqa: BLE001 - never kill the worker
                self.errors += 1
                if self.errors <= 3 or self.errors % 100 == 0:
                    self._log(f"[SLEEPING] error (contained): {type(exc).__name__}: {exc}")

    def _process(self, camera_id, frame, tracks, observed_at, frame_id, frame_width, frame_height):
        result = self._pose.get_or_infer(camera_id, frame_id, frame)
        self.processed += 1
        if result is None or result.boxes is None or result.keypoints is None or len(result.boxes) == 0:
            self.no_pose += 1
            return
        boxes = result.boxes.xyxy.cpu().numpy()
        kxy = result.keypoints.xy.cpu().numpy()
        kcf = (result.keypoints.conf.cpu().numpy() if result.keypoints.conf is not None
               else np.ones(kxy.shape[:2]))

        if IDENTITY == "chain":
            scores = (result.boxes.conf.cpu().numpy() if getattr(result.boxes, "conf", None) is not None
                      else np.ones(len(boxes)))
            self._process_chain(camera_id, frame, tracks, observed_at, frame_width, frame_height, boxes, kxy, kcf, scores)
            self._tracker.prune(observed_at)
            return

        # ── Pass 1: main-tracker persons matched to pose skeletons ────────────
        # Uses the main detector's track ID so the alert bbox matches the
        # tracker's bounding box (the one drawn on screen). This is the
        # preferred path when the detector sees the person clearly.
        matched_pose_indices = set()
        for track_id, bbox in tracks:
            best, best_iou = None, MATCH_IOU
            for i, box in enumerate(boxes):
                if i in matched_pose_indices:
                    continue
                iou = _iou(bbox, box)
                if iou >= best_iou:
                    best, best_iou = i, iou
            if best is None:
                continue
            matched_pose_indices.add(best)
            kpts  = kxy[best]
            confs = kcf[best]
            down, _ = head_down(kpts, confs, bbox)
            if down is not None:
                self.judged += 1
                self.head_down_samples += int(down)
            decision = self._tracker.observe(camera_id, track_id, bbox, down, observed_at)
            if decision:
                finding = SleepFinding(camera_id, track_id, bbox, frame, frame_width, frame_height,
                                       observed_at, decision["samples"], decision["down_fraction"],
                                       decision["movement"], decision["span"])
                try:
                    self._results.put_nowait(finding)
                    self.raised += 1
                except queue.Full:
                    self.dropped += 1

        self._tracker.prune(observed_at)

    def _process_chain(self, camera_id, frame, tracks, observed_at, frame_width, frame_height, boxes, kxy, kcf, scores):
        """IDENTITY "chain": every skeleton, followed by its own box across samples (see IDENTITY)."""
        chains = [c for c in self._chains.get(camera_id, []) if observed_at - c["last"] <= CHAIN_GAP]
        taken = set()
        for i in sorted(range(len(boxes)), key=lambda j: -float(scores[j])):
            box = [float(v) for v in boxes[i]]
            best, best_iou = None, CHAIN_IOU
            for c in chains:
                if c["id"] in taken:
                    continue
                v = _iou(c["box"], box)
                if v >= best_iou:
                    best, best_iou = c, v
            if best is None:
                self._chain_seq += 1
                best = {"id": f"SLP-{self._chain_seq:05d}", "box": box, "last": observed_at}
                chains.append(best)
            taken.add(best["id"]); best["box"], best["last"] = box, observed_at
            down, _ = head_down(kxy[i], kcf[i], box)
            if down is not None:
                self.judged += 1
                self.head_down_samples += int(down)
            decision = self._tracker.observe(camera_id, best["id"], box, down, observed_at)
            if decision:
                reported, r_iou = best["id"], MATCH_IOU            # the detector's track id when one matches
                for track_id, tbox in tracks:
                    v = _iou(tbox, box)
                    if v >= r_iou:
                        reported, r_iou = track_id, v
                finding = SleepFinding(camera_id, reported, box, frame, frame_width, frame_height, observed_at,
                                       decision["samples"], decision["down_fraction"], decision["movement"],
                                       decision["span"])
                finding.chain_id = best["id"]
                try:
                    self._results.put_nowait(finding)
                    self.raised += 1
                except queue.Full:
                    self.dropped += 1
        self._chains[camera_id] = chains

    def flush(self):
        findings = []
        while True:
            try:
                findings.append(self._results.get_nowait())
            except queue.Empty:
                return findings

    def forget_camera(self, camera_id):
        self._next_sample.pop(camera_id, None)
        self._tracker.forget_camera(camera_id)
        self._chains.pop(camera_id, None)

    def close(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(2.0)
        self._log(f"[SLEEPING] shutdown submitted={self.submitted} processed={self.processed} "
                  f"judged={self.judged} head_down={self.head_down_samples} raised={self.raised} "
                  f"dropped={self.dropped} errors={self.errors}")

    def stats(self):
        return {"cameras": sorted(self._enabled), "identity": IDENTITY, "submitted": self.submitted, "processed": self.processed,
                "judged": self.judged, "head_down_samples": self.head_down_samples, "no_pose": self.no_pose,
                "raised": self.raised, "dropped": self.dropped, "errors": self.errors,
                "queue_depth": self._queue.qsize()}

