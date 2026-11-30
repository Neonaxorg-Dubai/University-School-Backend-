"""
Fight (violence) detection - fully asynchronous adapter.

    adapter = build_production_adapter()              # once, at startup
    adapter.set_enabled_cameras(["CAM-R22"])          # from the dashboard
    adapter.submit(camera_id, frame, tracks, ts)      # per camera, per tick
    fights = adapter.flush()                          # once per tick

WHY AN ADAPTER AND NOT AN INLINE POLICY
---------------------------------------
Unlike fall_policy.py, this genuinely needs a model. The decision is entirely
keypoint-velocity based: a strike is a wrist or ankle moving faster than
STRIKE_SPEED_PS body-heights per second that lands within STRIKE_REACH of the
other person's torso. There is no bounding-box shortcut. So it follows
fire_smoke_adapter.py's shape instead - bounded queue, dedicated worker, lazy
model, drop rather than block - and the camera loop never waits for pose.

It does NOT add a person detector or a tracker. pose_runtime attaches keypoints
to the tracks multicam_inf.py already produced.

THE ONE DELIBERATE CHANGE FROM THE PROTOTYPE
--------------------------------------------
test_fightfall_det.py calls limb_velocities(..., TARGET_FPS) with a CONSTANT
fps, which is only correct because it throttles every source to exactly
1/TARGET_FPS. This adapter cannot: a bounded queue that drops under load has a
variable, unknown gap between the frames it actually processes. Multiplying a
larger real displacement by a constant fps OVERSTATES limb speed - so dropping
frames would manufacture strikes, and would do it hardest when the machine is
busiest. That is the wrong direction for a violence alarm.

So velocity uses the MEASURED interval between the two frames actually
differenced, and is discarded outright when that interval exceeds
FIGHT_MAX_GAP_SECONDS - a punch is over in well under a second, and
differencing across two seconds is meaningless however it is normalised. This
is the same correction fall_policy.py made when it re-clocked the prototype's
frame counts onto wall-clock seconds.

AND ONE MORE: THE COOLDOWN IS IN SECONDS, AND LONGER
----------------------------------------------------
The prototype's FIGHT_COOLDOWN_FRAMES = 15 is 0.5 s at 30 fps. Offline
validation showed one pair in fight3.mp4 re-firing five times at exactly 0.5 s
intervals. As an operator-facing event that is one fight reported ten times.
The window here is FIGHT_COOLDOWN_SECONDS, defaulting to 60 - the pipeline's
own debouncer is a second guard, but a sustained fight must not depend on it
alone (fall_policy.py makes the same argument).

Every threshold that decides WHAT a fight is - proximity, IOU, strike speed,
reach, mutual confirmation, minimum keypoints - is used verbatim from
test_fightfall_det.py. Only the two clocks above changed.

ZAYED 2026-11-16 - THE READ CLOCK IS NOT THE CAMERA'S CLOCK
-----------------------------------------------------------
"The MEASURED interval" above was the gap between the moments the stream reader
got the two frames (cctv.py stamps time.time() on read). That is the capture
interval only while the reader keeps up. When it falls behind - inference
warm-up after a restart, a stalled camera - frames queue upstream and are then
read in a burst, minutes of motion arriving in seconds. The read interval
shrinks while the real one does not, and speed = displacement / interval is
overstated by the same factor: exactly the "manufactured strikes" this module
exists to prevent.

Live: ZEV-6B27775ACBBC41F3, camera_03, 67 s after a restart (status lines
0.8 -> 20.7 fps; camera_01/02 read 0-1 frames in one 10 s window, camera_03 97).
Two women standing, one fixing her headscarf with both hands, raised "strikes
3/2". The NVR footage of that moment through this adapter: no fight at the
true clock, nor with it compressed 2x or 4x; compressed 8x it fires on the same
pair, same box, 3-4/2 strikes.

So every interval is now the LONGER of the read interval and the stream
interval - frames elapsed on the reader's own frame counter / FIGHT_STREAM_FPS.
A burst cannot shorten the stream interval, and a reconnect gap (frame counter
continuous, read clock not) still lengthens the read one. Taking the longer
can only make a limb slower and a strike window shorter in real time - never
the reverse. Without a frame_id the read clock is used alone, as before.
"""

import os
import queue
import threading
import time
from collections import defaultdict, deque


def _bool_env(name, default):
    return os.getenv(name, str(default)).strip().lower() in ("1", "true", "yes", "on")


def _float_env(name, default):
    try:
        return float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _int_env(name, default):
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


# The dashboard feature that arms this. Both this key and the event type below
# ALREADY EXIST and are already mapped to each other in cameras/views.py's
# EVENT_FEATURE_KEY - this adapter adds no vocabulary.
FIGHT_CAMERA_FEATURE = "violence_detection"
EVENT_TYPE = "violence_detected"
PERSON_GROUP = "person"

FIGHT_ENABLED = _bool_env("FIGHT_ENABLED", True)      # kill switch only
FIGHT_QUEUE_SIZE = _int_env("FIGHT_QUEUE_SIZE", 8)
FIGHT_INTERVAL_SECONDS = _float_env("FIGHT_INTERVAL_SECONDS", 0.1)
FIGHT_SHUTDOWN_SECONDS = _float_env("FIGHT_SHUTDOWN_SECONDS", 5.0)

# Velocity clock (see module docstring).
FIGHT_MAX_GAP_SECONDS = _float_env("FIGHT_MAX_GAP_SECONDS", 0.5)
# Event debounce, in seconds rather than the prototype's frames.
FIGHT_COOLDOWN_SECONDS = _float_env("FIGHT_COOLDOWN_SECONDS", 60.0)
FIGHT_WINDOW_SECONDS = _float_env("FIGHT_WINDOW_SECONDS", 1.2)
FIGHT_TRACK_CACHE_CAP = _int_env("FIGHT_TRACK_CACHE_CAP", 4096)
#: ZAYED 2026-11-16: the cameras' own frame rate - the STREAM clock. A frame's timestamp is the
#: moment the reader got it, not the moment the camera took it; see _elapsed().
FIGHT_STREAM_FPS = _float_env("FIGHT_STREAM_FPS", 30.0)
#: ZAYED 2026-11-22 (fix/cctv-false-alarm-closure) - CLASS B, ONE-SIDED ASSAULT. The mutual rule (class A, below,
#: unchanged) needs strikes from BOTH people, so an attack on someone who does not hit back is never reported: the
#: staged 30 Sep camera_02 fight (one attacker, 15-20 strike frames, victim 0-9) was missed in every phase. Class B
#: reports ONE attacker repeatedly striking ONE victim: >= FIGHT_ASSAULT_MIN_STRIKES strike frames within
#: FIGHT_ASSAULT_WINDOW_SECONDS, in >= FIGHT_ASSAULT_MIN_BURSTS separate bursts (a new burst starts after a gap of more
#: than FIGHT_ASSAULT_BURST_GAP s). Measured on the production engines (21 Nov replays, one skeleton per person):
#:   staged assault        10-12 strike frames and 4-5 bursts within 10 s (3 phases)
#:   every false clip      at most 6 strike frames and 3 bursts within 10 s (doorway 10:48, door crowd, neighbours)
#: Same strike definition, same proximity, same one-skeleton-per-person ownership, same per-pair cooldown as class A.
#: 0 strikes = off (the live behaviour).
# ZAYED 2026-11-30: OFF by default - merged into main but not approved for production (closure brief: NOT READY).
# Switch on with FIGHT_ASSAULT_MIN_STRIKES=8 (the validated value; 0 = class B off).
FIGHT_ASSAULT_MIN_STRIKES = _int_env("FIGHT_ASSAULT_MIN_STRIKES", 0)
FIGHT_ASSAULT_WINDOW_SECONDS = _float_env("FIGHT_ASSAULT_WINDOW_SECONDS", 10.0)
FIGHT_ASSAULT_MIN_BURSTS = _int_env("FIGHT_ASSAULT_MIN_BURSTS", 3)
FIGHT_ASSAULT_BURST_GAP = _float_env("FIGHT_ASSAULT_BURST_GAP", 0.6)
FIGHT_RULE_REVISION = "zayed-fight-assault-2026-11-22"


def assault_evidence(strike_times, now):
    """(strikes, bursts) of ONE attacker on ONE victim within the assault window ending at `now`."""
    ts = [t for t in strike_times if 0 <= now - t <= FIGHT_ASSAULT_WINDOW_SECONDS]
    bursts, last = 0, None
    for t in ts:
        if last is None or t - last > FIGHT_ASSAULT_BURST_GAP:
            bursts += 1
        last = t
    return len(ts), bursts


class FightEvent:
    """One confirmed fight between two tracked people."""

    def __init__(self, camera_id, track_a, track_b, strikes_a, strikes_b,
                 bbox, observed_at, frame_width=None, frame_height=None, kind="mutual", bursts=None):
        self.camera_id = camera_id
        self.track_a = track_a
        self.track_b = track_b
        self.strikes_a = strikes_a
        self.strikes_b = strikes_b
        self.bbox = bbox
        self.observed_at = observed_at
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.kind = kind                 # "mutual" (class A) or "one_sided_assault" (class B: track_a attacks)
        self.bursts = bursts

    @property
    def track_id(self):
        """The pipeline wants one track id on the event; report the first."""
        return self.track_a

    def metadata(self):
        return {
            "track_a": self.track_a,
            "track_b": self.track_b,
            "strikes_a": self.strikes_a,
            "strikes_b": self.strikes_b,
            "window_seconds": FIGHT_WINDOW_SECONDS if self.kind == "mutual" else FIGHT_ASSAULT_WINDOW_SECONDS,
            "mutual": self.kind == "mutual",
            "fight_class": self.kind,
            **({"attacker": self.track_a, "victim": self.track_b, "bursts": self.bursts}
               if self.kind == "one_sided_assault" else {}),
            "rule_revision": FIGHT_RULE_REVISION,
            "method": "pose_limb_velocity_strike",
            "pose_used": True,
        }

    def scope(self):
        """Debounce per PAIR, so two separate fights are two events."""
        a, b = sorted((str(self.track_a), str(self.track_b)))
        return f"fight:{a}:{b}"

    def __repr__(self):
        return (f"<FightEvent {self.camera_id} {self.track_a}~{self.track_b} "
                f"strikes={self.strikes_a}/{self.strikes_b}>")


class _Stats:
    def __init__(self):
        self.submitted = 0
        self.processed = 0
        self.dropped_queue_full = 0
        self.skipped_interval = 0
        self.raised = 0
        self.worker_errors = 0
        self.velocity_gaps_discarded = 0

    def as_dict(self):
        return dict(self.__dict__)


class FightAdapter:
    """Bounded queue in, confirmed fights out. Never blocks the camera loop."""

    def __init__(self, enabled=None, pose=None, logic=None, queue_size=None,
                 interval_seconds=None):
        self.enabled = FIGHT_ENABLED if enabled is None else bool(enabled)
        self._pose = pose
        self._logic = logic
        self._queue = queue.Queue(maxsize=queue_size or FIGHT_QUEUE_SIZE)
        self._interval = (FIGHT_INTERVAL_SECONDS if interval_seconds is None
                          else interval_seconds)
        self._results = queue.Queue()
        self._camera_lock = threading.Lock()
        self._enabled_cameras = frozenset()
        self._last_submit = {}
        self._stats = _Stats()
        self._closed = False
        self._acquired = False

        # per camera -> per track -> (kpts, confs, timestamp, frame_id)
        self._prev = defaultdict(dict)
        # per camera -> per pair -> deque[(timestamp, frame_id, a_hits, b_hits)]
        self._pair_hits = defaultdict(lambda: defaultdict(deque))
        self._assault = defaultdict(lambda: defaultdict(deque))   # cam -> (attacker, victim) -> strike times
        self._cooldown = {}

        self._thread = None
        if self.enabled:
            self._thread = threading.Thread(
                target=self._run, name="fight-adapter", daemon=True)
            self._thread.start()

    # ------------------------------------------------------------ arming
    def set_enabled_cameras(self, camera_ids):
        wanted = frozenset(c.upper() for c in (camera_ids or ()))
        with self._camera_lock:
            changed = wanted != self._enabled_cameras
            self._enabled_cameras = wanted
        if changed:
            names = ", ".join(f"{c}=ON" for c in sorted(wanted)) or "no camera armed"
            print(f"[FIGHT] camera configuration: {names}")
        # Build the pose engine only once a camera actually wants it.
        if wanted and not self._acquired and self._pose is not None:
            self._acquired = True
            self._pose.acquire()

    def camera_armed(self, camera_id):
        with self._camera_lock:
            return bool(camera_id) and camera_id.upper() in self._enabled_cameras

    # ------------------------------------------------------------ produce
    def submit(self, camera_id, frame, tracks, timestamp=None, frame_id=None):
        """Called from the camera loop. Copies and returns; never waits."""
        if not self.enabled or self._closed or frame is None:
            return False
        if not self.camera_armed(camera_id):
            return False

        people = [(t.track_id, tuple(t.bbox)) for t in (tracks or ())
                  if getattr(t, "group", None) == PERSON_GROUP and t.track_id]
        # A fight needs two people. One person is not a cheap check to skip -
        # it avoids a pose inference that could not produce an event anyway.
        if len(people) < 2:
            return False

        now = time.monotonic() if timestamp is None else timestamp
        last = self._last_submit.get(camera_id)
        if last is not None and (now - last) < self._interval:
            self._stats.skipped_interval += 1
            return False

        h, w = frame.shape[:2]
        try:
            self._queue.put_nowait({
                "camera_id": camera_id, "frame": frame.copy(),
                "tracks": people, "timestamp": now, "frame_id": frame_id,
                "frame_width": w, "frame_height": h,
            })
        except queue.Full:
            # Dropping is correct: the camera loop must not wait on analytics.
            self._stats.dropped_queue_full += 1
            return False
        self._last_submit[camera_id] = now
        self._stats.submitted += 1
        return True

    def flush(self):
        """Called once per tick from the main loop. Drains confirmed fights."""
        out = []
        while True:
            try:
                out.append(self._results.get_nowait())
            except queue.Empty:
                break
        return out

    # ------------------------------------------------------------- worker
    def _run(self):
        while True:
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                return
            try:
                self._process(item)
            except Exception as exc:  # noqa: BLE001 - a worker fault is not fatal
                self._stats.worker_errors += 1
                print(f"[FIGHT] worker error (contained): "
                      f"{type(exc).__name__}: {exc}")
            finally:
                self._stats.processed += 1
                self._queue.task_done()

    def _process(self, item):
        if self._pose is None or not self._pose.available:
            return
        logic = self._logic
        if logic is None:
            return

        cam = item["camera_id"]
        now = item["timestamp"]
        frame_id = item.get("frame_id")
        # camera_id + frame_id let the shared runtime compute this frame ONCE
        # and hand the same result to every other consumer asking for it.
        people = self._pose.infer(item["frame"], item["tracks"],
                                  camera_id=cam, frame_id=item.get("frame_id"))
        if len(people) < 2:
            self._remember(cam, people, now, frame_id)
            return

        limb_vel = self._velocities(cam, people, now, logic, frame_id)
        self._remember(cam, people, now, frame_id)

        for ta, tb, _ca, _cb, a_hits, b_hits in logic.detect_fights(people, limb_vel):
            key = tuple(sorted((str(ta), str(tb))))
            hist = self._pair_hits[cam][key]
            hist.append((now, frame_id, a_hits, b_hits))
            while hist and self._elapsed(hist[0][0], hist[0][1], now, frame_id) > FIGHT_WINDOW_SECONDS:
                hist.popleft()

            a_n = sum(1 for _, _, a, _ in hist if a)
            b_n = sum(1 for _, _, _, b in hist if b)
            kind, attacker, victim, bursts = None, ta, tb, None
            if a_n >= logic.FIGHT_MIN_STRIKES_EACH and b_n >= logic.FIGHT_MIN_STRIKES_EACH:
                kind = "mutual"                                           # class A, unchanged
            elif FIGHT_ASSAULT_MIN_STRIKES > 0:                           # class B
                for att, vic, hit in ((ta, tb, a_hits), (tb, ta, b_hits)):
                    times = self._assault[cam][(str(att), str(vic))]
                    if times and times[-1] > self._clock(now, frame_id):
                        times.clear()                     # the clock went backwards (stream reconnect): start over
                    if hit:
                        times.append(self._clock(now, frame_id))
                    while times and self._clock(now, frame_id) - times[0] > FIGHT_ASSAULT_WINDOW_SECONDS:
                        times.popleft()
                    n, b = assault_evidence(times, self._clock(now, frame_id))
                    if kind is None and n >= FIGHT_ASSAULT_MIN_STRIKES and b >= FIGHT_ASSAULT_MIN_BURSTS:
                        kind, attacker, victim, bursts = "one_sided_assault", att, vic, b
                        a_n, b_n = n, sum(1 for t in self._assault[cam][(str(vic), str(att))]
                                          if self._clock(now, frame_id) - t <= FIGHT_ASSAULT_WINDOW_SECONDS)
            if kind is None:
                continue
            if now < self._cooldown.get((cam, key), 0.0):
                continue
            self._cooldown[(cam, key)] = now + FIGHT_COOLDOWN_SECONDS
            hist.clear()
            self._assault[cam].pop((str(ta), str(tb)), None)
            self._assault[cam].pop((str(tb), str(ta)), None)

            bbox = self._union_bbox(people, ta, tb)
            self._stats.raised += 1
            event = FightEvent(
                camera_id=cam, track_a=str(attacker), track_b=str(victim),
                strikes_a=a_n, strikes_b=b_n, bbox=bbox, observed_at=now,
                frame_width=item["frame_width"], frame_height=item["frame_height"], kind=kind, bursts=bursts)
            # The decision frame, for the evidence crop: a reference to this
            # worker's own frame.copy(), the frame the strikes were measured on.
            event.frame = item["frame"]
            self._results.put(event)

        # ZAYED 2026-11-22: class-B memory stays bounded - drop every directed history with no strike inside the
        # window (it can no longer contribute; the next evaluation would prune it to empty anyway).
        if FIGHT_ASSAULT_MIN_STRIKES > 0 and self._assault.get(cam):
            clock = self._clock(now, frame_id)
            for k in [k for k, d in self._assault[cam].items() if not d or clock - d[-1] > FIGHT_ASSAULT_WINDOW_SECONDS]:
                del self._assault[cam][k]

    def _clock(self, now, frame_id):
        """ZAYED: a time for the class-B strike history on the same clock _elapsed() trusts - the stream clock
        (frame_id / FIGHT_STREAM_FPS) when frame ids exist, the read clock otherwise."""
        if frame_id is not None and FIGHT_STREAM_FPS > 0:
            return frame_id / FIGHT_STREAM_FPS
        return now

    @staticmethod
    def _elapsed(then, then_frame, now, now_frame):
        """ZAYED: seconds between two frames - the longer of the read clock and the stream clock
        (frames elapsed / FIGHT_STREAM_FPS). See the module docstring."""
        elapsed = now - then
        if then_frame is not None and now_frame is not None and FIGHT_STREAM_FPS > 0:
            elapsed = max(elapsed, (now_frame - then_frame) / FIGHT_STREAM_FPS)
        return elapsed

    def _velocities(self, cam, people, now, logic, frame_id=None):
        """Limb speeds using the MEASURED interval - see module docstring."""
        prev = self._prev[cam]
        vel = {}
        for tid, kpts, confs, bbox in people:
            entry = prev.get(tid)
            if entry is None:
                continue
            pk, pc, pt, pf = entry
            dt = self._elapsed(pt, pf, now, frame_id)
            if dt <= 0 or dt > FIGHT_MAX_GAP_SECONDS:
                # Too long a gap: a strike would be over. Reporting a speed
                # here would be inventing one.
                self._stats.velocity_gaps_discarded += 1
                continue
            vel[tid] = logic.limb_velocities(pk, pc, kpts, confs, bbox, 1.0 / dt)
        return vel

    def _remember(self, cam, people, now, frame_id=None):
        prev = self._prev[cam]
        for tid, kpts, confs, _bbox in people:
            prev[tid] = (kpts, confs, now, frame_id)
        if len(prev) > FIGHT_TRACK_CACHE_CAP:
            for tid in sorted(prev, key=lambda t: prev[t][2])[:len(prev) - FIGHT_TRACK_CACHE_CAP]:
                del prev[tid]

    @staticmethod
    def _union_bbox(people, ta, tb):
        boxes = [p[3] for p in people if p[0] in (ta, tb)]
        if not boxes:
            return None
        x1 = min(float(b[0]) for b in boxes)
        y1 = min(float(b[1]) for b in boxes)
        x2 = max(float(b[2]) for b in boxes)
        y2 = max(float(b[3]) for b in boxes)
        return [int(x1), int(y1), int(x2), int(y2)]

    # ----------------------------------------------------------- shutdown
    def close(self):
        if self._closed:
            return
        self._closed = True
        if self._thread is not None:
            try:
                self._queue.put_nowait(None)
            except queue.Full:
                pass
            self._thread.join(timeout=FIGHT_SHUTDOWN_SECONDS)
        if self._pose is not None and self._acquired:
            self._pose.release()
        s = self._stats.as_dict()
        print(f"[FIGHT] shutdown  submitted={s['submitted']} processed={s['processed']} "
              f"queue_dropped={s['dropped_queue_full']} raised={s['raised']} "
              f"worker_errors={s['worker_errors']}")

    def queue_depth(self):
        return self._queue.qsize()

    def stats(self):
        out = self._stats.as_dict()
        out["queue_depth"] = self.queue_depth()
        with self._camera_lock:
            out["cameras"] = sorted(self._enabled_cameras)
        return out


def build_production_adapter():
    """Wire the real pose runtime and the prototype's own decision functions."""
    import pose_runtime
    import fight_fall_prototype as logic
    return FightAdapter(pose=pose_runtime.shared_pose, logic=logic)
