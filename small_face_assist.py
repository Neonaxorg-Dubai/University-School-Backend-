"""
Small-face recognition assist - a CONTROLLED, reversible relaxation for faces below the normal quality gate.

WHAT THIS IS
    Production recognises a face only when it is at least FACE_ID_MIN_FACE_WIDTH x FACE_ID_MIN_FACE_HEIGHT
    (50x50) with det >= FACE_ID_MIN_DET_SCORE (0.65), and then needs similarity >= 0.50 with a 0.05 margin.
    A rear-row classroom face is typically 34x42 px, so it never reaches recognition at all.

    This module adds a SECOND, clearly-marked path for exactly those faces: still det >= 0.65, but
    similarity >= SMALL_FACE_THRESHOLD (0.42) and, crucially, a result is only believed after
    SMALL_FACE_CONFIRMATION_COUNT agreeing observations of the SAME person on the SAME track inside
    SMALL_FACE_CONFIRMATION_WINDOW seconds.

WHAT IT IS NOT - the three hard rails, in order of importance
    1. It is KNOWN-PERSON VERIFICATION ONLY. A small face may be compared against the enrolled gallery and
       nothing else. It never mints or updates a FaceIdentity, never writes a gallery vector, never touches
       enrollment. This is enforced structurally: the caller runs this INSTEAD of the quality-gated path and
       returns immediately afterwards, so the identity code below the gate is unreachable for small faces.
    2. It never changes the normal path. The 0.50 threshold, the 0.05 margin and the 50x50 / 0.65 gate are
       untouched; a face that passes the gate is handled exactly as before and never reaches this module.
    3. It is not whole-track majority. The previous offline study (ZAYED_SMALL_FACE_TRACK_AGGREGATION_REPORT.md)
       showed that long tracks frequently contain two people - 38.9% of tracks with >= 1000 observations - so a
       lifetime majority confidently mislabels them. Confirmation here is a SHORT sliding window that expires,
       and any disagreement inside the window abstains rather than voting.

WHY 0.42 AND NOT 0.38
    The same study measured, on 59,606 appearance-labelled faces: at 0.38 a CLEAN 100%-Salman rear track had
    6 of 6 crossing observations agree on "Akshay" - a systematic embedding bias that repetition cannot fix.
    At 0.42 the track-level errors on the held-out set were the SAME two tracker-contaminated tracks that
    already fail at 0.50, i.e. none that the threshold itself introduced. 0.42 is therefore the lowest value
    with no threshold-attributable track error in that material. It is still a relaxation, and results from it
    are reported as low confidence.

Env (all optional):
    SMALL_FACE_ASSIST_ENABLED          master switch (default false - off unless deliberately enabled)
    SMALL_FACE_THRESHOLD               similarity floor for small faces (default 0.42)
    SMALL_FACE_SAMPLE_INTERVAL         per-track submit interval for small-face tracks, seconds (default 1.0)
    SMALL_FACE_CONFIRMATION_COUNT      agreeing observations needed (default 2)
    SMALL_FACE_CONFIRMATION_WINDOW     confirmation window, seconds (default 15)
    SMALL_FACE_ASSIST_EMIT_SIGHTINGS   send confirmations to the sighting sink (default true). The dashboard
                                       stores a sighting without provenance columns, so a confirmed low-
                                       confidence result is NOT visually distinguishable there yet; set this
                                       false to keep small-face results to the inference log and counters only.
    SMALL_FACE_MAX_TRACKS              bound on remembered tracks (default 2048)
"""
import os
import threading
import time


def _f(name, default):
    try:
        return float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _i(name, default):
    try:
        return int(float(os.getenv(name, str(default))))
    except (TypeError, ValueError):
        return default


def _b(name, default):
    return os.getenv(name, str(default)).strip().lower() in ("1", "true", "yes", "on")


ENABLED = _b("SMALL_FACE_ASSIST_ENABLED", False)
THRESHOLD = _f("SMALL_FACE_THRESHOLD", 0.42)
SAMPLE_INTERVAL = _f("SMALL_FACE_SAMPLE_INTERVAL", 1.0)
CONFIRMATION_COUNT = _i("SMALL_FACE_CONFIRMATION_COUNT", 2)
CONFIRMATION_WINDOW = _f("SMALL_FACE_CONFIRMATION_WINDOW", 15.0)
EMIT_SIGHTINGS = _b("SMALL_FACE_ASSIST_EMIT_SIGHTINGS", True)
MAX_TRACKS = _i("SMALL_FACE_MAX_TRACKS", 2048)

#: Written into every small-face sighting payload and log line.
MODE = "small_face_assist"
CONFIDENCE = "low"
NORMAL_MODE = "normal"
NORMAL_CONFIDENCE = "normal"

#: Reasons quality_check gives when the face fails ONLY because it is too small. A face rejected for any other
#: reason (det score, blur) is NOT eligible: the det floor is deliberately kept.
_SIZE_ONLY_REASONS = ("face_too_narrow", "face_too_short")


def is_size_only_rejection(reason):
    """True when quality_check rejected this face purely on pixel size."""
    return bool(reason) and reason.split("(")[0] in _SIZE_ONLY_REASONS


class _TrackState:
    """Candidate evidence for ONE (camera, track). Short-lived by construction."""

    __slots__ = ("person_uid", "name", "hits", "first_at", "last_at", "confirmed_at", "best_similarity")

    def __init__(self):
        self.person_uid = None
        self.name = None
        self.hits = []              # timestamps of agreeing observations inside the window
        self.first_at = None
        self.last_at = None
        self.confirmed_at = None
        self.best_similarity = None

    def reset(self, person_uid, name, ts, similarity):
        self.person_uid = person_uid
        self.name = name
        self.hits = [ts]
        self.first_at = ts
        self.last_at = ts
        self.confirmed_at = None
        self.best_similarity = similarity


class SmallFaceAssist:
    """
    The candidate -> confirmation state machine, plus the per-track sampling hint the adapter reads.

    Thread safety: the worker thread calls observe()/note_small_face() and the inference thread calls
    should_sample_fast(); one lock guards both maps. Both are O(1) and bounded by MAX_TRACKS.
    """

    def __init__(self, threshold=None, count=None, window=None, interval=None, max_tracks=None):
        self.threshold = THRESHOLD if threshold is None else threshold
        self.count = CONFIRMATION_COUNT if count is None else count
        self.window = CONFIRMATION_WINDOW if window is None else window
        self.interval = SAMPLE_INTERVAL if interval is None else interval
        self.max_tracks = MAX_TRACKS if max_tracks is None else max_tracks
        self._lock = threading.Lock()
        self._tracks = {}           # (camera, track) -> _TrackState
        self._small_seen = {}       # (camera, track) -> last timestamp a SMALL face was processed
        self.counters = {
            "small_faces_seen": 0, "candidates": 0, "below_threshold": 0, "ambiguous_margin": 0,
            "disagreements": 0, "confirmations": 0, "already_confirmed": 0, "expired": 0,
            "tracks_evicted": 0, "superseded_by_normal": 0,
        }

    # ---------------------------------------------------------------- sampling hint
    def note_small_face(self, camera_id, track_id, now=None):
        """Remember that this track is currently producing small faces, so the adapter samples it faster."""
        now = time.time() if now is None else now
        key = (camera_id, track_id)
        with self._lock:
            self._small_seen[key] = now
            self._evict_locked(now)

    def note_normal_recognition(self, camera_id, track_id):
        """A >=50x50 face was recognised normally: normal recognition takes precedence, so drop any
        low-confidence candidate state for this track rather than letting it confirm afterwards."""
        key = (camera_id, track_id)
        with self._lock:
            if self._tracks.pop(key, None) is not None:
                self.counters["superseded_by_normal"] += 1

    def should_sample_fast(self, camera_id, track_id, now, last_submit, normal_cooldown):
        """
        Interval for THIS track. A track that recently produced a small face is eligible every
        SMALL_FACE_SAMPLE_INTERVAL seconds; every other track keeps the normal cooldown untouched.
        Returns True when the adapter may submit now.
        """
        if last_submit is None:
            return True
        elapsed = now - last_submit
        if elapsed >= normal_cooldown:
            return True
        if not ENABLED:
            return False
        with self._lock:
            seen = self._small_seen.get((camera_id, track_id))
        # Only while the track is actually in a small-face phase - one normal cooldown's grace, so a person
        # who walks closer reverts to the normal cadence by themselves.
        if seen is None or (now - seen) > normal_cooldown:
            return False
        return elapsed >= self.interval

    # ---------------------------------------------------------------- confirmation
    def observe(self, camera_id, track_id, person_uid, name, similarity, margin, ts=None, min_margin=0.05):
        """
        Record one small-face candidate and say whether the track is NOW confirmed.

        Returns None for "nothing to report", or a dict describing a FRESH confirmation. A track confirms
        once per window; later agreeing observations extend it without re-reporting, so the event stream is
        not spammed at the sampling rate.
        """
        ts = time.time() if ts is None else ts
        with self._lock:
            self.counters["small_faces_seen"] += 1
            if person_uid is None or similarity is None or similarity < self.threshold:
                self.counters["below_threshold"] += 1
                return None
            if margin is not None and margin < min_margin:
                self.counters["ambiguous_margin"] += 1
                return None

            self.counters["candidates"] += 1
            key = (camera_id, track_id)
            st = self._tracks.get(key)

            if st is None:
                st = _TrackState()
                st.reset(person_uid, name, ts, similarity)
                self._tracks[key] = st
                self._evict_locked(ts)
                return None

            # Window expiry: an old candidate must never confirm a new one.
            if st.first_at is None or (ts - st.first_at) > self.window:
                self.counters["expired"] += 1
                st.reset(person_uid, name, ts, similarity)
                return None

            # Disagreement inside the window: abstain and start again from this observation.
            if st.person_uid != person_uid:
                self.counters["disagreements"] += 1
                st.reset(person_uid, name, ts, similarity)
                return None

            st.hits.append(ts)
            st.last_at = ts
            if similarity > (st.best_similarity or -1):
                st.best_similarity = similarity

            if st.confirmed_at is not None:
                self.counters["already_confirmed"] += 1
                return None
            if len(st.hits) < self.count:
                return None

            st.confirmed_at = ts
            self.counters["confirmations"] += 1
            return {
                "camera_id": camera_id, "track_id": track_id, "person_uid": person_uid, "name": name,
                "recognition_mode": MODE, "recognition_confidence": CONFIDENCE,
                "support_count": len(st.hits), "window_seconds": round(ts - st.first_at, 2),
                "best_similarity": st.best_similarity, "similarity": similarity, "margin": margin,
                "first_seen_at": st.first_at, "confirmed_at": ts,
            }

    def forget_track(self, camera_id, track_id):
        """Track ended: drop all state so it can never contribute to a later confirmation."""
        key = (camera_id, track_id)
        with self._lock:
            self._tracks.pop(key, None)
            self._small_seen.pop(key, None)

    def retain_tracks(self, camera_id, active_track_ids):
        """Drop state for every track of this camera that is no longer active."""
        active = set(active_track_ids)
        with self._lock:
            for m in (self._tracks, self._small_seen):
                for key in [k for k in m if k[0] == camera_id and k[1] not in active]:
                    m.pop(key, None)

    def _evict_locked(self, now):
        """Bound both maps. Oldest-first, and anything past the window is worthless anyway."""
        for m, age in ((self._tracks, self.window * 4), (self._small_seen, self.window * 4)):
            if len(m) <= self.max_tracks:
                continue
            stale = [k for k, v in m.items()
                     if (now - (v.last_at if isinstance(v, _TrackState) else v)) > age]
            for k in stale:
                m.pop(k, None)
                self.counters["tracks_evicted"] += 1
            while len(m) > self.max_tracks:
                oldest = min(m, key=lambda k: (m[k].last_at if isinstance(m[k], _TrackState) else m[k]))
                m.pop(oldest, None)
                self.counters["tracks_evicted"] += 1

    def stats(self):
        with self._lock:
            return {"small_face_assist_enabled": ENABLED, "small_face_threshold": self.threshold,
                    "small_face_confirmation_count": self.count,
                    "small_face_confirmation_window_s": self.window,
                    "small_face_sample_interval_s": self.interval,
                    "small_face_tracked_candidates": len(self._tracks),
                    **{f"small_face_{k}": v for k, v in self.counters.items()}}


#: Process-wide instance: the adapter (inference thread) and the manager (worker thread) share one.
ASSIST = SmallFaceAssist()
