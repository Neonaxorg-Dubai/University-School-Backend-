"""
Cosmos SHADOW worker (Zayed, 2026-11-25) - compose profile "cosmos", container cosmos-worker.

One-day test: can this GB10 run Cosmos-Reason2-8B beside live CCTV inference? Load = ALARMS ONLY. zayed-inference
(cosmos_shadow.py) posts every fall / fight / sleeping alarm and every camera_01 sleeping-shadow candidate here; this
worker grabs 7 more live frames from MediaMTX (2 s apart), asks Cosmos the validated question for that family with the
alarm frame + those frames, and writes the verdict to runtime/cosmos_shadow/verdicts.jsonl. Every 5 s it also samples
CCTV health (metrics.json), GPU utilisation (nvidia-smi) and host memory into samples.csv, so the cost of each Cosmos
request on CCTV can be measured (tools/cosmos_capacity_report.py).

SHADOW ONLY: no database, dashboard or notification access; nothing here can change an alarm.
ONE Cosmos request at a time (one executor thread; the server also runs --max-num-seqs 1).

Stops making requests (keeps sampling) when:  runtime/cosmos_shadow/off exists | COSMOS_SHADOW_UNTIL has passed |
the BRAKE trips (CCTV below COSMOS_BRAKE_MIN_FPS, prediction failures rising, or MemAvailable below the floor).

HTTP (dell_network only, no host port):  POST /alarm   POST /verify   GET /health
27 Nov additions (owner: "go ahead with A and B"):
  A  COSMOS_MODE=lean - the SAME validated prompt and schema, but generation stops right after the verdict (it is the first
     JSON field, so the answer is the one the full request would give on the same frames; ~10 output tokens instead of
     ~150), and fewer / smaller frames (COSMOS_LEAN_FRAMES, COSMOS_LEAN_WIDTH; these change the input and were evaluated
     separately, ops/cosmos_lean_headroom_2026-11-27).
  B  COSMOS_HEADROOM=1 - frames are captured AT the alarm (CPU only), the GPU request waits until CCTV has headroom:
     every sample in the last COSMOS_HEADROOM_SECONDS (and since the previous request ended) has CCTV FPS >=
     COSMOS_HEADROOM_MIN_FPS and GPU utilisation <= COSMOS_HEADROOM_MAX_GPU. Not judged within COSMOS_MAX_WAIT s ->
     skipped "no_headroom" (CCTV first).
29 Nov addition (owner: "control the alert reach the dashboard and channel with cosmos decision"):
  POST /verify - SYNCHRONOUS verdict for the alarm gate in zayed-inference (cosmos_gate.py): same checks, capture and
     request as /alarm, but the HTTP reply carries the answer. The gate decides what happens to the alarm; this worker
     still has no database, dashboard or notification access.
Prompts: copied from the validated evaluation scripts (ops/false_fall_2026-11-25/cosmos/vlm_check.py posture-shadow-v1
/ fight-shadow-v1; ops/false_sleep_2026-11-24/cosmos_demo/vlm_check.py sleep-detect-fullframe-v1).
"""
import base64
import csv
import json
import os
import queue
import re
import shutil
import subprocess
import tempfile
import threading
import time
from collections import deque
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import requests


def _env_time(name):
    v = os.getenv(name, "").strip()
    if not v:
        return None
    try:
        return float(v)
    except ValueError:
        return datetime.fromisoformat(v).timestamp()


BASE_URL = os.getenv("COSMOS_BASE_URL", "http://cosmos-vlm:8000").rstrip("/")
MODEL = os.getenv("COSMOS_MODEL", "cosmos-reason2-8b")
OUT = os.getenv("COSMOS_OUT_DIR", "/app/runtime/cosmos_shadow")
METRICS_PATH = os.getenv("METRICS_PATH", "/app/runtime/metrics.json")
CAMERA_CACHE = os.getenv("CAMERA_CONFIG_CACHE", "/app/runtime/cameras.cache.json")
MEDIAMTX = os.getenv("MEDIAMTX_BASE_URL", "rtsp://mediamtx:8554").rstrip("/")
PORT = int(os.getenv("COSMOS_WORKER_PORT", "8090"))
UNTIL = _env_time("COSMOS_SHADOW_UNTIL")
BRAKE_MIN_FPS = float(os.getenv("COSMOS_BRAKE_MIN_FPS", "20"))
BRAKE_MIN_MEM_GIB = float(os.getenv("COSMOS_BRAKE_MIN_MEM_GIB", "12"))
GRAB_FRAMES = int(os.getenv("COSMOS_GRAB_FRAMES", "7"))
GRAB_INTERVAL = float(os.getenv("COSMOS_GRAB_INTERVAL", "2.0"))
MAX_TOKENS = int(os.getenv("COSMOS_MAX_TOKENS", "500"))
REQUEST_TIMEOUT = float(os.getenv("COSMOS_REQUEST_TIMEOUT", "120"))
QUEUE_SIZE = int(os.getenv("COSMOS_QUEUE", "10"))
SAMPLE_SECONDS = float(os.getenv("COSMOS_SAMPLE_SECONDS", "5"))
STALE_SECONDS = float(os.getenv("COSMOS_STALE_SECONDS", "300"))   # an alarm older than this is not judged "as current"
WIDTH = 1296
MODE = os.getenv("COSMOS_MODE", "full").strip().lower()                 # full | lean
LEAN_FRAMES = int(os.getenv("COSMOS_LEAN_FRAMES", "4"))                 # alarm frame + (LEAN_FRAMES - 1) live frames
LEAN_INTERVAL = float(os.getenv("COSMOS_LEAN_INTERVAL", "4.0"))         # keeps about the same time span as 8 x 2 s
LEAN_WIDTH = int(os.getenv("COSMOS_LEAN_WIDTH", "1296"))
LEAN_MAX_TOKENS = int(os.getenv("COSMOS_LEAN_MAX_TOKENS", "16"))
HEADROOM = os.getenv("COSMOS_HEADROOM", "0") == "1"
HEADROOM_MIN_FPS = float(os.getenv("COSMOS_HEADROOM_MIN_FPS", "29.0"))
HEADROOM_MAX_GPU = float(os.getenv("COSMOS_HEADROOM_MAX_GPU", "60"))
HEADROOM_SECONDS = float(os.getenv("COSMOS_HEADROOM_SECONDS", "30"))
HEADROOM_MIN_SAMPLES = int(os.getenv("COSMOS_HEADROOM_MIN_SAMPLES", "3"))
MAX_WAIT = float(os.getenv("COSMOS_MAX_WAIT", "900"))
PENDING_MAX = int(os.getenv("COSMOS_PENDING_MAX", "50"))

# ---------------------------------------------------------------- prompts (validated; do not edit without re-evaluating)
CELLS = [f"{r}-{c}" for r in ("top", "middle", "bottom") for c in ("left", "centre", "right")]
SYSTEM = ("You watch CCTV of a university classroom. Cameras are high on the wall or ceiling and look down. Judge only "
          "what is visible in the images. Do not guess; if the images do not show enough, answer unsure.")
FIGHT_DEF = ("FIGHT means two or more people deliberately hitting, kicking, shoving hard or wrestling each other. ASSAULT "
             "means one person repeatedly hitting, kicking or shoving another person who does not fight back. NOT a fight: "
             "talking, gesturing, pointing, waving, handshakes, high fives, hugs, a pat on the shoulder, passing objects, "
             "people brushing past each other in a crowd or doorway, cleaning or carrying things, playing, sitting close.")
POSTURE_DEF = ("States: FALLEN = the person has gone down and is lying or sitting on the floor (not on a chair) after a fall. "
               "ASLEEP = seated with the head resting down on the desk, arms or chest, still. BENDING = leaning or bending "
               "down (for example to pick something up) while still supported on the feet or a chair. SITTING = seated "
               "normally, including leaning forward over a desk, reading, writing or using a phone. STANDING_OR_WALKING.")
SLEEP_DEF = ("ASLEEP means: the head is resting down on the desk, arms or chest and stays still across the frames, the "
             "person is not reading, writing, typing, or holding or using a phone, laptop or any object.")
STATES = ["fallen", "asleep", "bending", "sitting", "standing_or_walking", "unsure"]
PROMPT_VERSION = {"fall": "posture-shadow-v1", "fight": "fight-shadow-v1", "sleep": "sleep-detect-fullframe-v1"}
ANSWER_KEY = {"fall": "any_fallen", "fight": "violence", "sleep": "any_asleep"}
VALID = {"fall": {"yes", "no", "unsure"}, "fight": {"fight", "assault", "none", "unsure"}, "sleep": {"yes", "no", "unsure"}}
SCHEMA = {
    "fight": {"type": "object", "additionalProperties": False, "required": ["violence", "people_involved", "interaction", "explanation"],
              "properties": {"violence": {"type": "string", "enum": ["fight", "assault", "none", "unsure"]},
                             "people_involved": {"type": "array", "maxItems": 4, "items": {
                                 "type": "object", "additionalProperties": False, "required": ["grid_cell", "role", "evidence"],
                                 "properties": {"grid_cell": {"type": "string", "enum": CELLS},
                                                "role": {"type": "string", "enum": ["attacker", "victim", "participant"]},
                                                "evidence": {"type": "string"}}}},
                             "interaction": {"type": "string"}, "explanation": {"type": "string"}}},
    "fall": {"type": "object", "additionalProperties": False, "required": ["any_fallen", "people", "explanation"],
             "properties": {"any_fallen": {"type": "string", "enum": ["yes", "no", "unsure"]},
                            "people": {"type": "array", "maxItems": 5, "items": {
                                "type": "object", "additionalProperties": False, "required": ["grid_cell", "state", "evidence"],
                                "properties": {"grid_cell": {"type": "string", "enum": CELLS},
                                               "state": {"type": "string", "enum": STATES}, "evidence": {"type": "string"}}}},
                            "explanation": {"type": "string"}}},
    "sleep": {"type": "object", "additionalProperties": False, "required": ["any_asleep", "asleep_people", "other_people", "explanation"],
              "properties": {"any_asleep": {"type": "string", "enum": ["yes", "no", "unsure"]},
                             "asleep_people": {"type": "array", "maxItems": 5, "items": {
                                 "type": "object", "additionalProperties": False, "required": ["grid_cell", "evidence"],
                                 "properties": {"grid_cell": {"type": "string", "enum": CELLS + ["roi"]},
                                                "evidence": {"type": "string"}}}},
                             "other_people": {"type": "string"}, "explanation": {"type": "string"}}},
}


def prompt_text(family, n, span):
    if family == "sleep":
        return (f"Images: {n} frames from one classroom camera, in time order, covering the last {span:.0f} seconds; times are "
                "relative to the last frame.\nThe images show the whole camera view. Locate people on a 3x3 grid of the image: "
                "rows top / middle / bottom, columns left / centre / right (e.g. \"top-right\").\nQuestion: is any person in "
                f"these frames asleep?\n{SLEEP_DEF}\nAnswer as JSON:\n- any_asleep: \"yes\", \"no\" or \"unsure\".\n- "
                "asleep_people: for each person you judge asleep, the grid_cell of the person and the visible evidence (empty "
                "list if none).\n- other_people: what the other visible people are doing, one short sentence.\n- explanation: "
                "one or two sentences.")
    head = (f"Images: {n} frames from one classroom camera, in time order, covering {span:.1f} seconds; times are relative "
            "to the last frame.\nThe images show the whole camera view. Locate people on a 3x3 grid of the image: rows top / "
            "middle / bottom, columns left / centre / right (e.g. \"top-right\").\n")
    if family == "fight":
        return (head + f"Question: is any person fighting or assaulting another person in these frames?\n{FIGHT_DEF}\n"
                "Answer as JSON:\n- violence: \"fight\", \"assault\", \"none\" or \"unsure\".\n- people_involved: for a fight or "
                "assault, each person involved with grid_cell, role (attacker, victim or participant) and the visible "
                "evidence (empty list if none).\n- interaction: what the people closest to each other are doing, one short "
                "sentence.\n- explanation: one or two sentences.")
    return (head + f"Question: has any person fallen to the floor in these frames?\n{POSTURE_DEF}\nAnswer as JSON:\n"
            "- any_fallen: \"yes\", \"no\" or \"unsure\".\n- people: every person who is FALLEN, ASLEEP or BENDING, or whose "
            "state you are unsure of, with grid_cell, state and the visible evidence (empty list if everyone is simply "
            "sitting, standing or walking).\n- explanation: one or two sentences.")


def body_for(family, frames, mode=None):
    """mode "lean": same prompt and schema; stop at the first "," - i.e. right after the verdict, which is the first
    property of every schema, so greedy decoding gives the full request's answer for the same frames."""
    mode = mode or MODE
    span = -frames[0]["t_rel"] if frames else 0.0
    parts = [{"type": "text", "text": prompt_text(family, len(frames), span)}]
    for i, f in enumerate(frames):
        parts += [{"type": "text", "text": f"Frame {i + 1} (t = {f['t_rel']:+.1f} s):"},
                  {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(f["jpeg"]).decode()}}]
    body = {"model": MODEL, "temperature": 0, "top_p": 1, "seed": 0, "max_tokens": MAX_TOKENS, "stream": True,
            "stream_options": {"include_usage": True},
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": parts}],
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "alarm_verdict", "schema": SCHEMA[family], "strict": True}}}
    if mode == "lean":
        body.update(max_tokens=LEAN_MAX_TOKENS, stop=[","])
    return body


def call(body, timeout_s=REQUEST_TIMEOUT, post=None):
    """One streamed chat request. Returns a dict; never raises. (Same protocol as cosmos_verifier/vlm.py.)"""
    post = post or requests.post
    t0 = time.time()
    chunks, usage, finish, ttft = [], {}, None, None
    try:
        r = post(f"{BASE_URL}/v1/chat/completions", json=body, stream=True, timeout=(5, timeout_s))
        if r.status_code != 200:
            return {"status": "http_error", "http": r.status_code, "error": r.text[:300], "wall_s": round(time.time() - t0, 3)}
        for line in r.iter_lines():
            if time.time() - t0 > timeout_s:
                r.close()
                return {"status": "timeout", "text": "".join(chunks), "wall_s": round(time.time() - t0, 3)}
            if not line or not line.startswith(b"data: ") or line == b"data: [DONE]":
                continue
            d = json.loads(line[6:])
            if d.get("usage"):
                usage = d["usage"]
            for c in d.get("choices", []):
                piece = (c.get("delta") or {}).get("content")
                if piece:
                    ttft = ttft if ttft is not None else time.time() - t0
                    chunks.append(piece)
                finish = c.get("finish_reason") or finish
        return {"status": "ok", "text": "".join(chunks), "finish_reason": finish, "usage": usage,
                "ttft_s": round(ttft, 3) if ttft is not None else None, "wall_s": round(time.time() - t0, 3)}
    except requests.ConnectionError as exc:
        return {"status": "connection_error", "error": str(exc)[:300], "wall_s": round(time.time() - t0, 3)}
    except Exception as exc:                                   # noqa: BLE001
        return {"status": "error", "error": f"{type(exc).__name__}: {exc}"[:300], "wall_s": round(time.time() - t0, 3)}


_PREFIX = {f: re.compile(r'^\s*\{\s*"%s"\s*:\s*"([a-z_]+)"\s*$' % k) for f, k in ANSWER_KEY.items()}


def parse(family, res):
    obj = None
    text = res.get("text") or ""
    try:
        obj = json.loads(text)
    except (TypeError, ValueError):
        m = _PREFIX[family].match(text)                     # lean: '{"violence": "none"' stopped at the ","
        if m and res.get("finish_reason") == "stop":
            obj = {ANSWER_KEY[family]: m.group(1), "_verdict_only": True}
    answer = obj.get(ANSWER_KEY[family]) if isinstance(obj, dict) else None
    ok = res.get("status") == "ok" and res.get("finish_reason") != "length" and answer in VALID[family]
    return (answer if ok else "verification_failed"), obj


def resize_jpeg(jpeg, width):
    """Downscale a JPEG to `width` (never upscale). Returns the input unchanged if it cannot be decoded."""
    try:
        import cv2
        import numpy as np
        img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if img is None or img.shape[1] <= width:
            return jpeg
        h = int(round(img.shape[0] * width / img.shape[1] / 2.0)) * 2
        ok, buf = cv2.imencode(".jpg", cv2.resize(img, (width, h), interpolation=cv2.INTER_AREA),
                               [cv2.IMWRITE_JPEG_QUALITY, 90])
        return buf.tobytes() if ok else jpeg
    except Exception:                                          # noqa: BLE001
        return jpeg


def grid_cell(bbox, w, h):
    if not bbox or len(bbox) != 4 or not w or not h:
        return None
    cx, cy = (bbox[0] + bbox[2]) / 2.0 / w, (bbox[1] + bbox[3]) / 2.0 / h
    return f"{('top', 'middle', 'bottom')[min(2, int(cy * 3))]}-{('left', 'centre', 'right')[min(2, int(cx * 3))]}"


# ---------------------------------------------------------------- monitoring
def read_metrics(path=METRICS_PATH):
    try:
        with open(path) as fh:
            return json.load(fh)
    except Exception:                                          # noqa: BLE001
        return None


def meminfo():
    out = {}
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                k, v = line.split(":", 1)
                out[k] = int(v.split()[0]) / 1048576.0             # kB -> GiB
    except Exception:                                          # noqa: BLE001
        pass
    return out


def gpu_util():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,temperature.gpu,power.draw",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
        u, t, p = [x.strip() for x in r.stdout.strip().splitlines()[0].split(",")]
        return u, t, p
    except Exception:                                          # noqa: BLE001
        return "", "", ""


def brake_reason(metrics, mem, last_failures, now=None):
    """Why a request must not start now (None = go). Fail closed when CCTV monitoring is missing or stale."""
    now = now or time.time()
    if metrics is None:
        return "metrics missing"
    if now - float(metrics.get("at", 0)) > 30:
        return "metrics stale"
    if float(metrics.get("inferred_fps_total", 0)) < BRAKE_MIN_FPS:
        return f"cctv fps {metrics.get('inferred_fps_total')} < {BRAKE_MIN_FPS}"
    if last_failures is not None and int(metrics.get("predict_failures_total", 0)) > last_failures:
        return "cctv prediction failures rising"
    if mem.get("MemAvailable", 1e9) < BRAKE_MIN_MEM_GIB:
        return f"MemAvailable {mem.get('MemAvailable'):.1f} GiB < {BRAKE_MIN_MEM_GIB}"
    return None


def headroom_reason(history, now, since=0.0, min_fps=None, max_gpu=None, seconds=None, min_samples=None):
    """B: None when CCTV has had headroom for the whole window, else why not. history: [(t, fps, gpu_util)]; only
    samples after `since` (the end of the previous Cosmos request) count, so each request waits for CCTV to recover."""
    min_fps = HEADROOM_MIN_FPS if min_fps is None else min_fps
    max_gpu = HEADROOM_MAX_GPU if max_gpu is None else max_gpu
    seconds = HEADROOM_SECONDS if seconds is None else seconds
    min_samples = HEADROOM_MIN_SAMPLES if min_samples is None else min_samples
    win = [h for h in history if h[0] >= max(now - seconds, since)]
    if len(win) < min_samples:
        return f"waiting for {min_samples} samples ({len(win)})"
    low = [h[1] for h in win if h[1] is None or h[1] < min_fps]
    if low:
        return f"cctv fps {min(x or 0 for x in low)} < {min_fps}"
    busy = [h[2] for h in win if h[2] is None or h[2] > max_gpu]
    if busy:
        return f"gpu util {max(x or 999 for x in busy)} > {max_gpu}"
    return None


# ---------------------------------------------------------------- frames
def camera_url(camera_id, cache=CAMERA_CACHE):
    try:
        with open(cache) as fh:
            for c in json.load(fh).get("cameras", []):
                if c.get("camera_id") == camera_id:
                    return c.get("stream_url") or f"{MEDIAMTX}/{c.get('mediamtx_path') or camera_id}"
    except Exception:                                          # noqa: BLE001
        pass
    return f"{MEDIAMTX}/{camera_id}"


def grab(url, n=GRAB_FRAMES, interval=GRAB_INTERVAL, run=subprocess.run):
    """n frames, `interval` s apart, from the live stream (CPU decode), scaled to WIDTH. [(wall_time, jpeg_bytes)]."""
    tmp = tempfile.mkdtemp(prefix="cosgrab-")
    try:
        run(["ffmpeg", "-nostdin", "-v", "error", "-rtsp_transport", "tcp", "-i", url, "-an",
             "-vf", f"fps=1/{interval},scale={WIDTH}:-2", "-frames:v", str(n), "-q:v", "3", os.path.join(tmp, "f%02d.jpg")],
            capture_output=True, timeout=n * interval + 30)
        out = []
        for name in sorted(os.listdir(tmp)):
            p = os.path.join(tmp, name)
            with open(p, "rb") as fh:
                out.append((os.path.getmtime(p), fh.read()))
        return out
    except Exception:                                          # noqa: BLE001
        return []
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------- worker
class Worker:
    def __init__(self, out=OUT, call_fn=call, grab_fn=grab, metrics_fn=read_metrics, mem_fn=meminfo, clock=time.time,
                 until=UNTIL):
        self.out, self.call_fn, self.grab_fn = out, call_fn, grab_fn
        self.metrics_fn, self.mem_fn, self.clock, self.until = metrics_fn, mem_fn, clock, until
        self.q = queue.Queue(maxsize=QUEUE_SIZE)
        self.seen = set()
        self.busy = None
        self.active_max = 0
        self._active = 0
        self._lock = threading.Lock()
        self._gate = threading.Lock()          # ONE Cosmos request at a time, whatever calls process()
        self.counts = {"received": 0, "done": 0, "skipped": 0, "failed": 0, "duplicate": 0, "queue_full": 0}
        self.last_failures = None
        self.mode = MODE
        self.headroom = HEADROOM
        self.history = deque(maxlen=720)        # (t, cctv fps, gpu util) from the sampler, for the headroom rule
        self.pending = deque()                  # captured jobs waiting for headroom (B)
        self.last_request_end = 0.0
        self.counts.update(no_headroom=0, pending_full=0)
        os.makedirs(os.path.join(out, "frames"), exist_ok=True)

    def off(self):
        return os.path.exists(os.path.join(self.out, "off"))

    def record(self, rec):
        rec = {"written_utc": datetime.fromtimestamp(self.clock(), timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), **rec}
        with self._lock, open(os.path.join(self.out, "verdicts.jsonl"), "a") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")

    def submit(self, job):
        eid = job.get("event_id")
        if not eid or job.get("family") not in SCHEMA:
            return 400, {"accepted": False, "detail": "event_id and a known family are required"}
        with self._lock:
            if eid in self.seen:
                self.counts["duplicate"] += 1
                return 200, {"accepted": False, "detail": "duplicate"}
            self.seen.add(eid)
        job["received_at"] = self.clock()
        self.counts["received"] += 1
        try:
            self.q.put_nowait(job)
        except queue.Full:
            self.counts["queue_full"] += 1
            self.record(self._base(job) | {"status": "skipped", "reason": "queue_full"})
            return 200, {"accepted": False, "detail": "queue_full"}
        return 202, {"accepted": True}

    @staticmethod
    def _base(job):
        return {k: job.get(k) for k in ("event_id", "kind", "family", "event_type", "camera_id", "timestamp", "observed_at",
                                        "hooked_at", "received_at", "bbox")} | {
            "alarm_cell": grid_cell([v * float(job.get("frame_scale") or 1) for v in (job.get("bbox") or [])],
                                    int((job.get("frame_width") or 0) * float(job.get("frame_scale") or 1)),
                                    int((job.get("frame_height") or 0) * float(job.get("frame_scale") or 1))),
            "shadow_kind": (job.get("metadata") or {}).get("shadow_kind") or job.get("shadow_kind")}

    def _gate_reason(self, job):
        return ("off file present" if self.off() else
                "deadline passed" if self.until and self.clock() > self.until else None)

    def capture(self, job):
        """Frames for one alarm: the alarm frame from the hook plus live frames grabbed NOW (CPU decode), or the frames
        a replay job carries. Returns the prepared job, or None after recording why not."""
        base = self._base(job)
        lean = self.mode == "lean"
        frames, fdir = [], os.path.join(self.out, "frames", str(job["event_id"]).replace("/", "_"))
        os.makedirs(fdir, exist_ok=True)
        t_grab = self.clock()
        if job.get("frames_jpeg_b64"):                              # replay / test job: frames supplied
            ts = job.get("frames_t") or list(range(len(job["frames_jpeg_b64"])))
            frames = [(float(t), base64.b64decode(b)) for t, b in zip(ts, job["frames_jpeg_b64"])]
        else:
            if job.get("frame_jpeg_b64"):
                j = base64.b64decode(job["frame_jpeg_b64"])
                frames.append((float(job.get("observed_at") or job.get("hooked_at") or self.clock()), j))
            if lean:
                frames += self.grab_fn(camera_url(job.get("camera_id")), n=max(0, LEAN_FRAMES - len(frames)),
                                       interval=LEAN_INTERVAL)
            else:
                frames += self.grab_fn(camera_url(job.get("camera_id")))
        grab_s = round(self.clock() - t_grab, 2)
        if lean:
            frames = [(t, resize_jpeg(j, LEAN_WIDTH)) for t, j in frames]
        if not frames:
            self.counts["failed"] += 1
            self.record(base | {"status": "failed", "reason": "no frames", "grab_s": grab_s})
            return None
        last = frames[-1][0]
        items = []
        for i, (t, j) in enumerate(frames):
            with open(os.path.join(fdir, f"f{i + 1:02d}.jpg"), "wb") as fh:
                fh.write(j)
            items.append({"t_rel": round(t - last, 1), "jpeg": j})
        return {"job": job, "base": base, "items": items, "fdir": fdir, "grab_s": grab_s, "captured_at": self.clock()}

    def judge(self, prep, waited_s=None):
        job, base, items, fdir = prep["job"], prep["base"], prep["items"], prep["fdir"]
        family = job["family"]
        with self._gate:
            m0 = self.metrics_fn()
            with self._lock:
                self._active += 1
                self.active_max = max(self.active_max, self._active)
                self.busy = job["event_id"]
            t0 = self.clock()
            try:
                res = self.call_fn(body_for(family, items, self.mode))
            finally:
                with self._lock:
                    self._active -= 1
                    self.busy = None
            t1 = self.clock()
            self.last_request_end = t1
        answer, obj = parse(family, res)
        ok = answer != "verification_failed"
        self.counts["done" if ok else "failed"] += 1
        rec = base | {"status": "done" if ok else "failed", "prompt_version": PROMPT_VERSION[family], "model": MODEL,
                            "mode": self.mode, "headroom": self.headroom, "waited_s": waited_s,
                            "n_frames": len(items), "frame_t_rel": [f["t_rel"] for f in items], "grab_s": prep["grab_s"],
                            "request_start": t0, "request_end": t1, "latency_s": res.get("wall_s"), "ttft_s": res.get("ttft_s"),
                            "usage": res.get("usage"), "finish_reason": res.get("finish_reason"), "call_status": res.get("status"),
                            "error": res.get("error"), "answer": answer, "parsed": obj, "raw": res.get("text"),
                            "cctv_before": _cctv(m0), "frames_dir": os.path.relpath(fdir, self.out)}
        self.record(rec)
        return rec

    def _brake(self):
        metrics, mem = self.metrics_fn(), self.mem_fn()
        why = brake_reason(metrics, mem, self.last_failures, self.clock())
        if metrics is not None:
            self.last_failures = int(metrics.get("predict_failures_total", 0))
        return why

    def process(self, job):
        """Synchronous path (COSMOS_HEADROOM=0): checks, capture, then one request now."""
        base = self._base(job)
        why = self._gate_reason(job) or (
            "alarm too old" if self.clock() - float(job.get("received_at") or self.clock()) > STALE_SECONDS else None)
        why = why or self._brake()
        if why:
            self.counts["skipped"] += 1
            self.record(base | {"status": "skipped", "reason": why})
            return
        prep = self.capture(job)
        if prep:
            self.judge(prep)

    def verify(self, job):
        """Synchronous verdict for the alarm gate (POST /verify). Same checks, capture and single-request lock as the
        /alarm path, never the headroom wait (a held alarm cannot wait minutes). Returns (http status, reply)."""
        eid = job.get("event_id")
        if not eid or job.get("family") not in SCHEMA:
            return 400, {"status": "bad_request", "answer": None, "detail": "event_id and a known family are required"}
        job.setdefault("kind", "gate")
        job["received_at"] = self.clock()
        self.counts["received"] += 1
        self.counts["gate"] = self.counts.get("gate", 0) + 1
        base = self._base(job)
        why = self._gate_reason(job) or self._brake()
        if why:
            self.counts["skipped"] += 1
            self.record(base | {"status": "skipped", "reason": why})
            return 200, {"status": "skipped", "answer": None, "reason": why}
        prep = self.capture(job)
        if prep is None:
            return 200, {"status": "failed", "answer": None, "reason": "no frames"}
        rec = self.judge(prep)
        return 200, {"status": rec["status"], "answer": rec["answer"], "latency_s": rec.get("latency_s"),
                     "grab_s": rec.get("grab_s"), "n_frames": rec.get("n_frames"), "frames_dir": rec.get("frames_dir"),
                     "cctv_before": rec.get("cctv_before"), "error": rec.get("error")}

    # ---- B: capture now, judge when CCTV has headroom
    def capture_one(self, job):
        why = self._gate_reason(job)
        if why:
            self.counts["skipped"] += 1
            self.record(self._base(job) | {"status": "skipped", "reason": why})
            return
        prep = self.capture(job)
        if prep is None:
            return
        with self._lock:
            if len(self.pending) >= PENDING_MAX:
                self.counts["pending_full"] += 1
                self.record(prep["base"] | {"status": "skipped", "reason": "pending_full"})
                return
            self.pending.append(prep)

    def judge_step(self):
        """One scheduling decision. Returns what happened (for tests / logs)."""
        with self._lock:
            if not self.pending:
                return "idle"
            prep = self.pending[0]
        now = self.clock()
        waited = now - float(prep["job"].get("received_at") or prep["captured_at"])
        gate = self._gate_reason(prep["job"])
        if gate or waited > MAX_WAIT:
            with self._lock:
                self.pending.popleft()
            key = "skipped" if gate else "no_headroom"
            self.counts[key] += 1
            self.record(prep["base"] | {"status": "skipped", "reason": gate or f"no_headroom within {MAX_WAIT:.0f} s",
                                        "waited_s": round(waited, 1)})
            return key
        why = headroom_reason(list(self.history), now, since=self.last_request_end) or self._brake()
        if why:
            prep["last_wait_reason"] = why
            return "wait"
        with self._lock:
            self.pending.popleft()
        self.judge(prep, waited_s=round(waited, 1))
        return "judged"

    def run_headroom(self):
        threading.Thread(target=self._judge_loop, name="judge", daemon=True).start()
        while True:
            job = self.q.get()
            try:
                self.capture_one(job)
            except Exception as exc:                           # noqa: BLE001
                self.counts["failed"] += 1
                self.record(self._base(job) | {"status": "failed", "reason": f"{type(exc).__name__}: {exc}"[:300]})

    def _judge_loop(self):
        while True:
            try:
                r = self.judge_step()
            except Exception as exc:                           # noqa: BLE001
                print(f"[COSMOS-WORKER] judge failed: {exc}", flush=True)
                with self._lock:
                    prep = self.pending.popleft() if self.pending else None
                if prep:
                    self.counts["failed"] += 1
                    self.record(prep["base"] | {"status": "failed", "reason": f"{type(exc).__name__}: {exc}"[:300]})
                r = "error"
            if r in ("idle", "wait", "error"):
                time.sleep(2.0)

    def run(self):
        while True:
            job = self.q.get()
            try:
                self.process(job)
            except Exception as exc:                           # noqa: BLE001 - never kill the executor
                self.counts["failed"] += 1
                self.record(self._base(job) | {"status": "failed", "reason": f"{type(exc).__name__}: {exc}"[:300]})

    def sample_row(self):
        m, mem = self.metrics_fn() or {}, self.mem_fn()
        u, t, p = gpu_util()
        cams = m.get("cameras") or {}
        try:
            fresh = m and self.clock() - float(m.get("at", 0)) <= 30
            self.history.append((self.clock(), float(m["inferred_fps_total"]) if fresh else None,
                                 float(u) if u not in ("", None) else None))
        except (KeyError, TypeError, ValueError):
            self.history.append((self.clock(), None, None))
        return {"t": round(self.clock(), 1), "busy": int(self.busy is not None), "job": self.busy or "",
                "cctv_fps": m.get("inferred_fps_total", ""), "infer_p50": m.get("inference_ms_p50", ""),
                "infer_p95": m.get("inference_ms_p95", ""), "predict_failures": m.get("predict_failures_total", ""),
                "metrics_at": m.get("at", ""),
                **{f"{c}_frames": (cams.get(c) or {}).get("inferred_frames", "") for c in ("camera_01", "camera_02", "camera_03")},
                **{f"{c}_e2e_p95": (cams.get(c) or {}).get("e2e_latency_ms_p95", "") for c in ("camera_01", "camera_02", "camera_03")},
                "gpu_util": u, "gpu_temp": t, "gpu_power": p,
                "mem_available_gib": round(mem.get("MemAvailable", 0), 2),
                "swap_used_gib": round(mem.get("SwapTotal", 0) - mem.get("SwapFree", 0), 2),
                "off": int(self.off()), "queue": self.q.qsize(), "pending": len(self.pending)}

    def sampler(self):
        path = os.path.join(self.out, "samples.csv")
        while True:
            try:
                row = self.sample_row()
                new = not os.path.exists(path)
                with open(path, "a", newline="") as fh:
                    w = csv.DictWriter(fh, fieldnames=list(row))
                    if new:
                        w.writeheader()
                    w.writerow(row)
            except Exception as exc:                           # noqa: BLE001
                print(f"[COSMOS-WORKER] sample failed: {exc}", flush=True)
            time.sleep(SAMPLE_SECONDS)

    def health(self):
        try:
            model = requests.get(f"{BASE_URL}/health", timeout=3).status_code == 200
        except Exception:                                      # noqa: BLE001
            model = False
        with self._lock:
            pend = [{"event_id": p["job"].get("event_id"), "waiting_s": round(self.clock() - p["captured_at"], 1),
                     "why": p.get("last_wait_reason")} for p in self.pending]
        return {"ok": True, "model_ready": model, "busy": self.busy, "queue": self.q.qsize(), "off": self.off(),
                "until": self.until, "counts": self.counts, "active_max": self.active_max, "mode": self.mode,
                "headroom": self.headroom, "pending": pend}


def _cctv(m):
    if not m:
        return None
    return {"fps": m.get("inferred_fps_total"), "p95": m.get("inference_ms_p95"), "at": m.get("at"),
            "frames": {c: v.get("inferred_frames") for c, v in (m.get("cameras") or {}).items()}}


def serve(worker, port=PORT):
    class H(BaseHTTPRequestHandler):
        def _send(self, code, obj):
            b = json.dumps(obj, default=str).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            self._send(200, worker.health()) if self.path.startswith("/health") else self._send(404, {"detail": "not found"})

        def do_POST(self):
            if not (self.path.startswith("/alarm") or self.path.startswith("/verify")):
                return self._send(404, {"detail": "not found"})
            try:
                job = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            except ValueError:
                return self._send(400, {"detail": "bad json"})
            if self.path.startswith("/verify"):
                try:
                    return self._send(*worker.verify(job))
                except Exception as exc:                       # noqa: BLE001 - the gate gets an answer, never a hang
                    worker.counts["failed"] += 1
                    return self._send(200, {"status": "failed", "answer": None, "reason": f"{type(exc).__name__}: {exc}"[:300]})
            self._send(*worker.submit(job))

        def log_message(self, *a):
            pass

    return ThreadingHTTPServer(("0.0.0.0", port), H)


def main():
    w = Worker()
    print(f"[COSMOS-WORKER] start: model {MODEL} at {BASE_URL}; out {OUT}; until {UNTIL}; brake fps<{BRAKE_MIN_FPS} "
          f"mem<{BRAKE_MIN_MEM_GIB} GiB; mode {MODE}"
          + (f" ({LEAN_FRAMES} frames, width {LEAN_WIDTH}, stop after verdict)" if MODE == "lean" else
             f" ({GRAB_FRAMES} live frames {GRAB_INTERVAL} s apart)")
          + (f"; headroom: fps>={HEADROOM_MIN_FPS} gpu<={HEADROOM_MAX_GPU}% for {HEADROOM_SECONDS:.0f} s, max wait "
             f"{MAX_WAIT:.0f} s" if HEADROOM else "; no headroom wait")
          + "; /alarm = shadow verdicts, /verify = synchronous verdict for the zayed-inference alarm gate", flush=True)
    threading.Thread(target=w.sampler, name="sampler", daemon=True).start()
    threading.Thread(target=w.run_headroom if HEADROOM else w.run, name="executor", daemon=True).start()
    serve(w).serve_forever()


if __name__ == "__main__":
    main()
