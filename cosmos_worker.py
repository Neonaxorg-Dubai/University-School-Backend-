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

HTTP (dell_network only, no host port):  POST /alarm   GET /health
Prompts: copied from the validated evaluation scripts (ops/false_fall_2026-11-25/cosmos/vlm_check.py posture-shadow-v1
/ fight-shadow-v1; ops/false_sleep_2026-11-24/cosmos_demo/vlm_check.py sleep-detect-fullframe-v1).
"""
import base64
import csv
import json
import os
import queue
import shutil
import subprocess
import tempfile
import threading
import time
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


def body_for(family, frames):
    span = -frames[0]["t_rel"] if frames else 0.0
    parts = [{"type": "text", "text": prompt_text(family, len(frames), span)}]
    for i, f in enumerate(frames):
        parts += [{"type": "text", "text": f"Frame {i + 1} (t = {f['t_rel']:+.1f} s):"},
                  {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(f["jpeg"]).decode()}}]
    return {"model": MODEL, "temperature": 0, "top_p": 1, "seed": 0, "max_tokens": MAX_TOKENS, "stream": True,
            "stream_options": {"include_usage": True},
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": parts}],
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "alarm_verdict", "schema": SCHEMA[family], "strict": True}}}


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


def parse(family, res):
    obj = None
    try:
        obj = json.loads(res.get("text") or "")
    except (TypeError, ValueError):
        pass
    answer = obj.get(ANSWER_KEY[family]) if isinstance(obj, dict) else None
    ok = res.get("status") == "ok" and res.get("finish_reason") != "length" and answer in VALID[family]
    return (answer if ok else "verification_failed"), obj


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

    def process(self, job):
        base = self._base(job)
        why = ("off file present" if self.off() else
               "deadline passed" if self.until and self.clock() > self.until else
               "alarm too old" if self.clock() - float(job.get("received_at") or self.clock()) > STALE_SECONDS else None)
        metrics, mem = self.metrics_fn(), self.mem_fn()
        why = why or brake_reason(metrics, mem, self.last_failures, self.clock())
        if metrics is not None:
            self.last_failures = int(metrics.get("predict_failures_total", 0))
        if why:
            self.counts["skipped"] += 1
            self.record(base | {"status": "skipped", "reason": why})
            return
        frames, fdir = [], os.path.join(self.out, "frames", str(job["event_id"]).replace("/", "_"))
        os.makedirs(fdir, exist_ok=True)
        if job.get("frame_jpeg_b64"):
            j = base64.b64decode(job["frame_jpeg_b64"])
            frames.append((float(job.get("observed_at") or job.get("hooked_at") or self.clock()), j))
        t_grab = self.clock()
        frames += self.grab_fn(camera_url(job.get("camera_id")))
        grab_s = round(self.clock() - t_grab, 2)
        if not frames:
            self.counts["failed"] += 1
            self.record(base | {"status": "failed", "reason": "no frames", "grab_s": grab_s})
            return
        last = frames[-1][0]
        items = []
        for i, (t, j) in enumerate(frames):
            with open(os.path.join(fdir, f"f{i + 1:02d}.jpg"), "wb") as fh:
                fh.write(j)
            items.append({"t_rel": round(t - last, 1), "jpeg": j})
        family = job["family"]
        with self._gate:
            m0 = self.metrics_fn()
            with self._lock:
                self._active += 1
                self.active_max = max(self.active_max, self._active)
                self.busy = job["event_id"]
            t0 = self.clock()
            try:
                res = self.call_fn(body_for(family, items))
            finally:
                with self._lock:
                    self._active -= 1
                    self.busy = None
            t1 = self.clock()
        answer, obj = parse(family, res)
        ok = answer != "verification_failed"
        self.counts["done" if ok else "failed"] += 1
        self.record(base | {"status": "done" if ok else "failed", "prompt_version": PROMPT_VERSION[family], "model": MODEL,
                            "n_frames": len(items), "frame_t_rel": [f["t_rel"] for f in items], "grab_s": grab_s,
                            "request_start": t0, "request_end": t1, "latency_s": res.get("wall_s"), "ttft_s": res.get("ttft_s"),
                            "usage": res.get("usage"), "finish_reason": res.get("finish_reason"), "call_status": res.get("status"),
                            "error": res.get("error"), "answer": answer, "parsed": obj, "raw": res.get("text"),
                            "cctv_before": _cctv(m0), "frames_dir": os.path.relpath(fdir, self.out)})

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
        return {"t": round(self.clock(), 1), "busy": int(self.busy is not None), "job": self.busy or "",
                "cctv_fps": m.get("inferred_fps_total", ""), "infer_p50": m.get("inference_ms_p50", ""),
                "infer_p95": m.get("inference_ms_p95", ""), "predict_failures": m.get("predict_failures_total", ""),
                "metrics_at": m.get("at", ""),
                **{f"{c}_frames": (cams.get(c) or {}).get("inferred_frames", "") for c in ("camera_01", "camera_02", "camera_03")},
                **{f"{c}_e2e_p95": (cams.get(c) or {}).get("e2e_latency_ms_p95", "") for c in ("camera_01", "camera_02", "camera_03")},
                "gpu_util": u, "gpu_temp": t, "gpu_power": p,
                "mem_available_gib": round(mem.get("MemAvailable", 0), 2),
                "swap_used_gib": round(mem.get("SwapTotal", 0) - mem.get("SwapFree", 0), 2),
                "off": int(self.off()), "queue": self.q.qsize()}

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
        return {"ok": True, "model_ready": model, "busy": self.busy, "queue": self.q.qsize(), "off": self.off(),
                "until": self.until, "counts": self.counts, "active_max": self.active_max}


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
            if not self.path.startswith("/alarm"):
                return self._send(404, {"detail": "not found"})
            try:
                job = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            except ValueError:
                return self._send(400, {"detail": "bad json"})
            self._send(*worker.submit(job))

        def log_message(self, *a):
            pass

    return ThreadingHTTPServer(("0.0.0.0", port), H)


def main():
    w = Worker()
    print(f"[COSMOS-WORKER] start: model {MODEL} at {BASE_URL}; out {OUT}; until {UNTIL}; brake fps<{BRAKE_MIN_FPS} "
          f"mem<{BRAKE_MIN_MEM_GIB} GiB; {GRAB_FRAMES} live frames {GRAB_INTERVAL} s apart; shadow only", flush=True)
    threading.Thread(target=w.sampler, name="sampler", daemon=True).start()
    threading.Thread(target=w.run, name="executor", daemon=True).start()
    serve(w).serve_forever()


if __name__ == "__main__":
    main()
