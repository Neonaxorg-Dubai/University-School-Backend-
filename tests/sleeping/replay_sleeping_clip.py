"""
Offline replay of one camera clip through the production SLEEPING path - isolated, writes nothing but
its own output files (no events, outbox, evidence, dashboard, database or network).

    python3 replay_sleeping_clip.py --clip CLIP.mp4 --camera camera_01 --wall-start "2026-11-19 17:16:49" \
        --baseline /app/sleeping.py [--candidate /cand/sleeping.py] --out-dir /out [--max-fps 12]

WHAT IT REPRODUCES (zayed_inference.process_result, per camera, per inferred frame)
  * frames spaced at TARGET_INFERENCE_FPS (10) out of the ~30 fps stream. The live loop's phase is not
    recorded, so all three interleaved frame sets (phase 0/1/2) are run, each with its OWN tracker and
    adapters; every frame is decoded once and handed to the phase it belongs to;
  * the production detector engine at DETECTOR_IMGSZ 960 with the live predict floor
    (min(camera 0.45, unattended 0.25) = 0.25), then detection_routing.route() with the live camera
    state (person + unattended classes allowed, unattended armed, phone analytic OFF on all cameras);
  * tracking.TrackManager built exactly as zayed_inference.py builds it, then the live EMA smoothing;
  * persons = PERSON_GROUP tracks -> SleepingAdapter.submit(camera, frame, persons, observed_at, frame_id,
    w, h, simulated_now=t) and the adapter's own _process() run synchronously on the SHARED
    pose_l960_runtime (production engine, imgsz 960, conf 0.25).
  observed_at is video time, so the rule's 2 s sampling, 120 s window and 600 s cooldown run on the
  clip's own clock (no wall-clock speed-up).

WHAT IT COMPARES
  The baseline module (the file production runs) and, when given, a candidate module each get their own
  SleepingAdapter fed identical frames and tracks; the pose result is computed once (runtime cache).
  Every skeleton judged by the baseline is logged with its 17 keypoints, so rule variants can be scored
  offline; findings from both are logged as "would raise" rows - NOTHING is emitted.

FAILURE IS EXPLICIT
  The summary's "valid" is false (exit 3) when the pose runtime did not load, or no pose sample was
  processed, or the clip could not be decoded.
"""
import argparse
import importlib.util
import json
import os
import sys
import time
from datetime import datetime, timedelta

APP = os.environ.get("REPLAY_APP_DIR", "/app")
sys.path.insert(0, APP)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import abandoned  # noqa: E402
import detection_routing  # noqa: E402
import object_logger  # noqa: E402
import phone_use  # noqa: E402
import tracking  # noqa: E402

TARGET_FPS = 10.0
CAMERA_CONF = 0.45                       # cameras.cache.json detection.confidence (all 3 cameras, 21 Nov)
PREDICT_CONF = min(CAMERA_CONF, abandoned.OBJECT_CONFIDENCE)   # zayed_inference.predict_confidence()
SMOOTH_ALPHA = 0.45
PERSON_CLASSES = {0}
CARRIED_CLASSES = set(abandoned.CANDIDATE_CLASS_IDS)
PHONE_CLASSES = {phone_use.PHONE_CLASS_ID}
ALLOWED = PERSON_CLASSES | CARRIED_CLASSES   # classes_for(): person features + abandoned_object; no phone feature


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def r(v, nd=2):
    return None if v is None else round(float(v), nd)


class Phase:
    def __init__(self, idx, camera, baseline_mod, candidate_mod, pose, wall_of):
        self.idx, self.camera, self.wall_of = idx, camera, wall_of
        self.tracker = tracking.TrackManager(
            person_classes=PERSON_CLASSES, vehicle_classes=set(),
            class_names=dict(enumerate(object_logger.COCO_NAMES)),
            object_classes=CARRIED_CLASSES | PHONE_CLASSES | object_logger.LOGGABLE_CLASS_IDS)
        self.smooth = {}
        self.samples, self.frames, self.raised = [], [], {"baseline": [], "candidate": []}
        self.inferred = 0
        self.poses = []          # every skeleton of every sampled frame (pose-only analysis)
        self.adapters = {"baseline": self._adapter(baseline_mod, pose, "baseline")}
        if candidate_mod is not None:
            self.adapters["candidate"] = self._adapter(candidate_mod, pose, "candidate")

    def _adapter(self, mod, pose, which):
        adapter = mod.SleepingAdapter(pose=pose, log=lambda m: print(f"[{which} p{self.idx}] {m}", flush=True))
        adapter._enabled = frozenset([self.camera])     # armed, but no worker thread: _process runs inline
        if which == "baseline":
            orig_head_down, orig_observe = mod.head_down, adapter._tracker.observe
            current = {}

            def head_down(kpts, confs, bbox, _orig=orig_head_down):
                down, detail = _orig(kpts, confs, bbox)
                current["sample"] = {"kpts": [[r(x, 1), r(y, 1), r(c, 3)] for (x, y), c in zip(kpts, confs)],
                                     "down": down, "detail": detail}
                return down, detail

            def observe(camera_id, track_id, bbox, down, now, _orig=orig_observe):
                decision = _orig(camera_id, track_id, bbox, down, now)
                s = current.pop("sample", {})
                self.samples.append({"t": round(now, 3), "wall": self.wall_of(now), "track": track_id,
                                     "bbox": [int(v) for v in bbox], **s,
                                     "baseline_decision": decision})
                return decision

            mod.head_down = head_down            # the baseline module serves only this adapter
            adapter._tracker.observe = observe
        return adapter

    def step(self, frame, t, frame_id, result, width, height):
        self.inferred += 1
        detections = []
        if result.boxes is not None and len(result.boxes):
            for cls, conf, box in zip(result.boxes.cls.cpu().numpy().astype(int),
                                      result.boxes.conf.cpu().numpy(), result.boxes.xyxy.cpu().numpy()):
                _, to_tracker = detection_routing.route(int(cls), float(conf), allowed=ALLOWED,
                                                        min_confidence=CAMERA_CONF, abandon_armed=True,
                                                        phone_armed=False)
                if to_tracker:
                    detections.append((int(cls), float(conf), tuple(int(v) for v in box)))
        tracked = self.tracker.update(self.camera, detections, now=t)
        for tr in tracked:
            rx1, ry1, rx2, ry2 = tr.bbox
            prev = self.smooth.get(tr.track_id)
            s = ([float(rx1), float(ry1), float(rx2), float(ry2)] if prev is None else
                 [SMOOTH_ALPHA * rx1 + (1 - SMOOTH_ALPHA) * prev[0], SMOOTH_ALPHA * ry1 + (1 - SMOOTH_ALPHA) * prev[1],
                  SMOOTH_ALPHA * rx2 + (1 - SMOOTH_ALPHA) * prev[2], SMOOTH_ALPHA * ry2 + (1 - SMOOTH_ALPHA) * prev[3]])
            self.smooth[tr.track_id] = s
            tr.bbox = [int(v) for v in s]
        active = {tr.track_id for tr in tracked}
        for gone in [k for k in self.smooth if k not in active]:
            del self.smooth[gone]
        persons = [tr for tr in tracked if tr.group == tracking.PERSON_GROUP]
        self.frames.append({"t": round(t, 3), "persons": [[p.track_id] + list(p.bbox) for p in persons]})
        for which, adapter in self.adapters.items():
            if adapter.submit(self.camera, frame, persons, t, frame_id, width, height, simulated_now=t):
                adapter._process(*adapter._queue.get_nowait())
                if which == "baseline":                # every skeleton of this sampled frame (runtime cache hit)
                    res = adapter._pose.get_or_infer(self.camera, frame_id, frame)
                    sk = []
                    if res is not None and res.boxes is not None and res.keypoints is not None and len(res.boxes):
                        bx = res.boxes.xyxy.cpu().numpy(); sc = res.boxes.conf.cpu().numpy()
                        kx = res.keypoints.xy.cpu().numpy(); kc = res.keypoints.conf.cpu().numpy()
                        for j in range(len(bx)):
                            sk.append({"box": [r(v, 1) for v in bx[j]], "score": r(sc[j], 3),
                                       "kpts": [[r(x, 1), r(y, 1), r(c, 3)] for (x, y), c in zip(kx[j], kc[j])]})
                    self.poses.append({"t": round(t, 3), "frame_id": frame_id, "skeletons": sk})
            for f in adapter.flush():
                row = {"t": round(f.observed_at, 3), "wall": self.wall_of(f.observed_at), "track": f.track_id,
                       "bbox": f.bbox, **f.metadata()}
                f.frame = None
                self.raised[which].append(row)
                print(f"phase {self.idx} {which} WOULD RAISE SLEEPING {row}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clip", required=True)
    ap.add_argument("--camera", required=True)
    ap.add_argument("--wall-start", required=True, help="real (Dubai) time of clip frame 0, 'YYYY-mm-dd HH:MM:SS'")
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--candidate")
    ap.add_argument("--detect-engine", default="/engines/zayed/current/yolo26l.engine")
    ap.add_argument("--detect-imgsz", type=int, default=960)
    ap.add_argument("--phases", default="0,1,2")
    ap.add_argument("--max-fps", type=float, default=0.0, help="cap on detector calls per wall second (0 = none)")
    ap.add_argument("--t0", type=float, default=0.0)
    ap.add_argument("--t1", type=float, default=1e9)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    start_wall = datetime.strptime(args.wall_start, "%Y-%m-%d %H:%M:%S")

    def wall_of(t):
        return (start_wall + timedelta(seconds=t)).strftime("%H:%M:%S.%f")[:-3]

    import pose_l960_runtime
    smoke = os.environ.get("REPLAY_SMOKE_CPU") == "1"
    device = "cpu" if smoke else "cuda:0"
    if smoke:
        # WIRING TEST ONLY (never validation): the same .pt weights on CPU, cached per (camera, frame_id) like the
        # shared runtime. summary.json records smoke_cpu=true and valid=false.
        from ultralytics import YOLO as _Y

        class _CpuPose:
            def __init__(self):
                self.m, self.cache, self.n = _Y(os.environ["SMOKE_POSE_PT"]), {}, 0

            def acquire(self):
                return self

            def ensure_loaded(self):
                return True

            def get_or_infer(self, camera_id, frame_id, frame):
                key = (camera_id, frame_id)
                if key not in self.cache:
                    self.n += 1
                    self.cache[key] = self.m.predict(source=[frame], imgsz=960, conf=0.25, device="cpu", verbose=False)[0]
                return self.cache[key]

            def stats(self):
                return {"smoke_cpu_inferences": self.n}
        pose = _CpuPose()
    else:
        pose = pose_l960_runtime.shared_l960
    pose.acquire()
    pose_ok = pose.ensure_loaded()
    baseline_mod = load_module(args.baseline, "sleeping_baseline")
    candidate_mod = load_module(args.candidate, "sleeping_candidate") if args.candidate else None
    from ultralytics import YOLO
    detector = YOLO(os.environ["SMOKE_DETECT_PT"] if smoke else args.detect_engine, task="detect")

    phases = {int(p): Phase(int(p), args.camera, baseline_mod, candidate_mod, pose, wall_of)
              for p in args.phases.split(",")}
    cap = cv2.VideoCapture(args.clip)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(fps / TARGET_FPS)))
    index, decoded_ok, t_start = 0, 0, time.perf_counter()
    min_gap = 1.0 / args.max_fps if args.max_fps else 0.0
    last_call = 0.0
    while True:
        ok = cap.grab()
        if not ok:
            break
        t = index / fps
        index += 1
        ph = (index - 1) % step
        if ph not in phases or t < args.t0:
            continue
        if t > args.t1:
            break
        ok, frame = cap.retrieve()
        if not ok:
            continue
        decoded_ok += 1
        if min_gap:
            wait = last_call + min_gap - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
            last_call = time.perf_counter()
        result = detector.predict(source=[frame], imgsz=args.detect_imgsz, conf=PREDICT_CONF, device=device,
                                  verbose=False)[0]
        h, w = frame.shape[:2]
        phases[ph].step(frame, t, index - 1, result, w, h)
    cap.release()

    os.makedirs(args.out_dir, exist_ok=True)
    summary = {"clip": os.path.basename(args.clip), "camera": args.camera, "wall_start": args.wall_start,
               "fps": round(fps, 3), "frames_decoded": index, "detect_engine": args.detect_engine,
               "detect_imgsz": args.detect_imgsz, "predict_conf": PREDICT_CONF,
               "pose_engine": os.environ.get("SMOKE_POSE_PT") if smoke else getattr(pose_l960_runtime, "ENGINE_PATH", None),
               "pose_imgsz": getattr(pose_l960_runtime, "IMG_SIZE", None),
               "pose_conf": getattr(pose_l960_runtime, "POSE_CONF", None), "pose_loaded": bool(pose_ok),
               "baseline": args.baseline, "candidate": args.candidate,
               "seconds": round(time.perf_counter() - t_start, 1), "phases": []}
    valid = bool(pose_ok) and decoded_ok > 0
    for idx, p in phases.items():
        stats = {k: a.stats() for k, a in p.adapters.items()}
        with open(os.path.join(args.out_dir, f"samples_phase{idx}.jsonl"), "w") as fh:
            for row in p.samples:
                fh.write(json.dumps(row, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n")
        with open(os.path.join(args.out_dir, f"poses_phase{idx}.jsonl"), "w") as fh:
            for row in p.poses:
                fh.write(json.dumps(row) + "\n")
        with open(os.path.join(args.out_dir, f"tracks_phase{idx}.jsonl"), "w") as fh:
            for row in p.frames:
                fh.write(json.dumps(row) + "\n")
        processed = stats["baseline"]["processed"]
        if processed == 0:
            valid = False
        summary["phases"].append({"phase": idx, "frames_inferred": p.inferred, "adapter_stats": stats,
                                  "samples_logged": len(p.samples),
                                  "baseline_raised": p.raised["baseline"], "candidate_raised": p.raised["candidate"]})
        print(f"phase {idx}: inferred={p.inferred} pose_processed={processed} no_pose={stats['baseline']['no_pose']} "
              f"judged={stats['baseline']['judged']} head_down={stats['baseline']['head_down_samples']} "
              f"baseline_raised={len(p.raised['baseline'])} candidate_raised="
              f"{len(p.raised['candidate']) if candidate_mod else '-'}", flush=True)
    summary["pose_runtime_stats"] = pose.stats() if hasattr(pose, "stats") else None
    summary["smoke_cpu"] = smoke
    summary["valid"] = valid and not smoke
    with open(os.path.join(args.out_dir, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1, default=str)
    print(f"VALID={summary['valid']} seconds={summary['seconds']}", flush=True)
    sys.exit(0 if valid else 3)


if __name__ == "__main__":
    main()
