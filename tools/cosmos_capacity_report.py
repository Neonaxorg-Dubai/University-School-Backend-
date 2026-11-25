"""Summarise the one-day Cosmos + CCTV coexistence test (2026-11-25).

    python3 tools/cosmos_capacity_report.py [runtime/cosmos_shadow] [--model-loaded-at EPOCH] [--out REPORT.md]

Reads samples.csv (every 5 s: CCTV FPS / p95 / per-camera frames from metrics.json, GPU util, host memory, busy flag)
and verdicts.jsonl written by cosmos_worker.py. CCTV metrics are 10-s windows, so a sample is counted as "during a
Cosmos request" when its metrics window overlaps a request (request_start - 10 s .. request_end + 10 s).
Phases: BASELINE (before the model was loaded), IDLE (model loaded, no request), REQUEST (a request in the window).
Stdlib only."""
import csv
import json
import os
import statistics
import sys
from datetime import datetime, timezone


def pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return round(xs[lo] + (xs[hi] - xs[lo]) * (k - lo), 2)


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def main(argv):
    d = argv[1] if len(argv) > 1 and not argv[1].startswith("--") else "runtime/cosmos_shadow"
    loaded = float(argv[argv.index("--model-loaded-at") + 1]) if "--model-loaded-at" in argv else None
    out = argv[argv.index("--out") + 1] if "--out" in argv else None
    rows = list(csv.DictReader(open(os.path.join(d, "samples.csv"))))
    verdicts = [json.loads(l) for l in open(os.path.join(d, "verdicts.jsonl"))] if os.path.exists(os.path.join(d, "verdicts.jsonl")) else []
    reqs = [(v["request_start"], v["request_end"]) for v in verdicts if v.get("request_start")]

    def phase(r):
        t = num(r["t"])
        if loaded is not None and t < loaded:
            return "BASELINE"
        mat = num(r.get("metrics_at")) or t
        if any(s - 10 <= mat <= e + 10 for s, e in reqs) or r.get("busy") == "1":
            return "REQUEST"
        return "IDLE"

    groups = {"BASELINE": [], "IDLE": [], "REQUEST": []}
    for r in rows:
        groups[phase(r)].append(r)
    lines = ["# Cosmos + CCTV coexistence: one-day test", ""]
    t0, t1 = num(rows[0]["t"]), num(rows[-1]["t"])
    fmt = lambda t: datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")
    lines += [f"Samples {len(rows)} from {fmt(t0)} to {fmt(t1)} ({(t1 - t0) / 3600:.1f} h); "
              f"model loaded at {fmt(loaded) if loaded else 'n/a'}.", "",
              "| Phase | Samples | CCTV FPS median | FPS min | FPS p5 | Inference p95 median (ms) | Min frames/camera/10 s | GPU util median | MemAvailable min (GiB) | Swap used max (GiB) |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for name, rs in groups.items():
        fps = [x for x in (num(r["cctv_fps"]) for r in rs) if x is not None]
        p95 = [x for x in (num(r["infer_p95"]) for r in rs) if x is not None]
        fr = [x for r in rs for x in (num(r.get(f"{c}_frames")) for c in ("camera_01", "camera_02", "camera_03")) if x is not None]
        gu = [x for x in (num(r["gpu_util"]) for r in rs) if x is not None]
        mem = [x for x in (num(r["mem_available_gib"]) for r in rs) if x is not None]
        sw = [x for x in (num(r["swap_used_gib"]) for r in rs) if x is not None]
        lines.append(f"| {name} | {len(rs)} | {pct(fps, .5)} | {min(fps) if fps else None} | {pct(fps, .05)} | {pct(p95, .5)} | "
                     f"{min(fr) if fr else None} | {pct(gu, .5)} | {min(mem) if mem else None} | {max(sw) if sw else None} |")
    lat = [v["latency_s"] for v in verdicts if v.get("latency_s")]
    by = {}
    for v in verdicts:
        by.setdefault(v.get("status"), []).append(v)
    lines += ["", f"Cosmos requests: {len(verdicts)} records - " + ", ".join(f"{k}: {len(v)}" for k, v in by.items()),
              f"Latency: median {pct(lat, .5)} s, p95 {pct(lat, .95)} s, max {max(lat) if lat else None} s.", "",
              "| Event | Kind | Family | Camera | Alarm cell | Status | Cosmos answer | Latency s | CCTV FPS before | Reason |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for v in verdicts:
        lines.append(f"| {v.get('event_id')} | {v.get('kind')}{'/' + v['shadow_kind'] if v.get('shadow_kind') else ''} | "
                     f"{v.get('family')} | {v.get('camera_id')} | {v.get('alarm_cell')} | {v.get('status')} | {v.get('answer', '')} | "
                     f"{v.get('latency_s', '')} | {(v.get('cctv_before') or {}).get('fps', '')} | {v.get('reason', '')} |")
    text = "\n".join(lines) + "\n"
    if out:
        with open(out, "w") as fh:
            fh.write(text)
    print(text)


if __name__ == "__main__":
    main(sys.argv)
