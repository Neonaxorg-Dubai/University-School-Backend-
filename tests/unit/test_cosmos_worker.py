"""Cosmos shadow worker (cosmos_worker.py), 2026-11-25: one request at a time, brake / off / deadline skips, verdict
parsing per family, the HTTP intake. No GPU, no network beyond localhost, fake model and fake frame grabber."""
import base64
import json
import os
import tempfile
import threading
import time
import unittest
import urllib.request

import helpers  # noqa: F401

import cosmos_worker as W

GOOD_METRICS = {"at": None, "inferred_fps_total": 29.7, "inference_ms_p50": 32, "inference_ms_p95": 45,
                "predict_failures_total": 0, "cameras": {"camera_01": {"inferred_frames": 99}}}
MEM = {"MemAvailable": 80.0, "SwapTotal": 15.0, "SwapFree": 14.0}
JPEG = b"\xff\xd8fake"


def metrics(**kw):
    return dict(GOOD_METRICS, at=time.time(), **kw)


def fake_grab(url, n=W.GRAB_FRAMES, interval=W.GRAB_INTERVAL):
    t = time.time()
    return [(t + i * interval, JPEG) for i in range(n)]


def reply(family, answer, finish="stop"):
    obj = {"fall": {"any_fallen": answer, "people": [], "explanation": "x"},
           "fight": {"violence": answer, "people_involved": [], "interaction": "x", "explanation": "x"},
           "sleep": {"any_asleep": answer, "asleep_people": [], "other_people": "x", "explanation": "x"}}[family]
    return {"status": "ok", "text": json.dumps(obj), "finish_reason": finish, "usage": {"prompt_tokens": 1}, "wall_s": 0.01}


def job(eid="ZEV-1", family="fall", **kw):
    return {"event_id": eid, "family": family, "kind": "alarm", "event_type": "fall_detected", "camera_id": "camera_02",
            "bbox": [1801, 1160, 2351, 1537], "frame_width": 2592, "frame_height": 1944, "frame_scale": 0.5,
            "frame_jpeg_b64": base64.b64encode(JPEG).decode(), "observed_at": time.time(), **kw}


class Worker(unittest.TestCase):
    def make(self, call_fn=None, metrics_fn=None, until=None):
        self.dir = tempfile.mkdtemp()
        return W.Worker(out=self.dir, call_fn=call_fn or (lambda body: reply("fall", "no")), grab_fn=fake_grab,
                        metrics_fn=metrics_fn or (lambda: metrics()), mem_fn=lambda: MEM, until=until)

    def records(self):
        with open(os.path.join(self.dir, "verdicts.jsonl")) as fh:
            return [json.loads(l) for l in fh]

    def test_a_verdict_is_written_with_8_frames(self):
        w = self.make()
        self.assertEqual(w.submit(job())[0], 202)
        w.process(w.q.get())
        r = self.records()[-1]
        self.assertEqual((r["status"], r["answer"], r["n_frames"], r["prompt_version"]), ("done", "no", 8, "posture-shadow-v1"))
        self.assertEqual(r["alarm_cell"], "bottom-right")
        self.assertEqual(len(os.listdir(os.path.join(self.dir, r["frames_dir"]))), 8)

    def test_each_family_uses_its_own_question(self):
        for fam, ans, ver in (("fight", "none", "fight-shadow-v1"), ("sleep", "yes", "sleep-detect-fullframe-v1")):
            seen = {}
            w = self.make(call_fn=lambda body, fam=fam, ans=ans: seen.setdefault("b", body) and reply(fam, ans))
            w.submit(job(eid=f"E-{fam}", family=fam))
            w.process(w.q.get())
            r = self.records()[-1]
            self.assertEqual((r["answer"], r["prompt_version"]), (ans, ver))
            self.assertEqual(seen["b"]["response_format"]["json_schema"]["schema"], W.SCHEMA[fam])

    def test_truncated_or_invalid_reply_is_a_failure_not_an_answer(self):
        w = self.make(call_fn=lambda body: reply("fall", "no", finish="length"))
        w.submit(job())
        w.process(w.q.get())
        self.assertEqual(self.records()[-1]["answer"], "verification_failed")

    def test_brake_low_cctv_fps_skips(self):
        called = []
        w = self.make(call_fn=lambda b: called.append(1), metrics_fn=lambda: metrics(inferred_fps_total=18.0))
        w.submit(job())
        w.process(w.q.get())
        r = self.records()[-1]
        self.assertEqual(r["status"], "skipped")
        self.assertIn("cctv fps", r["reason"])
        self.assertEqual(called, [])

    def test_brake_fails_closed_on_stale_or_missing_metrics(self):
        self.assertEqual(W.brake_reason(None, MEM, None), "metrics missing")
        self.assertEqual(W.brake_reason(dict(GOOD_METRICS, at=time.time() - 100), MEM, None), "metrics stale")
        self.assertIn("MemAvailable", W.brake_reason(metrics(), {"MemAvailable": 5.0}, None))
        self.assertIn("failures", W.brake_reason(metrics(predict_failures_total=3), MEM, 1))
        self.assertIsNone(W.brake_reason(metrics(), MEM, 0))

    def test_off_file_and_deadline_skip(self):
        w = self.make()
        open(os.path.join(self.dir, "off"), "w").close()
        w.submit(job())
        w.process(w.q.get())
        self.assertEqual(self.records()[-1]["reason"], "off file present")
        w = self.make(until=time.time() - 1)
        w.submit(job())
        w.process(w.q.get())
        self.assertEqual(self.records()[-1]["reason"], "deadline passed")

    def test_duplicates_and_queue_limit(self):
        w = self.make()
        self.assertEqual(w.submit(job())[0], 202)
        self.assertEqual(w.submit(job())[1]["detail"], "duplicate")
        for i in range(W.QUEUE_SIZE):
            w.submit(job(eid=f"Q{i}"))
        self.assertEqual(w.submit(job(eid="over"))[1]["detail"], "queue_full")

    def test_never_more_than_one_request_at_a_time(self):
        def slow(body):
            time.sleep(0.05)
            return reply("fall", "no")
        w = self.make(call_fn=slow)
        for i in range(4):
            w.submit(job(eid=f"P{i}"))
        threading.Thread(target=w.run, daemon=True).start()
        threading.Thread(target=w.run, daemon=True).start()   # even a second executor thread shares the one gate
        deadline = time.time() + 5
        while w.counts["done"] < 4 and time.time() < deadline:
            time.sleep(0.02)
        self.assertEqual(w.counts["done"], 4)
        self.assertEqual(w.active_max, 1)

    def test_http_intake(self):
        w = self.make()
        srv = W.serve(w, port=0)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            req = urllib.request.Request(f"http://127.0.0.1:{srv.server_address[1]}/alarm", data=json.dumps(job()).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=5) as r:
                self.assertEqual(r.status, 202)
        finally:
            srv.shutdown()

    def test_sample_row_has_cctv_and_memory(self):
        w = self.make()
        row = w.sample_row()
        self.assertEqual((row["cctv_fps"], row["busy"], row["mem_available_gib"]), (29.7, 0, 80.0))
        self.assertEqual(row["swap_used_gib"], 1.0)


if __name__ == "__main__":
    unittest.main()
