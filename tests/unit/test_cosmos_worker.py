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


class Lean(unittest.TestCase):
    """A (27 Nov): same prompt + schema, stop right after the verdict; fewer frames."""

    def test_lean_body_keeps_prompt_and_schema_and_stops_after_verdict(self):
        frames = [{"t_rel": -6.0, "jpeg": JPEG}, {"t_rel": 0.0, "jpeg": JPEG}]
        full, lean = W.body_for("fight", frames, "full"), W.body_for("fight", frames, "lean")
        self.assertEqual(full["messages"], lean["messages"])
        self.assertEqual(full["response_format"], lean["response_format"])
        self.assertEqual((lean["stop"], lean["max_tokens"]), ([","], W.LEAN_MAX_TOKENS))
        self.assertNotIn("stop", full)

    def test_verdict_prefix_is_parsed_only_when_stopped(self):
        for fam, key, ans in (("fight", "violence", "none"), ("fall", "any_fallen", "yes"), ("sleep", "any_asleep", "no")):
            ok = {"status": "ok", "text": '{"%s": "%s"' % (key, ans), "finish_reason": "stop"}
            self.assertEqual(W.parse(fam, ok)[0], ans)
            self.assertEqual(W.parse(fam, dict(ok, finish_reason="length"))[0], "verification_failed")
            self.assertEqual(W.parse(fam, dict(ok, text='{"%s": "maybe"' % key))[0], "verification_failed")
        self.assertEqual(W.parse("fight", reply("fight", "fight"))[0], "fight")      # full replies still parse

    def test_lean_capture_grabs_fewer_frames(self):
        d = tempfile.mkdtemp()
        grabs = []

        def grab(url, n=W.GRAB_FRAMES, interval=W.GRAB_INTERVAL):
            grabs.append((n, interval))
            return fake_grab(url, n, interval)
        w = W.Worker(out=d, call_fn=lambda b: reply("fall", "no"), grab_fn=grab, metrics_fn=metrics, mem_fn=lambda: MEM)
        w.mode = "lean"
        w.submit(job())
        prep = w.capture(w.q.get())
        self.assertEqual(len(prep["items"]), W.LEAN_FRAMES)
        self.assertEqual(grabs, [(W.LEAN_FRAMES - 1, W.LEAN_INTERVAL)])

    def test_resize_never_fails_on_bad_jpeg(self):
        self.assertEqual(W.resize_jpeg(b"not a jpeg", 640), b"not a jpeg")


class Headroom(unittest.TestCase):
    """B (27 Nov): capture at the alarm, judge only when CCTV has headroom, give up after MAX_WAIT."""

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.now = [1000.0]
        self.calls = []
        self.w = W.Worker(out=self.dir, call_fn=lambda b: self.calls.append(1) or reply("fall", "no"), grab_fn=fake_grab,
                          metrics_fn=lambda: dict(GOOD_METRICS, at=self.now[0]), mem_fn=lambda: MEM,
                          clock=lambda: self.now[0])
        self.w.headroom = True

    def feed(self, fps, gpu, n=6, step=5.0):
        for _ in range(n):
            self.now[0] += step
            self.w.history.append((self.now[0], fps, gpu))

    def records(self):
        with open(os.path.join(self.dir, "verdicts.jsonl")) as fh:
            return [json.loads(l) for l in fh]

    def test_rule(self):
        h = [(t, 29.6, 30.0) for t in range(0, 31, 5)]
        self.assertIsNone(W.headroom_reason(h, 30, min_fps=29, max_gpu=60, seconds=30, min_samples=3))
        self.assertIn("fps", W.headroom_reason(h + [(31, 27.0, 30.0)], 31, min_fps=29, max_gpu=60, seconds=30, min_samples=3))
        self.assertIn("gpu", W.headroom_reason(h + [(31, 29.6, 80.0)], 31, min_fps=29, max_gpu=60, seconds=30, min_samples=3))
        self.assertIn("samples", W.headroom_reason(h, 30, since=29, min_fps=29, max_gpu=60, seconds=30, min_samples=3))
        self.assertIn("fps", W.headroom_reason(h + [(31, None, 30.0)], 31, min_fps=29, max_gpu=60, seconds=30, min_samples=3))

    def test_waits_in_class_then_judges_when_quiet(self):
        self.w.submit(job())
        self.w.capture_one(self.w.q.get())
        self.assertEqual(len(self.w.pending), 1)
        self.feed(26.5, 55.0)
        self.assertEqual(self.w.judge_step(), "wait")
        self.assertEqual(self.calls, [])
        self.feed(29.6, 25.0, n=5)
        self.assertEqual(self.w.judge_step(), "wait")             # the 30-s window still holds a class sample
        self.feed(29.6, 25.0, n=2)
        self.assertEqual(self.w.judge_step(), "judged")
        r = self.records()[-1]
        self.assertEqual((r["status"], r["answer"], r["headroom"]), ("done", "no", True))
        self.assertGreater(r["waited_s"], 0)

    def test_needs_fresh_samples_after_each_request(self):
        for i in range(2):
            self.w.submit(job(eid=f"H{i}"))
            self.w.capture_one(self.w.q.get())
        self.feed(29.6, 25.0)
        self.assertEqual(self.w.judge_step(), "judged")
        self.assertIn("samples", self.w.judge_step() and self.w.pending[0]["last_wait_reason"])
        self.feed(29.6, 25.0)
        self.assertEqual(self.w.judge_step(), "judged")
        self.assertEqual(len(self.calls), 2)

    def test_gives_up_after_max_wait(self):
        self.w.submit(job())
        self.w.capture_one(self.w.q.get())
        self.feed(25.0, 70.0, n=int(W.MAX_WAIT / 5) + 2)
        self.assertEqual(self.w.judge_step(), "no_headroom")
        self.assertEqual((self.records()[-1]["status"], self.calls), ("skipped", []))

    def test_replay_job_frames_are_used_without_grabbing(self):
        self.w.grab_fn = lambda *a, **k: self.fail("must not grab")
        self.w.submit(job(eid="R1", frames_jpeg_b64=[base64.b64encode(JPEG).decode()] * 3, frames_t=[0, 4, 8]))
        self.w.capture_one(self.w.q.get())
        self.assertEqual([i["t_rel"] for i in self.w.pending[0]["items"]], [-8.0, -4.0, 0.0])


class Verify(unittest.TestCase):
    """POST /verify (29 Nov): the synchronous verdict the zayed-inference alarm gate waits for."""
    def make(self, answer="yes", family="fall", metrics_fn=None):
        self.dir = tempfile.mkdtemp()
        self.calls = []
        def call_fn(body):
            self.calls.append(body)
            return reply(family, answer)
        w = W.Worker(out=self.dir, call_fn=call_fn, grab_fn=fake_grab, metrics_fn=metrics_fn or (lambda: metrics()),
                     mem_fn=lambda: MEM)
        w.mode = "lean"
        return w

    def test_reply_carries_the_answer_and_the_verdict_is_recorded(self):
        w = self.make("no")
        code, r = w.verify(job("GATE-camera_02-1", kind="gate"))
        self.assertEqual((code, r["status"], r["answer"], r["n_frames"]), (200, "done", "no", 4))
        with open(os.path.join(self.dir, "verdicts.jsonl")) as fh:
            rec = json.loads(fh.readlines()[-1])
        self.assertEqual((rec["kind"], rec["answer"], rec["mode"]), ("gate", "no", "lean"))
        self.assertEqual(self.calls[0]["stop"], [","])

    def test_brake_and_off_file_answer_skipped_without_a_request(self):
        w = self.make(metrics_fn=lambda: metrics(inferred_fps_total=12.0))
        code, r = w.verify(job("GATE-2"))
        self.assertEqual((r["status"], r["answer"]), ("skipped", None))
        w = self.make()
        open(os.path.join(self.dir, "off"), "w").close()
        self.assertEqual(w.verify(job("GATE-3"))[1]["status"], "skipped")
        self.assertEqual(self.calls, [])

    def test_bad_request(self):
        w = self.make()
        self.assertEqual(w.verify({"family": "fall"})[0], 400)
        self.assertEqual(w.verify({"event_id": "x", "family": "dance"})[0], 400)

    def test_http_verify_waits_for_the_answer(self):
        w = self.make("assault", family="fight")
        srv = W.serve(w, port=0)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            req = urllib.request.Request(f"http://127.0.0.1:{srv.server_address[1]}/verify",
                                         data=json.dumps(job("GATE-4", family="fight")).encode(),
                                         headers={"Content-Type": "application/json"})
            r = json.loads(urllib.request.urlopen(req, timeout=10).read())
            self.assertEqual((r["status"], r["answer"]), ("done", "assault"))
        finally:
            srv.shutdown()


if __name__ == "__main__":
    unittest.main()
