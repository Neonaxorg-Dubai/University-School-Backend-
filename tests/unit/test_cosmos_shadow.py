"""Cosmos shadow hook (cosmos_shadow.py) and its call site in events.EventPipeline.handle_camera_event, 2026-11-25.
The hook must never raise, never block the alarm path, do nothing when disabled or switched off, and only forward the
alarm types Cosmos has a validated question for."""
import json
import os
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

os.environ.setdefault("EVENTS_ENABLED", "0")

import helpers  # noqa: F401,E402

import cosmos_shadow as CS  # noqa: E402
import events  # noqa: E402


class Capture:
    def __init__(self):
        self.posts = []
        self.got = threading.Event()
        outer = self

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                outer.posts.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                self.send_response(202); self.end_headers(); outer.got.set()

            def log_message(self, *a):
                pass

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"

    def close(self):
        self.srv.shutdown()


def event(etype="fall_detected"):
    return {"camera_id": "camera_02", "event_type": etype, "timestamp": "2026-11-25T15:49:28+04:00", "bbox": [10, 20, 110, 220],
            "frame_width": 2592, "frame_height": 1944, "metadata": {"down_rule": "ground"}}


class Hook(unittest.TestCase):
    def setUp(self):
        self.saved = (CS.ENABLED, CS.URL, CS.OFF_FILE)
        self.dir = tempfile.mkdtemp()
        CS.OFF_FILE = os.path.join(self.dir, "off")
        CS._off["checked"] = 0.0

    def tearDown(self):
        CS.ENABLED, CS.URL, CS.OFF_FILE = self.saved
        CS._off["checked"] = 0.0

    def test_disabled_is_a_no_op(self):
        CS.ENABLED = False
        self.assertFalse(CS.notify("alarm", event(), np.zeros((1944, 2592, 3), np.uint8)))

    def test_only_families_with_a_validated_question(self):
        CS.ENABLED = True
        for etype in ("crowd_detected", "MOBILE_PHONE_DETECTED", "camera_tamper", "abandoned_object"):
            self.assertFalse(CS.notify("alarm", event(etype)))

    def test_off_file_stops_it(self):
        CS.ENABLED = True
        open(CS.OFF_FILE, "w").close()
        self.assertFalse(CS.notify("alarm", event(), None))

    def test_bad_frame_never_raises(self):
        CS.ENABLED = True
        self.assertFalse(CS.notify("alarm", event(), "not a frame"))
        self.assertFalse(CS.notify("alarm", None))

    def test_worker_down_is_non_blocking(self):
        CS.ENABLED, CS.URL = True, "http://127.0.0.1:9"
        frame = np.zeros((1944, 2592, 3), np.uint8)
        t0 = time.perf_counter()
        CS.notify("alarm", dict(event(), event_id="ZEV-T1"), frame, time.time())
        self.assertLess(time.perf_counter() - t0, 0.05)      # one resize; the post happens on the background thread

    def test_posts_frame_and_waits_for_the_outbox_event_id(self):
        cap = Capture()
        try:
            CS.ENABLED, CS.URL = True, cap.url
            ev = event()
            self.assertTrue(CS.notify("alarm", ev, np.full((1944, 2592, 3), 90, np.uint8), 1795600000.0))
            time.sleep(0.4)
            ev["event_id"] = "ZEV-ABC"                          # assigned later by the outbox, as in production
            self.assertTrue(cap.got.wait(5))
            p = cap.posts[0]
            self.assertEqual((p["event_id"], p["family"], p["kind"], p["camera_id"]), ("ZEV-ABC", "fall", "alarm", "camera_02"))
            self.assertTrue(p["frame_jpeg_b64"])
            self.assertAlmostEqual(p["frame_scale"], 1296 / 2592)
        finally:
            cap.close()


class SendingSender:
    def __init__(self):
        self.sent = []

    def submit(self, event, notable=False):
        self.sent.append(event)


class CallSite(unittest.TestCase):
    def test_event_is_sent_even_if_the_hook_raises(self):
        p = events.EventPipeline("http://127.0.0.1:9", "unused")
        p.sender, p.evidence = SendingSender(), None
        saved = events.cosmos_shadow
        events.cosmos_shadow = type("Boom", (), {"notify": staticmethod(lambda *a, **k: 1 / 0)})
        try:
            r = p.handle_camera_event("camera_02", "fall_detected", {"down_rule": "ground"}, 2592, 1944, time.time(),
                                      bbox=[10, 20, 110, 220], frame=None, scope="fall:1")
        finally:
            events.cosmos_shadow = saved
        self.assertEqual(r, "sent")
        self.assertEqual(len(p.sender.sent), 1)

    def test_disabled_hook_leaves_the_event_untouched(self):
        p = events.EventPipeline("http://127.0.0.1:9", "unused")
        p.sender, p.evidence = SendingSender(), None
        saved = CS.ENABLED
        CS.ENABLED = False
        try:
            p.handle_camera_event("camera_02", "fall_detected", {"a": 1}, 2592, 1944, time.time(), bbox=[1, 2, 3, 4],
                                  frame=None, scope="fall:2")
        finally:
            CS.ENABLED = saved
        self.assertEqual(set(p.sender.sent[0]), {"camera_id", "event_type", "timestamp", "track_id", "confidence", "bbox",
                                                 "frame_width", "frame_height", "metadata"})


if __name__ == "__main__":
    unittest.main()
