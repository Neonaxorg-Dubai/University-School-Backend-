"""Cosmos alarm gate (cosmos_gate.py) and its call site in events.EventPipeline.handle_camera_event, 2026-11-29.
A held fall / fight / sleeping alarm is sent only when Cosmos confirms it; a rejected one is never sent and is recorded;
no verdict follows COSMOS_GATE_ON_ERROR; every other event type - and every alarm while the gate is off - is sent at
once, exactly as before. No GPU, no network: the worker reply is faked."""
import json
import os
import tempfile
import time
import unittest

import numpy as np

os.environ.setdefault("EVENTS_ENABLED", "0")

import helpers  # noqa: F401,E402

import cosmos_gate as CG  # noqa: E402
import events  # noqa: E402

FRAME = np.full((1944, 2592, 3), 90, np.uint8)


def event(etype="fall_detected", cam="camera_02"):
    return {"camera_id": cam, "event_type": etype, "timestamp": "2026-11-30T10:00:00+04:00", "bbox": [10, 20, 110, 220],
            "frame_width": 2592, "frame_height": 1944, "metadata": {"down_rule": "ground"}}


class Base(unittest.TestCase):
    def setUp(self):
        self.saved = (CG.ENABLED, CG.OFF_FILE, CG.OUT_DIR, CG.ON_ERROR, CG.ON_UNSURE, CG.MAX_HELD, CG._ask, set(CG.TYPES))
        self.dir = tempfile.mkdtemp()
        CG.ENABLED, CG.OFF_FILE, CG.OUT_DIR = True, os.path.join(self.dir, "off"), self.dir
        CG.ON_ERROR, CG.ON_UNSURE, CG.MAX_HELD = "pass", "pass", 8
        CG._off["checked"] = 0.0
        CG._held[0] = 0
        self.asked = []

    def tearDown(self):
        (CG.ENABLED, CG.OFF_FILE, CG.OUT_DIR, CG.ON_ERROR, CG.ON_UNSURE, CG.MAX_HELD, CG._ask, types) = self.saved
        CG.TYPES.clear(); CG.TYPES.update(types)
        CG._off["checked"] = 0.0
        CG._held[0] = 0

    def reply(self, answer=None, status="done", **kw):
        def ask(payload, post=None):
            self.asked.append(payload)
            return {"status": status, "answer": answer, **kw}
        CG._ask = ask

    def decisions(self, n=1, wait=5.0):
        path = os.path.join(self.dir, "decisions.jsonl")
        end = time.time() + wait
        while time.time() < end:
            if os.path.exists(path):
                with open(path) as fh:
                    rows = [json.loads(l) for l in fh]
                if len(rows) >= n:
                    return rows
            time.sleep(0.02)
        self.fail("no gate decision written")


class Decide(Base):
    def test_mapping(self):
        self.assertEqual(CG.decide("fall", {"answer": "yes"})[0], "pass")
        self.assertEqual(CG.decide("fall", {"answer": "no"})[0], "block")
        self.assertEqual(CG.decide("fight", {"answer": "assault"})[0], "pass")
        self.assertEqual(CG.decide("fight", {"answer": "fight"})[0], "pass")
        self.assertEqual(CG.decide("fight", {"answer": "none"})[0], "block")
        self.assertEqual(CG.decide("sleep", {"answer": "no"})[0], "block")

    def test_unsure_and_no_verdict_follow_the_policies(self):
        self.assertEqual(CG.decide("fall", {"answer": "unsure"})[0], "pass")
        self.assertEqual(CG.decide("fall", None)[0], "pass")
        self.assertEqual(CG.decide("fall", {"status": "skipped", "answer": None, "reason": "brake"})[0], "pass")
        CG.ON_ERROR, CG.ON_UNSURE = "block", "block"
        self.assertEqual(CG.decide("fall", {"answer": "unsure"})[0], "block")
        self.assertEqual(CG.decide("fall", {"status": "unreachable", "answer": None})[0], "block")
        self.assertEqual(CG.decide("fall", {"answer": "verification_failed"})[0], "block")


class Take(Base):
    def test_disabled_off_file_and_other_types_are_not_held(self):
        self.reply("yes")
        CG.ENABLED = False
        self.assertFalse(CG.take(event(), FRAME, time.time(), lambda: "sent"))
        CG.ENABLED = True
        for etype in ("abandoned_object", "camera_tamper", "OCCUPANCY_UPDATED", "FACE_IDENTIFIED", "crowd_detected"):
            self.assertFalse(CG.take(event(etype), FRAME, time.time(), lambda: "sent"))
        open(CG.OFF_FILE, "w").close()
        CG._off["checked"] = 0.0
        self.assertFalse(CG.take(event(), FRAME, time.time(), lambda: "sent"))
        self.assertEqual(self.asked, [])

    def test_confirmed_alarm_is_delivered_with_the_verdict(self):
        self.reply("yes", latency_s=3.9)
        sent = []
        ev = event()
        self.assertTrue(CG.take(ev, FRAME, 1795800000.0, lambda: sent.append(ev) or "sent"))
        r = self.decisions()[0]
        self.assertEqual((r["decision"], r["answer"], r["delivered"]), ("pass", "yes", "sent"))
        self.assertEqual(len(sent), 1)
        self.assertEqual(sent[0]["metadata"]["cosmos_gate"]["decision"], "pass")
        self.assertTrue(sent[0]["metadata"]["cosmos_gate"]["verified"])
        p = self.asked[0]
        self.assertEqual((p["family"], p["kind"], p["camera_id"]), ("fall", "gate", "camera_02"))
        self.assertTrue(p["event_id"].startswith("GATE-camera_02-"))
        self.assertTrue(p["frame_jpeg_b64"])
        self.assertAlmostEqual(p["frame_scale"], 1296 / 2592)

    def test_rejected_alarm_is_never_delivered_and_is_kept_for_review(self):
        self.reply("none")
        sent = []
        self.assertTrue(CG.take(event("violence_detected"), FRAME, time.time(), lambda: sent.append(1) or "sent"))
        r = self.decisions()[0]
        self.assertEqual((r["decision"], r["answer"]), ("block", "none"))
        self.assertEqual(r["event"]["event_type"], "violence_detected")
        time.sleep(0.1)
        self.assertEqual(sent, [])

    def test_no_verdict_passes_or_blocks_by_policy(self):
        self.reply(None, status="unreachable")
        sent = []
        CG.take(event(), FRAME, time.time(), lambda: sent.append(1) or "sent")
        r = self.decisions(1)[0]
        self.assertEqual(r["decision"], "pass")
        self.assertEqual(len(sent), 1)
        self.assertFalse(r.get("cosmos", {}).get("answer"))
        CG.ON_ERROR = "block"
        CG.take(event(cam="camera_01"), FRAME, time.time() + 1, lambda: sent.append(2) or "sent")
        r = self.decisions(2)[1]
        self.assertEqual(r["decision"], "block")
        time.sleep(0.1)
        self.assertEqual(sent, [1])

    def test_gate_never_raises_and_a_bad_frame_still_gets_a_decision(self):
        self.reply("yes")
        sent = []
        self.assertFalse(CG.take(None, FRAME, time.time(), lambda: "sent"))          # caller sends: never lost
        self.assertTrue(CG.take(event(), None, time.time(), lambda: sent.append(1) or "sent"))
        self.assertEqual(self.decisions()[0]["decision"], "pass")

    def test_too_many_held_follows_the_error_policy(self):
        CG.MAX_HELD = 0
        self.reply("yes")
        self.assertFalse(CG.take(event(), FRAME, time.time(), lambda: "sent"))      # pass: the caller sends it now
        CG.ON_ERROR = "block"
        self.assertTrue(CG.take(event(), FRAME, time.time(), lambda: "sent"))
        self.assertEqual(self.decisions()[0]["reason"], "too many alarms held")

    def test_take_is_fast_and_the_held_count_returns_to_zero(self):
        self.reply("no")
        t0 = time.perf_counter()
        CG.take(event(), FRAME, time.time(), lambda: "sent")
        self.assertLess(time.perf_counter() - t0, 0.05)                              # one resize, then a thread
        self.decisions()
        time.sleep(0.05)
        self.assertEqual(CG._held[0], 0)


class Sender:
    def __init__(self):
        self.sent = []

    def submit(self, event, notable=False):
        self.sent.append(event)


class CallSite(Base):
    def pipeline(self):
        p = events.EventPipeline("http://127.0.0.1:9", "unused")
        p.sender, p.evidence = Sender(), None
        return p

    def test_rejected_fall_never_reaches_the_sender(self):
        self.reply("no")
        p = self.pipeline()
        r = p.handle_camera_event("camera_02", "fall_detected", {"down_rule": "ground"}, 2592, 1944, time.time(),
                                  bbox=[10, 20, 110, 220], frame=FRAME, scope="fall:1")
        self.assertEqual(r, "held")
        self.decisions()
        time.sleep(0.1)
        self.assertEqual(p.sender.sent, [])

    def test_confirmed_fight_is_sent_once(self):
        self.reply("assault")
        p = self.pipeline()
        r = p.handle_camera_event("camera_01", "violence_detected", {"strikes": 3}, 2592, 1944, time.time(),
                                  bbox=[10, 20, 110, 220], frame=FRAME, scope="fight:1")
        self.assertEqual(r, "held")
        self.decisions()
        time.sleep(0.05)
        self.assertEqual(len(p.sender.sent), 1)
        self.assertEqual(p.sender.sent[0]["metadata"]["cosmos_gate"]["answer"], "assault")

    def test_other_events_and_gate_off_are_sent_immediately_and_unchanged(self):
        self.reply("no")
        p = self.pipeline()
        r = p.handle_camera_event("camera_01", "camera_tamper", {"a": 1}, 2592, 1944, time.time(), bbox=[0, 0, 2592, 1944],
                                  scope="tamper:1")
        self.assertEqual(r, "sent")
        CG.ENABLED = False
        r = p.handle_camera_event("camera_02", "fall_detected", {"a": 1}, 2592, 1944, time.time(), bbox=[1, 2, 3, 4],
                                  frame=None, scope="fall:2")
        self.assertEqual(r, "sent")
        self.assertEqual(len(p.sender.sent), 2)
        self.assertNotIn("cosmos_gate", p.sender.sent[1]["metadata"])
        self.assertEqual(self.asked, [])

    def test_gated_alarm_is_not_also_sent_to_the_shadow_hook(self):
        self.reply("yes")
        p = self.pipeline()
        calls = []
        saved = events.cosmos_shadow
        events.cosmos_shadow = type("Spy", (), {"notify": staticmethod(lambda *a, **k: calls.append(a))})
        try:
            p.handle_camera_event("camera_02", "fall_detected", {}, 2592, 1944, time.time(), bbox=[1, 2, 3, 4],
                                  frame=None, scope="fall:3")
            CG.ENABLED = False
            p.handle_camera_event("camera_02", "fall_detected", {}, 2592, 1944, time.time(), bbox=[1, 2, 3, 4],
                                  frame=None, scope="fall:4")
        finally:
            events.cosmos_shadow = saved
        self.assertEqual(len(calls), 1)                      # only the ungated one


if __name__ == "__main__":
    unittest.main()
