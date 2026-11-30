"""tools/cosmos_gate_resend.py - re-sending an alarm the Cosmos gate blocked (2026-11-29). No network: the outbox is a
temp SQLite file and the evidence store is faked; the outbox row is deleted by hand as the live process would."""
import json
import os
import sqlite3
import tempfile
import threading
import time
import unittest

import cv2
import numpy as np

os.environ.setdefault("EVENTS_ENABLED", "0")

import helpers  # noqa: F401,E402

import events  # noqa: E402
import outbox  # noqa: E402
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location(        # by path: an installed package is also called "tools"
    "cosmos_gate_resend", os.path.join(helpers.ROOT, "tools", "cosmos_gate_resend.py"))
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)

GATE = "GATE-camera_02-1795958459293"


class Store:
    name = "fake"

    def __init__(self, fail=False):
        self.put_calls, self.fail = [], fail

    def put(self, key, data, content_type="image/jpeg"):
        if self.fail:
            raise OSError("filer down")
        self.put_calls.append((key, len(data)))


class Base(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.gate, self.shadow = os.path.join(self.dir, "gate"), os.path.join(self.dir, "shadow")
        os.makedirs(self.gate)
        os.makedirs(os.path.join(self.shadow, "frames", GATE))
        frame = np.full((972, 1296, 3), 120, np.uint8)
        cv2.imwrite(os.path.join(self.shadow, "frames", GATE, "f01.jpg"), frame)
        self.write([self.record()])
        events.set_classroom_resolver(lambda cam: "C102")
        self.sender = outbox.OutboxEventSender("http://127.0.0.1:9", "t", path=os.path.join(self.dir, "o.sqlite3"),
                                               enrich=events.zayed_enrich, log=lambda m: None)

    def record(self, decision="block", gate_id=GATE, frames=True):
        r = {"gate_id": gate_id, "event_type": "violence_detected", "camera_id": "camera_02",
             "timestamp": "2026-11-30T10:20:59+04:00", "observed_at": 1795990859.29, "held_s": 22.3,
             "decision": decision, "reason": "cosmos: none", "answer": "none",
             "cosmos": {"status": "done", "answer": "none", "frames_dir": f"frames/{gate_id}" if frames else None}}
        if decision == "block":
            r["event"] = {"camera_id": "camera_02", "event_type": "violence_detected",
                          "timestamp": "2026-11-30T10:20:59+04:00", "track_id": "", "confidence": 1.0,
                          "bbox": [800, 600, 1400, 1400], "frame_width": 2592, "frame_height": 1944,
                          "metadata": {"strikes": 3}}
        return r

    def write(self, rows):
        with open(os.path.join(self.gate, "decisions.jsonl"), "w") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")

    def deliver_soon(self, state=None):
        """Act as the live inference outbox thread: accept (delete) or reject the row shortly after it appears."""
        def run():
            db = sqlite3.connect(self.sender.path, timeout=30)
            for _ in range(100):
                if db.execute("SELECT COUNT(*) FROM outbox WHERE state='pending'").fetchone()[0]:
                    if state == "dead":
                        db.execute("UPDATE outbox SET state='dead', last_error='HTTP 400: bad' WHERE state='pending'")
                    else:
                        db.execute("DELETE FROM outbox WHERE state='pending'")
                    db.commit()
                    return
                time.sleep(0.05)
        threading.Thread(target=run, daemon=True).start()

    def payload(self):
        db = sqlite3.connect(self.sender.path)
        return [json.loads(p) for (p,) in db.execute("SELECT payload FROM outbox")]

    def resend(self, **kw):
        kw.setdefault("sender", self.sender)
        kw.setdefault("store", Store())
        return R.resend(GATE, gate_dir=self.gate, shadow_dir=self.shadow, out=lambda *a: None, **kw)


class Resend(Base):
    def test_blocked_alarm_is_sent_as_a_normal_alarm_with_its_still(self):
        store = Store()
        self.deliver_soon()
        captured = []
        real = self.sender.submit
        self.sender.submit = lambda ev, notable=False: (real(ev, notable), captured.append(json.loads(json.dumps(ev))))
        r = self.resend(note="real fight, checked", store=store)
        self.assertEqual(r["outcome"], "delivered")
        ev = captured[0]
        self.assertEqual(ev["event_type"], "FIGHT_DETECTED")                    # enriched exactly like a live alarm
        self.assertEqual(ev["metadata"]["source_event_type"], "violence_detected")
        self.assertEqual(ev["classroom_id"], "C102")
        self.assertEqual(ev["timestamp"], "2026-11-30T10:20:59+04:00")           # the real alarm time
        self.assertEqual(ev["event_id"], R.event_id_for(GATE))
        g = ev["metadata"]["cosmos_gate"]
        self.assertEqual((g["decision"], g["answer"], g["resent"], g["note"]), ("block", "none", True, "real fight, checked"))
        self.assertEqual(ev["metadata"]["evidence"]["storage_key"], ev["evidence_reference"])
        self.assertEqual(len(store.put_calls), 1)
        self.assertEqual(ev["metadata"]["strikes"], 3)

    def test_event_id_is_stable_and_a_second_resend_is_refused(self):
        self.assertEqual(R.event_id_for(GATE), R.event_id_for(GATE))
        self.assertNotEqual(R.event_id_for(GATE), R.event_id_for(GATE + "1"))
        self.assertRegex(R.event_id_for(GATE), r"^ZEV-[0-9A-F]{16}$")
        self.deliver_soon()
        self.resend()
        with self.assertRaises(R.ResendError):
            self.resend()
        self.deliver_soon()
        self.assertEqual(self.resend(force=True)["event_id"], R.event_id_for(GATE))

    def test_passed_or_unknown_alarm_is_refused(self):
        self.write([self.record(decision="pass")])
        with self.assertRaises(R.ResendError):
            self.resend()
        self.write([])
        with self.assertRaises(R.ResendError):
            self.resend()
        self.assertEqual(self.payload(), [])

    def test_dry_run_sends_nothing_and_writes_the_still(self):
        r = self.resend(dry_run=True)
        self.assertEqual(r["outcome"], "dry_run")
        self.assertTrue(os.path.getsize(r["still"]) > 0)
        self.assertEqual(self.payload(), [])
        self.assertFalse(os.path.exists(os.path.join(self.gate, "resent.jsonl")))

    def test_no_frames_or_upload_failure_still_sends_without_a_picture(self):
        self.write([self.record(frames=False)])
        r = self.resend(wait=0)
        self.assertEqual(r["outcome"], "queued")
        self.assertIn("no frames", r["no_picture"])
        self.assertNotIn("evidence", self.payload()[0]["metadata"])
        self.write([self.record(gate_id=GATE)])
        r = self.resend(wait=0, force=True, store=Store(fail=True))
        self.assertIn("upload failed", r["no_picture"])

    def test_dashboard_rejection_is_reported_and_logged(self):
        self.deliver_soon(state="dead")
        r = self.resend()
        self.assertEqual(r["outcome"], "rejected")
        with open(os.path.join(self.gate, "resent.jsonl")) as fh:
            self.assertEqual(json.loads(fh.readline())["outcome"], "rejected")
        self.deliver_soon()
        self.assertEqual(self.resend()["outcome"], "delivered")             # a rejected one may be tried again

    def test_still_box_is_scaled_to_the_half_size_frame(self):
        rec = R.find_blocked(GATE, self.gate)
        (jpeg, w, h), why = R.evidence_still(rec, self.shadow)
        self.assertIsNone(why)
        self.assertTrue(250 < w < 400 and 350 < h < 500)                   # 300x400 box at 0.5, plus padding


class Review(Base):
    def test_review_sheet_has_the_frames_and_close_ups(self):
        for i in (2, 3, 4):
            cv2.imwrite(os.path.join(self.shadow, "frames", GATE, f"f0{i}.jpg"), np.full((972, 1296, 3), 60, np.uint8))
        path = R.review_sheet(R.find_blocked(GATE, self.gate), os.path.join(self.gate, "review"), self.shadow)
        img = cv2.imread(path)
        self.assertEqual(img.shape[1], 1920)
        self.assertGreater(img.shape[0], 1440)                             # 2x2 frames + title + close-up strip
        self.assertIn(GATE, os.path.basename(path))

    def test_no_frames_gives_no_sheet(self):
        self.write([self.record(frames=False)])
        self.assertIsNone(R.review_sheet(R.find_blocked(GATE, self.gate), self.gate, self.shadow))


class Cli(Base):
    def test_list_hides_resent_unless_all(self):
        self.write([self.record(), self.record(gate_id="GATE-camera_01-1795990000000")])
        with open(os.path.join(self.gate, "resent.jsonl"), "w") as fh:
            fh.write(json.dumps({"gate_id": GATE, "outcome": "delivered", "resent_at": "x"}) + "\n")
        R.SHADOW_DIR = self.shadow
        import contextlib
        import io
        for args, n in ((["list", "--days", "100000"], 1), (["list", "--all", "--days", "100000"], 2)):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                R.main(["--dir", self.gate] + args)
            self.assertEqual(buf.getvalue().count("GATE-camera_"), n, buf.getvalue())


if __name__ == "__main__":
    unittest.main()
