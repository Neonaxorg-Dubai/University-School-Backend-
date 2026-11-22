"""Sleeping, inference half of the alarm lifecycle (22 Nov sleeping-closure brief §G).

zayed_inference.emit_finding() hands every flushed SleepFinding to EventPipeline.handle_camera_event(camera, EVENT_TYPE,
finding.metadata(), w, h, observed_at, bbox=finding.bbox, frame=..., scope=finding.scope()) - nothing else creates a
sleeping event. These tests drive the REAL SleepingAdapter and the REAL EventPipeline (events.py) with a capturing sender
in place of the outbox (no network), exactly as emit_finding calls it (zayed_inference.py cannot be imported in a unit
test: it loads the GPU models at import). The dashboard half (event -> Alarm -> notification) is tested with the payload
captured here: ops/cctv_sleeping_closure_2026-11-22/ALARM_LIFECYCLE_TESTS.md.
"""
import json
import os
import unittest

import numpy as np

os.environ.setdefault("EVENTS_ENABLED", "0")        # no outbox thread; the capturing sender is set below

import helpers  # noqa: F401,E402

import events  # noqa: E402
import sleeping as S  # noqa: E402
from test_sleeping_face_hidden_fallback import FakeResult, SequencePose, fixture, with_fallback  # noqa: E402


class CapturingSender:
    def __init__(self):
        self.sent = []

    def submit(self, event, notable=False):
        self.sent.append(event)


def pipeline():
    p = events.EventPipeline("http://127.0.0.1:9", "unused")
    p.sender, p.evidence = CapturingSender(), None
    return p


def emit(p, finding):
    """zayed_inference.emit_finding, minus the floor-plan location and the evidence crop (no frame in a unit test)."""
    return p.handle_camera_event(finding.camera_id, S.EVENT_TYPE, finding.metadata(), frame_width=finding.frame_width,
                                 frame_height=finding.frame_height, observed_at=finding.observed_at, bbox=finding.bbox,
                                 frame=None, scope=finding.scope())


def drive(name, camera="camera_01"):
    samples = [s for s in fixture(name)["samples"] if s["skeleton"]]
    results = [FakeResult([s["skeleton"]["box"]], [np.asarray(s["skeleton"]["kpts"])[:, :2]],
                          [np.asarray(s["skeleton"]["kpts"])[:, 2]]) for s in samples]
    adapter = S.SleepingAdapter(pose=SequencePose(results), log=lambda *_: None)
    adapter._enabled = frozenset([camera])
    for i, s in enumerate(samples):
        # observed_at: epoch seconds as in production; the fixture's clip time is added to a fixed base
        adapter._process(camera, None, [("P-7", s["skeleton"]["box"])], 1795000000.0 + s["t"], i, 2592, 1944)
    return adapter.flush()


class SleepingEventPath(unittest.TestCase):
    def test_a_genuine_sleeper_becomes_exactly_one_sleeping_event(self):
        p = pipeline()
        found = drive("back_sleeper_cam01")
        self.assertEqual(len(found), 1)
        self.assertEqual(emit(p, found[0]), "sent")
        self.assertEqual(len(p.sender.sent), 1)
        ev = p.sender.sent[0]
        self.assertEqual((ev["camera_id"], ev["event_type"]), ("camera_01", "SLEEPING_DETECTED"))
        self.assertEqual(ev["metadata"]["track_id"], "P-7")
        self.assertEqual(ev["metadata"]["rule_revision"], S.RULE_REVISION)
        self.assertIsNone(events.validate_event(ev, require_track=False))
        out = os.environ.get("SLEEPING_PAYLOAD_OUT")      # hand the exact payload to the dashboard half
        if out:
            with open(out, "w") as fh:
                json.dump(ev, fh, indent=1)

    def test_no_finding_means_no_event(self):
        # live rule on the same back-row sleeper: no finding -> emit_finding is never called -> nothing is sent
        with with_fallback(0.0):
            found = drive("back_sleeper_cam01")
        self.assertEqual(found, [])

    def test_invalid_pose_output_never_reaches_the_pipeline(self):
        adapter = S.SleepingAdapter(pose=SequencePose([None] * 80), log=lambda *_: None)
        adapter._enabled = frozenset(["camera_01"])
        for i in range(80):
            adapter._process("camera_01", None, [("P-1", [100, 100, 200, 400])], 1795000000.0 + 2 * i, i, 2592, 1944)
        self.assertEqual(adapter.flush(), [])

    def test_the_same_sleeper_is_not_sent_twice_within_the_scope_cooldown(self):
        p = pipeline()
        f = drive("back_sleeper_cam01")[0]
        self.assertEqual(emit(p, f), "sent")
        self.assertEqual(emit(p, f), "suppressed")
        self.assertEqual(len(p.sender.sent), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
