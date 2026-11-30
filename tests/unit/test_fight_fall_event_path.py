"""Fight and fall, inference half of the alarm lifecycle (22 Nov closure, shared/ALARM_LIFECYCLE.md).

zayed_inference.handle_fight_events / handle_fall_pose_events hand every flushed event to
EventPipeline.handle_camera_event(camera, EVENT_TYPE, event.metadata(), ..., scope=event.scope()); the outbox sender
then maps the type with events.zayed_enrich (violence_detected -> FIGHT_DETECTED, fall_detected -> FALL_DETECTED).
These tests drive the REAL detectors (FightAdapter on the real 21 Nov strike sequences; FallPosePolicy on the
measured 18:11 / edge-lean fixtures) and the REAL EventPipeline + zayed_enrich, with a capturing sender in place of
the outbox. SAVE_PAYLOADS=<dir> writes the produced payloads for the dashboard half.
"""
# The change under test is OFF by default in production (ZAYED 2026-11-30); these tests exercise it switched ON.
import os as _os
_os.environ.setdefault("POSE_ADAPTER_ONE_TO_ONE", "1")
_os.environ.setdefault("FIGHT_ASSAULT_MIN_STRIKES", "8")
_os.environ.setdefault("FALL_POSE_EDGE_HIP_RISE", "0.20")

import contextlib
import io
import json
import os
import sys
import unittest

os.environ.setdefault("EVENTS_ENABLED", "0")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "fall")))

import events                    # noqa: E402
import fall_pose_policy as P     # noqa: E402
import fight_adapter as F        # noqa: E402
from test_fall_edge_hip_rise import FALSE_0829, FRAME_W, GENUINE_1811, scenario   # noqa: E402
from test_fight_assault import CLIPS, replay   # noqa: E402


class Sender:
    def __init__(self):
        self.sent = []

    def submit(self, event, notable=False):
        self.sent.append(events.zayed_enrich(dict(event, metadata=dict(event["metadata"]))))


def pipeline():
    p = events.EventPipeline("http://127.0.0.1:9", "unused")
    p.sender, p.evidence = Sender(), None
    return p


def emit(p, ev, event_type, observed_at):
    """handle_fight_events / handle_fall_pose_events, minus the evidence crop (no frame in a unit test)."""
    return p.handle_camera_event(ev.camera_id, event_type, ev.metadata(), frame_width=ev.frame_width or 2592,
                                 frame_height=ev.frame_height or 1944, observed_at=observed_at, bbox=ev.bbox,
                                 frame=None, scope=ev.scope())


def falls(cases, conf_scale=1.0):
    """Several tracks through one FallPosePolicy (one process-wide instance, as live).
    conf_scale < 1 lowers every keypoint confidence: a pose too weak to judge."""
    pol = P.FallPosePolicy(); out = []; buf = io.StringIO()
    frames = []
    for tid, case in cases:
        frames += [(t, tid, k, [x * conf_scale for x in c], bb) for t, _tr, k, c, bb in scenario(**case)]
    with contextlib.redirect_stdout(buf):
        for t, tid, k, c, bb in sorted(frames, key=lambda f: f[0]):
            r = pol.observe("camera_02", tid, k, c, bb, observed_at=t, frame_width=FRAME_W, frame_height=1944)
            if r.event is not None:
                r.event.frame_width, r.event.frame_height = FRAME_W, 1944
                out.append(r.event)
    return out, buf.getvalue(), pol


class FightEventPath(unittest.TestCase):
    def test_the_staged_assault_becomes_one_fight_event(self):
        p = pipeline()
        evs = replay(CLIPS["staged_fight_p0"]["rows"])
        self.assertEqual(len(evs), 1)
        self.assertEqual(emit(p, evs[0], F.EVENT_TYPE, 1795000000.0), "sent")
        ev = p.sender.sent[0]
        self.assertEqual(ev["event_type"], "FIGHT_DETECTED")
        self.assertEqual(ev["metadata"]["source_event_type"], "violence_detected")
        self.assertEqual(ev["metadata"]["fight_class"], "one_sided_assault")
        self.assertIsNone(events.validate_event(ev, require_track=False))
        self.assertEqual(emit(p, evs[0], F.EVENT_TYPE, 1795000001.0), "suppressed")   # same pair, debounced
        save("fight_one_sided_assault.json", ev)

    def test_a_false_fight_sequence_sends_nothing(self):
        for name in ("today_1048_p0", "fight_1335_p1", "fight_1331_p1", "fight_1140_p1"):
            self.assertEqual(replay(CLIPS[name]["rows"]), [], name)


class FallEventPath(unittest.TestCase):
    def test_the_genuine_1811_fall_becomes_one_fall_event(self):
        p = pipeline()
        evs, log, _ = falls([("T9", GENUINE_1811)])
        self.assertEqual(len(evs), 1)
        self.assertEqual(emit(p, evs[0], P.EVENT_TYPE, 1795000000.0), "sent")
        ev = p.sender.sent[0]
        self.assertEqual(ev["event_type"], "FALL_DETECTED")
        self.assertEqual(ev["metadata"]["policy_revision"], P.POLICY_REVISION)
        self.assertNotIn("candidate REJECTED", log)
        save("fall_genuine.json", ev)

    def test_the_edge_lean_is_rejected_before_any_event_and_audited(self):
        evs, log, pol = falls([("T1", FALSE_0829)])
        self.assertEqual(evs, [])
        self.assertIn("candidate REJECTED (no event, no alarm)", log)
        self.assertEqual(pol.stats()["fall_pose_edge_lean_episodes"], 1)

    def test_one_rejection_does_not_suppress_another_track_or_detector(self):
        p = pipeline()
        evs, log, _ = falls([("T1", FALSE_0829), ("T9", GENUINE_1811)])        # same camera, same policy instance
        self.assertEqual([e.track_id for e in evs], ["T9"])
        self.assertIn("track=T1", log)
        self.assertEqual(emit(p, evs[0], P.EVENT_TYPE, 1795000000.0), "sent")
        fight = replay(CLIPS["staged_fight_p1"]["rows"])[0]
        self.assertEqual(emit(p, fight, F.EVENT_TYPE, 1795000000.5), "sent")   # a fight on the same camera still goes
        self.assertEqual([e["event_type"] for e in p.sender.sent], ["FALL_DETECTED", "FIGHT_DETECTED"])


class MissingEvidence(unittest.TestCase):
    """Brief §6 item 10: missing evidence or failed inference is neither an event nor a successful rejection."""

    def test_a_pose_too_weak_to_judge_is_uncertain_not_a_fall_and_not_a_rejection(self):
        evs, log, pol = falls([("T1", FALSE_0829), ("T9", GENUINE_1811)], conf_scale=0.2)
        s = pol.stats()
        self.assertEqual(evs, [])
        self.assertNotIn("candidate REJECTED", log)
        self.assertEqual(s["fall_pose_edge_lean_episodes"], 0)
        self.assertGreater(s["fall_pose_uncertain"], 0)

    def test_an_unavailable_pose_runtime_gives_no_fight_and_no_strike_history(self):
        from test_fight_assault import _Logic, _Pose
        pose = _Pose(); pose.available = False
        ad = F.FightAdapter(enabled=False, pose=pose, logic=_Logic())
        for t in (0.0, 0.1, 0.2):
            ad._process({"camera_id": "camera_02", "timestamp": 1000.0 + t, "frame_id": int(round((60 + t) * 30)),
                         "frame": None, "tracks": [], "frame_width": 2592, "frame_height": 1944})
        self.assertTrue(ad._results.empty())
        self.assertEqual(sum(len(v) for v in ad._assault.values()), 0)


def save(name, ev):
    d = os.environ.get("SAVE_PAYLOADS")
    if d:
        with open(os.path.join(d, name), "w") as fh:
            json.dump(ev, fh, indent=1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
