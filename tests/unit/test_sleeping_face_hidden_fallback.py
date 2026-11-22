"""fix/sleeping-false-alarms (2026-11-21): the face-hidden fallback, driven by synthetic skeletons AND by real 2-s pose
sequences cut from footage (tests/fixtures/sleeping/*.json - each file states its source clip and pose engine).

What these tests prove and what they do not:
  * the genuine back-row sleeper (19 Nov, camera_01) is now reported; with the fallback switched off (= live 60c2a7e)
    he is not - the defect this branch fixes;
  * the genuine front sleeper is reported with and without the change;
  * the known FALSE alarm (Case A, 20 Nov 17:50:55, camera_02, phone in the lap) is STILL RAISED - the change does not
    fix it, and no posture feature in this rule can (see SLEEPING_ROOT_CAUSE_AND_FIX.md). The acceptance test for it is
    marked expectedFailure so the suite stays honest instead of green;
  * missing / invalid pose output never becomes a finding.
Sequences use pose-box identity (one person per fixture). The production tracker, detector and TensorRT engine are
exercised only by tests/sleeping/replay_sleeping_clip.py on the GPU.
"""
import json
import os
import unittest

import numpy as np

import helpers  # noqa: F401

import sleeping as S

FIX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fixtures", "sleeping")


def fixture(name):
    with open(os.path.join(FIX, name + ".json")) as handle:
        return json.load(handle)


def skeleton(width=60.0, shoulders_y=200.0, head=None, conf=0.9):
    """Shoulders at shoulders_y; head = list of (index, rise_in_widths, confidence)."""
    k = np.zeros((17, 2)); c = np.zeros(17)
    k[S.L_SHOULDER] = (100 + width, shoulders_y); k[S.R_SHOULDER] = (100, shoulders_y)
    c[S.L_SHOULDER] = c[S.R_SHOULDER] = conf
    for index, rise, cc in head or []:
        k[index] = (100 + width / 2, shoulders_y - rise * width); c[index] = cc
    return k, c


class with_margin:
    """Temporarily set HEAD_FALLBACK_MARGIN."""

    def __init__(self, value):
        self.value = value

    def __enter__(self):
        self.old = S.HEAD_FALLBACK_MARGIN; S.HEAD_FALLBACK_MARGIN = self.value

    def __exit__(self, *exc):
        S.HEAD_FALLBACK_MARGIN = self.old


class with_fallback:
    """Temporarily set HEAD_FALLBACK_CONF (0 = the live 60c2a7e behaviour)."""

    def __init__(self, value):
        self.value = value

    def __enter__(self):
        self.old = S.HEAD_FALLBACK_CONF; S.HEAD_FALLBACK_CONF = self.value

    def __exit__(self, *exc):
        S.HEAD_FALLBACK_CONF = self.old


def run_sequence(samples, track_of=lambda i, s: "P-1", drop=lambda i: False):
    """Feed a fixture through head_down + SleepTracker exactly as SleepingAdapter._process does for one track."""
    tracker = S.SleepTracker(); raised = []; verdicts = []
    for i, s in enumerate(samples):
        if drop(i) or s["skeleton"] is None:
            continue
        k = np.asarray(s["skeleton"]["kpts"], float); box = s["skeleton"]["box"]
        down, detail = S.head_down(k[:, :2], k[:, 2], box)
        verdicts.append((s["t"], down, detail))
        decision = tracker.observe("camera_x", track_of(i, s), box, down, s["t"])
        if decision:
            raised.append((s["t"], decision))
    return raised, verdicts


class FaceHiddenFallbackUnitTests(unittest.TestCase):
    def test_low_confidence_head_points_below_the_shoulders_are_head_down(self):
        k, c = skeleton(head=[(S.NOSE, -0.30, 0.15), (S.L_EAR, -0.15, 0.25)])
        down, detail = S.head_down(k, c, [80, 140, 190, 400])          # box top far above the shoulders
        self.assertTrue(down)
        self.assertTrue(detail["head_low_confidence"])

    def test_the_same_skeleton_was_upright_under_the_live_rule(self):
        k, c = skeleton(head=[(S.NOSE, -0.30, 0.15), (S.L_EAR, -0.15, 0.25)])
        with with_fallback(0.0):
            self.assertFalse(S.head_down(k, c, [80, 140, 190, 400])[0], "box top used: judged upright")

    def test_low_confidence_head_points_above_the_shoulders_stay_upright(self):
        k, c = skeleton(head=[(S.NOSE, 0.5, 0.2), (S.L_EYE, 0.6, 0.3)])
        self.assertFalse(S.head_down(k, c, [80, 140, 190, 400])[0])

    def test_the_highest_low_confidence_point_is_used(self):
        # one point above the line is enough to call the head up: conservative
        k, c = skeleton(head=[(S.NOSE, -0.4, 0.2), (S.L_EAR, 0.1, 0.12)])
        self.assertFalse(S.head_down(k, c, [80, 140, 190, 400])[0])

    def test_points_below_the_fallback_confidence_are_ignored(self):
        k, c = skeleton(head=[(S.NOSE, -0.4, 0.05)])
        down, detail = S.head_down(k, c, [80, 140, 190, 400])
        self.assertFalse(down)                                             # box top again
        self.assertNotIn("head_low_confidence", detail)

    def test_no_head_point_at_all_still_uses_the_box_top(self):
        k, c = skeleton()
        self.assertTrue(S.head_down(k, c, [80, 201, 190, 400])[0])
        self.assertFalse(S.head_down(k, c, [80, 140, 190, 400])[0])

    def test_confident_head_points_are_unchanged(self):
        for rise in (-0.3, -0.01, 0.05, 0.4):
            k, c = skeleton(head=[(S.NOSE, rise, 0.9)])
            a = S.head_down(k, c, [80, 140, 190, 400])
            with with_fallback(0.0):
                b = S.head_down(k, c, [80, 140, 190, 400])
            self.assertEqual(a, b, rise)

    def test_low_confidence_points_on_the_shoulder_line_are_not_head_down(self):
        # within HEAD_FALLBACK_MARGIN of the line: too uncertain to call down
        k, c = skeleton(head=[(S.NOSE, -0.03, 0.2)])
        self.assertFalse(S.head_down(k, c, [80, 140, 190, 400])[0])
        k, c = skeleton(head=[(S.NOSE, -0.08, 0.2)])
        self.assertTrue(S.head_down(k, c, [80, 140, 190, 400])[0])

    def test_the_margin_does_not_touch_confident_points(self):
        k, c = skeleton(head=[(S.NOSE, -0.03, 0.9)])
        self.assertTrue(S.head_down(k, c, [80, 140, 190, 400])[0])

    def test_unjudgeable_shoulders_are_still_unjudgeable(self):
        k, c = skeleton(head=[(S.NOSE, -0.3, 0.2)], conf=0.1)
        self.assertIsNone(S.head_down(k, c, [80, 140, 190, 400])[0])


class RealSequenceTests(unittest.TestCase):
    def test_genuine_back_row_sleeper_is_reported(self):
        raised, verdicts = run_sequence(fixture("back_sleeper_cam01")["samples"])
        self.assertEqual(len(raised), 1, verdicts)
        t, decision = raised[0]
        self.assertTrue(21 <= t - decision["span"] and t <= 160, (t, decision))   # inside his head-down interval

    def test_genuine_back_row_sleeper_was_missed_by_the_live_rule(self):
        with with_fallback(0.0):
            raised, _ = run_sequence(fixture("back_sleeper_cam01")["samples"])
        self.assertEqual(raised, [], "documents the defect this branch fixes")

    def test_genuine_front_sleeper_is_reported_with_and_without_the_change(self):
        for value in (S.HEAD_FALLBACK_CONF, 0.0):
            with with_fallback(value):
                raised, _ = run_sequence(fixture("front_sleeper_cam01")["samples"])
            self.assertEqual(len(raised), 1, value)

    def test_short_interruption_does_not_lose_the_back_row_sleeper(self):
        # his own 153-157 s hand-to-face shift is in the fixture; additionally drop every 4th sample (missing frames)
        raised, _ = run_sequence(fixture("back_sleeper_cam01")["samples"], drop=lambda i: i % 4 == 3)
        self.assertEqual(len(raised), 1)

    def test_a_track_switch_restarts_the_evidence(self):
        # documented limitation shared with the live rule: an ID switch mid-sleep starts a new 120 s window
        samples = fixture("back_sleeper_cam01")["samples"]
        raised, _ = run_sequence(samples, track_of=lambda i, s: "P-1" if s["t"] < 90 else "P-2")
        self.assertEqual(raised, [])

    def test_case_a_decision_is_not_changed_by_this_branch(self):
        samples = fixture("caseA_phone_cam02")["samples"]
        new, _ = run_sequence(samples)
        with with_fallback(0.0):
            old, _ = run_sequence(samples)
        self.assertEqual([t for t, _ in new], [t for t, _ in old])

    def test_known_17nov_1141_false_alarm_is_not_re_raised(self):
        # the live 120 s rule is silent on this student; the fallback WITHOUT a margin raised him (11:41:54)
        samples = fixture("neg_1117_1141_cam02")["samples"]
        new, _ = run_sequence(samples)
        self.assertEqual(new, [])
        with with_fallback(0.0):
            live, _ = run_sequence(samples)
        self.assertEqual(live, [])

    def test_without_the_margin_the_1141_student_would_be_raised(self):
        # documents why the margin exists: the fixture reproduces the regression it prevents
        with with_margin(0.0):
            raised, _ = run_sequence(fixture("neg_1117_1141_cam02")["samples"])
        self.assertEqual(len(raised), 1)

    @unittest.expectedFailure
    def test_ACCEPTANCE_known_phone_in_lap_false_alarm_does_not_raise(self):
        # 20 Nov 17:50:55 camera_02. Still raised at t=296 s (17:50:56) - UNRESOLVED, see SLEEPING_ROOT_CAUSE_AND_FIX.md.
        raised, _ = run_sequence(fixture("caseA_phone_cam02")["samples"])
        self.assertEqual(raised, [])


class FakeTensor:
    def __init__(self, a):
        self.a = np.asarray(a)

    def cpu(self):
        return self

    def numpy(self):
        return self.a


class FakeResult:
    def __init__(self, boxes, kxy, kcf):
        self.boxes = type("B", (), {"xyxy": FakeTensor(boxes), "__len__": lambda s: len(boxes)})()
        self.keypoints = type("K", (), {"xy": FakeTensor(kxy), "conf": FakeTensor(kcf)})()


class SequencePose:
    """get_or_infer returns the fixture skeleton for that frame (or the given invalid result)."""

    def __init__(self, results):
        self.results = results

    def acquire(self):
        return self

    def get_or_infer(self, camera_id, frame_id, frame):
        return self.results[frame_id]


class AdapterPathTests(unittest.TestCase):
    """SleepingAdapter._process -> flush(): the only producer of SLEEPING findings (zayed_inference.emit_finding
    turns each flushed finding into an event; nothing else does)."""

    def drive(self, results, boxes, times):
        adapter = S.SleepingAdapter(pose=SequencePose(results), log=lambda *_: None)
        adapter._enabled = frozenset(["camera_01"])
        for i, (box, t) in enumerate(zip(boxes, times)):
            adapter._process("camera_01", None, [("P-7", box)], t, i, 2592, 1944)
        return adapter.flush(), adapter.stats()

    def test_genuine_back_row_sleeper_produces_one_finding_with_its_rule_revision(self):
        samples = [s for s in fixture("back_sleeper_cam01")["samples"] if s["skeleton"]]
        results = [FakeResult([s["skeleton"]["box"]], [np.asarray(s["skeleton"]["kpts"])[:, :2]],
                              [np.asarray(s["skeleton"]["kpts"])[:, 2]]) for s in samples]
        found, stats = self.drive(results, [s["skeleton"]["box"] for s in samples], [s["t"] for s in samples])
        self.assertEqual(len(found), 1, stats)
        self.assertEqual(found[0].metadata()["rule_revision"], S.RULE_REVISION)

    def test_missing_pose_output_never_becomes_a_finding(self):
        invalid = [None, FakeResult([], np.zeros((0, 17, 2)), np.zeros((0, 17)))] * 40
        found, stats = self.drive(invalid, [[100, 100, 200, 400]] * 80, [1000.0 + 2 * i for i in range(80)])
        self.assertEqual(found, [])
        self.assertEqual(stats["no_pose"], 80)
        self.assertEqual(stats["raised"], 0)

    def test_unmatched_skeleton_never_becomes_a_finding(self):
        # IDENTITY "track" (the live behaviour); chain mode follows such skeletons on purpose (ChainIdentityTests)
        self.old_identity = S.IDENTITY; S.IDENTITY = "track"
        self.addCleanup(setattr, S, "IDENTITY", self.old_identity)
        k, c = skeleton(head=[(S.NOSE, -0.3, 0.9)])
        far = [FakeResult([[1500, 900, 1600, 1100]], [k], [c])] * 80          # IoU 0 with the track
        found, stats = self.drive(far, [[100, 100, 200, 400]] * 80, [1000.0 + 2 * i for i in range(80)])
        self.assertEqual(found, [])
        self.assertEqual(stats["judged"], 0)


class ChainIdentityTests(unittest.TestCase):
    """IDENTITY "chain" (22 Nov): the sleeping rule follows skeletons by their own box, not the detector's tracks."""

    def setUp(self):
        self.old = S.IDENTITY
        self.addCleanup(setattr, S, "IDENTITY", self.old)

    def back_sleeper(self, track_every):
        samples = [s for s in fixture("back_sleeper_cam01")["samples"] if s["skeleton"]]
        res = [FakeResult([s["skeleton"]["box"]], [np.asarray(s["skeleton"]["kpts"])[:, :2]],
                          [np.asarray(s["skeleton"]["kpts"])[:, 2]]) for s in samples]
        adapter = S.SleepingAdapter(pose=SequencePose(res), log=lambda *_: None)
        adapter._enabled = frozenset(["camera_01"])
        for i, s in enumerate(samples):
            # the person detector found him only now and then (production: no box in 47 of 65 samples)
            tracks = [(f"P-{i // 7}", s["skeleton"]["box"])] if i % track_every == 0 else []
            adapter._process("camera_01", None, tracks, 1000.0 + s["t"], i, 2592, 1944)
        return adapter.flush()

    def test_a_sleeper_the_detector_keeps_losing_is_still_reported(self):
        S.IDENTITY = "chain"
        found = self.back_sleeper(track_every=4)
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0].metadata()["identity"], "chain")
        self.assertTrue(found[0].metadata()["chain_id"].startswith("SLP-"))

    def test_the_live_track_identity_misses_him(self):
        S.IDENTITY = "track"
        self.assertEqual(self.back_sleeper(track_every=4), [])

    def test_two_people_never_share_a_chain(self):
        S.IDENTITY = "chain"
        k, c = skeleton(head=[(S.NOSE, -0.3, 0.9)])
        two = FakeResult([[100, 100, 200, 400], [1500, 100, 1600, 400]], [k, k], [c, c])
        adapter = S.SleepingAdapter(pose=SequencePose([two] * 70), log=lambda *_: None)
        adapter._enabled = frozenset(["camera_01"])
        for i in range(70):
            adapter._process("camera_01", None, [("P-1", [100, 100, 200, 400])], 1000.0 + 2 * i, i, 2592, 1944)
        found = adapter.flush()
        self.assertEqual(len(found), 2)
        self.assertEqual(len({f.metadata()["chain_id"] for f in found}), 2)

    def test_the_detector_track_id_is_reported_when_one_matches(self):
        S.IDENTITY = "chain"
        k, c = skeleton(head=[(S.NOSE, -0.3, 0.9)])
        one = FakeResult([[98, 150, 202, 402]], [k], [c])
        adapter = S.SleepingAdapter(pose=SequencePose([one] * 70), log=lambda *_: None)
        adapter._enabled = frozenset(["camera_01"])
        for i in range(70):
            adapter._process("camera_01", None, [("P-9", [100, 150, 200, 400])], 1000.0 + 2 * i, i, 2592, 1944)
        found = adapter.flush()
        self.assertEqual([f.track_id for f in found], ["P-9"])

    def test_a_chain_is_not_resumed_after_the_gap(self):
        S.IDENTITY = "chain"
        k, c = skeleton(head=[(S.NOSE, -0.3, 0.9)])
        one = FakeResult([[100, 100, 200, 400]], [k], [c])
        adapter = S.SleepingAdapter(pose=SequencePose([one] * 2), log=lambda *_: None)
        adapter._enabled = frozenset(["camera_01"])
        adapter._process("camera_01", None, [("P-1", [0, 0, 1, 1])], 1000.0, 0, 2592, 1944)
        first = adapter._chains["camera_01"][0]["id"]
        adapter._process("camera_01", None, [("P-1", [0, 0, 1, 1])], 1000.0 + S.CHAIN_GAP + 1, 1, 2592, 1944)
        self.assertNotEqual(adapter._chains["camera_01"][-1]["id"], first)


if __name__ == "__main__":
    unittest.main(verbosity=2)
