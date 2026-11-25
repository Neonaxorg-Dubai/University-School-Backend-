"""fix/cctv-false-alarm-closure (2026-11-25): the hands-active veto and the per-seat cooldown of the sleeping rule.

What these tests prove and what they do not:
  * a head-down, still person whose wrist moves (writing) is NOT raised; the same person with still hands is;
  * left/right wrist swaps and keypoint jitter under SLEEP_HANDS_MIN_PX are not hand activity;
  * SLEEP_HANDS_VETO=0 and SLEEP_SEAT_COOLDOWN_SECONDS=0 restore the d9d23f0 decisions;
  * one seat raises at most once per SLEEP_SEAT_COOLDOWN_SECONDS even when the identity changes (24 Nov: 4 alarms
    on one seat, one per new id);
  * the owner's staged sleep demo (19 Nov, front + back row, tests/fixtures/sleeping - DEV CPU poses) still raises.
The thresholds were calibrated on the production engine in ops/false_sleep_2026-11-24/CALIBRATION_25NOV.md; those
replays are not unit tests. The only positives are one person staging sleep - no natural sleeper is covered.
"""
import json
import os
import unittest

import numpy as np

import helpers  # noqa: F401

import sleeping as S

FIX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fixtures", "sleeping")
BOX = [100.0, 100.0, 300.0, 400.0]          # 300 px tall seated person


def fixture(name):
    with open(os.path.join(FIX, name + ".json")) as handle:
        return json.load(handle)


class patched:
    """Temporarily set module constants of sleeping."""

    def __init__(self, **values):
        self.values = values

    def __enter__(self):
        self.old = {k: getattr(S, k) for k in self.values}
        for k, v in self.values.items():
            setattr(S, k, v)

    def __exit__(self, *exc):
        for k, v in self.old.items():
            setattr(S, k, v)


def still_wrists(t):
    return ((150.0, 350.0, 0.9), (250.0, 350.0, 0.9))


def writing_wrists(t):
    """The writing hand moves 20 px between every 2-s sample."""
    return ((150.0 + (20.0 if int(t / 2) % 2 else 0.0), 350.0, 0.9), (250.0, 350.0, 0.9))


def run(wrists, start=0.0, seconds=130, camera="cam", track="P-1", box=BOX, tracker=None, down=True):
    """2-s samples of a head-down, still person; returns (tracker, [(t, decision)])."""
    tracker = tracker or S.SleepTracker(); raised = []
    for i in range(int(seconds / 2) + 1):
        t = start + 2.0 * i
        decision = tracker.observe(camera, track if not callable(track) else track(t), box, down, t,
                                   wrists=None if wrists is None else wrists(t))
        if decision:
            raised.append((t, decision))
    return tracker, raised


class WristStepTests(unittest.TestCase):

    def test_left_right_swap_is_not_movement(self):
        a = ((150.0, 350.0, 0.9), (170.0, 352.0, 0.9))
        b = (a[1], a[0])                                  # same two points, labels swapped
        steps = S.wrist_steps([(0.0, 300.0, a), (2.0, 300.0, b)])
        self.assertEqual(len(steps), 1)
        self.assertAlmostEqual(steps[0][1], 0.0)

    def test_jitter_below_the_pixel_floor_does_not_count(self):
        seq = [(2.0 * i, 100.0, ((150.0 + (5.0 if i % 2 else 0.0), 350.0, 0.9), (170.0, 350.0, 0.9)))
               for i in range(20)]                        # 5 px on a 100 px person = 0.05 heights, but < 8 px
        share, n = S.hands_share(seq)
        self.assertEqual(n, 19)
        self.assertEqual(share, 0.0)

    def test_low_confidence_wrists_and_gaps_are_ignored(self):
        low = ((150.0, 350.0, 0.1), (250.0, 350.0, 0.1))
        moved = ((190.0, 350.0, 0.1), (290.0, 350.0, 0.1))
        self.assertEqual(S.hands_share([(0.0, 300.0, low), (2.0, 300.0, moved)]), (None, 0))
        far = [(0.0, 300.0, still_wrists(0)), (5.0, 300.0, writing_wrists(2))]       # 5 s apart > 3 s
        self.assertEqual(S.hands_share(far), (None, 0))

    def test_one_confident_wrist_is_enough(self):
        a = ((150.0, 350.0, 0.9), (250.0, 350.0, 0.1))
        b = ((180.0, 350.0, 0.9), (250.0, 350.0, 0.1))
        share, n = S.hands_share([(0.0, 300.0, a), (2.0, 300.0, b)])
        self.assertEqual((share, n), (1.0, 1))


class HandsVetoTests(unittest.TestCase):

    def test_still_hands_still_raise(self):
        tracker, raised = run(still_wrists)
        self.assertEqual(len(raised), 1)
        self.assertEqual(raised[0][1]["hands_share"], 0.0)
        self.assertEqual(tracker.hands_vetoed, 0)

    def test_writing_hand_is_vetoed(self):
        tracker, raised = run(writing_wrists)
        self.assertEqual(raised, [])
        self.assertGreater(tracker.hands_vetoed, 0)

    def test_veto_off_restores_the_d9d23f0_decision(self):
        with patched(HANDS_VETO=False):
            _, raised = run(writing_wrists)
        self.assertEqual(len(raised), 1)

    def test_no_wrists_means_no_veto(self):
        _, raised = run(None)
        self.assertEqual(len(raised), 1)
        self.assertIsNone(raised[0][1]["hands_share"])

    def test_veto_does_not_clear_the_window(self):
        """Writes for 60 s, then lies still: raised once the writing has slid far enough out of the window."""
        def wrists(t):
            return writing_wrists(t) if t < 60 else still_wrists(t)
        _, raised = run(wrists, seconds=220)
        self.assertEqual(len(raised), 1)
        self.assertGreater(raised[0][0], 120.0)
        self.assertLess(raised[0][1]["hands_share"], S.HANDS_SHARE)

    def test_share_just_under_the_cut_raises(self):
        def wrists(t):                                     # shifts 20 px on 1 step in 5 = share 0.20 < 0.25
            i = int(round(t / 2))
            return ((150.0 + 20.0 * (i // 5), 350.0, 0.9), (250.0, 350.0, 0.9))
        _, raised = run(wrists)
        self.assertEqual(len(raised), 1)


class SeatCooldownTests(unittest.TestCase):

    def test_new_identity_on_the_same_seat_is_suppressed(self):
        tracker, first = run(still_wrists, track="P-1")
        _, second = run(still_wrists, start=200.0, track="P-2", tracker=tracker)
        self.assertEqual(len(first), 1)
        self.assertEqual(second, [])
        self.assertGreaterEqual(tracker.seat_suppressed, 1)

    def test_same_seat_raises_again_after_the_cooldown(self):
        tracker, first = run(still_wrists, track="P-1")
        _, later = run(still_wrists, start=first[0][0] + S.SEAT_COOLDOWN_SECONDS + 10, track="P-2", tracker=tracker)
        self.assertEqual(len(later), 1)

    def test_another_seat_and_another_camera_are_independent(self):
        tracker, _ = run(still_wrists, track="P-1")
        _, other_seat = run(still_wrists, start=200.0, track="P-2", tracker=tracker, box=[900.0, 100.0, 1100.0, 400.0])
        _, other_cam = run(still_wrists, start=200.0, track="P-3", tracker=tracker, camera="cam_b")
        self.assertEqual(len(other_seat), 1)
        self.assertEqual(len(other_cam), 1)

    def test_seat_cooldown_off_restores_per_identity_behaviour(self):
        with patched(SEAT_COOLDOWN_SECONDS=0.0):
            tracker, first = run(still_wrists, track="P-1")
            _, second = run(still_wrists, start=200.0, track="P-2", tracker=tracker)
        self.assertEqual((len(first), len(second)), (1, 1))

    def test_forget_camera_and_prune_clear_the_seat(self):
        tracker, _ = run(still_wrists, track="P-1")
        tracker.forget_camera("cam")
        self.assertNotIn("cam", tracker._seat_raises)
        tracker, raised = run(still_wrists, track="P-1")
        tracker.prune(raised[0][0] + S.SEAT_COOLDOWN_SECONDS + 1)
        self.assertEqual(tracker._seat_raises, {})


class DemoFixtureTests(unittest.TestCase):
    """The owner's STAGED sleep demo (19 Nov camera_01) with its wrists, through head_down + SleepTracker."""

    def replay(self, name):
        tracker = S.SleepTracker(); raised = []
        for s in fixture(name)["samples"]:
            if not s["skeleton"]:
                continue
            k = np.asarray(s["skeleton"]["kpts"], float); box = s["skeleton"]["box"]
            down, _ = S.head_down(k[:, :2], k[:, 2], box)
            decision = tracker.observe("camera_01", "P-1", box, down, s["t"], wrists=S.wrists_of(k[:, :2], k[:, 2]))
            if decision:
                raised.append((s["t"], decision))
        return tracker, raised

    def test_front_and_back_demo_sleepers_still_raise_with_the_veto(self):
        for name in ("front_sleeper_cam01", "back_sleeper_cam01"):
            with self.subTest(name=name):
                tracker, raised = self.replay(name)
                self.assertEqual(len(raised), 1)
                self.assertLess(raised[0][1]["hands_share"], S.HANDS_SHARE)
                self.assertEqual(tracker.hands_vetoed, 0)

    def test_case_A_phone_in_the_lap_is_not_fixed_by_the_veto(self):
        """Honest record: a phone user keeps the hands still, so the veto does not remove Case A (camera_02)."""
        _, raised = self.replay("caseA_phone_cam02")
        self.assertEqual(len(raised), 1)


class AdapterMetadataTests(unittest.TestCase):

    def test_finding_carries_hands_share_and_config(self):
        from test_sleeping_face_hidden_fallback import FakeResult, SequencePose
        samples = [s for s in fixture("back_sleeper_cam01")["samples"] if s["skeleton"]]
        res = [FakeResult([s["skeleton"]["box"]], [np.asarray(s["skeleton"]["kpts"])[:, :2]],
                          [np.asarray(s["skeleton"]["kpts"])[:, 2]]) for s in samples]
        adapter = S.SleepingAdapter(pose=SequencePose(res), log=lambda *_: None)
        adapter._enabled = frozenset(["camera_01"])
        with patched(IDENTITY="chain"):
            for i, s in enumerate(samples):
                adapter._process("camera_01", None, [], 1000.0 + s["t"], i, 2592, 1944)
        found = adapter.flush()
        self.assertEqual(len(found), 1)
        meta = found[0].metadata()
        self.assertEqual(meta["rule_revision"], "zayed-sleep-hands-seat-2026-11-25")
        self.assertIsNotNone(meta["hands_share"])
        self.assertEqual(meta["hands_veto"]["min_px"], S.HANDS_MIN_PX)
        self.assertEqual(adapter.stats()["hands_vetoed"], 0)


if __name__ == "__main__":
    unittest.main()
