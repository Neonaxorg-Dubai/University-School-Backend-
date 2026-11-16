import unittest

import numpy as np

import helpers  # noqa: F401

import sleeping as S


def skeleton(head_rise, shoulders_y=200.0, width=60.0, face=True, conf=0.9):
    """17 keypoints: shoulders at shoulders_y, head `head_rise` shoulder-widths above them."""
    k = np.zeros((17, 2))
    c = np.zeros(17)
    k[S.L_SHOULDER] = (100 + width, shoulders_y)
    k[S.R_SHOULDER] = (100, shoulders_y)
    c[S.L_SHOULDER] = c[S.R_SHOULDER] = conf
    if face:
        k[S.NOSE] = (100 + width / 2, shoulders_y - head_rise * width)
        c[S.NOSE] = conf
    return k, c


class HeadDownTests(unittest.TestCase):
    def test_upright_is_not_head_down(self):
        k, c = skeleton(0.7)
        self.assertEqual(S.head_down(k, c, [80, 100, 190, 400])[0], False)

    def test_head_below_the_shoulder_line_is_head_down(self):
        # October's real head-on-desk sleepers: rise -0.31 to -0.01.
        for rise in (-0.31, -0.01):
            k, c = skeleton(rise)
            self.assertEqual(S.head_down(k, c, [80, 150, 190, 400])[0], True, rise)

    def test_a_bowed_but_raised_head_is_not_head_down(self):
        # 2026-11-16: the cleaner wiping a desk rose 0.18-0.31; laptop / phone / writing 0.1-0.4.
        for rise in (0.05, 0.18, 0.31):
            k, c = skeleton(rise)
            self.assertEqual(S.head_down(k, c, [80, 150, 190, 400])[0], False, rise)

    def test_face_hidden_uses_the_top_of_the_box(self):
        k, c = skeleton(0.0, face=False)
        self.assertEqual(S.head_down(k, c, [80, 201, 190, 400])[0], True, "nothing above the shoulders")
        self.assertEqual(S.head_down(k, c, [80, 140, 190, 400])[0], False, "a head is above them")

    def test_invisible_shoulders_cannot_be_judged(self):
        k, c = skeleton(0.05, conf=0.1)
        self.assertIsNone(S.head_down(k, c, [80, 150, 190, 400])[0])


class TrackerTests(unittest.TestCase):
    def run_track(self, down_pattern, seconds=130, step=2.0, jitter=0.0):
        t = S.SleepTracker()
        out = None
        for i in range(int(seconds / step)):
            box = [100 + (jitter * (i % 2)), 100, 200 + (jitter * (i % 2)), 400]
            r = t.observe("camera_01", "P-1", box, down_pattern(i), 1000.0 + i * step)
            out = out or r
        return out, t

    def test_sustained_head_down_and_still_raises(self):
        decision, _ = self.run_track(lambda i: True)
        self.assertIsNotNone(decision)
        self.assertGreaterEqual(decision["down_fraction"], S.HEAD_DOWN_FRACTION)

    def test_mostly_upright_does_not_raise(self):
        decision, _ = self.run_track(lambda i: i % 3 == 0)
        self.assertIsNone(decision)

    def test_moving_student_does_not_raise(self):
        # Two positions 150 px apart: 0.25 of the 300 px box from their median, past STILL_FRACTION.
        decision, _ = self.run_track(lambda i: True, jitter=150.0)
        self.assertIsNone(decision, "writing / reaching is not sleeping")

    def test_short_episode_does_not_raise(self):
        # Shorter than the configured window (it was 60 s against the original 120 s window).
        decision, _ = self.run_track(lambda i: True, seconds=S.SLEEP_SECONDS * 0.8)
        self.assertIsNone(decision)

    def test_the_cleaner_wiping_a_desk_does_not_raise(self):
        # ALM-ZEV-1C787678DA034D4A (cam02 2026-11-16 18:42 Dubai), measured on its clip: standing,
        # head 0.18-0.31 widths above the shoulders, bent ~18 s, centroid movement 0.345. The demo
        # values raised it; head-down is now judged by head_down() itself, so feed it real skeletons.
        rises = [0.31, 0.18, 0.18, 0.22, 0.22, 0.26, 0.26, 0.26, 0.23, 0.24]
        t = S.SleepTracker()
        out = None
        for i in range(60):                                    # even if he wiped for two minutes
            k, c = skeleton(rises[i % len(rises)])
            down, _ = S.head_down(k, c, [80, 150, 190, 400])
            out = out or t.observe("camera_02", "P-F6UH-2762", [745, 185, 928, 570], down, 1000.0 + 2.0 * i)
        self.assertIsNone(out)

    def test_a_settled_sleeper_moving_like_octobers_still_raises(self):
        # Real sleepers moved up to 0.185 of their box height: inside STILL_FRACTION.
        # Two alternating positions sit jitter/2 from their median: 2 * 0.185 * 300 px = 0.185.
        decision, _ = self.run_track(lambda i: True, jitter=2 * 0.185 * 300.0)
        self.assertIsNotNone(decision)

    def test_a_short_doze_is_not_reported(self):
        # The accepted cost of the strict window: ~20 s of head-down never raises.
        decision, _ = self.run_track(lambda i: True, seconds=20)
        self.assertIsNone(decision)

    def test_unjudgeable_samples_do_not_count(self):
        decision, _ = self.run_track(lambda i: None)
        self.assertIsNone(decision)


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


class FakePose:
    def __init__(self, result):
        self.result = result
        self.calls = 0

    def acquire(self):
        return self

    def get_or_infer(self, camera_id, frame_id, frame):
        self.calls += 1
        return self.result


class AdapterTests(unittest.TestCase):
    def test_worker_matches_skeletons_and_parks_findings(self):
        k, c = skeleton(-0.05, shoulders_y=200)          # head just below the shoulder line
        pose = FakePose(FakeResult([[98, 150, 202, 402]], [k], [c]))
        adapter = S.SleepingAdapter(pose=pose, log=lambda *_: None)
        adapter.set_enabled_cameras(["camera_01"])
        track = helpers.Track("P-9", [100, 150, 200, 400])
        for i in range(70):                                  # drive the worker synchronously
            adapter._process("camera_01", None, [(track.track_id, track.bbox)], 1000.0 + i * 2.0, i, 2592, 1944)
        found = adapter.flush()
        adapter.close()
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0].track_id, "P-9")
        self.assertEqual(found[0].metadata()["method"], "pose_head_at_shoulder_level_and_still")

    def test_submit_is_throttled_per_camera(self):
        adapter = S.SleepingAdapter(pose=FakePose(None), log=lambda *_: None)
        adapter.set_enabled_cameras(["camera_01"])
        track = helpers.Track("P-1", [0, 0, 10, 10])
        sent = [adapter.submit("camera_01", None, [track], 1.0, i, 10, 10) for i in range(5)]
        adapter.close()
        self.assertEqual(sent, [True, False, False, False, False])


if __name__ == "__main__":
    unittest.main(verbosity=2)
