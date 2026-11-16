"""Fight limb speed is measured on the camera's clock, not the reader's (ZAYED 2026-11-16).

    python -m pytest tests/unit/test_fight_stream_clock.py -q

ZEV-6B27775ACBBC41F3 fired 67 s after a restart: frames that had queued while inference warmed up
were read in a burst, so the read-time interval between two frames was a fraction of the real one
and every limb looked several times faster. The adapter now uses the longer of the read interval
and the stream interval (frame counter / FIGHT_STREAM_FPS). See fight_adapter's module docstring.
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import fight_adapter as F  # noqa: E402


class FakePose:
    """Two people; person A's wrist moves `step` px per processed frame."""
    available = True

    def __init__(self, step):
        self.step, self.n = step, 0

    def acquire(self):
        pass

    def infer(self, frame, tracks, camera_id=None, frame_id=None):
        x = 100.0 + self.step * self.n
        self.n += 1
        a = [(x, 100.0)] * 17
        b = [(300.0, 100.0)] * 17
        conf = [0.9] * 17
        return [("A", a, conf, (0, 0, 100, 100)), ("B", b, conf, (200, 0, 300, 100))]


class FakeLogic:
    """Body-heights per second from the first keypoint; a 'strike' above STRIKE_SPEED for both."""
    FIGHT_MIN_STRIKES_EACH = 2
    STRIKE_SPEED = 1.5

    def __init__(self):
        self.speeds = []

    def limb_velocities(self, pk, pc, kpts, confs, bbox, fps):
        speed = abs(kpts[0][0] - pk[0][0]) / 100.0 * fps
        if bbox[0] == 0:                       # person A, the one moving
            self.speeds.append(speed)
        return {9: speed}

    def detect_fights(self, people, vel):
        fast = vel.get("A", {}).get(9, 0.0) > self.STRIKE_SPEED
        if fast:
            yield "A", "B", 0, 0, True, True


def run(read_dt, frames_per_step, steps=8, step_px=20.0):
    """Feed `steps` frames: read clock advances read_dt, the frame counter frames_per_step."""
    logic = FakeLogic()
    ad = F.FightAdapter(enabled=False, pose=FakePose(step_px), logic=logic, interval_seconds=0.0)
    ad.enabled = True
    ad.set_enabled_cameras(["CAM"])
    frame = __import__("numpy").zeros((10, 10, 3), dtype="uint8")

    class T:
        group = F.PERSON_GROUP

        def __init__(self, tid, bbox):
            self.track_id, self.bbox = tid, bbox

    tracks = [T("A", (0, 0, 100, 100)), T("B", (200, 0, 300, 100))]
    for i in range(steps):
        assert ad.submit("CAM", frame, tracks, timestamp=100.0 + i * read_dt, frame_id=i * frames_per_step)
        ad._process(ad._queue.get_nowait())
    return logic.speeds, ad.flush()


class StreamClockTests(unittest.TestCase):

    def test_real_time_is_unchanged(self):
        # 3 stream frames per 0.1 s read: both clocks agree, 20 px / 100 px / 0.1 s = 2.0 bh/s
        speeds, events = run(read_dt=0.1, frames_per_step=3)
        self.assertTrue(all(abs(s - 2.0) < 1e-9 for s in speeds), speeds)
        self.assertEqual(len(events), 1, "a genuinely fast limb still raises")

    def test_a_catch_up_burst_does_not_manufacture_speed(self):
        # The same motion, read 8x faster than it was filmed: the read clock alone says 16 bh/s.
        speeds, events = run(read_dt=0.1 / 8, frames_per_step=3)
        self.assertTrue(all(abs(s - 2.0) < 1e-9 for s in speeds), speeds)
        slow_speeds, slow_events = run(read_dt=0.1 / 8, frames_per_step=3, step_px=5.0)
        self.assertTrue(all(abs(s - 0.5) < 1e-9 for s in slow_speeds), slow_speeds)
        self.assertEqual(slow_events, [], "a slow movement read in a burst is still slow")

    def test_a_reconnect_gap_is_still_discarded(self):
        # Frame counter continuous but the read clock jumped 2 s: the longer interval wins and is
        # over FIGHT_MAX_GAP_SECONDS, so no speed is reported at all.
        speeds, events = run(read_dt=2.0, frames_per_step=1)
        self.assertEqual(speeds, [])
        self.assertEqual(events, [])

    def test_without_a_frame_id_the_read_clock_is_used(self):
        self.assertEqual(F.FightAdapter._elapsed(10.0, None, 10.1, None), 10.1 - 10.0)
        self.assertEqual(F.FightAdapter._elapsed(10.0, 0, 10.0125, 3), 3 / F.FIGHT_STREAM_FPS)

    def test_the_strike_window_counts_stream_time(self):
        # Two strike frames 0.05 s apart on the read clock but 60 stream frames (2 s) apart are
        # NOT inside the same 1.2 s window.
        self.assertGreater(F.FightAdapter._elapsed(0.0, 0, 0.05, 60), F.FIGHT_WINDOW_SECONDS)


if __name__ == "__main__":
    unittest.main()
