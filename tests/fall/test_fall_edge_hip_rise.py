"""
SEATED LEAN AT THE FRAME EDGE (2026-11-21, ops/cctv_code_first_validation_2026-11-21).

Fixtures carry the numbers the GPU replay measured with the production engines (detector 960,
yolo26l-pose 960, 3 phases each) at the moment the live policy raised its event:

    clip                      torso    box w/h  box at   hips since upright  label
    19 Nov 08:29 camera_02    81.1     1.38     x = 0    -0.74 (rose)        false: seated, leaning over desk
    18 Nov 10:27 camera_02    68.2     1.155    x = 0    -0.36 (rose)        false: seated, leaning over desk
    19 Nov 18:11 camera_02    77.5     2.0      inside   +0.61 (down)        GENUINE fall out of the chair

The geometry is synthetic (COCO-17 built from body centres by test_fall_pose_zayed.body) and set to
reproduce those measurements; time runs at the live 10 samples/s. With FALL_BASELINE_POLICY set
(run_fall_tests.sh) every false-alarm fixture must still make the production policy fire, so a
fixture that stops reproducing the defect fails instead of passing quietly.
"""
# The change under test is OFF by default in production (ZAYED 2026-11-30); these tests exercise it switched ON.
import os as _os
_os.environ.setdefault("FALL_POSE_EDGE_HIP_RISE", "0.20")

import math
import unittest

import fall_pose_policy as P
from test_fall_pose_zayed import B, DT, body, needs_baseline, run

FRAME_W = 2592
TORSO_LEN = 100.0          # upright torso length in px; drops below are in these units
UP_SHOULDER = (300.0, 500.0)


def upright_seated(x_shift=0.0):
    sx, sy = UP_SHOULDER[0] + x_shift, UP_SHOULDER[1]
    pose = body((sx, sy), (sx, sy + TORSO_LEN), knee=(sx + 60.0, sy + TORSO_LEN + 10.0), extra_visible=5)
    return pose, (sx - 40.0, sy - 50.0, sx + 40.0, sy + TORSO_LEN + 60.0)      # w/h 0.38: upright


def down(torso_deg, hip_drop, aspect, at_edge, side="left", x_shift=0.0):
    """Torso tilted torso_deg from vertical, hips moved hip_drop torso lengths down the image
    (negative = up), the knee->shoulder axis across the view, box with the given w/h."""
    hx = UP_SHOULDER[0] + x_shift
    hy = UP_SHOULDER[1] + TORSO_LEN + hip_drop * TORSO_LEN
    a = math.radians(torso_deg)
    sx, sy = hx - TORSO_LEN * math.sin(a), hy - TORSO_LEN * math.cos(a)
    pose = body((sx, sy), (hx, hy), knee=(hx + 140.0, hy + 5.0), extra_visible=5)
    h = 160.0
    w = aspect * h
    if at_edge and side == "left":
        x1 = 0.0
    elif at_edge:
        x1 = FRAME_W - w
    else:
        x1 = 1200.0
    return pose, (x1, sy - 60.0, x1 + w, sy - 60.0 + h)


def scenario(torso_deg, hip_drop, aspect, at_edge, side="left", seconds=4.5):
    """Upright for 1 s, a 0.7 s transition (as measured), then down for `seconds`."""
    x_shift = (FRAME_W - 700.0) if side == "right" and at_edge else 0.0
    up_pose, up_box = upright_seated(x_shift)
    dn_pose, dn_box = down(torso_deg, hip_drop, aspect, at_edge, side, x_shift)
    frames = [(round(i * DT, 3), "T1", up_pose[0], up_pose[1], up_box) for i in range(11)]
    t0 = 1.0 + 0.7
    frames += [(round(t0 + i * DT, 3), "T1", dn_pose[0], dn_pose[1], dn_box) for i in range(int(seconds / DT) + 1)]
    return frames


FALSE_0829 = dict(torso_deg=81.1, hip_drop=-0.74, aspect=1.38, at_edge=True)
FALSE_1027 = dict(torso_deg=68.2, hip_drop=-0.36, aspect=1.155, at_edge=True)
GENUINE_1811 = dict(torso_deg=77.5, hip_drop=0.61, aspect=2.0, at_edge=False)


class Fixtures(unittest.TestCase):
    def test_00_fixtures_measure_what_the_replay_measured(self):
        for case in (FALSE_0829, FALSE_1027, GENUINE_1811):
            pol = P.FallPosePolicy()
            m = None
            for t, tr, k, c, bb in scenario(**case):
                r = pol.observe("camera_02", tr, k, c, bb, observed_at=t, frame_width=FRAME_W, frame_height=1944)
                if t > 1.0 and m is None:
                    m = r.measurements          # the first down sample
            self.assertAlmostEqual(m["torso_angle"], case["torso_deg"], delta=0.5)
            self.assertAlmostEqual(m["hip_drop_ratio"], case["hip_drop"], delta=0.02)
            self.assertAlmostEqual(m["body_aspect_ratio"], case["aspect"], delta=0.01)


class EdgeLeansAreNotFalls(unittest.TestCase):
    def test_01_measured_false_falls_raise_nothing(self):
        for name, case in (("08:29", FALSE_0829), ("10:27", FALSE_1027)):
            _, events, last = run(P, scenario(**case), camera="camera_02")
            self.assertEqual(events, [], name)
            self.assertIn("frame edge", last["T1"].reason, name)

    @needs_baseline
    def test_01_before_production_policy_raises_both(self):
        for name, case in (("08:29", FALSE_0829), ("10:27", FALSE_1027)):
            _, events, _ = run(B, scenario(**case), camera="camera_02")
            self.assertEqual(len(events), 1, f"{name}: the fixture no longer reproduces the live false fall")

    def test_02_right_edge_is_treated_the_same(self):
        _, events, last = run(P, scenario(**dict(FALSE_0829, side="right")), camera="camera_02")
        self.assertEqual(events, [])
        self.assertIn("frame edge", last["T1"].reason)


class GenuineFallsStillFire(unittest.TestCase):
    def test_03_genuine_1811_numbers_fire_once(self):
        _, events, _ = run(P, scenario(**GENUINE_1811), camera="camera_02")
        self.assertEqual(len(events), 1)

    def test_04_fall_at_the_edge_with_the_hips_coming_down_fires(self):
        _, events, _ = run(P, scenario(**dict(GENUINE_1811, at_edge=True)), camera="camera_02")
        self.assertEqual(len(events), 1)

    def test_05_edge_fall_with_hips_level_fires(self):
        _, events, _ = run(P, scenario(**dict(FALSE_1027, hip_drop=0.0)), camera="camera_02")
        self.assertEqual(len(events), 1)


class NarrowScope(unittest.TestCase):
    @needs_baseline
    def test_06_away_from_the_edge_nothing_changes(self):
        for case in (FALSE_0829, FALSE_1027):
            c = dict(case, at_edge=False)
            _, new, _ = run(P, scenario(**c), camera="camera_02")
            _, old, _ = run(B, scenario(**c), camera="camera_02")
            self.assertEqual(len(new), len(old))

    def test_07_threshold_boundary(self):
        _, at, _ = run(P, scenario(**dict(FALSE_1027, hip_drop=-0.18)), camera="camera_02")
        _, past, _ = run(P, scenario(**dict(FALSE_1027, hip_drop=-0.22)), camera="camera_02")
        self.assertEqual(len(at), 1)
        self.assertEqual(past, [])

    def test_08_zero_disables_the_rule(self):
        old = P.EDGE_HIP_RISE
        try:
            P.EDGE_HIP_RISE = 0.0
            _, events, _ = run(P, scenario(**FALSE_0829), camera="camera_02")
            self.assertEqual(len(events), 1)
        finally:
            P.EDGE_HIP_RISE = old

    def test_09_unknown_frame_width_leaves_the_rule_off(self):
        ev = {"hip_drop_ratio": -0.9}
        self.assertFalse(P.seated_lean_at_edge((0, 0, 100, 100), None, ev))
        self.assertTrue(P.seated_lean_at_edge((0, 0, 100, 100), FRAME_W, ev))
        self.assertFalse(P.seated_lean_at_edge((0, 0, 100, 100), FRAME_W, {"hip_drop_ratio": None}))

    def test_10_event_metadata_names_the_revision(self):
        _, events, _ = run(P, scenario(**GENUINE_1811), camera="camera_02")
        md = events[0][2].metadata()
        text = repr(md)
        self.assertIn("zayed-edge-hip-rise-2026-11-21", text)


class AuditTrail(unittest.TestCase):
    """A rejected edge lean is recorded (log line + counters) and creates no event - nothing reaches the alarm path."""

    def run_logged(self, case, camera="camera_02"):
        import contextlib, io
        pol = P.FallPosePolicy(); buf = io.StringIO(); events = []
        with contextlib.redirect_stdout(buf):
            for t, tr, k, c, bb in scenario(**case):
                r = pol.observe(camera, tr, k, c, bb, observed_at=t, frame_width=FRAME_W, frame_height=1944)
                if r.event is not None:
                    events.append(r.event)
        return pol, buf.getvalue(), events

    def test_11_edge_lean_is_logged_once_per_episode_and_creates_no_event(self):
        for case in (FALSE_0829, FALSE_1027, dict(FALSE_0829, side="right")):
            pol, log, events = self.run_logged(case)
            self.assertEqual(events, [])
            lines = [line for line in log.splitlines() if "candidate REJECTED" in line]
            self.assertEqual(len(lines), 1, log)
            for field in ("no event, no alarm", "camera=camera_02", "track=T1", "rule=" + P.POLICY_REVISION,
                          "reason=seated_lean_at_frame_edge", "hip_rise="):
                self.assertIn(field, lines[0])
            st = pol.stats()
            self.assertEqual(st["fall_pose_edge_lean_episodes"], 1)
            self.assertGreater(st["fall_pose_edge_lean_rejected"], 10)

    def test_12_a_genuine_fall_logs_no_rejection(self):
        pol, log, events = self.run_logged(GENUINE_1811)
        self.assertEqual(len(events), 1)
        self.assertNotIn("candidate REJECTED", log)
        self.assertEqual(pol.stats()["fall_pose_edge_lean_episodes"], 0)


if __name__ == "__main__":
    unittest.main()
