"""Fixed fittings and night ghosts never alert as unattended objects (ZAYED 2026-11-14).

    python -m pytest tests/unit/test_unattended_fixtures_and_ghosts.py

WHY. After the empty-room rule (2026-11-13) every "Unattended Object" alarm C102 still raised was a
part of the room: a floor outlet cover on camera_02, called "laptop" at 0.25-0.37 under the night IR
after the room had been empty for hours and detected for 9 s of 60-313 s, and a fitting on the
teacher's desk on camera_03, "laptop" at 0.25-0.32, 12 alarms on 3 days. Real bags and phones were
detected at 0.25-0.39 too, so a confidence floor is not the fix. These pin the three rules - seen
while empty, arrival, fixtures - and that real objects left behind still alert.
"""
import json
import os
import tempfile
import unittest

import helpers  # noqa: F401

import abandoned as A
from test_unattended_episodes import CAM, CAM2, FAR_PERSON, Obj, Scene

LAPTOP = dict(class_id=63, class_name="laptop")
OUTLET = [1189, 1222, 1335, 1329]                  # camera_02's floor outlet cover, as detected
DESK = [1500, 900, 1640, 980]                       # a student's desk spot, nowhere near the fixture
PANEL = [1700, 1730, 1920, 1935]                    # camera_01's teacher-desk control panel ("always")


def thing(box=DESK, conf=0.6, every=1, **kw):
    """Objects for Scene.run: this box on one frame in `every` (10 fps)."""
    kind = dict(LAPTOP, **kw)
    return lambda e: [Obj("O-1", box, confidence=conf, **kind)] if int(round(e * 10)) % every == 0 else []


def class_then_empty(objects, class_seconds=300, empty_seconds=200):
    """A class in session (someone in view, nobody near the object), then everyone leaves."""
    s = Scene().run(class_seconds, objects=objects, persons=lambda t: [FAR_PERSON])
    left_at = s.t
    s.run(empty_seconds, objects=objects)
    return s, left_at


class Base(unittest.TestCase):
    def setUp(self):
        self.saved = (A.REQUIRE_EMPTY_VIEW, A.FIXTURES)
        A.REQUIRE_EMPTY_VIEW = True
        A.FIXTURES = {CAM: [list(map(float, OUTLET))]}

    def tearDown(self):
        A.REQUIRE_EMPTY_VIEW, A.FIXTURES = self.saved

    def held(self, s):
        return [ep["held"] for ep in s.det.episodes() if ep["held"]]


# ------------------------------------------------------------------------------- real objects still alert
class RealObjectsStillAlertTests(Base):
    def test_a_laptop_left_by_the_class_alerts_once_the_room_is_empty(self):
        s, left_at = class_then_empty(thing())
        self.assertEqual(len(s.alerts), 1)
        meta = s.alerts[0][3]
        self.assertLess(s.alerts[0][0] - left_at, A.EMPTY_VIEW_SECONDS + 1.0, "no extra delay")
        self.assertAlmostEqual(meta["peak_confidence"], 0.6, places=3)
        self.assertGreaterEqual(meta["observed_while_empty_seconds"], A.EMPTY_VIEW_SECONDS - 1.0)

    def test_a_steadily_seen_low_confidence_bag_still_alerts(self):
        """Real bags scored 0.25-0.39 on 2026-11-11/12: confidence alone must not hold them."""
        s, _ = class_then_empty(thing(conf=0.28, class_id=24, class_name="backpack"))
        self.assertEqual(len(s.alerts), 1)

    def test_a_bag_with_detector_dropouts_still_alerts(self):
        """CAM-R25 (2026-09-15): a still backpack missed for seconds at a time - seen half the time."""
        s, _ = class_then_empty(thing(conf=0.3, every=2, class_id=24, class_name="backpack"))
        self.assertEqual(len(s.alerts), 1)

    def test_an_object_revealed_when_the_last_person_leaves_still_alerts(self):
        """First seen 30 s into the empty room - e.g. it was behind its owner - is inside the grace."""
        s = Scene().run(300, persons=lambda t: [FAR_PERSON])
        s.run(30)
        s.run(200, objects=thing())
        self.assertEqual(len(s.alerts), 1)

    def test_a_real_laptop_put_on_a_fixture_alerts(self):
        s, _ = class_then_empty(thing(box=OUTLET, conf=0.7))
        self.assertEqual(len(s.alerts), 1, "the detector is sure: something real is on the fitting")


# ------------------------------------------------------------------------------- the night ghost
class ArrivalTests(Base):
    def test_an_object_that_appears_in_a_long_empty_room_never_alerts(self):
        """camera_02, 2026-11-13 21:55/22:12 Dubai: the outlet cover 'appears' when the IR comes on,
        the room having been empty for 3.8-4.1 h. Nobody was there to leave anything."""
        s = Scene().run(A.ARRIVAL_GRACE_SECONDS + 600)                       # empty, nothing seen
        s.run(900, objects=thing(box=[600, 1400, 760, 1500], conf=0.45))      # not a listed fixture
        self.assertEqual(s.alerts, [])
        self.assertEqual(self.held(s), [A.HELD_ARRIVED_EMPTY])
        self.assertEqual(s.det.held[A.HELD_ARRIVED_EMPTY], 1, "counted once per episode, not per frame")

    def test_the_switch_restores_the_previous_rule(self):
        A.REQUIRE_EMPTY_VIEW = False
        s = Scene().run(A.ARRIVAL_GRACE_SECONDS + 600)
        s.run(60, objects=thing(box=[600, 1400, 760, 1500], conf=0.45))
        self.assertEqual(len(s.alerts), 1)


# ------------------------------------------------------------------------------- flicker
class SeenWhileEmptyTests(Base):
    def test_a_box_detected_one_frame_in_ten_never_alerts(self):
        """camera_02/03: seen 9.0-9.3 s of 57-313 s. The old check only asked for 0.3 x 30 s = 9 s."""
        s, _ = class_then_empty(thing(box=[600, 1400, 760, 1500], conf=0.27, every=10), empty_seconds=400)
        self.assertEqual(s.alerts, [])
        self.assertIn(A.HELD_RARELY_SEEN, self.held(s))

    def test_the_old_rule_would_have_alerted_on_it(self):
        """Pins what changed: without the empty-room rules the same flicker alerts."""
        A.REQUIRE_EMPTY_VIEW = False
        s, _ = class_then_empty(thing(box=[600, 1400, 760, 1500], conf=0.27, every=10), empty_seconds=400)
        self.assertEqual(len(s.alerts), 1)

    def test_people_returning_restart_the_count(self):
        """Detected time is counted per empty run: a run that ends does not lend its time to the next."""
        s, _ = class_then_empty(thing(), empty_seconds=40)                    # not yet empty long enough
        s.run(5, objects=thing(), persons=lambda t: [FAR_PERSON])               # someone looks in
        s.run(A.EMPTY_VIEW_SECONDS + 5, objects=thing(every=10))               # now it flickers
        self.assertEqual(s.alerts, [])


# ------------------------------------------------------------------------------- fixed fittings
class FixtureTests(Base):
    def test_a_fixture_seen_steadily_after_class_never_alerts(self):
        """camera_03, 2026-11-13 15:41 Dubai: the desk fitting first seen as the class left (so the
        arrival rule passes) and seen steadily (so does seen-while-empty) - only the fixture rule holds it."""
        s = Scene().run(300, persons=lambda t: [FAR_PERSON])
        s.run(400, objects=thing(box=OUTLET, conf=0.28))
        self.assertEqual(s.alerts, [])
        self.assertEqual(self.held(s), [A.HELD_FIXTURE])

    def test_a_fixture_holds_with_the_empty_room_rule_switched_off(self):
        A.REQUIRE_EMPTY_VIEW = False
        s = Scene().run(120, objects=thing(box=OUTLET, conf=0.3))
        self.assertEqual(s.alerts, [])

    def test_a_slightly_different_box_on_the_fixture_is_still_the_fixture(self):
        s, _ = class_then_empty(thing(box=[1175, 1230, 1330, 1335], conf=0.3))
        self.assertEqual(s.alerts, [])

    def test_fixtures_are_per_camera(self):
        s = Scene(cameras=(CAM, CAM2))
        s.run(300, objects=lambda e: [Obj("O-9", OUTLET, confidence=0.3, camera_id=CAM2, **LAPTOP)],
              persons=lambda t: [FAR_PERSON], camera=CAM2)
        s.run(200, objects=lambda e: [Obj("O-9", OUTLET, confidence=0.3, camera_id=CAM2, **LAPTOP)], camera=CAM2)
        self.assertEqual(len(s.alerts), 1, "the box is a fixture of camera_01 only")


# ------------------------------------------------------------------------------- "always" fixtures
class AlwaysFixtureTests(Base):
    """camera_01, 20-30 Nov 2026: the desk control panel is 'laptop' at 0.53-0.91 - 21 alerts. ZAYED 2026-11-30."""
    def setUp(self):
        super().setUp()
        A.FIXTURES = {CAM: [list(map(float, OUTLET)), list(map(float, PANEL)) + [True]]}

    def test_the_panel_never_alerts_however_sure_the_detector_is(self):
        for box in ([1736, 1732, 1919, 1933], [1707, 1732, 1840, 1933], [1699, 1730, 1890, 1931]):
            s, _ = class_then_empty(thing(box=box, conf=0.91))
            self.assertEqual(s.alerts, [], box)
            self.assertEqual(self.held(s), [A.HELD_FIXTURE])

    def test_a_laptop_beside_or_over_the_panel_still_alerts(self):
        for box in ([1450, 1650, 1800, 1944], [1600, 1650, 2000, 1944]):     # IoU 0.16 / 0.38 < 0.5
            s, _ = class_then_empty(thing(box=box, conf=0.8))
            self.assertEqual(len(s.alerts), 1, box)

    def test_an_ordinary_fixture_keeps_its_confidence_floor(self):
        s, _ = class_then_empty(thing(box=OUTLET, conf=0.7))
        self.assertEqual(len(s.alerts), 1)

    def test_always_is_per_camera(self):
        s = Scene(cameras=(CAM, CAM2))
        obj = lambda e: [Obj("O-9", PANEL, confidence=0.9, camera_id=CAM2, **LAPTOP)]
        s.run(300, objects=obj, persons=lambda t: [FAR_PERSON], camera=CAM2)
        s.run(200, objects=obj, camera=CAM2)
        self.assertEqual(len(s.alerts), 1)


# ------------------------------------------------------------------------------- the fixtures file
class FixturesFileTests(unittest.TestCase):
    def write(self, content):
        fd, path = tempfile.mkstemp(suffix=".json")
        with os.fdopen(fd, "w") as fh:
            fh.write(content if isinstance(content, str) else json.dumps(content))
        self.addCleanup(os.remove, path)
        return path

    def test_the_shipped_file_lists_the_three_c102_fittings(self):
        shipped = A.load_fixtures(os.path.join(os.path.dirname(A.__file__), "unattended_fixtures.json"))
        self.assertEqual(shipped, {"camera_01": [[1700.0, 1730.0, 1920.0, 1935.0, True]],
                                   "camera_02": [[1189.0, 1222.0, 1335.0, 1329.0]],
                                   "camera_03": [[263.0, 293.0, 323.0, 329.0]]})

    def test_only_a_literal_true_makes_a_fixture_always(self):
        path = self.write({"cameras": {"camera_01": [{"bbox": [0, 0, 5, 5], "always": True},
                                                     {"bbox": [0, 0, 6, 6], "always": "yes"},
                                                     {"bbox": [0, 0, 7, 7]}]}})
        got = A.load_fixtures(path)["camera_01"]
        self.assertEqual([A.fixture_always(b) for b in got], [True, False, False])

    def test_a_missing_file_means_no_fixtures(self):
        self.assertEqual(A.load_fixtures("/nonexistent/fixtures.json"), {})

    def test_a_malformed_file_is_refused_not_guessed(self):
        logs = []
        self.assertEqual(A.load_fixtures(self.write("{not json"), log=logs.append), {})
        self.assertEqual(A.load_fixtures(self.write("[1, 2]"), log=logs.append), {})
        self.assertEqual(len(logs), 2)

    def test_a_bad_entry_is_refused_and_the_rest_kept(self):
        logs = []
        path = self.write({"cameras": {"camera_01": [{"bbox": [10, 10, 50, 50]}, {"bbox": [50, 50, 10, 10]},
                                                     {"bbox": "x"}, [1, 2, 3]],
                                       "camera_02": [[0, 0, 5, 5]]}})
        self.assertEqual(A.load_fixtures(path, log=logs.append),
                         {"camera_01": [[10.0, 10.0, 50.0, 50.0]], "camera_02": [[0.0, 0.0, 5.0, 5.0]]})
        self.assertEqual(len(logs), 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
