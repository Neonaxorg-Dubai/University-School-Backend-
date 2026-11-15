"""Unattended objects alert once NOBODY is in the whole classroom, for the time set on the camera
page (ZAYED 2026-11-15, owner decision).

    python -m pytest tests/unit/test_unattended_classroom_empty.py

WHY. "Empty" used to mean one camera's view. C102 is watched by three cameras: a student sitting in
camera_02's corner leaves camera_01's view empty, and an object on camera_01 could alert while the
class was still in the room. Now every camera placed in the classroom must see nobody, for the
seconds set under the Abandoned Object switch (unattended.alert_after_seconds in /api/ai/cameras/).
A camera of the room that is offline or does not look for people means the room cannot be called
empty, and its objects are held rather than alerted on a guess.
"""
import os
import sys
import unittest

import helpers  # noqa: F401

import abandoned as A
from test_unattended_episodes import CAM, CAM2, FAR_PERSON, H, Obj, W

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import dashboard  # noqa: E402

CAM3 = "camera_03"
LAPTOP = dict(class_id=63, class_name="laptop")
DESK = [1500, 900, 1640, 980]


def laptop(camera=CAM):
    return [Obj("O-1", DESK, confidence=0.7, camera_id=camera, **LAPTOP)]


class Room:
    """Three cameras of one classroom stepped together at 10 fps on an explicit clock."""

    def __init__(self, rooms=None, alert_after=None, person_cameras=None, features=None):
        cams = (CAM, CAM2, CAM3)
        features = features or {c: {"abandoned_object": True} for c in cams}
        self.det = A.AbandonedObjectDetector(features, dwell_seconds=30.0, log=lambda *_: None)
        self.det.update_config(features,
                               camera_rooms=rooms if rooms is not None else {c: "C102" for c in cams},
                               person_cameras=person_cameras, alert_after=alert_after)
        self.t, self.alerts = 1000.0, []

    def run(self, seconds, people=(), objects=None, silent=()):
        """people: cameras that see someone; objects: {camera: [Obj]}; silent: cameras sending no frames."""
        objects = objects if objects is not None else {CAM: laptop()}
        for _ in range(int(round(seconds * 10))):
            self.t += 0.1
            for cam in (CAM, CAM2, CAM3):
                if cam in silent:
                    continue
                persons = [FAR_PERSON] if cam in people else []
                for obj, meta in self.det.update(cam, objects.get(cam, []), persons, W, H, now=self.t):
                    self.alerts.append((self.t, cam, meta))
        return self

    def held(self):
        return [ep["held"] for ep in self.det.episodes() if ep["held"]]


class Base(unittest.TestCase):
    def setUp(self):
        self.saved = (A.REQUIRE_EMPTY_VIEW, A.FIXTURES)
        A.REQUIRE_EMPTY_VIEW, A.FIXTURES = True, {}

    def tearDown(self):
        A.REQUIRE_EMPTY_VIEW, A.FIXTURES = self.saved


class ClassroomEmptyTests(Base):
    def test_someone_on_another_camera_of_the_classroom_holds_the_alert(self):
        r = Room().run(300, people={CAM, CAM2}).run(600, people={CAM2})
        self.assertEqual(r.alerts, [], "camera_01 sees nobody, but a student is still in camera_02's corner")

    def test_it_alerts_once_every_camera_of_the_classroom_is_empty(self):
        r = Room().run(300, people={CAM, CAM2}).run(120, people={CAM2})
        left = r.t
        r.run(A.EMPTY_VIEW_SECONDS + 10)
        self.assertEqual(len(r.alerts), 1)
        t, cam, meta = r.alerts[0]
        self.assertEqual(cam, CAM)
        self.assertGreaterEqual(t - left, A.EMPTY_VIEW_SECONDS - 0.2)
        self.assertLess(t - left, A.EMPTY_VIEW_SECONDS + 1.0)
        self.assertEqual(meta["classroom_id"], "C102")

    def test_a_camera_with_the_switch_off_still_counts_people(self):
        features = {CAM: {"abandoned_object": True}, CAM2: {}, CAM3: {}}
        r = Room(features=features).run(300, people={CAM2}).run(300, people={CAM2})
        self.assertEqual(r.alerts, [], "camera_02 is not armed for objects but still sees the student")

    def test_another_classroom_does_not_count(self):
        rooms = {CAM: "C102", CAM2: "C102", CAM3: "C103"}
        r = Room(rooms=rooms).run(300, people={CAM, CAM3}).run(A.EMPTY_VIEW_SECONDS + 40, people={CAM3})
        self.assertEqual(len(r.alerts), 1, "someone in C103 does not make C102 occupied")

    def test_a_camera_in_no_classroom_is_a_room_of_its_own(self):
        r = Room(rooms={}).run(300, people={CAM, CAM2}).run(A.EMPTY_VIEW_SECONDS + 40, people={CAM2})
        self.assertEqual(len(r.alerts), 1, "the 2026-11-13 per-camera rule")


class CannotTellTests(Base):
    def test_an_offline_camera_of_the_classroom_holds_the_alert(self):
        r = Room().run(300, people={CAM}).run(600, silent={CAM3})
        self.assertEqual(r.alerts, [])
        self.assertEqual(r.held(), [A.HELD_ROOM_UNWATCHED])
        self.assertEqual(r.det.held[A.HELD_ROOM_UNWATCHED], 1, "logged once per episode, not per frame")

    def test_it_alerts_once_the_camera_is_back_and_the_room_is_empty(self):
        r = Room().run(300, people={CAM}).run(120, silent={CAM3}).run(A.EMPTY_VIEW_SECONDS + 10)
        self.assertEqual(len(r.alerts), 1)

    def test_a_camera_that_does_not_detect_people_holds_the_alert(self):
        r = Room(person_cameras=[CAM, CAM2]).run(300, people={CAM}).run(600)
        self.assertEqual(r.alerts, [])
        self.assertEqual(r.held(), [A.HELD_ROOM_UNWATCHED])


class AlertTimeTests(Base):
    def test_the_time_set_on_the_camera_page_is_used(self):
        r = Room(alert_after={CAM: 300}).run(300, people={CAM}).run(290)
        self.assertEqual(r.alerts, [], "not before 300 s of empty classroom")
        r.run(20)
        self.assertEqual(len(r.alerts), 1)
        self.assertEqual(r.alerts[0][2]["alert_after_seconds"], 300.0)
        self.assertGreaterEqual(r.alerts[0][2]["empty_view_seconds"], 300.0 - 0.2)

    def test_a_short_time_also_shortens_the_dwell(self):
        r = Room(alert_after={CAM: 15}).run(300, people={CAM})
        left = r.t
        r.run(40)
        self.assertEqual(len(r.alerts), 1)
        self.assertLess(r.alerts[0][0] - left, 15 + A.GRACE_SECONDS + 1.0, "the 30 s dwell must not override 15 s")

    def test_each_camera_has_its_own_time(self):
        r = Room(alert_after={CAM: 30, CAM2: 200})
        objects = {CAM: laptop(CAM), CAM2: [Obj("O-2", DESK, confidence=0.7, camera_id=CAM2, **LAPTOP)]}
        r.run(300, people={CAM}, objects=objects).run(100, objects=objects)
        self.assertEqual([cam for _t, cam, _m in r.alerts], [CAM])
        r.run(120, objects=objects)
        self.assertEqual([cam for _t, cam, _m in r.alerts], [CAM, CAM2])

    def test_without_a_time_the_default_applies(self):
        det = A.AbandonedObjectDetector({CAM: {"abandoned_object": True}})
        self.assertEqual(det.alert_after_seconds(CAM), A.EMPTY_VIEW_SECONDS)
        det.update_config({CAM: {"abandoned_object": True}}, alert_after={CAM: None})
        self.assertEqual(det.alert_after_seconds(CAM), A.EMPTY_VIEW_SECONDS)

    def test_a_features_only_refresh_keeps_the_classroom_settings(self):
        r = Room(alert_after={CAM: 300})
        r.det.update_config({c: {"abandoned_object": True} for c in (CAM, CAM2, CAM3)})
        self.assertEqual(r.det.alert_after_seconds(CAM), 300.0)
        self.assertEqual(r.det._rooms[CAM], "C102")


class PayloadTests(unittest.TestCase):
    def entry(self, **extra):
        return dict({"camera_id": CAM, "ai_enabled": True, "stream_url": "rtsp://x/y",
                     "features": {"abandoned_object": True}}, **extra)

    def test_the_dashboard_time_reaches_the_camera_config(self):
        [config] = dashboard._parse({"cameras": [self.entry(unattended={"alert_after_seconds": 300})]})
        self.assertEqual(config.unattended_alert_seconds, 300.0)

    def test_an_older_dashboard_or_a_bad_value_means_the_default(self):
        for extra in ({}, {"unattended": {"alert_after_seconds": 5}}, {"unattended": {"alert_after_seconds": "x"}}):
            [config] = dashboard._parse({"cameras": [self.entry(**extra)]})
            self.assertIsNone(config.unattended_alert_seconds, extra)


if __name__ == "__main__":
    unittest.main(verbosity=2)
