"""Fight false alarms of 19 Nov 2026 (ops/false_alerts_2026-11-19).

    python -m pytest tests/unit/test_fight_crowd_duplicates.py -q

1. One skeleton per track (pose_runtime, POSE_ADAPTER_ONE_TO_ONE): two tracks on one student held the same
   skeleton, so her own hand movement counted as each "hitting" the other (13:35 camera_03).
(Part 2 of 1f40a89, torso-relative limb speed, is deliberately NOT ported: it cut genuine strike evidence 15-20 %.)
"""
# The change under test is OFF by default in production (ZAYED 2026-11-30); these tests exercise it switched ON.
import os as _os
_os.environ.setdefault("POSE_ADAPTER_ONE_TO_ONE", "1")

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import fight_adapter as F          # noqa: E402
import fight_fall_prototype as L   # noqa: E402
import pose_runtime as R           # noqa: E402


class _Arr:
    def __init__(self, a):
        self.a = np.asarray(a, dtype=float)

    def cpu(self):
        return self

    def numpy(self):
        return self.a

    def __len__(self):
        return len(self.a)


class _Res:
    def __init__(self, boxes, kxy):
        self.boxes = type("B", (), {"xyxy": _Arr(boxes)})()
        self.boxes.__len__ = lambda: len(boxes)
        self.keypoints = type("K", (), {"xy": _Arr(kxy), "conf": _Arr(np.full((len(kxy), 17), 0.9))})()


class _Boxes(list):
    pass


class FakeModel:
    def __init__(self, boxes):
        self.boxes = boxes

    def predict(self, frame, **kw):
        kxy = [[(b[0] + i, b[1] + i) for i in range(17)] for b in self.boxes]
        res = _Res(self.boxes, kxy)
        res.boxes = type("B", (), {"xyxy": _Arr(self.boxes), "__len__": lambda s: len(self.boxes)})()
        return [res]


def runtime(boxes):
    rt = R.PoseRuntime(model_factory=lambda: FakeModel(boxes))
    rt.acquire()
    return rt


class OneSkeletonPerTrack(unittest.TestCase):

    def test_two_tracks_on_one_person_do_not_share_her_skeleton(self):
        # 13:35: two tracks on one student (box IoU 0.78) and one skeleton.
        rt = runtime([(100, 100, 200, 300)])
        people = rt.infer(None, [("T1", (100, 100, 200, 300)), ("T2", (105, 110, 205, 300))])
        self.assertEqual([p[0] for p in people], ["T1"])

    def test_the_better_matching_track_gets_the_skeleton(self):
        rt = runtime([(100, 100, 200, 300)])
        people = rt.infer(None, [("T2", (120, 140, 220, 330)), ("T1", (101, 101, 200, 300))])
        self.assertEqual([p[0] for p in people], ["T1"])

    def test_two_people_keep_their_own_skeletons(self):
        rt = runtime([(100, 100, 200, 300), (180, 100, 280, 300)])
        people = rt.infer(None, [("A", (100, 100, 200, 300)), ("B", (180, 100, 280, 300))])
        self.assertEqual({p[0]: tuple(p[1][0]) for p in people}, {"A": (100.0, 100.0), "B": (180.0, 100.0)})

    def test_the_old_behaviour_is_available(self):
        old = R.POSE_ONE_TO_ONE
        R.POSE_ONE_TO_ONE = False
        try:
            rt = runtime([(100, 100, 200, 300)])
            people = rt.infer(None, [("T1", (100, 100, 200, 300)), ("T2", (105, 110, 205, 300))])
            self.assertEqual([p[0] for p in people], ["T1", "T2"])
        finally:
            R.POSE_ONE_TO_ONE = old



class OwnershipUnderCrossingAndOcclusion(unittest.TestCase):
    """22 Nov closure: assignment stays with the right person when two people cross, and a missing keypoint
    cannot produce a limb speed (so it cannot produce a strike)."""

    def test_two_people_crossing_keep_their_own_skeletons(self):
        # A walks right, B walks left; at every step each track's own skeleton is the better IoU match.
        for step in range(0, 81, 10):
            a = (100 + step, 100, 200 + step, 300); b = (180 - step, 100, 280 - step, 300)
            rt = runtime([a, b])
            people = rt.infer(None, [("A", a), ("B", b)])
            got = {p[0]: tuple(p[1][0]) for p in people}
            self.assertEqual(got.get("A"), (float(a[0]), float(a[1])), step)
            if step != 40:                       # at full overlap (identical boxes) only one track can own it
                self.assertEqual(got.get("B"), (float(b[0]), float(b[1])), step)
            self.assertLessEqual(len(people), 2)
            if step != 40:                       # identical boxes give byte-identical fake skeletons
                self.assertEqual(len({tuple(map(tuple, p[1])) for p in people}), len(people), "a skeleton was shared")

    def test_a_missing_keypoint_gives_no_limb_speed(self):
        k = np.array([(100.0, 100.0 + 10 * i) for i in range(17)]); c = np.full(17, 0.9)
        k2 = k.copy(); k2[10, 0] += 80.0                         # the right wrist "jumps" 80 px ...
        c2 = c.copy(); c2[10] = 0.1                              # ... but is not confidently seen
        vel = L.limb_velocities(k, c, k2, c2, (80, 90, 140, 290), 10.0)
        self.assertNotIn(10, vel)
        c2[10] = 0.9
        self.assertIn(10, L.limb_velocities(k, c, k2, c2, (80, 90, 140, 290), 10.0))


if __name__ == "__main__":
    unittest.main(verbosity=2)
