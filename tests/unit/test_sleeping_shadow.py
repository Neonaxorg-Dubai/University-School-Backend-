"""Sleeping SHADOW (log-only) cameras, 2026-11-25: a camera listed in SLEEP_SHADOW_FILE is judged like an armed camera,
but a camera not armed on the dashboard never yields a finding (so never an event, alarm or notification); its decisions
go to shadow_<date>.jsonl. Driven with the real SleepingAdapter on the 19 Nov back-row demo fixture."""
import json
import os
import tempfile
import unittest

import numpy as np

import helpers  # noqa: F401

import sleeping as S
from test_sleeping_face_hidden_fallback import FakeResult, SequencePose, fixture


def results_and_samples(name="back_sleeper_cam01"):
    samples = [s for s in fixture(name)["samples"] if s["skeleton"]]
    results = [FakeResult([s["skeleton"]["box"]], [np.asarray(s["skeleton"]["kpts"])[:, :2]],
                          [np.asarray(s["skeleton"]["kpts"])[:, 2]]) for s in samples]
    return samples, results


class Shadow(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self._saved = S.SHADOW_FILE
        S.SHADOW_FILE = os.path.join(self.dir, "cameras.json")

    def tearDown(self):
        S.SHADOW_FILE = self._saved

    def write_cameras(self, cams):
        with open(S.SHADOW_FILE, "w") as fh:
            json.dump({"cameras": cams}, fh)

    def run_adapter(self, armed=(), wrist_jitter=0.0, frame=None):
        samples, results = results_and_samples()
        if wrist_jitter:                                  # make the hands "active": move both wrists every sample
            for i, r in enumerate(results):
                k = r.keypoints.xy.cpu().numpy()
                k[0, 9:11, 0] += wrist_jitter * (1 if i % 2 else -1)
                k[0, 9:11, 1] += wrist_jitter * (1 if i % 2 else -1)
                r.keypoints.xy = _Arr(k)
                c = r.keypoints.conf.cpu().numpy(); c[0, 9:11] = 0.9; r.keypoints.conf = _Arr(c)
        adapter = S.SleepingAdapter(pose=SequencePose(results), log=lambda *_: None)
        adapter._enabled = frozenset(armed)
        adapter._refresh_shadow(force=True, start=False)
        for i, s in enumerate(samples):
            adapter._process("camera_01", frame, [("P-7", s["skeleton"]["box"])], 1795000000.0 + s["t"], i, 2592, 1944)
        return adapter, adapter.flush()

    def records(self):
        out = []
        for name in os.listdir(self.dir):
            if name.startswith("shadow_"):
                with open(os.path.join(self.dir, name)) as fh:
                    out += [json.loads(line) for line in fh]
        return out

    def test_shadow_only_camera_never_yields_a_finding_but_logs_the_raise(self):
        self.write_cameras(["camera_01"])
        adapter, found = self.run_adapter(armed=())
        self.assertEqual(found, [])
        kinds = [r["kind"] for r in self.records()]
        self.assertEqual(kinds.count("candidate_raise"), 1)
        rec = next(r for r in self.records() if r["kind"] == "candidate_raise")
        self.assertEqual(rec["camera_id"], "camera_01")
        self.assertFalse(rec["armed_live"])
        self.assertEqual(rec["rule_revision"], S.RULE_REVISION)
        self.assertIn("heartbeat", kinds)

    def test_shadow_raise_saves_the_person_crop(self):
        self.write_cameras(["camera_01"])
        self.run_adapter(armed=(), frame=np.full((1944, 2592, 3), 128, np.uint8))
        rec = next(r for r in self.records() if r["kind"] == "candidate_raise")
        path = os.path.join(self.dir, rec["crop"])
        self.assertTrue(os.path.getsize(path) > 0)
        with open(path, "rb") as fh:
            self.assertEqual(fh.read(2), b"\xff\xd8")

    def test_armed_and_shadow_camera_raises_and_logs(self):
        self.write_cameras(["camera_01"])
        _, found = self.run_adapter(armed=("camera_01",))
        self.assertEqual(len(found), 1)
        self.assertEqual([r["kind"] for r in self.records()].count("candidate_raise"), 1)

    def test_no_shadow_file_no_records_and_no_sampling(self):
        adapter = S.SleepingAdapter(pose=SequencePose([]), log=lambda *_: None)
        self.assertEqual(adapter._shadow, frozenset())
        self.assertFalse(adapter.submit("camera_01", None, [object()], 0.0, 0, 2592, 1944))
        self.assertEqual(self.records(), [])

    def test_unarmed_camera_not_in_shadow_is_ignored(self):
        self.write_cameras(["camera_02"])
        _, found = self.run_adapter(armed=())
        self.assertEqual(found, [])
        self.assertEqual([r for r in self.records() if r["kind"] != "heartbeat"], [])

    def test_bad_file_means_shadow_off_never_a_crash(self):
        with open(S.SHADOW_FILE, "w") as fh:
            fh.write("{not json")
        adapter = S.SleepingAdapter(pose=SequencePose([]), log=lambda *_: None)
        self.assertEqual(adapter._shadow, frozenset())

    def test_hands_veto_is_logged_once_per_cooldown(self):
        self.write_cameras(["camera_01"])
        _, found = self.run_adapter(armed=(), wrist_jitter=30.0)
        self.assertEqual(found, [])
        kinds = [r["kind"] for r in self.records()]
        self.assertEqual(kinds.count("candidate_raise"), 0)
        self.assertEqual(kinds.count("hands_veto"), 1)
        rec = next(r for r in self.records() if r["kind"] == "hands_veto")
        self.assertGreaterEqual(rec["hands_share"], S.HANDS_SHARE)


class _Arr:
    def __init__(self, a):
        self._a = a

    def cpu(self):
        return self

    def numpy(self):
        return self._a


if __name__ == "__main__":
    unittest.main()
