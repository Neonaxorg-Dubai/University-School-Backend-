"""Fight class B, one-sided assault (22 Nov closure, ops/cctv_false_alarm_closure_2026-11-22/fight/).

The strike sequences are REAL: every close pair the production engines evaluated in the 21 Nov GPU replays
(one skeleton per person), for the staged 30 Sep assault and the four false fight alarms, three phases each
(tests/fixtures/fight/strike_rows_1121.json). They are replayed through the real FightAdapter._process with the
logic's detect_fights() answering exactly what it answered on the GPU, so the class-A and class-B decisions,
windows, bursts and cooldowns are the production code's.
"""
# The change under test is OFF by default in production (ZAYED 2026-11-30); these tests exercise it switched ON.
import os as _os
_os.environ.setdefault("POSE_ADAPTER_ONE_TO_ONE", "1")
_os.environ.setdefault("FIGHT_ASSAULT_MIN_STRIKES", "8")

import json
import os
import sys
import unittest
from collections import defaultdict

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import fight_adapter as F          # noqa: E402
import fight_fall_prototype as L   # noqa: E402

FIX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fixtures", "fight", "strike_rows_1121.json")
CLIPS = json.load(open(FIX))["clips"]


class _Pose:
    available = True

    def __init__(self):
        self.people = []

    def infer(self, frame, tracks, camera_id=None, frame_id=None):
        return self.people


class _Logic:
    """The real module, except detect_fights() returns the logged rows of the current frame."""
    FIGHT_MIN_STRIKES_EACH = L.FIGHT_MIN_STRIKES_EACH

    def __init__(self):
        self.rows = []

    def limb_velocities(self, *a, **k):
        return {}

    def detect_fights(self, people, limb_vel):
        return [(a, b, None, None, bool(ah), bool(bh)) for a, b, ah, bh in self.rows]


def replay(rows):
    pose, logic = _Pose(), _Logic()
    ad = F.FightAdapter(enabled=False, pose=pose, logic=logic)
    by_t = defaultdict(list)
    for t, a, b, ah, bh in rows:
        by_t[t].append((a, b, ah, bh))
    events = []
    for t in sorted(by_t):
        logic.rows = by_t[t]
        ids = {x for r in by_t[t] for x in r[:2]}
        pose.people = [(i, None, None, (0, 0, 10, 10)) for i in ids] + [("_pad", None, None, (0, 0, 1, 1))]
        ad._process({"camera_id": "camera_02", "timestamp": 1000.0 + t, "frame_id": int(round((60 + t) * 30)),
                     "frame": None, "tracks": [], "frame_width": 2592, "frame_height": 1944})
        while not ad._results.empty():
            events.append(ad._results.get())
    return events


class AssaultOnRealStrikeSequences(unittest.TestCase):
    def test_the_staged_one_sided_assault_is_reported_in_every_phase(self):
        for p in (0, 1, 2):
            ev = replay(CLIPS[f"staged_fight_p{p}"]["rows"])
            self.assertEqual(len(ev), 1, p)
            m = ev[0].metadata()
            self.assertEqual(m["fight_class"], "one_sided_assault")
            self.assertFalse(m["mutual"])
            self.assertGreaterEqual(m["strikes_a"], F.FIGHT_ASSAULT_MIN_STRIKES)
            self.assertGreaterEqual(m["bursts"], F.FIGHT_ASSAULT_MIN_BURSTS)
            self.assertEqual(m["rule_revision"], F.FIGHT_RULE_REVISION)

    def test_no_known_false_fight_is_reported(self):
        for name in ("today_1048", "fight_1335", "fight_1331", "fight_1140"):
            for p in (0, 1, 2):
                self.assertEqual(replay(CLIPS[f"{name}_p{p}"]["rows"]), [], f"{name} p{p}")

    def test_switched_off_the_staged_assault_is_missed_as_today(self):
        old = F.FIGHT_ASSAULT_MIN_STRIKES
        F.FIGHT_ASSAULT_MIN_STRIKES = 0
        try:
            for p in (0, 1, 2):
                self.assertEqual(replay(CLIPS[f"staged_fight_p{p}"]["rows"]), [], p)
        finally:
            F.FIGHT_ASSAULT_MIN_STRIKES = old


class ClassesAndCooldown(unittest.TestCase):
    def test_mutual_strikes_still_raise_class_a(self):
        rows = [(round(0.1 * i, 1), "A", "B", 1, 1) for i in range(3)]
        ev = replay(rows)
        self.assertEqual(len(ev), 1)
        self.assertEqual(ev[0].metadata()["fight_class"], "mutual")
        self.assertTrue(ev[0].metadata()["mutual"])

    def test_one_burst_of_strikes_is_not_an_assault(self):
        rows = [(round(0.1 * i, 1), "A", "B", 1, 0) for i in range(12)]      # 12 strike frames, one burst
        self.assertEqual(replay(rows), [])

    def test_repeated_bursts_on_one_victim_are_an_assault(self):
        rows = [(round(b * 1.5 + 0.1 * i, 2), "A", "B", 1, 0) for b in range(4) for i in range(3)]
        ev = replay(rows)
        self.assertEqual(len(ev), 1)
        self.assertEqual((ev[0].track_a, ev[0].track_b), ("A", "B"))     # attacker first

    def test_strikes_spread_over_more_than_the_window_do_not_add_up(self):
        rows = [(round(b * 6.0, 1), "A", "B", 1, 0) for b in range(10)]       # one strike every 6 s
        self.assertEqual(replay(rows), [])

    def test_one_pair_raises_once_per_cooldown(self):
        rows = [(round(b * 1.5 + 0.1 * i, 2), "A", "B", 1, 0) for b in range(12) for i in range(3)]
        self.assertEqual(len(replay(rows)), 1)

    def test_strike_histories_are_dropped_once_outside_the_window(self):
        pose, logic = _Pose(), _Logic()
        ad = F.FightAdapter(enabled=False, pose=pose, logic=logic)

        def frame(t, rows):
            logic.rows = rows
            pose.people = [(i, None, None, (0, 0, 10, 10)) for i in ("A", "B", "C", "D")]
            ad._process({"camera_id": "camera_02", "timestamp": 1000.0 + t, "frame_id": int(round((60 + t) * 30)),
                         "frame": None, "tracks": [], "frame_width": 2592, "frame_height": 1944})
        frame(0.0, [("A", "B", 1, 0)])
        self.assertIn(("A", "B"), ad._assault["camera_02"])
        frame(5.0, [("C", "D", 0, 0)])                                    # A->B still inside the 10 s window
        self.assertIn(("A", "B"), ad._assault["camera_02"])
        self.assertNotIn(("C", "D"), ad._assault["camera_02"])           # no strike: nothing kept
        frame(10.5, [("C", "D", 0, 0)])                                   # A->B's only strike is now outside
        self.assertEqual(dict(ad._assault["camera_02"]), {})

    def test_the_clock_going_backwards_starts_the_history_over(self):
        ad = F.FightAdapter(enabled=False, pose=_Pose(), logic=_Logic())
        times = ad._assault["c"][("A", "B")]
        times.extend([100.0, 101.0])
        self.assertEqual(F.assault_evidence(times, 50.0), (0, 0))


if __name__ == "__main__":
    unittest.main(verbosity=2)
