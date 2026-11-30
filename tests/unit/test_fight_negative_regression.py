"""Permanent negative fight regression set (22 Nov unified closure brief s10).

Two moments of ordinary activity on camera_02 that the fight rules must NOT report:
  * friendly_touch_1117_1024 - two seated students, one touching her neighbour's arm (17 Nov 10:24 Dubai);
  * cleaning_staff_1116      - two cleaning staff working at the doorway with a bin (16 Nov).
The strike rows are REAL: every close pair the production engines evaluated in the 22 Nov paused-window GPU replay,
one skeleton per person (tests/fixtures/fight/negative_rows_1122.json). Production raised no alarm at either moment;
the branch's class A did, in replay. They are replayed through the real FightAdapter._process as in
test_fight_assault.py.

KNOWN DEFECT, recorded on purpose: class A (2 strikes each within 1.2 s, the unchanged live rule) fires on both.
Those two checks are expectedFailure. When class A is corrected they start passing, unittest reports an
"unexpected success" and the run fails - remove the decorator then, so the set guards the fix.
"""
# The change under test is OFF by default in production (ZAYED 2026-11-30); these tests exercise it switched ON.
import os as _os
_os.environ.setdefault("POSE_ADAPTER_ONE_TO_ONE", "1")
_os.environ.setdefault("FIGHT_ASSAULT_MIN_STRIKES", "8")

import json
import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import fight_fall_prototype as L               # noqa: E402
from test_fight_assault import replay           # noqa: E402

FIX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fixtures", "fight", "negative_rows_1122.json")
SEGMENTS = json.load(open(FIX))["segments"]


def events(name):
    return [e.metadata() for e in replay([tuple(r) for r in SEGMENTS[name]["rows"]])]


class OrdinaryActivityIsNotAFight(unittest.TestCase):
    def test_no_one_sided_assault_in_ordinary_activity(self):
        for name in SEGMENTS:
            self.assertEqual([m for m in events(name) if m["fight_class"] == "one_sided_assault"], [], name)

    @unittest.expectedFailure
    def test_friendly_touch_between_seated_students_is_not_a_fight(self):
        self.assertEqual(events("friendly_touch_1117_1024"), [])

    @unittest.expectedFailure
    def test_cleaning_staff_working_together_is_not_a_fight(self):
        self.assertEqual(events("cleaning_staff_1116"), [])

    def test_the_known_defect_is_class_a_at_its_threshold(self):
        # Documents what the replay raised, so a change in the rows or the rule is noticed.
        for name in SEGMENTS:
            ms = events(name)
            self.assertEqual(len(ms), 1, name)
            self.assertEqual(ms[0]["fight_class"], "mutual", name)
            self.assertEqual((ms[0]["strikes_a"], ms[0]["strikes_b"]), (L.FIGHT_MIN_STRIKES_EACH,) * 2, name)


if __name__ == "__main__":
    unittest.main()
