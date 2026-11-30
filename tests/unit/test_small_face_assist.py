"""
Unit tests for the controlled small-face recognition assist.

Two layers are covered:
  * small_face_assist.SmallFaceAssist - the candidate/confirmation state machine, pure and deterministic;
  * FaceIDManager._small_face_assist  - the hook, exercised against fakes so no GPU, Qdrant or network is
    needed. The hook is called unbound on a stub `self`, which is also the point: it must depend on very
    little of the manager.

The rails these tests exist to defend (see small_face_assist.py):
  small faces never mint or touch a FaceIdentity, never modify the gallery, the det >= 0.65 floor and the
  0.05 margin still apply, 0.42 applies to small faces ONLY, and one lucky observation never confirms.
"""
import types
import unittest

import helpers  # noqa: F401  (puts the inference modules on sys.path)

import small_face_assist as SFA
from face_id_manager import FaceIDManager


def assist(**kw):
    kw.setdefault("threshold", 0.42)
    kw.setdefault("count", 2)
    kw.setdefault("window", 15.0)
    kw.setdefault("interval", 1.0)
    return SFA.SmallFaceAssist(**kw)


class EligibilityTests(unittest.TestCase):
    def test_size_only_rejections_are_eligible(self):
        self.assertTrue(SFA.is_size_only_rejection("face_too_narrow(33px<50)"))
        self.assertTrue(SFA.is_size_only_rejection("face_too_short(42px<50)"))

    def test_det_score_and_blur_rejections_are_not_eligible(self):
        """The detector-confidence floor is deliberately kept: a low-det face is not a 'small' face."""
        self.assertFalse(SFA.is_size_only_rejection("low_det_score(0.41<0.65)"))
        self.assertFalse(SFA.is_size_only_rejection("blurry(12<50)"))
        self.assertFalse(SFA.is_size_only_rejection(None))

    def test_quality_gate_itself_is_unchanged(self):
        face = types.SimpleNamespace(bbox=(0, 0, 49, 80), det_score=0.9)
        ok, reason, m = FaceIDManager.quality_check(face)
        self.assertFalse(ok)
        self.assertTrue(SFA.is_size_only_rejection(reason))
        face_ok = types.SimpleNamespace(bbox=(0, 0, 60, 80), det_score=0.9)
        self.assertTrue(FaceIDManager.quality_check(face_ok)[0])
        low_det = types.SimpleNamespace(bbox=(0, 0, 60, 80), det_score=0.5)
        self.assertEqual(FaceIDManager.quality_check(low_det)[1].split("(")[0], "low_det_score")


class ConfirmationTests(unittest.TestCase):
    def test_one_observation_does_not_confirm(self):
        a = assist()
        self.assertIsNone(a.observe("cam1", "T1", "uid-ak", "Akshay", 0.44, 0.20, ts=100.0))
        self.assertEqual(a.counters["confirmations"], 0)

    def test_two_agreeing_observations_confirm(self):
        a = assist()
        a.observe("cam1", "T1", "uid-ak", "Akshay", 0.44, 0.20, ts=100.0)
        got = a.observe("cam1", "T1", "uid-ak", "Akshay", 0.46, 0.21, ts=103.0)
        self.assertIsNotNone(got)
        self.assertEqual(got["person_uid"], "uid-ak")
        self.assertEqual(got["support_count"], 2)
        self.assertEqual(got["recognition_mode"], "small_face_assist")
        self.assertEqual(got["recognition_confidence"], "low")
        self.assertAlmostEqual(got["window_seconds"], 3.0)
        self.assertAlmostEqual(got["best_similarity"], 0.46)

    def test_below_threshold_is_not_a_candidate(self):
        a = assist()
        a.observe("cam1", "T1", "uid-ak", "Akshay", 0.41, 0.20, ts=100.0)
        self.assertIsNone(a.observe("cam1", "T1", "uid-ak", "Akshay", 0.41, 0.20, ts=101.0))
        self.assertEqual(a.counters["candidates"], 0)
        self.assertEqual(a.counters["below_threshold"], 2)

    def test_margin_below_0_05_is_ambiguous(self):
        a = assist()
        a.observe("cam1", "T1", "uid-ak", "Akshay", 0.50, 0.04, ts=100.0)
        self.assertIsNone(a.observe("cam1", "T1", "uid-ak", "Akshay", 0.50, 0.01, ts=101.0))
        self.assertEqual(a.counters["ambiguous_margin"], 2)

    def test_conflicting_identities_do_not_confirm(self):
        a = assist()
        a.observe("cam1", "T1", "uid-ak", "Akshay", 0.44, 0.20, ts=100.0)
        self.assertIsNone(a.observe("cam1", "T1", "uid-sal", "Salman", 0.45, 0.20, ts=101.0))
        self.assertIsNone(a.observe("cam1", "T1", "uid-ak", "Akshay", 0.44, 0.20, ts=102.0))
        # Each switch of identity is one disagreement, and each resets the window to the newest
        # observation: Akshay -> Salman -> Akshay is two. Nothing is confirmed from a flip-flopping track.
        self.assertEqual(a.counters["disagreements"], 2)
        self.assertEqual(a.counters["confirmations"], 0)

    def test_agreement_after_a_disagreement_can_still_confirm(self):
        """Abstaining is not a permanent ban: two agreeing looks AFTER the conflict are evidence again."""
        a = assist()
        a.observe("cam1", "T1", "uid-ak", "Akshay", 0.44, 0.20, ts=100.0)
        a.observe("cam1", "T1", "uid-sal", "Salman", 0.45, 0.20, ts=101.0)
        self.assertIsNotNone(a.observe("cam1", "T1", "uid-sal", "Salman", 0.45, 0.20, ts=102.0))

    def test_old_candidate_cannot_confirm_a_new_one(self):
        """A 5-minute-old look must never combine with a fresh one."""
        a = assist()
        a.observe("cam1", "T1", "uid-ak", "Akshay", 0.44, 0.20, ts=100.0)
        self.assertIsNone(a.observe("cam1", "T1", "uid-ak", "Akshay", 0.44, 0.20, ts=400.0))
        self.assertEqual(a.counters["expired"], 1)
        self.assertEqual(a.counters["confirmations"], 0)

    def test_confirmation_is_reported_once_per_window(self):
        """Event debounce: repeated agreeing looks update state, they do not re-report."""
        a = assist()
        a.observe("cam1", "T1", "uid-ak", "Akshay", 0.44, 0.20, ts=100.0)
        self.assertIsNotNone(a.observe("cam1", "T1", "uid-ak", "Akshay", 0.44, 0.20, ts=101.0))
        for i in range(2, 10):
            self.assertIsNone(a.observe("cam1", "T1", "uid-ak", "Akshay", 0.44, 0.20, ts=101.0 + i))
        self.assertEqual(a.counters["confirmations"], 1)

    def test_track_end_clears_state(self):
        a = assist()
        a.observe("cam1", "T1", "uid-ak", "Akshay", 0.44, 0.20, ts=100.0)
        a.forget_track("cam1", "T1")
        self.assertIsNone(a.observe("cam1", "T1", "uid-ak", "Akshay", 0.44, 0.20, ts=101.0))
        self.assertEqual(a.counters["confirmations"], 0)

    def test_retain_tracks_drops_inactive_only(self):
        a = assist()
        a.observe("cam1", "T1", "uid-ak", "Akshay", 0.44, 0.20, ts=100.0)
        a.observe("cam1", "T2", "uid-ak", "Akshay", 0.44, 0.20, ts=100.0)
        a.retain_tracks("cam1", ["T2"])
        self.assertIsNone(a.observe("cam1", "T1", "uid-ak", "Akshay", 0.44, 0.20, ts=101.0))
        self.assertIsNotNone(a.observe("cam1", "T2", "uid-ak", "Akshay", 0.44, 0.20, ts=101.0))

    def test_tracks_are_separate(self):
        a = assist()
        a.observe("cam1", "T1", "uid-ak", "Akshay", 0.44, 0.20, ts=100.0)
        self.assertIsNone(a.observe("cam1", "T2", "uid-ak", "Akshay", 0.44, 0.20, ts=100.5))
        self.assertIsNone(a.observe("cam2", "T1", "uid-ak", "Akshay", 0.44, 0.20, ts=100.5))

    def test_normal_recognition_supersedes_a_pending_candidate(self):
        a = assist()
        a.observe("cam1", "T1", "uid-ak", "Akshay", 0.44, 0.20, ts=100.0)
        a.note_normal_recognition("cam1", "T1")
        self.assertIsNone(a.observe("cam1", "T1", "uid-ak", "Akshay", 0.44, 0.20, ts=101.0))
        self.assertEqual(a.counters["superseded_by_normal"], 1)
        self.assertEqual(a.counters["confirmations"], 0)

    def test_state_is_bounded(self):
        a = assist(max_tracks=10)
        for i in range(200):
            a.observe("cam1", f"T{i}", "uid-ak", "Akshay", 0.44, 0.20, ts=100.0 + i)
        self.assertLessEqual(len(a._tracks), 10)
        self.assertGreater(a.counters["tracks_evicted"], 0)


class SamplingTests(unittest.TestCase):
    def test_normal_cadence_is_untouched_for_non_small_tracks(self):
        a = assist()
        self.assertTrue(a.should_sample_fast("cam1", "T1", 100.0, None, 5.0))
        self.assertFalse(a.should_sample_fast("cam1", "T1", 101.0, 100.0, 5.0))
        self.assertTrue(a.should_sample_fast("cam1", "T1", 105.0, 100.0, 5.0))

    def test_small_face_track_is_eligible_every_interval(self):
        a = assist()
        SFA.ENABLED = True
        try:
            a.note_small_face("cam1", "T1", now=100.0)
            self.assertFalse(a.should_sample_fast("cam1", "T1", 100.5, 100.0, 5.0))
            self.assertTrue(a.should_sample_fast("cam1", "T1", 101.2, 100.0, 5.0))
        finally:
            SFA.ENABLED = False

    def test_disabled_assist_leaves_cadence_exactly_as_before(self):
        a = assist()
        SFA.ENABLED = False
        a.note_small_face("cam1", "T1", now=100.0)
        self.assertFalse(a.should_sample_fast("cam1", "T1", 101.2, 100.0, 5.0))

    def test_track_reverts_to_normal_cadence_once_faces_grow(self):
        a = assist()
        SFA.ENABLED = True
        try:
            a.note_small_face("cam1", "T1", now=100.0)
            self.assertFalse(a.should_sample_fast("cam1", "T1", 107.0, 103.0, 5.0))
        finally:
            SFA.ENABLED = False


class _Recog:
    def __init__(self, status, uid="uid-ak", name="Akshay", sim=0.44, margin=0.2):
        self.status, self.person_uid, self.name = status, uid, name
        self.similarity, self.margin, self.runner_up_similarity = sim, margin, sim - margin


class _StubManager:
    """The smallest object _small_face_assist needs: a recogniser, counters and a sighting reporter."""

    def __init__(self, recognition, enabled=True):
        self._recogniser = types.SimpleNamespace(
            search=lambda emb, top_k=2, threshold=None, min_margin=None: self._record(threshold, recognition))
        self._counters = {}
        self.reported = []
        self.search_thresholds = []

    def _record(self, threshold, recognition):
        self.search_thresholds.append(threshold)
        return recognition

    def _report_known_person(self, observation, recognition, face=None, provenance=None):
        self.reported.append({"recognition": recognition, "provenance": provenance,
                              "track_id": observation.local_track_id})


def _obs(track="T1", ts=100.0):
    return types.SimpleNamespace(camera_id="cam1", local_track_id=track, timestamp=ts, crop=None)


def _face():
    return types.SimpleNamespace(bbox=(0, 0, 33, 42), det_score=0.80,
                                 embedding=[0.1] * 512, kps=None)


METRICS = {"face_width": 33, "face_height": 42, "face_area": 1386, "det_score": 0.8, "sharpness": 300}
SMALL_REASON = "face_too_narrow(33px<50)"


class HookTests(unittest.TestCase):
    def setUp(self):
        SFA.ENABLED = True
        SFA.ASSIST = assist()
        self.addCleanup(setattr, SFA, "ENABLED", False)

    def test_disabled_assist_is_a_no_op(self):
        SFA.ENABLED = False
        m = _StubManager(_Recog("RECOGNISED"))
        self.assertIsNone(FaceIDManager._small_face_assist(m, _obs(), _face(), METRICS, SMALL_REASON))

    def test_non_size_rejection_is_not_assisted(self):
        m = _StubManager(_Recog("RECOGNISED"))
        out = FaceIDManager._small_face_assist(m, _obs(), _face(), METRICS, "low_det_score(0.41<0.65)")
        self.assertIsNone(out)
        self.assertEqual(m.search_thresholds, [])

    def test_small_face_queries_the_gallery_at_0_42(self):
        m = _StubManager(_Recog("RECOGNISED"))
        FaceIDManager._small_face_assist(m, _obs(), _face(), METRICS, SMALL_REASON)
        self.assertEqual(m.search_thresholds, [SFA.THRESHOLD])
        self.assertEqual(SFA.THRESHOLD, 0.42)

    def test_first_small_face_is_a_candidate_not_a_recognition(self):
        m = _StubManager(_Recog("RECOGNISED"))
        out = FaceIDManager._small_face_assist(m, _obs(), _face(), METRICS, SMALL_REASON)
        self.assertEqual(out["decision"], "SMALL_FACE_CANDIDATE")
        self.assertIsNone(out["face_id"])
        self.assertEqual(m.reported, [])

    def test_second_agreeing_small_face_confirms_and_reports_provenance(self):
        m = _StubManager(_Recog("RECOGNISED"))
        FaceIDManager._small_face_assist(m, _obs(ts=100.0), _face(), METRICS, SMALL_REASON)
        out = FaceIDManager._small_face_assist(m, _obs(ts=102.0), _face(), METRICS, SMALL_REASON)
        self.assertEqual(out["decision"], "SMALL_FACE_CONFIRMED")
        self.assertIsNone(out["face_id"], "a small face must never carry an F-#### identity")
        self.assertEqual(out["recognition_mode"], "small_face_assist")
        self.assertEqual(out["recognition_confidence"], "low")
        self.assertEqual(len(m.reported), 1)
        prov = m.reported[0]["provenance"]
        self.assertEqual(prov["recognition_mode"], "small_face_assist")
        self.assertEqual(prov["recognition_confidence"], "low")
        self.assertEqual(prov["support_count"], 2)
        self.assertEqual(m.reported[0]["track_id"], "T1", "track_id must be preserved on the sighting")

    def test_no_hit_never_becomes_a_candidate(self):
        m = _StubManager(_Recog("NO_HIT", sim=0.2, margin=0.01))
        for ts in (100.0, 101.0, 102.0):
            out = FaceIDManager._small_face_assist(m, _obs(ts=ts), _face(), METRICS, SMALL_REASON)
            self.assertEqual(out["decision"], "SMALL_FACE_CANDIDATE")
        self.assertEqual(m.reported, [])

    def test_assist_never_returns_a_face_id_or_touches_identities(self):
        """The structural rail: no code path here can mint, match or update a FaceIdentity."""
        m = _StubManager(_Recog("RECOGNISED"))
        for ts in (100.0, 101.0, 102.0, 103.0):
            out = FaceIDManager._small_face_assist(m, _obs(ts=ts), _face(), METRICS, SMALL_REASON)
            self.assertIsNone(out["face_id"])
            self.assertNotIn(out["decision"], ("MATCH", "NEW"))
        self.assertFalse(hasattr(m, "identities"))
        self.assertFalse(hasattr(m, "_store"), "the assist must not reach the Face-ID gallery store")

    def test_recogniser_failure_costs_only_the_assist(self):
        m = _StubManager(_Recog("RECOGNISED"))
        m._recogniser = types.SimpleNamespace(
            search=lambda *a, **k: (_ for _ in ()).throw(RuntimeError("qdrant down")))
        self.assertIsNone(FaceIDManager._small_face_assist(m, _obs(), _face(), METRICS, SMALL_REASON))
        self.assertEqual(m._counters.get("small_face_errors"), 1)

    def test_recogniser_returning_none_is_handled(self):
        m = _StubManager(None)
        self.assertIsNone(FaceIDManager._small_face_assist(m, _obs(), _face(), METRICS, SMALL_REASON))


class ConfigTests(unittest.TestCase):
    def test_defaults_match_the_approved_values(self):
        self.assertEqual(SFA.THRESHOLD, 0.42)
        self.assertEqual(SFA.CONFIRMATION_COUNT, 2)
        self.assertEqual(SFA.CONFIRMATION_WINDOW, 15.0)
        self.assertEqual(SFA.SAMPLE_INTERVAL, 1.0)

    def test_normal_recognition_constants_are_untouched(self):
        import known_person
        import face_id_manager as F
        self.assertEqual(known_person.SIMILARITY_THRESHOLD, 0.50)
        self.assertEqual(known_person.MIN_MARGIN, 0.05)
        self.assertEqual(F.FACE_ID_MIN_FACE_WIDTH, 50)
        self.assertEqual(F.FACE_ID_MIN_FACE_HEIGHT, 50)
        self.assertEqual(F.FACE_ID_MIN_DET_SCORE, 0.65)

    def test_recogniser_search_defaults_are_unchanged(self):
        """Calling search() without the new kwargs must behave exactly as before."""
        import inspect
        import known_person
        sig = inspect.signature(known_person.KnownPersonRecogniser.search)
        self.assertIsNone(sig.parameters["threshold"].default)
        self.assertIsNone(sig.parameters["min_margin"].default)


if __name__ == "__main__":
    unittest.main()
