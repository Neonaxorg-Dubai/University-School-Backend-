"""THE REGRESSION: replay_zayed_inference.py built and armed CameraHealthManager but never
started its worker thread and never handed it a frame, so camera_tamper / camera_obstruction /
camera_defocus could not fire in a replay at all - the harness advertised an analytic it was
structurally incapable of producing.

Production does all three (zayed_inference.py: start(), observe(), and the frame loop). These
tests read the harness source rather than importing it, because importing the harness pulls in
TensorRT engines and a GPU; the defect was a missing CALL, which the source shows directly.
"""
import ast
import os
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
HARNESS = os.path.join(HERE, "..", "..", "replay_zayed_inference.py")


def _tree():
    with open(HARNESS) as handle:
        return ast.parse(handle.read())


def _calls_on(attr):
    """Every `<something>.cam_health.<attr>` reference in the harness, as (method, called)."""
    found = []
    for node in ast.walk(_tree()):
        if isinstance(node, ast.Attribute) and node.attr == attr:
            inner = node.value
            if isinstance(inner, ast.Attribute) and inner.attr == "cam_health":
                found.append(node)
    return found


def _enclosing_function(attr):
    """Name of the function that references cam_health.<attr>, or None."""
    for node in ast.walk(_tree()):
        if isinstance(node, ast.FunctionDef):
            for sub in ast.walk(node):
                if (isinstance(sub, ast.Attribute) and sub.attr == attr
                        and isinstance(sub.value, ast.Attribute)
                        and sub.value.attr == "cam_health"):
                    return node.name
    return None


class ReplayCameraHealthWiringTests(unittest.TestCase):

    def test_the_worker_thread_is_started(self):
        """Without start() the manager queues samples that are never judged."""
        self.assertTrue(_calls_on("start"),
                        "replay harness never calls cam_health.start(): queued samples are "
                        "never judged, so no camera-health event can ever be emitted")

    def test_frames_are_handed_to_the_detector(self):
        """Without observe() nothing is ever queued in the first place."""
        self.assertTrue(_calls_on("observe"),
                        "replay harness never calls cam_health.observe(): the detector is "
                        "armed but receives no frame")

    def test_observe_runs_on_the_per_frame_path(self):
        """It has to be the per-frame handler, not a one-off at start-up."""
        self.assertEqual(
            _enclosing_function("observe"), "process_result",
            "cam_health.observe() must run in process_result(), the per-frame handler that "
            "mirrors zayed_inference's frame loop")

    def test_the_manager_is_stopped_on_shutdown(self):
        """A daemon thread left running holds the process open on a clean exit."""
        self.assertTrue(_calls_on("stop"),
                        "replay harness never references cam_health.stop() in its shutdown path")

    def test_observe_precedes_the_detection_parse(self):
        """Health judges the RAW frame; it must not sit behind person-detection work."""
        source = open(HARNESS).read()
        observe_at = source.index("cam_health.observe(")
        # the NEXT detection-parse block after the observe call - the one inside process_result
        parse_at = source.index("detection parse", observe_at)
        self.assertLess(observe_at, parse_at,
                        "cam_health.observe() must run before the detection parse so a camera "
                        "with no person analytics is still sampled")


if __name__ == "__main__":
    unittest.main(verbosity=2)
