"""ZAYED 2026-11-30: the closure fight / fall changes were merged into main switched OFF, so a restart of production
runs the rules exactly as before until the owner approves them. Fails if a default is turned on by accident."""
import os
import subprocess
import sys
import unittest

import helpers

CHECK = """
import pose_runtime, fight_adapter, fall_pose_policy
print(pose_runtime.POSE_ONE_TO_ONE, fight_adapter.FIGHT_ASSAULT_MIN_STRIKES, fall_pose_policy.EDGE_HIP_RISE)
"""


class SwitchesOff(unittest.TestCase):
    def test_defaults_are_off(self):
        env = {k: v for k, v in os.environ.items()
               if k not in ("POSE_ADAPTER_ONE_TO_ONE", "FIGHT_ASSAULT_MIN_STRIKES", "FALL_POSE_EDGE_HIP_RISE")}
        out = subprocess.run([sys.executable, "-c", CHECK], cwd=helpers.ROOT, env=env, capture_output=True, text=True,
                             timeout=120)
        self.assertEqual(out.returncode, 0, out.stderr[-800:])
        self.assertEqual(out.stdout.strip().splitlines()[-1], "False 0 0.0")


if __name__ == "__main__":
    unittest.main()
