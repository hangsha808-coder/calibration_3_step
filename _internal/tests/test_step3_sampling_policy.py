import unittest
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "_internal"))
sys.path.insert(0, str(ROOT / "relative_pose"))
import step3_imu_camera as step3


def camera_info(size=(1360, 1360), fps=15.0):
    stamps = np.arange(100, dtype=np.int64) * int(round(1e9 / fps))
    return {
        "cam0": {"size": list(size), "stamps": stamps},
        "cam1": {"size": list(size), "stamps": stamps},
    }


class Step3SamplingPolicyTests(unittest.TestCase):
    def test_validated_sol_family_uses_10_fps(self):
        policy = step3.step3_sampling_policy("B1SOL00P607260499", camera_info())
        self.assertEqual(policy["requested_fps"], 10)
        self.assertEqual(policy["name"], "validated_sol_1360x1360_10fps")

    def test_other_device_preserves_existing_submission_rate(self):
        policy = step3.step3_sampling_policy("E1-041142", camera_info())
        self.assertEqual(policy["requested_fps"], 30)
        self.assertEqual(policy["name"], "source_rate_compatibility")

    def test_sol_serial_with_unvalidated_resolution_is_not_downsampled(self):
        policy = step3.step3_sampling_policy(
            "B1SOL00P607260499", camera_info(size=(1920, 1080), fps=60.0)
        )
        self.assertEqual(policy["requested_fps"], 60)
        self.assertEqual(policy["name"], "source_rate_compatibility")

    def test_missing_serial_is_not_downsampled(self):
        policy = step3.step3_sampling_policy(None, camera_info())
        self.assertEqual(policy["requested_fps"], 30)


if __name__ == "__main__":
    unittest.main()
