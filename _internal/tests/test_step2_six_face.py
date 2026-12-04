"""Tests for the standalone six-face IMU pose prior."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1] / "runtime"
sys.path.insert(0, str(ROOT / "dist" / "tools" / "calib"))
import calibrate_imu  # noqa: E402


class SixFacePriorTests(unittest.TestCase):
    def test_returns_one_representative_per_face_and_rejects_bad_windows(self):
        gravity = 9.80665
        faces = np.asarray([
            [1, 0, 0], [-1, 0, 0], [0, 1, 0],
            [0, -1, 0], [0, 0, 1], [0, 0, -1],
        ], float) * gravity
        rows = []
        for face in faces:
            rows.extend([face, face + np.asarray([.002, -.001, .001])])
        rows.append(np.asarray([gravity, .8, 0.0]))  # +X assignment, vector outlier.
        rows.append(np.asarray([gravity, gravity, gravity]) / np.sqrt(3))  # off-axis.
        selected, audit = calibrate_imu.six_face_accel_pose_observations(np.asarray(rows))
        self.assertEqual(selected.shape, (6, 3))
        self.assertEqual(audit["pose_clusters"], 6)
        self.assertEqual(audit["missing_faces"], [])
        self.assertIn(len(rows) - 1, audit["off_axis_window_indices"])
        self.assertIn(len(rows) - 2, audit["removed_window_indices"])

    def test_missing_face_is_reported(self):
        rows = np.eye(3) * 9.80665
        selected, audit = calibrate_imu.six_face_accel_pose_observations(rows)
        self.assertEqual(len(selected), 3)
        self.assertEqual(len(audit["missing_faces"]), 3)


if __name__ == "__main__":
    unittest.main()
