import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml

from common import PROJECT_ROOT, result_directory
from reporting import publish_step3, safe_identifier
import step2_imu
import step1_camera
import step3_imu_camera


def evaluation():
    rows = []
    for metric in ("cam0_self", "cam1_self", "cam0_to_cam1", "cam1_to_cam0"):
        for row in range(8):
            for column in range(8):
                rows.append({"metric": metric, "row": row, "column": column, "n": 5,
                             "mean": .1 + row / 100, "rms": .2 + column / 100, "p95": .3})
    return {"image_size": [1920, 1080], "heldout_evaluation": {"spatial_grid_8x8": rows}}


def calibration():
    matrix = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    camera = {"camera_model": "pinhole", "distortion_model": "equidistant",
              "intrinsics": [1, 1, 1, 1], "distortion_coeffs": [0, 0, 0, 0],
              "resolution": [1920, 1080], "T_cam_imu": matrix,
              "T_imu_cam": matrix, "timeshift_cam_imu_s": 0.01}
    return {"schema_version": 1, "device_serial": "device-a",
            "parameter_source": {"job_key": "internal"},
            "camera": {"cam0": camera, "cam1": camera},
            "stereo": {"T_cam1_cam0": matrix, "T_cam0_cam1": matrix, "baseline_m": .06},
            "imu": {"rate_hz": {"gyro": 300, "accel": 300}, "gravity_reference_m_s2": 9.80665,
                    "gyroscope": {"bias_rad_s": [0, 0, 0]},
                    "accelerometer": {"bias_m_s2": [0, 0, 0],
                                      "correction_matrix": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]},
                    "allan": {"gyro": {"noise_density": .1, "random_walk": .2},
                              "accel": {"noise_density": .3, "random_walk": .4}},
                    "source_evidence": [{"path": "private"}]}}


class OutputReportingTests(unittest.TestCase):
    def test_identifier_is_first_result_level(self):
        self.assertEqual(result_directory("camera", identifier="device-1"), PROJECT_ROOT / "result/device-1/camera")
        with self.assertRaises(ValueError):
            result_directory("camera")
        self.assertEqual(safe_identifier(" device 1 "), "device_1")

    def test_step3_report_contains_only_validation_and_check(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "result/device-a/relative_pose"
            local = source / "local"
            local.mkdir(parents=True)
            (source / "calibration.yaml").write_text(yaml.safe_dump(calibration()), encoding="utf-8")
            (source / "step3_quality_report.json").write_text(
                json.dumps({"qualified": True, "job_key": "job-a"}), encoding="utf-8")
            (local / "camera.yaml").write_text("camera: {}\n", encoding="utf-8")
            (local / "imu.yaml").write_text("imu: {}\n", encoding="utf-8")
            (local / "camera_evaluation.json").write_text(json.dumps(evaluation()), encoding="utf-8")
            destination = publish_step3(source, project_root=root)
            self.assertEqual(destination, root / "report/device-a")
            self.assertEqual({item.name for item in destination.iterdir()}, {"validation.yaml", "check"})
            self.assertEqual(
                {item.name for item in (destination / "check").iterdir() if item.is_dir()},
                {"cam0_self", "cam1_self", "cam0_to_cam1", "cam1_to_cam0"},
            )
            for metric in ("cam0_self", "cam1_self", "cam0_to_cam1", "cam1_to_cam0"):
                self.assertEqual(
                    {item.name for item in (destination / "check" / metric).glob("*.png")},
                    {"mean_px.png", "rms_px.png", "p95_px.png"},
                )
            validation = yaml.safe_load((destination / "validation.yaml").read_text(encoding="utf-8"))
            self.assertNotIn("validation", validation)
            self.assertNotIn("parameter_source", validation)
            self.assertNotIn("source_evidence", validation["imu"])
            self.assertNotIn("T_imu_cam", validation["camera"]["cam0"])
            self.assertNotIn("source", json.dumps(validation))

    def test_unqualified_step3_is_not_published(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "result/device-a/relative_pose"
            local = source / "local"
            local.mkdir(parents=True)
            (source / "calibration.yaml").write_text("schema_version: 1\n", encoding="utf-8")
            (source / "step3_quality_report.json").write_text(json.dumps({"qualified": False}), encoding="utf-8")
            for name in ("camera.yaml", "imu.yaml"):
                (local / name).write_text("value: {}\n", encoding="utf-8")
            (local / "camera_evaluation.json").write_text(json.dumps(evaluation()), encoding="utf-8")
            with self.assertRaises(ValueError):
                publish_step3(source, project_root=root)

    def test_imu_cli_builds_identifier_output(self):
        with patch.object(step2_imu, "default_identifier", return_value="device-a"):
            with patch.object(step2_imu, "calibrate") as calibrate:
                self.assertEqual(step2_imu.main(["--session", "input"]), 0)
                self.assertEqual(calibrate.call_args.args[2], PROJECT_ROOT / "result/device-a/imu")

    def test_relative_pose_cli_uses_same_identifier(self):
        with patch.object(step3_imu_camera, "default_identifier", return_value="device-a"):
            with patch.object(step3_imu_camera, "run") as run:
                self.assertEqual(step3_imu_camera.main(["--session", "input"]), 0)
                self.assertEqual(run.call_args.args[:2], (
                    PROJECT_ROOT / "result/device-a/camera/camera.yaml",
                    PROJECT_ROOT / "result/device-a/imu/imu.yaml"))
                self.assertEqual(run.call_args.kwargs["output"], PROJECT_ROOT / "result/device-a/relative_pose")

    def test_camera_gui_output_is_used(self):
        selection = ([Path("input")], "severe", {"rows": 6}, Path("result/device-a/camera"))
        with patch.object(step1_camera, "choose_gui", return_value=selection):
            with patch.object(step1_camera, "calibrate") as calibrate:
                self.assertEqual(step1_camera.main([]), 0)
                self.assertEqual(calibrate.call_args.kwargs["out"], Path("result/device-a/camera"))


if __name__ == "__main__":
    unittest.main()
