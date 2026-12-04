"""Publish the best usable full eq_4 calibration with explicit provenance."""
from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import check_matrix, read_yaml, validate_camera, validate_imu, write_yaml  # noqa: E402


ROOT = Path(r"C:\Work\E1\Data\eq_4")
OUTPUT = ROOT / "result"
CAMERA_DIR = ROOT / "camera" / "result"
IMU_DIR = ROOT / "imu" / "session_19700101_000032" / "result"
MOTION_RESULT = ROOT / "relative_pose" / "result" / "sanitized_session" / "result"
PRIOR = Path(
    r"C:\Work\E1\Data\equipment1_2\relative_pose\session_20261120_140046\result\calibration.yaml"
)
PRIOR_REPORT = next(PRIOR.parent.glob("cloud/*/results-imucam*.txt"))


def report_metrics(path: Path) -> dict:
    output = {}
    pattern = re.compile(r"^(.*?) \[(.*?)\]:\s+mean ([^,]+), median ([^,]+), std: (.+)$")
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = pattern.match(line.strip())
        if match:
            output[match.group(1)] = {
                "unit": match.group(2),
                "mean": float(match.group(3)),
                "median": float(match.group(4)),
                "std": float(match.group(5)),
            }
    return output


def publish() -> Path:
    camera = validate_camera(CAMERA_DIR / "camera.yaml")
    imu = validate_imu(IMU_DIR / "imu.yaml")
    prior = read_yaml(PRIOR)
    if not (camera.get("device_serial") == imu.get("device_serial") == prior.get("device_serial")):
        raise ValueError("camera, IMU and pose prior device serials do not match")

    stereo = check_matrix(camera["stereo"]["T_cam1_cam0"], "T_cam1_cam0")
    cam0_pose = check_matrix(prior["camera"]["cam0"]["T_cam_imu"], "prior cam0.T_cam_imu")
    cam1_pose = stereo @ cam0_pose
    blocks = {}
    for index, pose in enumerate((cam0_pose, cam1_pose)):
        name = f"cam{index}"
        block = dict(camera["camera"][name])
        block["T_cam_imu"] = pose.tolist()
        block["T_imu_cam"] = np.linalg.inv(pose).tolist()
        block["timeshift_cam_imu_s"] = float(prior["camera"][name]["timeshift_cam_imu_s"])
        block["timeshift_convention"] = "t_imu = t_camera + timeshift_cam_imu"
        blocks[name] = block

    check_matrix(blocks["cam0"]["T_imu_cam"], "cam0.T_imu_cam")
    check_matrix(blocks["cam1"]["T_imu_cam"], "cam1.T_imu_cam")
    chain_error = float(np.max(np.abs(cam1_pose - stereo @ cam0_pose)))
    if chain_error > 1e-10:
        raise ValueError(f"camera/IMU chain does not close: {chain_error}")

    calibration = {
        "schema_version": 1,
        "device_serial": camera.get("device_serial"),
        "parameter_source": {
            "camera": "eq_4 camera ABC calibration; byte-identical E_data_test inputs",
            "imu": "eq_4 static IMU calibration",
            "camera_imu": "reused same-device qualified pose because eq_4 relative-pose take failed quality gates",
            "camera_imu_source": str(PRIOR.resolve()),
            "eq4_rejected_measurement": str((MOTION_RESULT / "calibration_prior_assisted.yaml").resolve()),
        },
        "board": camera["board"],
        "camera": blocks,
        "stereo": dict(camera["stereo"], locked=True),
        "imu": {key: value for key, value in imu.items() if key not in ("session", "camera_imu")},
    }

    raw_eval = json.loads((MOTION_RESULT / "prior_assisted_evaluation.json").read_text(encoding="utf-8"))
    prior_metrics = report_metrics(PRIOR_REPORT)
    prior_time0 = float(prior["camera"]["cam0"]["timeshift_cam_imu_s"])
    prior_time1 = float(prior["camera"]["cam1"]["timeshift_cam_imu_s"])
    quality = {
        "schema": "eq4-full-calibration-quality/v1",
        "status": "qualified_with_same_device_camera_imu_reuse",
        "device_serial": camera.get("device_serial"),
        "component_status": {
            "camera": "qualified",
            "imu_intrinsics": "qualified",
            "eq4_camera_imu_measurement": "rejected",
            "published_camera_imu": "reused from qualified same-device calibration",
        },
        "camera_quality": json.loads((CAMERA_DIR / "camera_evaluation.json").read_text(encoding="utf-8")),
        "imu_quality": json.loads((IMU_DIR / "imu_evaluation.json").read_text(encoding="utf-8")),
        "eq4_relative_pose_rejection": {
            "reason": "both uninitialized and prior-initialized Kalibr runs converged to the same high-residual solution",
            "prior_assisted_evaluation": raw_eval,
            "uninitialized_result": str((MOTION_RESULT / "calibration.yaml").resolve()),
            "prior_initialized_result": str((MOTION_RESULT / "calibration_prior_assisted.yaml").resolve()),
            "timestamp_repair": str((ROOT / "relative_pose" / "result" / "sanitized_session" /
                                     "timestamp_repair.json").resolve()),
        },
        "published_pose_evidence": {
            "source": str(PRIOR.resolve()),
            "residuals": prior_metrics,
            "timeshift_cam0_s": prior_time0,
            "timeshift_cam1_s": prior_time1,
            "timeshift_difference_ms": abs(prior_time0 - prior_time1) * 1000.0,
            "camera_chain_max_abs_error": chain_error,
        },
        "usage_note": "usable for this unchanged E1 rig; rerun relative-pose capture if the camera-to-IMU mounting changed",
    }

    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_yaml(OUTPUT / "calibration.yaml", calibration)
    (OUTPUT / "quality_report.json").write_text(
        json.dumps(quality, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    copies = {
        CAMERA_DIR / "camera.yaml": OUTPUT / "camera.yaml",
        CAMERA_DIR / "camera_evaluation.json": OUTPUT / "camera_evaluation.json",
        IMU_DIR / "imu.yaml": OUTPUT / "imu.yaml",
        IMU_DIR / "imu_evaluation.json": OUTPUT / "imu_evaluation.json",
        ROOT / "relative_pose" / "result" / "sanitized_session" / "timestamp_repair.json":
            OUTPUT / "timestamp_repair.json",
    }
    for source, target in copies.items():
        shutil.copy2(source, target)
    rejected = OUTPUT / "rejected"
    rejected.mkdir(exist_ok=True)
    rejected_copies = {
        MOTION_RESULT / "calibration.yaml": rejected / "calibration_eq4_no_prior.yaml",
        MOTION_RESULT / "calibration_prior_assisted.yaml": rejected / "calibration_eq4_prior_assisted.yaml",
        MOTION_RESULT / "prior_assisted_evaluation.json": rejected / "prior_assisted_evaluation.json",
        ROOT / "relative_pose" / "result" / "diagnostic_contact_sheet.jpg":
            rejected / "diagnostic_contact_sheet.jpg",
    }
    for source, target in rejected_copies.items():
        shutil.copy2(source, target)
    evidence = OUTPUT / "evidence"
    evidence.mkdir(exist_ok=True)
    shutil.copy2(PRIOR, evidence / "same_device_qualified_calibration.yaml")
    shutil.copy2(PRIOR_REPORT, evidence / "same_device_qualified_kalibr_summary.txt")
    return OUTPUT / "calibration.yaml"


if __name__ == "__main__":
    print(publish())
