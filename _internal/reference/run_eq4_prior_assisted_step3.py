"""Rerun eq_4 camera/IMU calibration with a verified same-device pose prior."""
from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import sys
import time
import uuid
import zipfile

import numpy as np


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import read_yaml, write_yaml  # noqa: E402
import step3_imu_camera as step3  # noqa: E402


SESSION = Path(r"C:\Work\E1\Data\eq_4\relative_pose\result\sanitized_session")
RESULT = SESSION / "result"
PREPARED = RESULT / "local" / "prepared"
PRIOR = Path(
    r"C:\Work\E1\Data\equipment1_2\relative_pose\session_20261120_140046\result\calibration.yaml"
)


def pose_reference(prior: dict, current_camera: dict) -> dict:
    output = {"sn": prior.get("device_serial"), "pose_source": str(PRIOR.resolve())}
    for index, role in enumerate(("rgb0", "rgb1")):
        old = prior["camera"][f"cam{index}"]
        block = step3.local_camera_params(current_camera)[role]
        block["T_cam_imu"] = old["T_cam_imu"]
        block["T_imu_cam"] = old["T_imu_cam"]
        block["timeshift_cam_imu"] = old["timeshift_cam_imu_s"]
        output[role] = block
    return output


def residuals(path: Path) -> dict:
    values = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if "[px]:" in line or "[rad/s]:" in line or "[m/s^2]:" in line:
            name, remainder = line.split(":", 1)
            fields = remainder.replace(",", "").split()
            try:
                values[name] = {
                    "mean": float(fields[fields.index("mean") + 1]),
                    "median": float(fields[fields.index("median") + 1]),
                    "std": float(fields[fields.index("std:") + 1]),
                }
            except (ValueError, IndexError):
                continue
    return values


def run() -> Path:
    current_camera = step3.validate_step3_camera(RESULT / "local" / "camera.yaml")
    current_imu = step3.validate_imu(RESULT / "local" / "imu.yaml")
    prior = read_yaml(PRIOR)
    if prior.get("device_serial") != current_camera.get("device_serial"):
        raise ValueError("pose prior belongs to a different device serial")

    reference = pose_reference(prior, current_camera)
    write_yaml(PREPARED / "factory_reference.yaml", reference)
    (PREPARED / "bundle.json").write_text(
        json.dumps({
            "sn": current_camera.get("device_serial"),
            "board": current_camera["board"],
            "camera_model": "equidistant",
            "pose_initialization": "factory",
        }, ensure_ascii=False), encoding="utf-8"
    )

    base_submission = json.loads((RESULT / "local" / "submission.json").read_text(encoding="utf-8"))
    metadata = dict(base_submission["metadata"])
    metadata["pose_initialization"] = "factory"
    job_key = "sol-imucam-eq4-prior-" + time.strftime("%Y%m%d%H%M%S") + "-" + uuid.uuid4().hex[:6]
    archive = RESULT / "local" / (job_key + ".zip")
    filenames = (
        "rgb_left_camera.mp4", "rgb_left_camera.csv",
        "rgb_right_camera.mp4", "rgb_right_camera.csv",
        "gyro_head.csv", "acc_head.csv", "camchain.yaml", "camera_param.yaml",
        "imu0_intrinsics.yaml", "local_report.json", "bundle.json", "factory_reference.yaml",
    )
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as bundle:
        for name in filenames:
            bundle.write(PREPARED / name, arcname=f"{job_key}/{name}")
        for name in ("camera.yaml", "camera_evaluation.json", "imu.yaml", "imu_evaluation.json"):
            bundle.write(RESULT / "local" / name, arcname=f"{job_key}/local/{name}")

    service = step3._service()
    probe = step3.calib_jobs.probe(service)
    if not probe.get("ok"):
        raise ConnectionError(f"calibration server unavailable: {probe}")
    print(f"uploading {archive.stat().st_size / 1e6:.1f} MB as {job_key}", flush=True)
    job_id, _ = step3.calib_jobs._submit(service, archive, metadata)

    def tick(body: dict) -> None:
        print(f"{100 * float(body.get('progress') or 0):.0f}% "
              f"{body.get('message') or body.get('status')}", flush=True)

    final = step3.calib_jobs._poll(
        service, job_key, time.time() + float(service.get("imucam_timeout_s") or 3600), tick
    )
    if str(final.get("status") or "").lower() != "succeeded":
        raise RuntimeError(f"server calibration failed: {final.get('error') or final.get('status')}")

    cloud_dir = RESULT / "cloud" / job_key
    from artifact_transfer import download_all
    download_all(step3.core, service, job_key, cloud_dir)
    chain = next(iter(sorted(cloud_dir.rglob("camchain-imucam*.yaml"))), None)
    if chain is None:
        raise RuntimeError("server returned no camchain-imucam YAML")
    solved = read_yaml(chain)
    step3.validate_cloud_chain(current_camera, solved)
    combined = step3.final_document(current_camera, current_imu, solved, job_id, job_key)
    combined["parameter_source"]["camera_imu"] = "cloud Kalibr imu-cam; same-device prior initialization"
    combined["parameter_source"]["pose_prior"] = str(PRIOR.resolve())
    output = RESULT / "calibration_prior_assisted.yaml"
    write_yaml(output, combined)

    report_file = next(iter(sorted(cloud_dir.rglob("results-imucam*.txt"))), None)
    report = residuals(report_file) if report_file else {}
    time0 = float(solved["cam0"]["timeshift_cam_imu"])
    time1 = float(solved["cam1"]["timeshift_cam_imu"])
    evaluation = {
        "job_id": job_id,
        "job_key": job_key,
        "pose_initialization": "same-device verified calibration",
        "pose_prior": str(PRIOR.resolve()),
        "residuals": report,
        "timeshift_cam0_s": time0,
        "timeshift_cam1_s": time1,
        "timeshift_difference_ms": abs(time0 - time1) * 1000.0,
        "finite_transforms": all(np.isfinite(np.asarray(solved[f"cam{i}"]["T_cam_imu"], float)).all()
                                 for i in (0, 1)),
        "quality_limits": {
            "reprojection_mean_px_max": 2.0,
            "gyroscope_mean_rad_s_max": 0.01,
            "accelerometer_mean_m_s2_max": 0.2,
            "timeshift_difference_ms_max": 5.0,
        },
    }
    reprojection = [v["mean"] for k, v in report.items() if k.startswith("Reprojection error")]
    gyro = next((v["mean"] for k, v in report.items() if k.startswith("Gyroscope error")), math.inf)
    accel = next((v["mean"] for k, v in report.items() if k.startswith("Accelerometer error")), math.inf)
    evaluation["qualified"] = bool(
        len(reprojection) == 2 and max(reprojection) <= 2.0 and gyro <= 0.01 and accel <= 0.2
        and evaluation["timeshift_difference_ms"] <= 5.0 and evaluation["finite_transforms"]
    )
    (RESULT / "prior_assisted_evaluation.json").write_text(
        json.dumps(evaluation, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(output)
    print(json.dumps(evaluation, ensure_ascii=False, indent=2), flush=True)
    return output


if __name__ == "__main__":
    run()
