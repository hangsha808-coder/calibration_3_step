from pathlib import Path
import json
import re
import shutil

import cv2
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS = {
    "cam0_self": "cam0 self reprojection",
    "cam1_self": "cam1 self reprojection",
    "cam0_to_cam1": "cam0 pose to cam1",
    "cam1_to_cam0": "cam1 pose to cam0",
}
STATISTICS = ("mean", "rms", "p95")


def safe_identifier(value: str) -> str:
    value = re.sub(r"[^0-9A-Za-z._-]+", "_", str(value).strip()).strip("._-")
    if not value:
        raise ValueError("设备/数据唯一标识不能为空")
    return value


def _heatmap(grid: list[dict], metric: str, statistic: str, destination: Path) -> None:
    values = np.full((8, 8), np.nan, dtype=float)
    counts = np.zeros((8, 8), dtype=int)
    for entry in grid:
        if entry.get("metric") == metric and int(entry.get("n") or 0) > 0:
            row, column = int(entry["row"]), int(entry["column"])
            values[row, column] = float(entry.get(statistic) or 0)
            counts[row, column] = int(entry["n"])
    valid = np.isfinite(values)
    if not valid.any():
        return
    cell, header, legend = 120, 90, 170
    grid_px = cell * 8
    canvas = np.full((header + grid_px, grid_px + legend, 3), 255, np.uint8)
    minimum, maximum = float(np.nanmin(values)), float(np.nanmax(values))
    span = max(maximum - minimum, 1e-12)
    normalized = np.where(valid, (values - minimum) / span * 255, 0).astype(np.uint8)
    colors = cv2.applyColorMap(normalized, cv2.COLORMAP_TURBO)
    for row in range(8):
        for column in range(8):
            x0, y0 = column * cell, header + row * cell
            if valid[row, column]:
                color = tuple(int(v) for v in colors[row, column])
                cv2.rectangle(canvas, (x0, y0), (x0 + cell, y0 + cell), color, -1)
                value = values[row, column]
                luminance = 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2]
                text_color = (0, 0, 0) if luminance > 150 else (255, 255, 255)
                cv2.putText(canvas, f"{value:.3f}", (x0 + 17, y0 + 55), cv2.FONT_HERSHEY_SIMPLEX, .58, text_color, 2, cv2.LINE_AA)
                cv2.putText(canvas, f"n={counts[row, column]}", (x0 + 30, y0 + 88), cv2.FONT_HERSHEY_SIMPLEX, .42, text_color, 1, cv2.LINE_AA)
            else:
                cv2.rectangle(canvas, (x0, y0), (x0 + cell, y0 + cell), (220, 220, 220), -1)
                cv2.putText(canvas, "N/A", (x0 + 40, y0 + 65), cv2.FONT_HERSHEY_SIMPLEX, .5, (90, 90, 90), 1, cv2.LINE_AA)
            cv2.rectangle(canvas, (x0, y0), (x0 + cell, y0 + cell), (40, 40, 40), 1)
    title = f"{METRICS[metric]} - {statistic.upper()} (px)"
    cv2.putText(canvas, title, (18, 40), cv2.FONT_HERSHEY_SIMPLEX, .75, (20, 20, 20), 2, cv2.LINE_AA)
    cv2.putText(canvas, "Each cell shows error value and observation count", (18, 70), cv2.FONT_HERSHEY_SIMPLEX, .46, (60, 60, 60), 1, cv2.LINE_AA)
    gradient = np.linspace(255, 0, grid_px, dtype=np.uint8).reshape(-1, 1)
    gradient = cv2.applyColorMap(gradient, cv2.COLORMAP_TURBO)
    gradient = cv2.resize(gradient, (45, grid_px))
    gx = grid_px + 25
    canvas[header:header + grid_px, gx:gx + 45] = gradient
    cv2.putText(canvas, f"{maximum:.3f}", (gx + 55, header + 15), cv2.FONT_HERSHEY_SIMPLEX, .42, (20, 20, 20), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"{minimum:.3f}", (gx + 55, header + grid_px - 5), cv2.FONT_HERSHEY_SIMPLEX, .42, (20, 20, 20), 1, cv2.LINE_AA)
    cv2.putText(canvas, "px", (gx + 55, header + grid_px // 2), cv2.FONT_HERSHEY_SIMPLEX, .48, (20, 20, 20), 1, cv2.LINE_AA)
    encoded, data = cv2.imencode(".png", canvas)
    if not encoded:
        raise RuntimeError(f"无法生成重投影误差图片: {metric}/{statistic}")
    destination.write_bytes(data.tobytes())


def _delivery_document(calibration: dict, quality: dict) -> dict:
    cameras = {}
    for name in ("cam0", "cam1"):
        source = calibration["camera"][name]
        cameras[name] = {
            "camera_model": source["camera_model"],
            "distortion_model": source["distortion_model"],
            "intrinsics": source["intrinsics"],
            "distortion_coeffs": source["distortion_coeffs"],
            "resolution": source["resolution"],
            "T_cam_imu": source["T_cam_imu"],
            "timeshift_cam_imu_s": source["timeshift_cam_imu_s"],
        }
    imu = calibration["imu"]
    allan = imu.get("allan") or {}
    return {
        "schema_version": 1,
        "device_serial": calibration.get("device_serial"),
        "coordinate_conventions": {
            "T_cam_imu": "transforms a point from the IMU frame to the camera frame",
            "T_cam1_cam0": "transforms a point from cam0 to cam1",
            "timeshift_cam_imu_s": "t_imu = t_camera + timeshift_cam_imu_s",
        },
        "camera": cameras,
        "stereo": {
            "T_cam1_cam0": calibration["stereo"]["T_cam1_cam0"],
            "baseline_m": calibration["stereo"].get("baseline_m"),
        },
        "imu": {
            "rate_hz": imu.get("rate_hz"),
            "gravity_reference_m_s2": imu.get("gravity_reference_m_s2"),
            "gyroscope": {
                "bias_rad_s": imu["gyroscope"]["bias_rad_s"],
                "noise_density": (allan.get("gyro") or {}).get("noise_density"),
                "random_walk": (allan.get("gyro") or {}).get("random_walk"),
            },
            "accelerometer": {
                "bias_m_s2": imu["accelerometer"]["bias_m_s2"],
                "correction_matrix": imu["accelerometer"]["correction_matrix"],
                "noise_density": (allan.get("accel") or {}).get("noise_density"),
                "random_walk": (allan.get("accel") or {}).get("random_walk"),
            },
        },
    }


def publish_step3(source: Path, identifier: str | None = None, project_root: Path | None = None) -> Path:
    project_root = Path(project_root or PROJECT_ROOT)
    source = Path(source).resolve()
    identifier = safe_identifier(identifier or source.parent.name)
    calibration_file = source / "calibration.yaml"
    quality_file = source / "step3_quality_report.json"
    camera_file = source / "local" / "camera.yaml"
    imu_file = source / "local" / "imu.yaml"
    camera_eval_file = source / "local" / "camera_evaluation.json"
    for required in (calibration_file, quality_file, camera_file, imu_file, camera_eval_file):
        if not required.is_file():
            raise FileNotFoundError(required)
    quality = json.loads(quality_file.read_text(encoding="utf-8-sig"))
    if quality.get("qualified") is not True:
        raise ValueError("Step3 未通过质量门限，不生成正式报告")
    destination = project_root / "report" / identifier
    check = destination / "check"
    if check.exists():
        shutil.rmtree(check)
    check.mkdir(parents=True, exist_ok=True)
    calibration = yaml.safe_load(calibration_file.read_text(encoding="utf-8-sig"))
    delivery = _delivery_document(calibration, quality)
    (destination / "validation.yaml").write_text(
        yaml.safe_dump(delivery, allow_unicode=True, sort_keys=False), encoding="utf-8")
    evaluation = json.loads(camera_eval_file.read_text(encoding="utf-8-sig"))
    grid = (evaluation.get("heldout_evaluation") or {}).get("spatial_grid_8x8") or []
    if not grid:
        raise ValueError("相机评价缺少 spatial_grid_8x8，无法生成报告图片")
    for metric in METRICS:
        metric_directory = check / metric
        metric_directory.mkdir(parents=True, exist_ok=True)
        for statistic in STATISTICS:
            _heatmap(grid, metric, statistic, metric_directory / f"{statistic}_px.png")
    return destination


def record_result(stage: str, source: Path, project_root=None, provenance=None):
    if stage != "relative_pose":
        return Path(source)
    return publish_step3(source, project_root=project_root)
