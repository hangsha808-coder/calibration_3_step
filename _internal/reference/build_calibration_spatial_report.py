"""Render Step1 8x8 reprojection maps and publish one scored calibration YAML."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import yaml


METRICS = {
    "cam0_self": "Cam0 self reprojection",
    "cam1_self": "Cam1 self reprojection",
    "cam0_to_cam1": "Cam0 pose to Cam1",
    "cam1_to_cam0": "Cam1 pose to Cam0",
}
STATS = {"rms": "RMS", "mean": "Mean", "p95": "P95"}


def _score(value, limit):
    if value is None or not math.isfinite(float(value)):
        return 0.0
    return round(max(0.0, min(100.0, 100.0 * (1.0 - float(value) / float(limit)))), 2)


def _grade(score):
    return "A" if score >= 90 else "B" if score >= 80 else "C" if score >= 70 else "D" if score >= 60 else "F"


def _render(rows, metric, field, output, image_size, upper=None, subtitle=None):
    values = {(int(row["row"]), int(row["column"])): row for row in rows if row["metric"] == metric}
    finite = [float(row[field]) for row in values.values() if row.get(field) is not None]
    upper = float(upper) if upper is not None else (max(finite) if finite else 1.0)
    upper = max(upper, 0.01)
    cell, top, right = 130, 150, 110
    canvas = np.full((top + 8 * cell + 80, 8 * cell + right, 3), 245, np.uint8)
    cv2.putText(canvas, f"8x8 | {METRICS[metric]} | {STATS[field]} (px)",
                (25, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (25, 25, 25), 2, cv2.LINE_AA)
    detail = subtitle or f"Image {image_size[0]}x{image_size[1]}"
    cv2.putText(canvas, f"{detail} | gray = no held-out corners | scale 0-{upper:.3f} px",
                (25, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (70, 70, 70), 1, cv2.LINE_AA)
    for row in range(8):
        for column in range(8):
            y0, x0 = top + row * cell, column * cell
            item = values.get((row, column))
            if item is None:
                color = (185, 185, 185); label = "NA"; count = "n=0"
            else:
                value = float(item[field])
                color = tuple(int(v) for v in cv2.applyColorMap(
                    np.array([[round(255 * value / upper)]], np.uint8), cv2.COLORMAP_TURBO)[0, 0])
                label = f"{value:.3f}"; count = f"n={int(item['n'])}"
            cv2.rectangle(canvas, (x0, y0), (x0 + cell, y0 + cell), color, -1)
            cv2.rectangle(canvas, (x0, y0), (x0 + cell, y0 + cell), (35, 35, 35), 1)
            brightness = sum(color) / 3
            ink = (20, 20, 20) if brightness > 135 else (255, 255, 255)
            cv2.putText(canvas, label, (x0 + 24, y0 + 56), cv2.FONT_HERSHEY_SIMPLEX, 0.58, ink, 2, cv2.LINE_AA)
            cv2.putText(canvas, count, (x0 + 35, y0 + 88), cv2.FONT_HERSHEY_SIMPLEX, 0.42, ink, 1, cv2.LINE_AA)
            cv2.putText(canvas, f"r{row} c{column}", (x0 + 34, y0 + 113), cv2.FONT_HERSHEY_SIMPLEX, 0.36, ink, 1, cv2.LINE_AA)
    for index in range(8):
        cv2.putText(canvas, f"C{index}", (index * cell + 52, top - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40,40,40), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"R{index}", (8 * cell + 16, top + index * cell + 70), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40,40,40), 1, cv2.LINE_AA)
    output.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", canvas)
    if not ok:
        raise RuntimeError(f"cannot write {output}")
    output.write_bytes(encoded.tobytes())


def build(camera_eval_path, imu_eval_path, calibration_path, step3_quality_path, output):
    camera_eval = json.loads(Path(camera_eval_path).read_text(encoding="utf-8-sig"))
    imu_eval = json.loads(Path(imu_eval_path).read_text(encoding="utf-8-sig"))
    calibration = yaml.safe_load(Path(calibration_path).read_text(encoding="utf-8-sig"))
    step3 = json.loads(Path(step3_quality_path).read_text(encoding="utf-8-sig"))
    grid = camera_eval["heldout_evaluation"].get("spatial_grid_8x8") or []
    if not grid:
        raise ValueError("camera evaluation does not contain spatial_grid_8x8")
    image_size = camera_eval["image_size"]
    output = Path(output)
    for metric in METRICS:
        for field in STATS:
            _render(grid, metric, field, output / "spatial_8x8" / metric / f"{field}_px.png", image_size)

    global_metrics = camera_eval["heldout_evaluation"]["metrics"]
    camera_scores = {}
    for metric, values in global_metrics.items():
        limit = 3.0 if metric.endswith("_self") else 5.0
        rms_score = _score(values.get("rms"), limit)
        p95_score = _score(values.get("p95"), limit)
        total = round(0.6 * rms_score + 0.4 * p95_score, 2)
        camera_scores[metric] = {"metrics_px": values, "limit_px": limit,
                                 "score": total, "grade": _grade(total)}
    camera_score = round(float(np.mean([v["score"] for v in camera_scores.values()])), 2)

    accel = imu_eval.get("accelerometer_fit") or {}
    static = imu_eval.get("static") or {}
    imu_checks = {
        "qualified": 100.0 if imu_eval.get("qualified") is True else 0.0,
        "gravity_rms": _score(accel.get("gravity_rms_m_s2"), 0.02),
        "gravity_max": _score(accel.get("gravity_max_m_s2"), 0.05),
        "static_duration": min(100.0, 100.0 * float(static.get("seconds") or 0) / 5.0),
    }
    imu_score = round(float(np.mean(list(imu_checks.values()))), 2)
    cloud_checks = []
    for check in step3.get("checks") or []:
        score = _score(check.get("value"), check.get("limit"))
        cloud_checks.append({**check, "score": score, "grade": _grade(score)})
    cloud_score = round(float(np.mean([c["score"] for c in cloud_checks])), 2) if cloud_checks else 0.0
    overall = round(0.45 * camera_score + 0.25 * imu_score + 0.30 * cloud_score, 2)
    calibration["evaluation_summary"] = {
        "scoring_version": "calibration-score/v1",
        "score_definition": "linear remaining margin to each production limit; overall = 45% camera + 25% IMU + 30% camera-IMU",
        "camera": {"score": camera_score, "grade": _grade(camera_score), "four_error_types": camera_scores},
        "imu": {"score": imu_score, "grade": _grade(imu_score), "checks": imu_checks,
                "qualified": imu_eval.get("qualified"), "preprocessing": imu_eval.get("preprocessing")},
        "camera_imu": {"score": cloud_score, "grade": _grade(cloud_score),
                       "qualified": step3.get("qualified"), "checks": cloud_checks},
        "overall": {"score": overall, "grade": _grade(overall)},
        "spatial_maps": {"grid": "8x8", "directory": "spatial_8x8",
                         "statistics": ["rms_px", "mean_px", "p95_px"]},
    }
    output.mkdir(parents=True, exist_ok=True)
    result = output / "calibration_scored.yaml"
    result.write_text(yaml.safe_dump(calibration, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera-eval", type=Path, required=True)
    parser.add_argument("--imu-eval", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--step3-quality", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(build(args.camera_eval, args.imu_eval, args.calibration, args.step3_quality, args.output))


if __name__ == "__main__":
    main()
