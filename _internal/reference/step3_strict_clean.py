"""Build a strictly audited Step3 session with affine camera-clock correction."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import sys

import cv2
import numpy as np


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import validate_camera, validate_session  # noqa: E402
import step1_pipeline as pipeline  # noqa: E402
import step3_native_prefilter as prefilter  # noqa: E402


FRAME_RMS_FLOOR_PX = 0.5
FRAME_MAX_PX = 2.0
PAIR_FLOORS = {
    "forward_rms_px": 1.0,
    "backward_rms_px": 1.0,
    "rotation_delta_deg": 0.5,
    "translation_delta_m": 0.005,
}


def corrected_stamp(stamp_ns: int, reference_ns: int, intercept_s: float,
                    drift_s_per_s: float) -> int:
    elapsed_s = (int(stamp_ns) - int(reference_ns)) * 1e-9
    correction_s = intercept_s + drift_s_per_s * elapsed_s
    return int(stamp_ns) + int(round(correction_s * 1e9))


def strict_camera_rows(rows: dict[int, dict]) -> tuple[dict[int, dict], dict]:
    rms = np.asarray([row["rms_px"] for row in rows.values()], float)
    median, mad, limit = pipeline.robust_limit(rms, FRAME_RMS_FLOOR_PX, 4.0)
    kept = {
        frame: row for frame, row in rows.items()
        if row["rms_px"] <= limit and row["max_px"] <= FRAME_MAX_PX
    }
    return kept, {
        "input_frames": len(rows),
        "retained_frames": len(kept),
        "removed_frames": len(rows) - len(kept),
        "rms_median_px": median,
        "rms_mad_px": mad,
        "rms_limit_px": limit,
        "maximum_corner_error_px": FRAME_MAX_PX,
    }


def strict_pairs(pairs: list[dict]) -> tuple[list[dict], dict]:
    limits = {}
    for field, floor in PAIR_FLOORS.items():
        median, mad, limit = pipeline.robust_limit(
            [row[field] for row in pairs], floor, 4.0
        )
        limits[field] = {"median": median, "mad": mad, "limit": limit}
    kept = [
        row for row in pairs
        if all(row[field] <= limits[field]["limit"] for field in limits)
    ]
    return kept, {
        "input_pairs": len(pairs),
        "retained_pairs": len(kept),
        "removed_pairs": len(pairs) - len(kept),
        "limits": limits,
    }


def choose_window(pairs: list[dict], reference_ns: int, intercept_s: float,
                  drift_s_per_s: float, imu_first_ns: int, imu_last_ns: int,
                  duration_s: float) -> tuple[int, int, list[dict]]:
    duration_ns = int(round(duration_s * 1e9))
    enriched = []
    for row in pairs:
        t0 = corrected_stamp(row["cam0_timestamp_ns"], reference_ns,
                             intercept_s, drift_s_per_s)
        t1 = corrected_stamp(row["cam1_timestamp_ns"], reference_ns,
                             intercept_s, drift_s_per_s)
        enriched.append(dict(row, corrected_cam0_timestamp_ns=t0,
                             corrected_cam1_timestamp_ns=t1,
                             corrected_pair_timestamp_ns=(t0 + t1) // 2))
    stamps = np.asarray([row["corrected_pair_timestamp_ns"] for row in enriched], np.int64)
    common_start = max(int(imu_first_ns), int(stamps.min()))
    common_end = min(int(imu_last_ns), int(stamps.max()))
    if common_end - common_start < duration_ns:
        raise ValueError("strict camera/IMU overlap is shorter than the requested duration")
    last_start = common_end - duration_ns
    candidates = np.unique(np.r_[common_start, last_start, stamps])
    candidates = candidates[(candidates >= common_start) & (candidates <= last_start)]
    best = max(
        ((int(np.count_nonzero((stamps >= start) & (stamps < start + duration_ns))),
          -int(start), int(start)) for start in candidates),
        key=lambda row: row[:2],
    )
    start = best[2]
    end = start + duration_ns
    selected = [row for row in enriched
                if start <= row["corrected_pair_timestamp_ns"] < end]
    return start, end, selected


def write_camera(source: Path, target: Path, pairs: list[dict], camera_index: int,
                 size: tuple[int, int]) -> int:
    frame_key = f"cam{camera_index}_frame"
    stamp_key = f"corrected_cam{camera_index}_timestamp_ns"
    selected = {int(row[frame_key]) for row in pairs}
    source_video = source / f"cam{camera_index}_000.mp4"
    cap = cv2.VideoCapture(str(source_video))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    cap.release()
    count = prefilter._encode_selected(
        source_video, target / f"cam{camera_index}_000.mp4", selected, size, fps
    )
    ordered = sorted(pairs, key=lambda row: row[stamp_key])
    if count != len(ordered):
        raise ValueError(f"cam{camera_index}: encoded {count}, expected {len(ordered)}")
    with (target / f"cam{camera_index}.csv").open(
            "w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("frame_index", "segment", "timestamp_ns"))
        writer.writerows((index, 0, row[stamp_key]) for index, row in enumerate(ordered))
    return count


def build(camera_file: Path, source: Path, output: Path, reference_ns: int,
          intercept_s: float, drift_s_per_s: float, duration_s: float = 60.0) -> Path:
    camera = validate_camera(camera_file)
    info = validate_session(source, cameras=True, imu=True)
    if any(len(info[f"cam{i}"]["videos"]) != 1 for i in (0, 1)):
        raise ValueError("strict cleaner currently requires one video per camera")
    fits = [prefilter._fit_of(camera, index) for index in (0, 1)]
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(prefilter._detect_camera, index, source, info,
                               camera["board"], fits[index]) for index in (0, 1)]
        detected = [future.result() for future in futures]
    strict = [strict_camera_rows(item[0]) for item in detected]
    rows = [item[0] for item in strict]
    pairs, _, initial_pair_audit = prefilter._pair_rows(rows, camera, camera["board"])
    pairs, pair_audit = strict_pairs(pairs)
    start, end, selected = choose_window(
        pairs, reference_ns, intercept_s, drift_s_per_s,
        info["imu"]["first_ns"], info["imu"]["last_ns"], duration_s,
    )
    if len(selected) < 300:
        raise ValueError(f"only {len(selected)} strict stereo pairs remain in the best window")

    output.mkdir(parents=True, exist_ok=True)
    counts = [write_camera(source, output, selected, index,
                           tuple(info[f"cam{index}"]["size"])) for index in (0, 1)]
    imu_count = 0
    with (output / "imu_000.csv").open("w", encoding="utf-8", newline="") as target:
        writer = csv.writer(target)
        for source_file in info["imu"]["files"]:
            with source_file.open(encoding="utf-8-sig", newline="") as stream:
                for row in csv.reader(stream):
                    if not row:
                        continue
                    try:
                        stamp = int(row[0])
                    except ValueError:
                        continue
                    if start <= stamp < end:
                        writer.writerow(row)
                        imu_count += 1

    manifest_file = source / "manifest.json"
    manifest = json.loads(manifest_file.read_text(encoding="utf-8-sig")) \
        if manifest_file.is_file() else {}
    manifest["session_id"] = output.name
    manifest["notes"] = "Strict Step3 stereo-pair cleanup with affine camera-clock correction"
    manifest["total_duration_sec"] = duration_s
    manifest["camera_clock_correction"] = {
        "convention": "corrected_camera_timestamp = recorded_timestamp + intercept + drift * elapsed",
        "reference_timestamp_ns": int(reference_ns),
        "intercept_s": float(intercept_s),
        "drift_s_per_s": float(drift_s_per_s),
    }
    if manifest.get("clips"):
        manifest["clips"][0]["duration_sec"] = duration_s
        manifest["clips"][0]["video"] = ["cam0_000.mp4", "cam1_000.mp4"]
        manifest["clips"][0]["imu"] = {
            "file": "imu_000.csv", "rate_hz": 400, "sample_count": imu_count,
        }
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False), encoding="utf-8"
    )
    validated = validate_session(output, cameras=True, imu=True)
    audit = {
        "schema": "step3-strict-clean/v1",
        "source": str(source.resolve()),
        "camera_parameters": str(camera_file.resolve()),
        "clock_correction": manifest["camera_clock_correction"],
        "camera_native_detection": [item[1] for item in detected],
        "camera_strict_filter": [item[1] for item in strict],
        "initial_pair_audit": initial_pair_audit,
        "strict_pair_filter": pair_audit,
        "selected_window": {
            "start_timestamp_ns": start,
            "end_timestamp_ns": end,
            "duration_s": duration_s,
            "stereo_pairs": len(selected),
            "camera_frames": counts,
            "imu_samples": imu_count,
        },
        "removed": {
            "native_or_pnp_cam0": info["cam0"]["frames"] - strict[0][1]["retained_frames"],
            "native_or_pnp_cam1": info["cam1"]["frames"] - strict[1][1]["retained_frames"],
            "strict_stereo_pairs": pair_audit["removed_pairs"],
            "outside_best_60s_pairs": len(pairs) - len(selected),
        },
        "retained_pair_frames": [{
            "cam0_source_frame": int(row["cam0_frame"]),
            "cam1_source_frame": int(row["cam1_frame"]),
            "cam0_timestamp_ns": int(row["corrected_cam0_timestamp_ns"]),
            "cam1_timestamp_ns": int(row["corrected_cam1_timestamp_ns"]),
        } for row in selected],
        "validated_frames": [validated["cam0"]["frames"], validated["cam1"]["frames"]],
    }
    (output / "strict_cleanup_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference-ns", type=int, required=True)
    parser.add_argument("--intercept-s", type=float, required=True)
    parser.add_argument("--drift-s-per-s", type=float, required=True)
    parser.add_argument("--duration-s", type=float, default=60.0)
    args = parser.parse_args()
    print(build(args.camera, args.source, args.output, args.reference_ns,
                args.intercept_s, args.drift_s_per_s, args.duration_s))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
