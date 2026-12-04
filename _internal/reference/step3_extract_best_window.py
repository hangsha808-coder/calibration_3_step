"""Extract the highest-quality contiguous time window for Step3."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path
import sys

import cv2
import numpy as np


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import validate_session  # noqa: E402
from step3_native_prefilter import _encode_selected  # noqa: E402


def _camera_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or "timestamp_ns" not in rows[0]:
        raise ValueError(f"{path}: no timestamped camera rows")
    return rows


def _quality_times(evidence: Path):
    camera_times = []
    for camera in (0, 1):
        rows = _camera_rows(evidence / f"cam{camera}.csv")
        camera_times.append(np.asarray([int(row["timestamp_ns"]) for row in rows], np.int64))
    with gzip.open(evidence / "native_prefilter_diagnostics.json.gz", "rt", encoding="utf-8") as stream:
        diagnostics = json.load(stream)
    pair_times = np.asarray(
        [int(row["cam0_timestamp_ns"]) for row in diagnostics["selected_pairs"]], np.int64
    )
    return camera_times, pair_times


def _choose_window(source_info: dict, quality_times: list[np.ndarray], pair_times: np.ndarray,
                   duration_seconds: float):
    duration_ns = int(round(duration_seconds * 1e9))
    common_start = max(source_info["cam0"]["stamps"][0], source_info["cam1"]["stamps"][0],
                       source_info["imu"]["first_ns"])
    common_end = min(source_info["cam0"]["stamps"][-1], source_info["cam1"]["stamps"][-1],
                     source_info["imu"]["last_ns"])
    if common_end - common_start < duration_ns:
        raise ValueError(f"common camera/IMU overlap is shorter than {duration_seconds:.3f} seconds")
    last_start = common_end - duration_ns
    candidates = np.unique(np.r_[common_start, last_start, quality_times[0], quality_times[1], pair_times])
    candidates = candidates[(candidates >= common_start) & (candidates <= last_start)]
    best = None
    for start in candidates:
        end = int(start) + duration_ns
        camera_counts = [int(np.count_nonzero((values >= start) & (values < end)))
                         for values in quality_times]
        pair_count = int(np.count_nonzero((pair_times >= start) & (pair_times < end)))
        score = camera_counts[0] + camera_counts[1] + 2 * pair_count
        candidate = (score, pair_count, sum(camera_counts), int(start), camera_counts)
        if best is None or candidate[:4] > best[:4]:
            best = candidate
    score, pair_count, _, start, camera_counts = best
    return start, start + duration_ns, {
        "score": score, "valid_camera_frames": camera_counts,
        "valid_stereo_pairs": pair_count,
    }


def extract(source: Path, evidence: Path, output: Path, duration_seconds: float) -> Path:
    source = source.resolve()
    evidence = evidence.resolve()
    output = output.resolve()
    if duration_seconds <= 0:
        raise ValueError("duration_seconds must be positive")
    info = validate_session(source, cameras=True, imu=True)
    quality_times, pair_times = _quality_times(evidence)
    start, end, quality = _choose_window(info, quality_times, pair_times, duration_seconds)
    output.mkdir(parents=True, exist_ok=True)

    selected_counts = []
    for camera in (0, 1):
        if len(info[f"cam{camera}"]["videos"]) != 1:
            raise ValueError("window extraction currently requires one video segment per camera")
        rows = _camera_rows(source / f"cam{camera}.csv")
        selected_rows = [row for row in rows if start <= int(row["timestamp_ns"]) < end]
        selected = {int(row["frame_index"]) for row in selected_rows}
        video = info[f"cam{camera}"]["videos"][0]
        fps = float(cv2.VideoCapture(str(video)).get(cv2.CAP_PROP_FPS))
        count = _encode_selected(video, output / f"cam{camera}_000.mp4", selected,
                                 tuple(info[f"cam{camera}"]["size"]), fps)
        if count != len(selected_rows):
            raise ValueError(f"cam{camera}: encoded {count}, expected {len(selected_rows)}")
        with (output / f"cam{camera}.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("frame_index", "segment", "timestamp_ns"))
            writer.writerows((index, 0, row["timestamp_ns"])
                             for index, row in enumerate(selected_rows))
        selected_counts.append(count)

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

    manifest_path = source / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig")) if manifest_path.is_file() else {}
    manifest["session_id"] = output.name
    manifest["notes"] = "Best contiguous Step3 window selected by native-tag and stereo quality"
    manifest["total_duration_sec"] = duration_seconds
    if manifest.get("clips"):
        manifest["clips"][0]["duration_sec"] = duration_seconds
        manifest["clips"][0]["video"] = ["cam0_000.mp4", "cam1_000.mp4"]
        manifest["clips"][0]["imu"] = {"file": "imu_000.csv", "rate_hz": 200,
                                         "sample_count": imu_count}
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False), encoding="utf-8"
    )
    validated = validate_session(output, cameras=True, imu=True)
    report = {
        "schema": "step3-best-contiguous-window/v1", "source": str(source),
        "quality_evidence": str(evidence), "output": str(output),
        "duration_seconds": duration_seconds, "start_timestamp_ns": start,
        "end_timestamp_ns": end, **quality,
        "selected_camera_frames": selected_counts, "selected_imu_samples": imu_count,
        "validated_overlap_seconds": (
            min(validated["cam0"]["stamps"][-1], validated["cam1"]["stamps"][-1],
                validated["imu"]["last_ns"])
            - max(validated["cam0"]["stamps"][0], validated["cam1"]["stamps"][0],
                  validated["imu"]["first_ns"])
        ) * 1e-9,
    }
    (output / "window_selection.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--duration-seconds", type=float, default=60.0)
    args = parser.parse_args()
    print(extract(args.source, args.evidence, args.output, args.duration_seconds))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
