"""Build a high-quality native-AprilTag motion take for Step3.

No inverse-projection detections are created.  Native detections use the Step1
subpixel detector, fixed-intrinsic robust PnP, whole-tag residual gating and
locked-stereo consistency before selected frames are re-encoded for Kalibr.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

import cv2
import numpy as np


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import ffmpeg_executable, read_yaml, validate_camera, validate_session  # noqa: E402
import step1_pipeline as pipeline  # noqa: E402
import stereo_method as method  # noqa: E402


TAG_GATE_PX = 5.0
PAIR_TOLERANCE_NS = 2_000_000
MIN_TAGS = 8
MIN_COVERAGE = 0.012


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def _fit_of(camera: dict, index: int) -> dict:
    block = camera["camera"][f"cam{index}"]
    fx, fy, cx, cy = map(float, block["intrinsics"])
    return {
        "K": np.asarray([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], float),
        "D": np.asarray(block["distortion_coeffs"], float).reshape(4, 1),
    }


def _pose_row(tags: dict, board: dict, fit: dict, size: tuple[int, int]):
    if len(tags) < MIN_TAGS:
        return None, "fewer_than_8_tags"
    tags = dict(tags)
    for _ in range(2):
        ids = sorted(tags)
        obj = np.concatenate([method.object_for(tag, board) for tag in ids])
        img = np.concatenate([tags[tag] for tag in ids]).astype(float)
        if cv2.contourArea(cv2.convexHull(img.astype("float32"))) <= size[0] * size[1] * MIN_COVERAGE:
            return None, "insufficient_board_coverage"
        try:
            rv, tv, delta = method.pose(obj, img, fit["K"], fit["D"])
        except (ValueError, cv2.error):
            return None, "pnp_failed"
        camera_points = obj @ cv2.Rodrigues(rv)[0].T + tv
        if not np.isfinite(camera_points).all() or np.min(camera_points[:, 2]) <= 1e-6:
            return None, "nonphysical_pose"
        corner_error = np.linalg.norm(delta, axis=1)
        keep = np.max(corner_error.reshape(-1, 4), axis=1) <= TAG_GATE_PX
        if np.all(keep):
            return {
                "tags": tags, "rv": rv, "tv": tv,
                "rms_px": float(np.sqrt(np.mean(corner_error ** 2))),
                "p95_px": float(np.percentile(corner_error, 95)),
                "max_px": float(np.max(corner_error)),
                "coverage": float(cv2.contourArea(cv2.convexHull(img.astype("float32"))) /
                                  (size[0] * size[1])),
            }, None
        tags = {tag: tags[tag] for tag, accepted in zip(ids, keep) if accepted}
        if len(tags) < MIN_TAGS:
            return None, "fewer_than_8_tags_after_5px_gate"
    return None, "tag_gate_did_not_converge"


def _detect_camera(index: int, session: Path, info: dict, board: dict, fit: dict):
    detector = method.detector(board["tag_border_bits"], board["tag_family"])
    stamps = info[f"cam{index}"]["stamps"]
    size = tuple(info[f"cam{index}"]["size"])
    records, rejected = {}, {}
    frame = 0
    for video in info[f"cam{index}"]["videos"]:
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            raise ValueError(f"cannot open {video}")
        try:
            while True:
                ok, image = cap.read()
                if not ok:
                    break
                if frame >= len(stamps):
                    raise ValueError(f"cam{index}: decoded more frames than timestamps")
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                tags = method.native_tags(gray, detector, board)
                row, reason = _pose_row(tags, board, fit, size)
                if row is None:
                    rejected[frame] = reason
                else:
                    records[frame] = dict(row, frame=frame, timestamp_ns=int(stamps[frame]))
                frame += 1
        finally:
            cap.release()
    if abs(frame - len(stamps)) > max(2, int(frame * .01)):
        raise ValueError(f"cam{index}: decoded {frame} frames but has {len(stamps)} timestamps")
    values = np.asarray([row["rms_px"] for row in records.values()], float)
    median, mad, limit = pipeline.robust_limit(values, 2.0)
    retained = {
        frame: row for frame, row in records.items() if row["rms_px"] <= limit
    }
    for frame, row in records.items():
        if frame not in retained:
            rejected[frame] = "frame_robust_rms_gate"
    return retained, {
        "camera": index, "decoded_frames": frame, "pnp_valid_frames": len(records),
        "retained_frames": len(retained), "rejected_by_reason": dict(
            (reason, list(rejected.values()).count(reason)) for reason in sorted(set(rejected.values()))
        ),
        "frame_rms_gate": {"median_px": median, "mad_px": mad, "limit_px": limit},
    }


def _pair_rows(rows: list[dict], camera: dict, board: dict):
    left = sorted(rows[0].values(), key=lambda row: row["timestamp_ns"])
    right = sorted(rows[1].values(), key=lambda row: row["timestamp_ns"])
    right_stamps = np.asarray([row["timestamp_ns"] for row in right], np.int64)
    stereo = np.asarray(camera["stereo"]["T_cam1_cam0"], float)
    rotation, translation = stereo[:3, :3], stereo[:3, 3]
    fits = [_fit_of(camera, index) for index in (0, 1)]
    candidates = []
    used_right = set()
    for row0 in left:
        position = int(np.searchsorted(right_stamps, row0["timestamp_ns"]))
        choices = [p for p in (position - 1, position) if 0 <= p < len(right)]
        if not choices:
            continue
        choice = min(choices, key=lambda p: abs(int(right_stamps[p]) - row0["timestamp_ns"]))
        row1 = right[choice]
        if row1["frame"] in used_right:
            continue
        skew = int(row1["timestamp_ns"]) - int(row0["timestamp_ns"])
        if abs(skew) > PAIR_TOLERANCE_NS:
            continue
        shared = sorted(set(row0["tags"]) & set(row1["tags"]))
        if len(shared) < MIN_TAGS:
            continue
        obj = np.concatenate([method.object_for(tag, board) for tag in shared])
        img0 = np.concatenate([row0["tags"][tag] for tag in shared])
        img1 = np.concatenate([row1["tags"][tag] for tag in shared])
        r0 = cv2.Rodrigues(np.asarray(row0["rv"], float))[0]
        r1 = cv2.Rodrigues(np.asarray(row1["rv"], float))[0]
        projected1 = method.project(obj, cv2.Rodrigues(rotation @ r0)[0].ravel(),
                                    rotation @ np.asarray(row0["tv"]) + translation,
                                    fits[1]["K"], fits[1]["D"])
        projected0 = method.project(obj, cv2.Rodrigues(rotation.T @ r1)[0].ravel(),
                                    rotation.T @ (np.asarray(row1["tv"]) - translation),
                                    fits[0]["K"], fits[0]["D"])
        error01 = np.linalg.norm(projected1 - img1, axis=1)
        error10 = np.linalg.norm(projected0 - img0, axis=1)
        tag_keep = ((np.max(error01.reshape(-1, 4), axis=1) <= TAG_GATE_PX) &
                    (np.max(error10.reshape(-1, 4), axis=1) <= TAG_GATE_PX))
        if int(np.count_nonzero(tag_keep)) < MIN_TAGS:
            continue
        measured_r = r1 @ r0.T
        measured_t = np.asarray(row1["tv"]) - measured_r @ np.asarray(row0["tv"])
        rotation_delta = math.degrees(float(np.linalg.norm(cv2.Rodrigues(measured_r @ rotation.T)[0])))
        translation_delta = float(np.linalg.norm(measured_t - translation))
        candidates.append({
            "cam0_frame": row0["frame"], "cam1_frame": row1["frame"],
            "cam0_timestamp_ns": row0["timestamp_ns"], "cam1_timestamp_ns": row1["timestamp_ns"],
            "skew_ms": skew * 1e-6, "shared_tags": len(shared),
            "accepted_shared_tags": int(np.count_nonzero(tag_keep)),
            "forward_rms_px": float(np.sqrt(np.mean(error01[np.repeat(tag_keep, 4)] ** 2))),
            "backward_rms_px": float(np.sqrt(np.mean(error10[np.repeat(tag_keep, 4)] ** 2))),
            "rotation_delta_deg": rotation_delta, "translation_delta_m": translation_delta,
        })
        used_right.add(row1["frame"])
    if len(candidates) < 12:
        raise ValueError(f"only {len(candidates)} synchronized native-tag pairs passed initial gates")
    gates = {}
    for field, floor in (("forward_rms_px", 2.0), ("backward_rms_px", 2.0),
                         ("rotation_delta_deg", 2.0), ("translation_delta_m", .02)):
        gates[field] = pipeline.robust_limit([row[field] for row in candidates], floor, 6.0)
    accepted = [
        row for row in candidates
        if all(row[field] <= gates[field][2] for field in gates)
    ]
    rejected = [
        row for row in candidates
        if any(row[field] > gates[field][2] for field in gates)
    ]
    if len(accepted) < 12:
        raise ValueError(f"only {len(accepted)} stereo pairs remain after robust consistency gates")
    return accepted, rejected, {
        "initial_pairs": len(candidates), "accepted_pairs": len(accepted),
        "rejected_pairs": len(candidates) - len(accepted),
        "gates": {field: {"median": value[0], "mad": value[1], "limit": value[2]}
                  for field, value in gates.items()},
    }


def _select_with_required(available: list[int], required: set[int], count: int) -> list[int]:
    available = sorted(set(available))
    required = set(required) & set(available)
    if count < len(required):
        raise ValueError(f"selection target {count} is below {len(required)} required stereo frames")
    optional = [frame for frame in available if frame not in required]
    need = count - len(required)
    if need >= len(optional):
        chosen = optional
    elif need:
        indices = np.linspace(0, len(optional) - 1, need).round().astype(int)
        chosen = [optional[index] for index in indices]
    else:
        chosen = []
    return sorted(required | set(chosen))


def _encode_selected(source: Path, target: Path, selected: set[int], size: tuple[int, int], fps: float):
    ffmpeg = ffmpeg_executable()
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required to encode filtered Step3 video")
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
               "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{size[0]}x{size[1]}",
               "-r", f"{fps:.8f}", "-i", "pipe:0", "-an", "-c:v", "libx264",
               "-preset", "fast", "-crf", "10", "-pix_fmt", "yuv420p", str(target)]
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                               stderr=subprocess.PIPE)
    cap = cv2.VideoCapture(str(source))
    written = 0
    try:
        frame = 0
        while True:
            ok, image = cap.read()
            if not ok:
                break
            if frame in selected:
                process.stdin.write(image.tobytes())
                written += 1
            frame += 1
        process.stdin.close()
        error = process.stderr.read().decode("utf-8", errors="replace")
        code = process.wait()
        if code:
            raise RuntimeError(f"ffmpeg failed: {error[-500:]}")
    finally:
        cap.release()
        if process.poll() is None:
            process.kill()
    return written


def _copy_or_link(source: Path, target: Path):
    if target.exists():
        return
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def build(camera_file: Path, session: Path, output: Path,
          duration_seconds: float | None = None) -> Path:
    camera = validate_camera(camera_file)
    info = validate_session(session, cameras=True, imu=True)
    board = camera["board"]
    fits = [_fit_of(camera, index) for index in (0, 1)]
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(_detect_camera, index, session, info, board, fits[index])
                   for index in (0, 1)]
        detected = [future.result() for future in futures]
    rows = [item[0] for item in detected]
    pairs, rejected_pairs, pair_diagnostics = _pair_rows(rows, camera, board)

    rejected_frames = [
        {row[f"cam{index}_frame"] for row in rejected_pairs} for index in (0, 1)
    ]
    required_frames = [
        {row[f"cam{index}_frame"] for row in pairs} for index in (0, 1)
    ]
    available_frames = [
        [frame for frame in rows[index] if frame not in rejected_frames[index]]
        for index in (0, 1)
    ]
    target_count = min(map(len, available_frames))
    source_fps = [
        float(1e9 / np.median(np.diff(np.asarray(info[f"cam{index}"]["stamps"], np.int64))))
        for index in (0, 1)
    ]
    if duration_seconds is not None:
        if not np.isfinite(duration_seconds) or duration_seconds <= 0:
            raise ValueError("duration_seconds must be positive")
        target_count = min(target_count, int(round(duration_seconds * min(source_fps))))
    selected_frames = [
        _select_with_required(available_frames[index], required_frames[index], target_count)
        for index in (0, 1)
    ]

    output.mkdir(parents=True, exist_ok=True)
    for index in (0, 1):
        selected_rows = sorted(
            (rows[index][frame] for frame in selected_frames[index]),
            key=lambda row: row["timestamp_ns"],
        )
        selected = {row["frame"] for row in selected_rows}
        source_video = info[f"cam{index}"]["videos"][0]
        fps = cv2.VideoCapture(str(source_video)).get(cv2.CAP_PROP_FPS)
        target_video = output / f"cam{index}_000.mp4"
        count = _encode_selected(source_video, target_video, selected,
                                 tuple(info[f"cam{index}"]["size"]), fps)
        if count != len(selected_rows):
            raise ValueError(f"cam{index}: encoded {count}, expected {len(selected_rows)}")
        with (output / f"cam{index}.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("frame_index", "segment", "timestamp_ns"))
            writer.writerows((new_index, 0, row["timestamp_ns"])
                             for new_index, row in enumerate(selected_rows))

    for source in info["imu"]["files"]:
        _copy_or_link(source, output / source.name)
    source_manifest = session / "manifest.json"
    manifest = json.loads(source_manifest.read_text(encoding="utf-8-sig")) if source_manifest.is_file() else {}
    manifest["session_id"] = output.name
    manifest["notes"] = "Step3 native-tag quality prefilter; no inverse-projection detections"
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    validate_session(output, cameras=True, imu=True)

    diagnostics = {
        "schema": "step3-native-prefilter/v1", "source": str(session.resolve()),
        "camera_parameters": str(camera_file.resolve()),
        "detector": {
            "source": "Step1 native detector", "inverse_projection": False,
            "subpixel": True, "whole_tag_gate_px": TAG_GATE_PX,
            "minimum_tags": MIN_TAGS, "minimum_coverage_fraction": MIN_COVERAGE,
        },
        "camera": [item[1] for item in detected], "stereo": pair_diagnostics,
        "selection": {
            "policy": "retain native-PnP-valid frames; reject failed synchronized stereo pairs; "
                      "equal-count uniform temporal selection while forcing accepted stereo pairs",
            "requested_video_duration_seconds": duration_seconds,
            "source_fps": source_fps,
            "encoded_video_duration_seconds": [target_count / fps for fps in source_fps],
            "target_frames_per_camera": target_count,
            "available_after_stereo_rejection": list(map(len, available_frames)),
            "required_accepted_stereo_frames": list(map(len, required_frames)),
        },
        "selected_pairs": pairs,
    }
    with gzip.open(output / "native_prefilter_diagnostics.json.gz", "wt", encoding="utf-8") as stream:
        json.dump(diagnostics, stream, ensure_ascii=False, default=_json_default)
    summary = dict(diagnostics)
    summary.pop("selected_pairs")
    (output / "native_prefilter_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=_json_default) + "\n", encoding="utf-8"
    )
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=Path, required=True)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--duration-seconds", type=float)
    args = parser.parse_args(argv)
    print(build(args.camera, args.session, args.output, args.duration_seconds))


if __name__ == "__main__":
    main()
