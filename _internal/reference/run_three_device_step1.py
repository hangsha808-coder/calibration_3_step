"""Run and verify Step1 for the three SYSTEM_SN_002 camera pairs."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import shutil

import cv2
import numpy as np

from common import read_yaml, validate_session


DEVICES = ("002a", "002b", "002c")
BOARD = {
    "board_type": "apriltag",
    # The printed "10x15" convention is columns x rows.
    "rows": 15,
    "cols": 10,
    "tag_size": 0.088,
    "tag_spacing": 0.3,
    "tag_border_bits": 2,
    "tag_family": "t36h11",
}
METRICS = (
    "cam0_self",
    "cam1_self",
    "cam0_to_cam1",
    "cam1_to_cam0",
)
METRIC_TITLES = {
    "cam0_self": "Cam0 self reprojection",
    "cam1_self": "Cam1 self reprojection",
    "cam0_to_cam1": "Cam0 pose projected to Cam1",
    "cam1_to_cam0": "Cam1 pose projected to Cam0",
}
COLORS = {"002a": "#176f86", "002b": "#39804b", "002c": "#c1502e"}


def _video_info(path: Path) -> tuple[int, float]:
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f"cannot open video: {path}")
        frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if frames < 20 or not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"invalid video metadata: {path}")
        return frames, fps
    finally:
        capture.release()


def _link_or_copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if os.path.samefile(source, target):
            return
        target.unlink()
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def _write_timestamps(path: Path, frames: int, fps: float) -> None:
    start_ns = 1_000_000_000
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("frame_index", "timestamp_ns"))
        for frame in range(frames):
            writer.writerow((frame, start_ns + round(frame * 1_000_000_000 / fps)))


def prepare(root: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    run_config = {
        "source": str(root.resolve()),
        "devices": list(DEVICES),
        "board": BOARD,
        "input_timestamp_note": (
            "Source contains video only. Synchronized timestamps were generated from each "
            "pair's reported FPS and equal frame counts."
        ),
        "calibration_sampling": "production Step1 stride 12 with stride 7 fallback",
        "verification_sampling": (
            "native plus full-board-plane inverse recovery, every 16th frame"
        ),
    }
    for device in DEVICES:
        left = root / f"rgb_left_camera_SYSTEM_SN_{device}.mp4"
        right = root / f"rgb_right_camera_SYSTEM_SN_{device}.mp4"
        if not left.is_file() or not right.is_file():
            raise FileNotFoundError(f"missing stereo videos for {device}")
        left_frames, left_fps = _video_info(left)
        right_frames, right_fps = _video_info(right)
        if left_frames != right_frames:
            raise ValueError(f"{device}: left/right frame counts differ")
        if abs(left_fps - right_fps) > 1e-6:
            raise ValueError(f"{device}: left/right FPS differ")
        session = output / device / "session"
        session.mkdir(parents=True, exist_ok=True)
        _link_or_copy(left, session / "rgb_left_camera.mp4")
        _link_or_copy(right, session / "rgb_right_camera.mp4")
        _write_timestamps(session / "rgb_left_camera.csv", left_frames, left_fps)
        _write_timestamps(session / "rgb_right_camera.csv", right_frames, right_fps)
        manifest = {
            "device": {"serial": f"SYSTEM_SN_{device}"},
            "board": BOARD,
            "source_videos": {"left": str(left.resolve()), "right": str(right.resolve())},
            "generated_timestamps": {"fps": left_fps, "frames": left_frames},
        }
        (session / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        validate_session(session, cameras=True, imu=False)
        run_config.setdefault("video_metadata", {})[device] = {
            "frames": left_frames,
            "fps": left_fps,
            "resolution": [1080, 1080],
        }
    (output / "run_config.json").write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def calibrate(output: Path, device: str) -> None:
    import step1_camera

    session = output / device / "session"
    result = output / device / "result"
    step1_camera.calibrate(
        session,
        "severe",
        dict(BOARD),
        out=result,
        workers=1,
        auto_device_prior=False,
    )


def _camera_parameters(camera_yaml: Path) -> tuple[dict, list[dict], np.ndarray]:
    data = read_yaml(camera_yaml)
    fits = []
    for camera in (0, 1):
        block = data["camera"][f"cam{camera}"]
        fx, fy, cx, cy = map(float, block["intrinsics"])
        fits.append({
            "K": np.asarray([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], float),
            "D": np.asarray(block["distortion_coeffs"], float).reshape(4, 1),
        })
    transform = np.asarray(data["stereo"]["T_cam1_cam0"], float)
    stereo = np.r_[cv2.Rodrigues(transform[:3, :3])[0].ravel(), transform[:3, 3]]
    return data["board"], fits, stereo


def verify(output: Path, device: str) -> None:
    import step1_pipeline as pipeline
    import stereo_method as method

    session = output / device / "session"
    result = output / device / "result"
    verification = result / "verification_stride16"
    cache = verification / "detection_cache"
    verification.mkdir(parents=True, exist_ok=True)
    board, fits, stereo = _camera_parameters(result / "camera.yaml")
    info = validate_session(session, cameras=True, imu=False)
    files = pipeline.file_manifest(session, info)
    bundle = pipeline.make_bundle(device, session, info, 16, files)
    detector = method.detector(board["tag_border_bits"], board["tag_family"])
    native, native_audit, native_reused = pipeline.detect_native(
        bundle, board, detector, 16, cache / "native_stride16.json.gz"
    )
    assisted, assisted_audit, assisted_reused = pipeline.detect_assisted(
        bundle,
        board,
        detector,
        16,
        cache / "assisted_stride16.json.gz",
        native,
        fits,
    )
    pairs = pipeline.build_pair_groups(
        [bundle], [assisted], board, tuple(info["cam0"]["size"])
    )[0]
    accepted, gate = pipeline.build_evaluation_gate(pairs, fits)
    evaluated = pipeline.evaluate(pairs, accepted, fits, stereo)
    report = {
        "schema": "step1-stride16-inverse-validation/v1",
        "device": device,
        "frame_stride": 16,
        "sampling": "every 16th decoded frame",
        "detection": "native AprilTag plus full-board-plane inverse recovery",
        "board": board,
        "sampled_pairs": len(bundle["pairs"]),
        "usable_pairs": len(pairs),
        "native_cache_reused": native_reused,
        "assisted_cache_reused": assisted_reused,
        "native_audit": native_audit,
        "assisted_audit": assisted_audit,
        "gate": gate,
        **evaluated,
    }
    (verification / "radial_validation.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=pipeline.json_default) + "\n",
        encoding="utf-8",
    )


def plot(output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    reports = {
        device: json.loads(
            (output / device / "result" / "verification_stride16" / "radial_validation.json")
            .read_text(encoding="utf-8")
        )
        for device in DEVICES
    }
    figure_dir = output / "radial_validation_figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for index, metric in enumerate(METRICS, start=1):
        figure, axis = plt.subplots(figsize=(10.5, 6.4), constrained_layout=True)
        for device, report in reports.items():
            rows = [row for row in report["radial_10px"] if row["metric"] == metric]
            rows.sort(key=lambda row: row["radius_center_px"])
            x = [row["radius_center_px"] for row in rows]
            mean = [row["mean_error_px"] for row in rows]
            p95 = [row["p95_error_px"] for row in rows]
            color = COLORS[device]
            axis.plot(x, mean, color=color, marker="o", markersize=3, linewidth=1.7,
                      label=f"{device} mean")
            axis.plot(x, p95, color=color, linestyle="--", linewidth=1.25,
                      label=f"{device} P95")
        axis.set_title(f"Stride-16 inverse-projection validation: {METRIC_TITLES[metric]}")
        axis.set_xlabel("Radius from calibrated optical axis (px)")
        axis.set_ylabel("Reprojection error (px)")
        axis.set_xlim(left=0)
        axis.set_ylim(bottom=0)
        axis.grid(alpha=0.25)
        axis.legend(ncol=2, frameon=False)
        target = figure_dir / f"{index:02d}_{metric}_radial_validation.png"
        figure.savefig(target, dpi=180)
        plt.close(figure)
        summary[metric] = {
            device: reports[device]["metrics"][metric] for device in DEVICES
        }
    (output / "radial_validation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("prepare", "calibrate", "verify", "plot", "all"),
                        default="all")
    parser.add_argument("--device", choices=DEVICES)
    args = parser.parse_args()
    root = args.root.resolve()
    output = args.output.resolve()
    if args.mode in ("prepare", "all"):
        prepare(root, output)
    if args.mode in ("calibrate", "verify") and args.device is None:
        parser.error(f"--mode {args.mode} requires --device")
    if args.mode == "calibrate":
        calibrate(output, args.device)
    elif args.mode == "verify":
        verify(output, args.device)
    elif args.mode == "plot":
        plot(output)
    elif args.mode == "all":
        for device in DEVICES:
            calibrate(output, device)
            verify(output, device)
        plot(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
