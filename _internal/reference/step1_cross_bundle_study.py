"""Train and cross-evaluate four Step1 KB4 stereo calibrations.

The study selects three legacy calibration bundles (A, B and C), extracts
the same severe-distortion observations used by standalone Step1, trains
parameters on A, B, C and A+B+C, and evaluates every parameter set on the
held-out portions of A, B, C and their pooled ABC set.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    plt = None


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CALIB_TOOLS = ROOT / "dist" / "tools" / "calib"
sys.path[:0] = [str(HERE), str(CALIB_TOOLS)]

from assisted_grid import ALGORITHM as ASSISTED_ALGORITHM  # noqa: E402
from assisted_grid import AssistedGrid  # noqa: E402
import calibrate_windows as calibration_api  # noqa: E402
from common import board_config  # noqa: E402
import stereo_bundle as stable_stereo  # noqa: E402
import stereo_method as method  # noqa: E402


DEFAULT_BUNDLES = {
    "A": "B1SOL00P607260403_20261111-160237",
    "B": "B1SOL00P607260447_20261111-162710",
    "C": "B1SOL00P607260499_20261111-173223",
}
METRICS = (
    "cam0_self",
    "cam1_self",
    "cam0_to_cam1",
    "cam1_to_cam0",
)
METRIC_LABELS = {
    "cam0_self": "Left self reprojection",
    "cam1_self": "Right self reprojection",
    "cam0_to_cam1": "Left pose to right",
    "cam1_to_cam0": "Right pose to left",
}
COLORS = {"mean_px": "#176f86", "rms_px": "#c1502e", "tags": "#666666"}
PDF_REFERENCE_PATH = ROOT / "runtime" / "pdf_calibration_stride7_20261116" / "reference" / "calibration.json"


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=json_default) + "\n",
        encoding="utf-8",
    )


def json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"cannot serialize {type(value).__name__}")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_timestamps(path: Path) -> np.ndarray:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or "timestamp_ns" not in reader.fieldnames:
            raise ValueError(f"{path}: timestamp_ns column is missing")
        values = np.asarray([int(row["timestamp_ns"]) for row in reader], dtype=np.int64)
    if len(values) < 20 or np.any(np.diff(values) <= 0):
        raise ValueError(f"{path}: timestamps are too short or nonmonotonic")
    return values


def video_properties(path: Path) -> tuple[int, int, int]:
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"cannot open video: {path}")
        result = (
            int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        )
    finally:
        cap.release()
    if min(result) <= 0:
        raise ValueError(f"invalid video properties: {path}: {result}")
    return result


def load_bundle(label: str, name: str, bundles_root: Path, stride: int) -> dict:
    root = bundles_root / name
    metadata_path = root / "bundle.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(metadata_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8-sig"))
    board = board_config.normalize(metadata.get("board") or {})
    report_path = root / "calibration" / "local" / "models" / "equidistant" / "calibration_report.json"
    if not report_path.is_file():
        report_path = root / "calibration" / "local" / "calibration_report.json"
    if not report_path.is_file():
        raise ValueError(f"{name}: Step1 report is required to resolve the physical board numbering direction")
    prior_report = json.loads(report_path.read_text(encoding="utf-8-sig"))
    prior_cameras = prior_report.get("cameras") or {}
    flips = {
        prior_cameras.get(camera, {}).get("flip_x")
        for camera in ("rgb_left_camera", "rgb_right_camera")
    }
    if len(flips) != 1 or None in flips:
        raise ValueError(f"{name}: left/right Step1 reports do not provide one consistent flip_x value: {flips}")
    board["flip_x"] = bool(flips.pop())
    camera = root / "camera"
    videos = [camera / "rgb_left_camera.mp4", camera / "rgb_right_camera.mp4"]
    timestamp_paths = [camera / "rgb_left_camera.csv", camera / "rgb_right_camera.csv"]
    if any(not path.is_file() for path in videos + timestamp_paths):
        raise ValueError(f"{name}: incomplete RGB stereo camera files")
    timestamps = [read_timestamps(path) for path in timestamp_paths]
    properties = [video_properties(path) for path in videos]
    sizes = [item[:2] for item in properties]
    if sizes[0] != sizes[1]:
        raise ValueError(f"{name}: left/right resolutions differ: {sizes}")
    for camera_index in (0, 1):
        frames = properties[camera_index][2]
        stamps = len(timestamps[camera_index])
        if abs(frames - stamps) > max(2, int(frames * 0.01)):
            raise ValueError(f"{name}: cam{camera_index} has {frames} frames and {stamps} timestamps")

    left, right = timestamps
    nearest = np.searchsorted(right, left).clip(0, len(right) - 1)
    previous = (nearest - 1).clip(0, len(right) - 1)
    nearest = np.where(abs(right[nearest] - left) < abs(right[previous] - left), nearest, previous)
    sampled_left = np.arange(0, len(left), stride, dtype=int)
    synchronized = abs(right[nearest[sampled_left]] - left[sampled_left]) <= 2_000_000
    pairs = [
        (int(index), int(nearest[index]), float((right[nearest[index]] - left[index]) * 1e-6))
        for index in sampled_left[synchronized]
    ]
    wanted = [
        set(sampled_left),
        set(np.arange(0, len(right), stride, dtype=int)) | {pair[1] for pair in pairs},
    ]
    return {
        "label": label,
        "name": name,
        "root": root,
        "camera": camera,
        "metadata_path": metadata_path,
        "metadata": metadata,
        "board": board,
        "videos": videos,
        "timestamps": timestamps,
        "properties": properties,
        "size": sizes[0],
        "pairs": pairs,
        "wanted": wanted,
    }


def read_selected_frames(path: Path, wanted: set[int], callback) -> None:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"cannot open video: {path}")
    frame_index = 0
    try:
        while cap.grab():
            if frame_index in wanted:
                ok, image = cap.retrieve()
                if not ok:
                    raise ValueError(f"cannot decode frame {frame_index}: {path}")
                callback(frame_index, image)
            frame_index += 1
    finally:
        cap.release()


def detection_pass(bundle: dict, detector, assisted: list | None = None) -> tuple[list[dict], list[dict]]:
    board = bundle["board"]
    origin = int(bundle["timestamps"][0][0])
    records: list[dict] = [{}, {}]
    counters = [Counter(), Counter()]
    for camera_index in (0, 1):
        timestamps = bundle["timestamps"][camera_index]

        def consume(frame_index: int, image: np.ndarray) -> None:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            native = method.native_tags(gray, detector, board)
            tags = native
            if assisted is not None and len(native) < board["rows"] * board["cols"]:
                _, points, ids = assisted[camera_index].detect(gray, assisted[2], detector)
                refined = {
                    int(tag): points.reshape(-1, 4, 2)[position].astype(float)
                    for position, tag in enumerate(ids)
                }
                tags = dict(native)
                tags.update(refined)
            counters[camera_index]["images"] += 1
            counters[camera_index]["native_tags"] += len(native)
            counters[camera_index]["accepted_tags"] += len(tags)
            counters[camera_index]["recovered_tags"] += len(set(tags) - set(native))
            records[camera_index][frame_index] = {
                "frame": frame_index,
                "time": float((int(timestamps[frame_index]) - origin) * 1e-9),
                "tags": tags,
                "camera": camera_index,
            }

        read_selected_frames(bundle["videos"][camera_index], bundle["wanted"][camera_index], consume)
    return records, [dict(item) for item in counters]


def serialize_records(records: list[dict]) -> list[list[dict]]:
    result = []
    for camera_records in records:
        result.append([
            {
                "frame": row["frame"],
                "time": row["time"],
                "camera": row["camera"],
                "tags": {str(tag): points.tolist() for tag, points in row["tags"].items()},
            }
            for row in camera_records.values()
        ])
    return result


def deserialize_records(value: list[list[dict]]) -> list[dict]:
    result = []
    for camera_records in value:
        rows = {}
        for row in camera_records:
            row["tags"] = {int(tag): np.asarray(points, float) for tag, points in row["tags"].items()}
            rows[int(row["frame"])] = row
        result.append(rows)
    return result


def cache_signature(bundle: dict, stride: int) -> dict:
    return {
        "schema": "step1-severe-observations/v1",
        "bundle": bundle["name"],
        "bundle_metadata_sha256": sha256(bundle["metadata_path"]),
        "videos": [
            {"path": str(path), "bytes": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns}
            for path in bundle["videos"]
        ],
        "board": bundle["board"],
        "stride": stride,
        "algorithm": ASSISTED_ALGORITHM,
    }


def native_priors(bundle: dict, detector) -> tuple[list[dict], list[dict]]:
    native, counts = detection_pass(bundle, detector)
    enriched = [
        [row for raw in native[camera].values() if (row := method.enrich(raw, bundle["board"], bundle["size"]))]
        for camera in (0, 1)
    ]
    priors = []
    for camera in (0, 1):
        train, _ = method.split(enriched[camera], 150)
        fit, _ = method.robust_mono(train, bundle["size"])
        priors.append({
            "model": "pinhole-equi",
            "K": fit["K"].tolist(),
            "D": fit["D"].ravel().tolist(),
            "rms_px": float(fit["rms"]),
            "training_views": len(fit["records"]),
            "source": "native-only tags in the Step1 training time blocks",
        })
    return priors, counts


def extract_severe_observations(bundle: dict, stride: int, cache_path: Path) -> tuple[list[dict], dict]:
    signature = cache_signature(bundle, stride)
    if cache_path.is_file():
        with gzip.open(cache_path, "rt", encoding="utf-8") as stream:
            cached = json.load(stream)
        if cached.get("signature") == signature:
            if "native_priors" not in cached["detection_counts"]:
                detector = method.detector(bundle["board"]["tag_border_bits"], bundle["board"]["tag_family"])
                print(json.dumps({"event": "native_seed_detection", "bundle": bundle["label"]}), flush=True)
                priors, native_counts = native_priors(bundle, detector)
                cached["detection_counts"]["native_priors"] = priors
                cached["detection_counts"]["native_pass"] = native_counts
                with gzip.open(cache_path, "wt", encoding="utf-8") as stream:
                    json.dump(cached, stream, ensure_ascii=False, separators=(",", ":"))
            print(json.dumps({"event": "reuse_observations", "bundle": bundle["label"]}), flush=True)
            return deserialize_records(cached["records"]), cached["detection_counts"]

    started = time.monotonic()
    detector = method.detector(bundle["board"]["tag_border_bits"], bundle["board"]["tag_family"])
    print(json.dumps({"event": "native_detection", "bundle": bundle["label"]}), flush=True)
    serialized_priors, native_counts = native_priors(bundle, detector)
    priors = [
        {"model": item["model"], "K": np.asarray(item["K"], float), "D": np.asarray(item["D"], float)}
        for item in serialized_priors
    ]
    grid = calibration_api.AprilGrid(
        bundle["board"]["rows"],
        bundle["board"]["cols"],
        bundle["board"]["tag_size"],
        bundle["board"]["tag_spacing"],
        flip_x=bundle["board"]["flip_x"],
    )
    assisted = [AssistedGrid(prior, bundle["size"], calibration_api) for prior in priors] + [grid]
    print(json.dumps({"event": "assisted_detection", "bundle": bundle["label"]}), flush=True)
    records, counts = detection_pass(bundle, detector, assisted)
    detection_counts = {
        "native_pass": native_counts,
        "native_priors": serialized_priors,
        "severe_pass": counts,
        "assisted_internal": [item.counts for item in assisted[:2]],
        "elapsed_seconds": round(time.monotonic() - started, 2),
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(cache_path, "wt", encoding="utf-8") as stream:
        json.dump(
            {"signature": signature, "detection_counts": detection_counts, "records": serialize_records(records)},
            stream,
            ensure_ascii=False,
            separators=(",", ":"),
        )
    return records, detection_counts


def all_tag_observation(row: dict, board: dict) -> tuple[np.ndarray, np.ndarray]:
    ids = sorted(row["tags"])
    return (
        np.concatenate([method.object_for(tag, board) for tag in ids]),
        np.concatenate([row["tags"][tag] for tag in ids]).astype(float),
    )


def build_dataset(bundle: dict, records: list[dict]) -> dict:
    board, size = bundle["board"], bundle["size"]
    mono = [
        [row for raw in records[camera].values() if (row := method.enrich(raw, board, size)) is not None]
        for camera in (0, 1)
    ]
    pairs = []
    for left_frame, right_frame, skew_ms in bundle["pairs"]:
        if left_frame not in records[0] or right_frame not in records[1]:
            continue
        left, right = records[0][left_frame], records[1][right_frame]
        shared = sorted(set(left["tags"]) & set(right["tags"]))
        if len(shared) < 8:
            continue
        obj = np.concatenate([method.object_for(tag, board) for tag in shared])
        img0 = np.concatenate([left["tags"][tag] for tag in shared]).astype(float)
        img1 = np.concatenate([right["tags"][tag] for tag in shared]).astype(float)
        if cv2.contourArea(cv2.convexHull(img0.astype("float32"))) <= size[0] * size[1] * 0.012:
            continue
        obj0, all0 = all_tag_observation(left, board)
        obj1, all1 = all_tag_observation(right, board)
        pairs.append({
            "dataset": bundle["label"],
            "obj": obj,
            "img0": img0,
            "img1": img1,
            "obj0": obj0,
            "all0": all0,
            "obj1": obj1,
            "all1": all1,
            "time": left["time"],
            "i0": left_frame,
            "i1": right_frame,
            "skew_ms": skew_ms,
            "cam0_tags": len(left["tags"]),
            "cam1_tags": len(right["tags"]),
            "shared_tags": len(shared),
        })
    return {"mono": mono, "pairs": pairs}


def training_records(records: list[dict]) -> list[dict]:
    return [row for row in records if not 7.2 <= row["time"] % 20 < 12.8]


def heldout_records(records: list[dict]) -> list[dict]:
    return [row for row in records if 8 <= row["time"] % 20 < 12]


def even_sample(records: list[dict], maximum: int) -> list[dict]:
    if len(records) <= maximum:
        return records
    indices = np.linspace(0, len(records) - 1, maximum).round().astype(int)
    return [records[index] for index in indices]


def balanced_sample(groups: list[list[dict]], maximum: int) -> list[dict]:
    if sum(map(len, groups)) <= maximum:
        return [row for group in groups for row in group]
    selected = []
    remaining = maximum
    for index, group in enumerate(groups):
        slots = remaining // (len(groups) - index)
        chosen = even_sample(group, min(slots, len(group)))
        selected.extend(chosen)
        remaining -= len(chosen)
    if remaining:
        used = {id(row) for row in selected}
        extras = [row for group in groups for row in group if id(row) not in used]
        selected.extend(even_sample(extras, remaining))
    return selected


def fit_mono_for_study(
    records: list[dict], size: tuple[int, int], board: dict, name: str, seed: dict
) -> tuple[dict, dict]:
    grid = calibration_api.AprilGrid(
        board["rows"],
        board["cols"],
        board["tag_size"],
        board["tag_spacing"],
        flip_x=board["flip_x"],
    )
    def make_camera_data(chosen: list[dict]) -> dict:
        ids = [sorted(row["tags"]) for row in chosen]
        return {
            "size": size,
            "ids": ids,
            "imgs": [
                np.concatenate([row["tags"][tag] for tag in frame_ids]).reshape(-1, 1, 2).astype(np.float64)
                for row, frame_ids in zip(chosen, ids)
            ],
            "times": [row["time"] for row in chosen],
        }

    camera_data = make_camera_data(records)
    prior = {
        "model": "pinhole-equi",
        "K": np.asarray(seed["K"], float),
        "D": np.asarray(seed["D"], float),
    }
    fallback = None
    rejected_views = []
    fitted_records = records
    try:
        fit = calibration_api._fit_cam_candidate(
            camera_data,
            name,
            "pinhole-equi",
            grid,
            prior=prior,
            free_dist=True,
        )
    except calibration_api._TryNext as exc:
        fallback = (
            "Free four-coefficient KB4 did not converge on all severe-mode views; "
            f"Step1 applied a native-seed PnP view gate before retrying: {exc}"
        )
        probe_rows = []
        for row in records:
            frame_ids = sorted(row["tags"])
            obj = np.concatenate([grid.points[tag] for tag in frame_ids]).reshape(-1, 1, 3)
            img = np.concatenate([row["tags"][tag] for tag in frame_ids]).reshape(-1, 1, 2)
            pose = calibration_api._pnp_pose(
                "pinhole-equi", prior["K"], prior["D"], obj, img
            )
            if pose is None:
                probe_rows.append((row, float("inf")))
                continue
            rotation, translation = pose
            points = obj.reshape(-1, 3) @ rotation.T + translation
            delta = calibration_api._project_cam(
                "pinhole-equi", points, prior["K"], prior["D"]
            ) - img.reshape(-1, 2)
            probe_rows.append((row, float(np.sqrt(np.mean(np.sum(delta * delta, axis=1))))))
        finite = np.asarray([error for _, error in probe_rows if np.isfinite(error)], float)
        if len(finite) < 20:
            raise ValueError(f"{name}: only {len(finite)} severe-mode views pass the native-seed pose solve")
        median = float(np.median(finite))
        mad = float(np.median(abs(finite - median)))
        limit = max(2.0, median + 4 * 1.4826 * mad)
        fitted_records = [row for row, error in probe_rows if np.isfinite(error) and error <= limit]
        rejected_views = [
            {"frame": row["frame"], "native_seed_pose_rms_px": error}
            for row, error in probe_rows
            if not np.isfinite(error) or error > limit
        ]
        if len(fitted_records) < 20:
            raise ValueError(f"{name}: only {len(fitted_records)} severe-mode views remain after the {limit:.3f}px PnP gate")
        filtered_data = make_camera_data(fitted_records)
        try:
            fit = calibration_api._fit_cam_candidate(
                filtered_data,
                name,
                "pinhole-equi",
                grid,
                prior=prior,
                free_dist=True,
            )
            fallback += " Free KB4 converged after view filtering."
        except calibration_api._TryNext:
            try:
                fit = calibration_api._fit_cam_candidate(
                    filtered_data,
                    name,
                    "pinhole-equi",
                    grid,
                    prior=prior,
                    free_dist=False,
                )
                fallback += " Free KB4 still failed; native-only distortion remained pinned while K and poses were retrained."
            except calibration_api._TryNext:
                per_view = []
                all_errors = []
                for row in fitted_records:
                    frame_ids = sorted(row["tags"])
                    obj = np.concatenate([grid.points[tag] for tag in frame_ids]).reshape(-1, 1, 3)
                    img = np.concatenate([row["tags"][tag] for tag in frame_ids]).reshape(-1, 1, 2)
                    pose = calibration_api._pnp_pose(
                        "pinhole-equi", prior["K"], prior["D"], obj, img
                    )
                    if pose is None:
                        continue
                    rotation, translation = pose
                    points = obj.reshape(-1, 3) @ rotation.T + translation
                    error = (
                        calibration_api._project_cam(
                            "pinhole-equi", points, prior["K"], prior["D"]
                        ) - img.reshape(-1, 2)
                    ).ravel()
                    all_errors.append(error)
                    per_view.append(float(np.sqrt(np.mean(error * error))))
                if not all_errors:
                    raise ValueError(f"{name}: native-only Step1 seed has no valid severe-mode poses")
                joined = np.concatenate(all_errors)
                fit = {
                    "K": prior["K"].copy(),
                    "D": prior["D"].copy(),
                    "rms": float(np.sqrt(np.mean(joined * joined))),
                    "per_view": per_view,
                    "intr_source": "native-only Step1 KB4 retained after severe-mode refits were underconstrained",
                }
                fallback += " K and distortion both remained at this dataset's native-only Step1 fit."
    # A candidate can report a low optimizer cost while fixed-model PnP fails on
    # a few views. Recheck the returned per-view errors and refit without those
    # views before accepting the intrinsics.
    for _ in range(2):
        per_view = np.asarray(fit.get("per_view", []), float)
        if len(per_view) != len(fitted_records) or not len(per_view):
            break
        finite = per_view[np.isfinite(per_view)]
        if len(finite) < 20:
            raise ValueError(f"{name}: only {len(finite)} views have finite fitted-model residuals")
        median = float(np.median(finite))
        mad = float(np.median(abs(finite - median)))
        limit = max(2.0, median + 4 * 1.4826 * mad)
        keep = np.isfinite(per_view) & (per_view <= limit)
        fit["rms"] = float(np.sqrt(np.mean(per_view[keep] ** 2)))
        if np.all(keep):
            break
        retained = [row for row, accepted in zip(fitted_records, keep) if accepted]
        if len(retained) < 20:
            raise ValueError(f"{name}: only {len(retained)} views remain after fitted-model residual rejection")
        rejected_views.extend(
            {"frame": row["frame"], "fitted_model_rms_px": float(error)}
            for row, error, accepted in zip(fitted_records, per_view, keep)
            if not accepted
        )
        fitted_records = retained
        filtered_data = make_camera_data(fitted_records)
        try:
            fit = calibration_api._fit_cam_candidate(
                filtered_data, name, "pinhole-equi", grid, prior=prior, free_dist=True
            )
        except calibration_api._TryNext:
            fit = calibration_api._fit_cam_candidate(
                filtered_data, name, "pinhole-equi", grid, prior=prior, free_dist=False
            )
        suffix = f" Fitted-model residual gate retained {len(fitted_records)} views."
        fallback = (fallback or "") + suffix

    fit["records"] = fitted_records
    return fit, {
        "solver": "calibrate_windows Step1 free KB4 NumPy bundle adjustment",
        "factory_prior_used": False,
        "seed_source": "balanced mean of native-only Step1 fits from the parameter set's training datasets",
        "seed_intrinsics": np.asarray(seed["K"], float).tolist(),
        "seed_distortion": np.asarray(seed["D"], float).tolist(),
        "fallback": fallback,
        "rejected_views": rejected_views,
        "intrinsics_source": fit["intr_source"],
        "per_view_rms_px": fit["per_view"],
    }


def fit_stereo_for_study(records: list[dict], f0: dict, f1: dict) -> tuple[np.ndarray, np.ndarray, dict]:
    if len(records) < 12:
        raise ValueError(f"only {len(records)} synchronized board pairs; need 12")
    rotations = []
    translations = []
    poses = []
    accepted_records = []
    for row in records:
        pose0 = calibration_api._pnp_pose(
            "pinhole-equi", f0["K"], f0["D"], row["obj"].reshape(-1, 1, 3), row["img0"].reshape(-1, 1, 2)
        )
        pose1 = calibration_api._pnp_pose(
            "pinhole-equi", f1["K"], f1["D"], row["obj"].reshape(-1, 1, 3), row["img1"].reshape(-1, 1, 2)
        )
        if pose0 is None or pose1 is None:
            continue
        rotation0, translation0 = pose0
        rotation1, translation1 = pose1
        relative = rotation1 @ rotation0.T
        rotations.append(relative)
        translations.append(translation1 - relative @ translation0)
        poses.append(np.r_[calibration_api.so3_log(rotation0), translation0])
        accepted_records.append(row)
    if len(accepted_records) < 12:
        raise ValueError(f"only {len(accepted_records)} stereo pairs have valid Step1 poses; need 12")
    initial_rotation = calibration_api.mean_rotation(rotations)
    global0 = np.r_[calibration_api.so3_log(initial_rotation), np.median(translations, axis=0)]
    poses0 = np.asarray(poses, float)

    def residual(global_params: np.ndarray, pose: np.ndarray, index: int) -> np.ndarray:
        rotation = calibration_api.so3_exp(global_params[:3])
        translation = global_params[3:6]
        board_rotation = calibration_api.so3_exp(pose[:3])
        points0 = accepted_records[index]["obj"] @ board_rotation.T + pose[3:6]
        points1 = points0 @ rotation.T + translation
        predicted0 = calibration_api._project_cam("pinhole-equi", points0, f0["K"], f0["D"])
        predicted1 = calibration_api._project_cam("pinhole-equi", points1, f1["K"], f1["D"])
        return np.concatenate((
            (predicted0 - accepted_records[index]["img0"]).ravel(),
            (predicted1 - accepted_records[index]["img1"]).ravel(),
        ))

    params, fitted_poses, history = stable_stereo.optimize(
        global0,
        poses0,
        residual,
        max_iter=60,
    )
    view_errors = np.asarray([
        np.sqrt(np.mean(residual(params, pose, index) ** 2) * 2)
        for index, pose in enumerate(fitted_poses)
    ])
    all_residuals = np.concatenate([
        residual(params, pose, index) for index, pose in enumerate(fitted_poses)
    ])
    diagnostics = {
        "solver": "stereo_bundle NumPy Schur optimizer",
        "input_pairs": len(records),
        "valid_pose_pairs": len(accepted_records),
        "rms_pixel_distance_both_cameras": float(np.sqrt(np.mean(all_residuals ** 2) * 2)),
        "history": history,
    }
    return params, view_errors, diagnostics


def fit_parameter_set(name: str, sources: list[str], datasets: dict) -> dict:
    print(json.dumps({"event": "fit_start", "parameter_set": name, "sources": sources}), flush=True)
    started = time.monotonic()
    fits = []
    mono_diagnostics = {}
    for camera in (0, 1):
        groups = [training_records(datasets[source]["mono"][camera]) for source in sources]
        selected = balanced_sample(groups, 150)
        seed_ks = [np.asarray(datasets[source]["native_priors"][camera]["K"], float) for source in sources]
        seed_ds = [np.asarray(datasets[source]["native_priors"][camera]["D"], float) for source in sources]
        seed = {"K": np.mean(seed_ks, axis=0), "D": np.mean(seed_ds, axis=0)}
        fit, solver_diagnostics = fit_mono_for_study(
            selected,
            next(iter(datasets.values()))["size"],
            next(iter(datasets.values()))["board"],
            f"{name}_cam{camera}",
            seed,
        )
        fits.append(fit)
        mono_diagnostics[f"cam{camera}"] = {
            "available_by_dataset": {source: len(group) for source, group in zip(sources, groups)},
            "selected_views": len(selected),
            "used_views": len(fit["records"]),
            "solver": solver_diagnostics,
            "training_rms_px": fit["rms"],
        }

    stereo_groups = [training_records(datasets[source]["pairs"]) for source in sources]
    selected_pairs = balanced_sample(stereo_groups, 100)
    params, view_errors, optimizer = fit_stereo_for_study(selected_pairs, *fits)
    median = np.median(view_errors)
    limit = max(2.0, median + 4 * 1.4826 * np.median(abs(view_errors - median)))
    keep = view_errors <= limit
    removed_pairs = [
        {
            "dataset": row["dataset"],
            "cam0_frame": row["i0"],
            "cam1_frame": row["i1"],
            "rms_px": float(error),
        }
        for row, error, accepted in zip(selected_pairs, view_errors, keep)
        if not accepted
    ]
    if not np.all(keep):
        selected_pairs = [row for row, accepted in zip(selected_pairs, keep) if accepted]
        params, _, optimizer = fit_stereo_for_study(selected_pairs, *fits)
    result = {
        "name": name,
        "sources": sources,
        "fits": fits,
        "stereo_params": params,
        "diagnostics": {
            "mono": mono_diagnostics,
            "stereo_available_by_dataset": {
                source: len(group) for source, group in zip(sources, stereo_groups)
            },
            "stereo_selected_pairs": len(selected_pairs),
            "stereo_selected_by_dataset": dict(Counter(row["dataset"] for row in selected_pairs)),
            "stereo_removed_pairs": removed_pairs,
            "stereo_optimizer": optimizer,
            "seconds": round(time.monotonic() - started, 2),
        },
    }
    print(json.dumps({"event": "fit_complete", "parameter_set": name, "seconds": result["diagnostics"]["seconds"]}), flush=True)
    return result


def parameter_payload(parameter_set: dict, board: dict, size: tuple[int, int]) -> dict:
    params = parameter_set["stereo_params"]
    rotation = cv2.Rodrigues(params[:3])[0]
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = params[3:6]
    cameras = {}
    for camera, fit in enumerate(parameter_set["fits"]):
        intrinsic = fit["K"]
        cameras[f"cam{camera}"] = {
            "camera_model": "pinhole",
            "distortion_model": "equidistant",
            "intrinsics": [
                float(intrinsic[0, 0]),
                float(intrinsic[1, 1]),
                float(intrinsic[0, 2]),
                float(intrinsic[1, 2]),
            ],
            "distortion_coeffs": fit["D"].ravel().tolist(),
            "resolution": list(size),
        }
    cameras["cam0"]["T_cn_cnm1"] = np.eye(4).tolist()
    cameras["cam1"]["T_cn_cnm1"] = transform.tolist()
    return {
        "schema_version": 1,
        "study": "Step1 severe-distortion A/B/C cross evaluation",
        "parameter_set": parameter_set["name"],
        "training_datasets": parameter_set["sources"],
        "board": board,
        "camera": cameras,
        "stereo": {
            "T_cam1_cam0": transform.tolist(),
            "T_cam0_cam1": np.linalg.inv(transform).tolist(),
            "baseline_m": float(np.linalg.norm(transform[:3, 3])),
        },
        "training_diagnostics": parameter_set["diagnostics"],
    }


def save_parameter_cache(path: Path, parameter_set: dict) -> None:
    write_json(path, {
        "schema": "step1-parameter-training-cache/v1",
        "name": parameter_set["name"],
        "sources": parameter_set["sources"],
        "fits": [
            {
                "K": fit["K"],
                "D": fit["D"],
                "rms": fit["rms"],
                "intr_source": fit["intr_source"],
            }
            for fit in parameter_set["fits"]
        ],
        "stereo_params": parameter_set["stereo_params"],
        "diagnostics": parameter_set["diagnostics"],
    })


def load_parameter_cache(path: Path, name: str, sources: list[str]) -> dict | None:
    if not path.is_file():
        return None
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("schema") != "step1-parameter-training-cache/v1" or value.get("name") != name \
            or value.get("sources") != sources:
        return None
    return {
        "name": name,
        "sources": sources,
        "fits": [
            {
                "K": np.asarray(fit["K"], float),
                "D": np.asarray(fit["D"], float),
                "rms": float(fit["rms"]),
                "intr_source": fit["intr_source"],
                "records": [],
            }
            for fit in value["fits"]
        ],
        "stereo_params": np.asarray(value["stereo_params"], float),
        "diagnostics": value["diagnostics"],
    }


def evaluate_pairs(parameter_set: dict, dataset_name: str, pairs: list[dict]) -> dict:
    fits = parameter_set["fits"]
    stereo = parameter_set["stereo_params"]
    rotation = cv2.Rodrigues(stereo[:3])[0]
    translation = stereo[3:6]
    errors = {metric: [] for metric in METRICS}
    rows = []
    skipped = 0
    for pair_index, row in enumerate(pairs):
        try:
            pose0 = calibration_api._pnp_pose(
                "pinhole-equi", fits[0]["K"], fits[0]["D"], row["obj0"].reshape(-1, 1, 3), row["all0"].reshape(-1, 1, 2)
            )
            pose1 = calibration_api._pnp_pose(
                "pinhole-equi", fits[1]["K"], fits[1]["D"], row["obj1"].reshape(-1, 1, 3), row["all1"].reshape(-1, 1, 2)
            )
        except (cv2.error, ValueError):
            skipped += 1
            continue
        if pose0 is None or pose1 is None:
            skipped += 1
            continue
        pose0_rotation, pose0_translation = pose0
        pose1_rotation, pose1_translation = pose1
        points0_all = row["obj0"] @ pose0_rotation.T + pose0_translation
        points1_all = row["obj1"] @ pose1_rotation.T + pose1_translation
        delta0 = calibration_api._project_cam(
            "pinhole-equi", points0_all, fits[0]["K"], fits[0]["D"]
        ) - row["all0"]
        delta1 = calibration_api._project_cam(
            "pinhole-equi", points1_all, fits[1]["K"], fits[1]["D"]
        ) - row["all1"]
        shared_points0 = row["obj"] @ pose0_rotation.T + pose0_translation
        shared_points1 = row["obj"] @ pose1_rotation.T + pose1_translation
        predicted1 = calibration_api._project_cam(
            "pinhole-equi",
            shared_points0 @ rotation.T + translation,
            fits[1]["K"],
            fits[1]["D"],
        )
        predicted0 = calibration_api._project_cam(
            "pinhole-equi",
            (shared_points1 - translation) @ rotation,
            fits[0]["K"],
            fits[0]["D"],
        )
        frame_errors = {
            "cam0_self": np.linalg.norm(delta0, axis=1),
            "cam1_self": np.linalg.norm(delta1, axis=1),
            "cam0_to_cam1": np.linalg.norm(predicted1 - row["img1"], axis=1),
            "cam1_to_cam0": np.linalg.norm(predicted0 - row["img0"], axis=1),
        }
        tag_counts = {
            "cam0_self": row["cam0_tags"],
            "cam1_self": row["cam1_tags"],
            "cam0_to_cam1": row["shared_tags"],
            "cam1_to_cam0": row["shared_tags"],
        }
        for metric, values in frame_errors.items():
            errors[metric].append(values)
            rows.append({
                "parameter_set": parameter_set["name"],
                "evaluation_dataset": dataset_name,
                "source_dataset": row["dataset"],
                "pair_index": pair_index,
                "cam0_frame": row["i0"],
                "cam1_frame": row["i1"],
                "skew_ms": row["skew_ms"],
                "metric": metric,
                "tag_count": tag_counts[metric],
                "corner_count": int(len(values)),
                "mean_px": float(np.mean(values)),
                "rms_px": float(np.sqrt(np.mean(values * values))),
                "median_px": float(np.median(values)),
                "p95_px": float(np.percentile(values, 95)),
            })
    summaries = {}
    for metric, chunks in errors.items():
        if not chunks:
            summaries[metric] = None
            continue
        values = np.concatenate(chunks)
        summaries[metric] = {
            "frames": len(chunks),
            "tags": int(sum(item["tag_count"] for item in rows if item["metric"] == metric)),
            "mean_tags_per_frame": float(np.mean([item["tag_count"] for item in rows if item["metric"] == metric])),
            "corners": int(len(values)),
            "mean_px": float(np.mean(values)),
            "median_px": float(np.median(values)),
            "rms_px": float(np.sqrt(np.mean(values * values))),
            "p95_px": float(np.percentile(values, 95)),
            "max_px": float(np.max(values)),
        }
    return {"rows": rows, "summary": summaries, "skipped_pose_pairs": skipped}


def load_pdf_reference(path: Path = PDF_REFERENCE_PATH) -> dict:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    stereo_heldout = value["stereo"]["heldout"]
    return {
        "label": "current PDF calibration",
        "source": str(path.resolve()),
        "resolution": value["resolution"],
        "sessions": value["dataset_selection"]["included_sessions"],
        "model": f"{value['projection_model']} + {value['distortion_model']} (KB4)",
        "baseline_mm": float(value["stereo"]["baseline_m"] * 1000.0),
        "heldout_rms_px": {
            "cam0_self": float(value["cameras"]["cam0"]["heldout_pixel_distance_metrics"]["rms"]),
            "cam1_self": float(value["cameras"]["cam1"]["heldout_pixel_distance_metrics"]["rms"]),
            "cam0_to_cam1": float(stereo_heldout["cross_projection_cam1_from_cam0_pose_native_px"]["rms"]),
            "cam1_to_cam0": None,
        },
        "comparison_scope": (
            "Independent reference only: the PDF uses 1920x1080 session_20261116 data, while "
            "A/B/C use 1360x1360 B1SOL bundles. Its parameters are not evaluated on A/B/C pixels."
        ),
    }


def build_comparison(evaluations: dict, pdf_reference: dict) -> dict:
    ranking = []
    for parameter_name in ("A", "B", "C", "ABC"):
        metric_values = {
            metric: float(evaluations[parameter_name]["ABC"]["summary"][metric]["rms_px"])
            for metric in METRICS
        }
        ranking.append({
            "parameter_set": parameter_name,
            "abc_heldout_metric_rms_px": metric_values,
            "mean_of_four_rms_px": float(np.mean(list(metric_values.values()))),
            "mean_self_rms_px": float(np.mean([metric_values["cam0_self"], metric_values["cam1_self"]])),
            "mean_cross_rms_px": float(np.mean([metric_values["cam0_to_cam1"], metric_values["cam1_to_cam0"]])),
        })
    ranking.sort(key=lambda item: item["mean_of_four_rms_px"])
    for rank, item in enumerate(ranking, 1):
        item["rank"] = rank
    return {
        "fair_same_data_ranking": ranking,
        "recommended_for_abc_data": ranking[0]["parameter_set"],
        "ranking_rule": "Ascending arithmetic mean of the four pooled ABC held-out RMS metrics.",
        "pdf_reference": pdf_reference,
        "pdf_comparable_to_abc": False,
        "conclusion_rule": (
            "Use the A/B/C/ABC ranking to choose parameters for these B1SOL bundles. "
            "The PDF values describe a different camera stream and cannot determine which parameter is better on A/B/C."
        ),
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"refusing to write empty CSV: {path}")
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_dataset(parameter_name: str, dataset_name: str, result: dict, output: Path) -> None:
    rows = result["rows"]
    fig, axes = plt.subplots(2, 2, figsize=(15, 9), constrained_layout=True)
    legend_handles = None
    legend_labels = None
    for axis, metric in zip(axes.flat, METRICS):
        selected = [row for row in rows if row["metric"] == metric]
        x = np.arange(len(selected))
        axis.plot(x, [row["mean_px"] for row in selected], color=COLORS["mean_px"], linewidth=1.25, label="Mean px")
        axis.plot(x, [row["rms_px"] for row in selected], color=COLORS["rms_px"], linewidth=1.25, label="RMS px")
        axis.set_title(
            f"{METRIC_LABELS[metric]} | pooled RMS {result['summary'][metric]['rms_px']:.3f} px"
        )
        axis.set_xlabel("Held-out stereo pair index")
        axis.set_ylabel("Reprojection error (px)")
        axis.set_ylim(bottom=0)
        axis.grid(alpha=0.25)
        tag_axis = axis.twinx()
        tag_axis.step(x, [row["tag_count"] for row in selected], where="mid", color=COLORS["tags"], alpha=0.35, linewidth=1, label="Tags")
        tag_axis.set_ylabel("Tag count")
        tag_axis.set_ylim(0, 38)
        if legend_handles is None:
            handles, labels = axis.get_legend_handles_labels()
            twin_handles, twin_labels = tag_axis.get_legend_handles_labels()
            legend_handles = handles + twin_handles
            legend_labels = labels + twin_labels
    fig.legend(legend_handles, legend_labels, loc="outside lower center", ncol=3, frameon=False)
    fig.suptitle(f"Step1 parameter {parameter_name} evaluated on {dataset_name} | severe KB4 | held-out frames")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=170)
    plt.close(fig)


def plot_overview(parameter_name: str, evaluations: dict, output: Path) -> None:
    datasets = ("A", "B", "C", "ABC")
    x = np.arange(len(datasets))
    width = 0.19
    fig, axes = plt.subplots(2, 1, figsize=(13, 10), constrained_layout=True)
    palette = ("#176f86", "#39804b", "#c1502e", "#8852a2")
    for index, metric in enumerate(METRICS):
        values = [evaluations[dataset]["summary"][metric]["rms_px"] for dataset in datasets]
        bars = axes[0].bar(x + (index - 1.5) * width, values, width, label=METRIC_LABELS[metric], color=palette[index])
        axes[0].bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
    axes[0].set_xticks(x, datasets)
    axes[0].set_ylabel("Pooled RMS reprojection error (px)")
    axes[0].set_ylim(bottom=0)
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(ncol=2, frameon=False)

    for index, metric in enumerate(METRICS):
        values = [evaluations[dataset]["summary"][metric]["mean_tags_per_frame"] for dataset in datasets]
        axes[1].bar(x + (index - 1.5) * width, values, width, label=METRIC_LABELS[metric], color=palette[index])
    axes[1].set_xticks(x, datasets)
    axes[1].set_ylabel("Mean tags per evaluated image/pair")
    axes[1].set_ylim(0, 38)
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(ncol=2, frameon=False)
    fig.suptitle(f"Step1 parameter {parameter_name}: A/B/C/ABC held-out comparison")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=170)
    plt.close(fig)


def plot_pdf_reference_comparison(comparison: dict, output: Path) -> None:
    ranking_by_name = {
        item["parameter_set"]: item
        for item in comparison["fair_same_data_ranking"]
    }
    parameter_names = ("A", "B", "C", "ABC")
    x = np.arange(len(parameter_names))
    width = 0.19
    palette = ("#176f86", "#39804b", "#c1502e", "#8852a2")
    fig, axes = plt.subplots(1, 2, figsize=(16, 7), constrained_layout=True)
    for index, metric in enumerate(METRICS):
        values = [ranking_by_name[name]["abc_heldout_metric_rms_px"][metric] for name in parameter_names]
        axes[0].bar(x + (index - 1.5) * width, values, width, label=METRIC_LABELS[metric], color=palette[index])
    axes[0].set_xticks(x, parameter_names)
    axes[0].set_ylabel("Pooled RMS reprojection error (px)")
    axes[0].set_yscale("log")
    axes[0].set_title("A/B/C/ABC parameters on the same pooled ABC held-out data (log scale)")
    axes[0].grid(axis="y", which="both", alpha=0.25)
    axes[0].legend(fontsize=8, frameon=False)

    pdf_values = comparison["pdf_reference"]["heldout_rms_px"]
    pdf_metrics = [metric for metric in METRICS if pdf_values[metric] is not None]
    bars = axes[1].bar(
        np.arange(len(pdf_metrics)),
        [pdf_values[metric] for metric in pdf_metrics],
        color=[palette[METRICS.index(metric)] for metric in pdf_metrics],
    )
    axes[1].bar_label(bars, fmt="%.3f", padding=3)
    axes[1].set_xticks(np.arange(len(pdf_metrics)), [METRIC_LABELS[metric] for metric in pdf_metrics], rotation=12)
    axes[1].set_ylabel("RMS reprojection error (px)")
    axes[1].set_title("Current PDF calibration on its own held-out data (reference only)")
    axes[1].grid(axis="y", alpha=0.25)
    fig.suptitle("Step1 calibration comparison | panels use different cameras, resolutions and held-out recordings")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=170)
    plt.close(fig)


def write_report(output: Path, config: dict, parameters: dict, evaluations: dict, comparison: dict) -> None:
    lines = [
        "# Step1 A/B/C cross-bundle camera study",
        "",
        "Only standalone Step1 is used. Step2 IMU and Step3 camera-IMU calibration are not run.",
        "The model is pinhole + equidistant (KB4) with severe-distortion inverse-projection tag recovery and native-pixel refinement.",
        "Training and evaluation use disjoint 20-second time blocks. ABC evaluation pools the A, B and C held-out sets; it is not a fourth independent recording.",
        "Individual and joint intrinsic training retain at most 150 balanced views per camera, matching standalone Step1's cap. Stereo training retains at most 100 balanced pairs.",
        "",
        "## Selected bundles",
        "",
        "| Label | Bundle |",
        "|---|---|",
    ]
    for label, name in config["bundles"].items():
        lines.append(f"| {label} | `{name}` |")
    lines += [
        "",
        "## Held-out reprojection summary",
        "",
        "| Parameter | Data | Metric | Frames | Tags | Mean tags/frame | Mean px | RMS px | P95 px |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for parameter_name in ("A", "B", "C", "ABC"):
        for dataset_name in ("A", "B", "C", "ABC"):
            for metric in METRICS:
                item = evaluations[parameter_name][dataset_name]["summary"][metric]
                lines.append(
                    f"| {parameter_name} | {dataset_name} | {metric} | {item['frames']} | {item['tags']} | "
                    f"{item['mean_tags_per_frame']:.2f} | {item['mean_px']:.3f} | {item['rms_px']:.3f} | {item['p95_px']:.3f} |"
                )
    lines += [
        "",
        "## Same-data ranking",
        "",
        "This is the valid selection comparison: every parameter set is scored on the same pooled ABC held-out observations.",
        "The overall score is the arithmetic mean of left self, right self, left-to-right and right-to-left pooled RMS.",
        "",
        "| Rank | Parameter | Four-metric mean RMS px | Self mean RMS px | Cross mean RMS px |",
        "|---:|---|---:|---:|---:|",
    ]
    for item in comparison["fair_same_data_ranking"]:
        lines.append(
            f"| {item['rank']} | {item['parameter_set']} | {item['mean_of_four_rms_px']:.3f} | "
            f"{item['mean_self_rms_px']:.3f} | {item['mean_cross_rms_px']:.3f} |"
        )
    pdf = comparison["pdf_reference"]
    pdf_rms = pdf["heldout_rms_px"]
    lines += [
        "",
        f"Recommended for the selected B1SOL ABC data by this rule: **{comparison['recommended_for_abc_data']}**.",
        "",
        "## Current PDF calibration reference",
        "",
        "The PDF calibration cannot participate in the ranking above. It was fitted and validated on different camera data "
        f"({pdf['resolution'][0]}x{pdf['resolution'][1]}, `{', '.join(pdf['sessions'])}`), while A/B/C are "
        f"{config['image_size'][0]}x{config['image_size'][1]} B1SOL bundles. Different resolution/crop and hardware make direct parameter application invalid.",
        "",
        "| PDF own held-out metric | RMS px |",
        "|---|---:|",
        f"| Left self reprojection | {pdf_rms['cam0_self']:.3f} |",
        f"| Right self reprojection | {pdf_rms['cam1_self']:.3f} |",
        f"| Left pose to right | {pdf_rms['cam0_to_cam1']:.3f} |",
        "| Right pose to left | Not reported by the PDF pipeline |",
        "",
        f"PDF baseline: {pdf['baseline_mm']:.3f} mm. These lower or higher numbers describe only its own held-out recordings; "
        "they do not prove that the PDF parameters are better or worse on A/B/C.",
        "See `figures/pdf_reference_comparison.png` for the deliberately separated two-panel view.",
    ]
    lines += [
        "",
        "Each parameter-set folder contains four 2x2 figures (A, B, C and pooled ABC) and one overview figure.",
        "The gray secondary-axis line is the tag count for every evaluated image/pair.",
        "`per_frame_metrics.csv` contains frame numbers, timestamp skew, tag count and all per-frame error statistics.",
        "Parameter YAML files are in `parameters/`; observation caches are retained so the study can be rerun without decoding and detecting tags again.",
    ]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def render_existing_plots(output: Path) -> None:
    if plt is None:
        raise RuntimeError("plot rendering requires matplotlib")
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    with (output / "per_frame_metrics.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    integer_fields = ("pair_index", "cam0_frame", "cam1_frame", "tag_count", "corner_count")
    float_fields = ("skew_ms", "mean_px", "rms_px", "median_px", "p95_px")
    for row in rows:
        for field in integer_fields:
            row[field] = int(row[field])
        for field in float_fields:
            row[field] = float(row[field])
    for parameter_name in ("A", "B", "C", "ABC"):
        evaluations = {}
        for dataset_name in ("A", "B", "C", "ABC"):
            selected = [
                row for row in rows
                if row["parameter_set"] == parameter_name and row["evaluation_dataset"] == dataset_name
            ]
            result = {
                "rows": selected,
                "summary": summary["evaluation"][parameter_name][dataset_name]["summary"],
            }
            evaluations[dataset_name] = result
            plot_dataset(
                parameter_name,
                dataset_name,
                result,
                output / "figures" / f"parameters_{parameter_name}" / f"evaluate_{dataset_name}.png",
            )
        plot_overview(
            parameter_name,
            evaluations,
            output / "figures" / f"parameters_{parameter_name}" / "overview_A_B_C_ABC.png",
        )
    plot_pdf_reference_comparison(summary["comparison"], output / "figures" / "pdf_reference_comparison.png")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundles-root", type=Path, default=ROOT / "dist" / "calib_bundles")
    parser.add_argument("--bundle-a", default=DEFAULT_BUNDLES["A"])
    parser.add_argument("--bundle-b", default=DEFAULT_BUNDLES["B"])
    parser.add_argument("--bundle-c", default=DEFAULT_BUNDLES["C"])
    parser.add_argument("--stride", type=int, default=12)
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "step1_cross_bundle_study_20261118")
    parser.add_argument("--plots-only", action="store_true")
    args = parser.parse_args(argv)
    if args.stride < 1:
        parser.error("--stride must be positive")

    output = args.output.resolve()
    if args.plots_only:
        render_existing_plots(output)
        print(json.dumps({"event": "plots_complete", "output": str(output)}), flush=True)
        return 0

    cv2.setNumThreads(1)
    started = time.monotonic()
    bundle_names = {"A": args.bundle_a, "B": args.bundle_b, "C": args.bundle_c}
    bundles = {
        label: load_bundle(label, name, args.bundles_root, args.stride)
        for label, name in bundle_names.items()
    }
    boards = [json.dumps(bundle["board"], sort_keys=True) for bundle in bundles.values()]
    sizes = [bundle["size"] for bundle in bundles.values()]
    if len(set(boards)) != 1:
        raise ValueError("A/B/C board definitions differ")
    if len(set(sizes)) != 1:
        raise ValueError(f"A/B/C image sizes differ: {sizes}")
    output.mkdir(parents=True, exist_ok=True)
    config = {
        "schema": "step1-cross-bundle-study/v1",
        "bundles": bundle_names,
        "bundles_root": str(args.bundles_root.resolve()),
        "output": str(output),
        "stride": args.stride,
        "board": next(iter(bundles.values()))["board"],
        "image_size": list(next(iter(bundles.values()))["size"]),
        "model": "pinhole + equidistant (KB4)",
        "lens_mode": "severe",
        "assisted_algorithm": ASSISTED_ALGORITHM,
        "steps_used": ["Step1 camera only"],
    }
    write_json(output / "config.json", config)

    datasets = {}
    detection_counts = {}
    for label, bundle in bundles.items():
        records, counts = extract_severe_observations(
            bundle,
            args.stride,
            output / "observations" / f"{label}_{bundle['name']}.json.gz",
        )
        data = build_dataset(bundle, records)
        data["size"] = bundle["size"]
        data["board"] = bundle["board"]
        data["native_priors"] = counts["native_priors"]
        datasets[label] = data
        detection_counts[label] = counts
        print(json.dumps({
            "event": "dataset_ready",
            "dataset": label,
            "mono_views": [len(rows) for rows in data["mono"]],
            "stereo_pairs": len(data["pairs"]),
            "heldout_pairs": len(heldout_records(data["pairs"])),
        }), flush=True)
    write_json(output / "detection_counts.json", detection_counts)

    parameter_sources = {"A": ["A"], "B": ["B"], "C": ["C"], "ABC": ["A", "B", "C"]}
    parameters = {}
    for name, sources in parameter_sources.items():
        cache_path = output / "training_cache" / f"parameters_{name}.json"
        parameter_set = load_parameter_cache(cache_path, name, sources)
        if parameter_set is None:
            parameter_set = fit_parameter_set(name, sources, datasets)
            save_parameter_cache(cache_path, parameter_set)
        else:
            print(json.dumps({"event": "reuse_parameter_training", "parameter_set": name}), flush=True)
        parameters[name] = parameter_set
    for name, parameter_set in parameters.items():
        payload = parameter_payload(
            parameter_set,
            next(iter(bundles.values()))["board"],
            next(iter(bundles.values()))["size"],
        )
        target = output / "parameters" / f"step1_parameters_{name}.yaml"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")

    heldout = {label: heldout_records(dataset["pairs"]) for label, dataset in datasets.items()}
    heldout["ABC"] = heldout["A"] + heldout["B"] + heldout["C"]
    evaluations = {}
    all_rows = []
    summary_for_json = {}
    for parameter_name, parameter_set in parameters.items():
        evaluations[parameter_name] = {}
        summary_for_json[parameter_name] = {}
        for dataset_name in ("A", "B", "C", "ABC"):
            result = evaluate_pairs(parameter_set, dataset_name, heldout[dataset_name])
            if any(result["summary"][metric] is None for metric in METRICS):
                raise ValueError(f"no evaluation results for {parameter_name} on {dataset_name}")
            evaluations[parameter_name][dataset_name] = result
            summary_for_json[parameter_name][dataset_name] = {
                "summary": result["summary"],
                "skipped_pose_pairs": result["skipped_pose_pairs"],
            }
            all_rows.extend(result["rows"])
            if plt is not None:
                plot_dataset(
                    parameter_name,
                    dataset_name,
                    result,
                    output / "figures" / f"parameters_{parameter_name}" / f"evaluate_{dataset_name}.png",
                )
        if plt is not None:
            plot_overview(
                parameter_name,
                evaluations[parameter_name],
                output / "figures" / f"parameters_{parameter_name}" / "overview_A_B_C_ABC.png",
            )
        print(json.dumps({"event": "evaluation_complete", "parameter_set": parameter_name}), flush=True)

    write_csv(output / "per_frame_metrics.csv", all_rows)
    pdf_reference = load_pdf_reference()
    comparison = build_comparison(evaluations, pdf_reference)
    summary = {
        "config": config,
        "training": {name: parameter["diagnostics"] for name, parameter in parameters.items()},
        "evaluation": summary_for_json,
        "comparison": comparison,
        "elapsed_seconds": round(time.monotonic() - started, 2),
    }
    write_json(output / "summary.json", summary)
    write_report(output, config, parameters, evaluations, comparison)
    print(json.dumps({"event": "complete", "output": str(output), "seconds": summary["elapsed_seconds"]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
