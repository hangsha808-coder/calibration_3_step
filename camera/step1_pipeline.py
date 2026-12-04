"""Production helpers for multi-session KB4 stereo calibration."""
from __future__ import annotations

from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

import stereo_method as method


CACHE_SCHEMA = "step1-observations/v3"
NATIVE_DETECTION_ALGORITHM = "20261116-native-plus-inverse-native-pose-gate-5px/v1"
INVERSE_DETECTION_ALGORITHM = "20261124-full-board-plane-square-rectification-900px/v1"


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


def source_files(session: Path, info: dict) -> list[Path]:
    files = []
    for camera in (0, 1):
        files.extend(info[f"cam{camera}"]["videos"])
        sol_name = "rgb_left_camera.csv" if camera == 0 else "rgb_right_camera.csv"
        csv_path = session / sol_name
        files.append(csv_path if csv_path.is_file() else session / f"cam{camera}.csv")
    for optional in (session / "manifest.json", session / "bundle.json"):
        if optional.is_file():
            files.append(optional)
    return files


def file_manifest(session: Path, info: dict) -> list[dict]:
    result = []
    for path in source_files(session, info):
        stat = path.stat()
        result.append({
            "path": str(path.resolve()),
            "bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "sha256": sha256(path),
        })
    return result


def _sampling_strides(stride: int | tuple[int, ...] | list[int]) -> tuple[int, ...]:
    values = (stride,) if isinstance(stride, int) else tuple(stride)
    if not values or any(not isinstance(value, int) or value < 1 for value in values):
        raise ValueError(f"sampling strides must be positive integers: {values}")
    return tuple(dict.fromkeys(values))


def make_bundle(label: str, session: Path, info: dict,
                stride: int | tuple[int, ...] | list[int], files: list[dict]) -> dict:
    strides = _sampling_strides(stride)
    stamps = [np.asarray(info[f"cam{i}"]["stamps"], np.int64) for i in (0, 1)]
    left, right = stamps
    nearest = np.searchsorted(right, left).clip(0, len(right) - 1)
    previous = (nearest - 1).clip(0, len(right) - 1)
    nearest = np.where(abs(right[nearest] - left) < abs(right[previous] - left), nearest, previous)
    sampled_left = np.unique(np.concatenate([
        np.arange(0, len(left), value, dtype=int) for value in strides
    ]))
    synchronized = abs(right[nearest[sampled_left]] - left[sampled_left]) <= 2_000_000
    pairs = [
        (int(index), int(nearest[index]), float((right[nearest[index]] - left[index]) * 1e-6))
        for index in sampled_left[synchronized]
    ]
    wanted = [
        set(sampled_left),
        set(np.unique(np.concatenate([
            np.arange(0, len(right), value, dtype=int) for value in strides
        ]))) | {pair[1] for pair in pairs},
    ]
    return {
        "label": label,
        "session": session.resolve(),
        "info": info,
        "stamps": stamps,
        "size": tuple(info["cam0"]["size"]),
        "sampling_strides": list(strides),
        "pairs": pairs,
        "wanted": wanted,
        "files": files,
    }


def _read_selected(videos: list[Path], wanted: set[int], callback) -> int:
    frame = 0
    for video in videos:
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            raise ValueError(f"cannot open video: {video}")
        try:
            while cap.grab():
                if frame in wanted:
                    ok, image = cap.retrieve()
                    if not ok:
                        raise ValueError(f"{video}: failed decoding frame {frame}")
                    callback(frame, image)
                frame += 1
        finally:
            cap.release()
    return frame


def _serialize_records(records: list[dict]) -> list[list[dict]]:
    result = []
    for camera_records in records:
        rows = []
        for row in camera_records.values():
            point_fields = ("tags", "native_tags", "candidate_tags")
            item = {k: v for k, v in row.items() if k not in point_fields}
            for field in point_fields:
                if field in row:
                    item[field] = {
                        str(tag): points.tolist() for tag, points in row[field].items()
                    }
            rows.append(item)
        result.append(rows)
    return result


def _deserialize_records(value: list[list[dict]]) -> list[dict]:
    result = []
    for camera_records in value:
        rows = {}
        for item in camera_records:
            row = dict(item)
            for field in ("tags", "native_tags", "candidate_tags"):
                if field in row:
                    row[field] = {
                        int(tag): np.asarray(points, float) for tag, points in row[field].items()
                    }
            rows[int(row["frame"])] = row
        result.append(rows)
    return result


def _cache_signature(bundle: dict, board: dict,
                     stride: int | tuple[int, ...] | list[int], mode: str, priors=None) -> dict:
    signature = {
        "schema": CACHE_SCHEMA,
        "mode": mode,
        "algorithm": (NATIVE_DETECTION_ALGORITHM if mode == "native"
                      else INVERSE_DETECTION_ALGORITHM),
        "session": str(bundle["session"]),
        "files": bundle["files"],
        "board": board,
        "sampling_strides": list(_sampling_strides(stride)),
    }
    if priors is not None:
        signature["preliminary_intrinsics"] = [
            {"K": np.asarray(fit["K"], float).tolist(), "D": np.asarray(fit["D"], float).ravel().tolist()}
            for fit in priors
        ]
    return signature


def _load_cache(path: Path, signature: dict):
    if not path.is_file():
        return None
    try:
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            value = json.load(stream)
    except (OSError, ValueError, KeyError):
        return None
    if value.get("signature") != signature:
        return None
    return _deserialize_records(value["records"]), value["audit"]


def _write_cache(path: Path, signature: dict, records: list[dict], audit: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        json.dump(
            {"signature": signature, "records": _serialize_records(records), "audit": audit},
            stream, ensure_ascii=False, separators=(",", ":"), default=json_default,
        )


def cached_assisted_priors(cache_paths: list[Path], bundles: list[dict], board: dict,
                           stride: int | tuple[int, ...] | list[int]):
    """Recover the exact preliminary model that produced valid severe caches."""
    recovered = []
    for path, bundle in zip(cache_paths, bundles):
        if not path.is_file():
            return None
        try:
            with gzip.open(path, "rt", encoding="utf-8") as stream:
                signature = json.load(stream)["signature"]
        except (OSError, ValueError, KeyError):
            return None
        expected = _cache_signature(bundle, board, stride, "severe")
        actual_base = {key: value for key, value in signature.items()
                       if key != "preliminary_intrinsics"}
        if actual_base != expected:
            return None
        values = signature.get("preliminary_intrinsics")
        if not isinstance(values, list) or len(values) != 2:
            return None
        try:
            priors = [
                {"K": np.asarray(value["K"], float).reshape(3, 3),
                 "D": np.asarray(value["D"], float).reshape(4, 1)}
                for value in values
            ]
        except (KeyError, TypeError, ValueError):
            return None
        if any(not np.isfinite(fit["K"]).all() or not np.isfinite(fit["D"]).all()
               or min(fit["K"][0, 0], fit["K"][1, 1]) <= 0 for fit in priors):
            return None
        recovered.append(priors)
    reference = recovered[0]
    if any(not all(np.array_equal(a[key], b[key]) for a, b in zip(reference, priors)
                   for key in ("K", "D")) for priors in recovered[1:]):
        return None
    return reference


def detect_native(bundle: dict, board: dict, detector,
                  stride: int | tuple[int, ...] | list[int], cache_path: Path,
                  existing_records: list[dict] | None = None):
    signature = _cache_signature(bundle, board, stride, "native")
    cached = _load_cache(cache_path, signature)
    if cached is not None:
        return (*cached, True)
    origin = int(bundle["stamps"][0][0])
    records = ([dict(existing_records[0]), dict(existing_records[1])]
               if existing_records is not None else [{}, {}])
    counters = [Counter(), Counter()]
    for camera in (0, 1):
        stamps = bundle["stamps"][camera]
        counters[camera]["images"] = len(records[camera])
        counters[camera]["native_tags"] = sum(
            len(row["tags"]) for row in records[camera].values()
        )
        already_detected = len(records[camera])

        def consume(frame: int, image: np.ndarray) -> None:
            tags = method.native_tags(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), detector, board)
            counters[camera]["images"] += 1
            counters[camera]["native_tags"] += len(tags)
            records[camera][frame] = {
                "session": bundle["label"], "frame": frame, "camera": camera,
                "time": float((int(stamps[frame]) - origin) * 1e-9), "tags": tags,
            }

        wanted = bundle["wanted"][camera] - set(records[camera])
        decoded = _read_selected(bundle["info"][f"cam{camera}"]["videos"], wanted, consume)
        expected = len(stamps)
        if abs(decoded - expected) > max(2, int(decoded * .01)):
            raise ValueError(f"{bundle['label']} cam{camera}: decoded {decoded}, timestamps {expected}")
        counters[camera]["reused_from_primary"] = already_detected
        counters[camera]["newly_detected"] = len(wanted)
    audit = {
        "mode": "native", "sampling_strides": list(_sampling_strides(stride)),
        "cam0": dict(counters[0]), "cam1": dict(counters[1]),
    }
    _write_cache(cache_path, signature, records, audit)
    return records, audit, False


def _native_pose(native: dict[int, np.ndarray], board: dict, fit: dict):
    if len(native) < 4:
        return None
    ids = sorted(native)
    obj = np.concatenate([method.object_for(tag, board) for tag in ids])
    img = np.concatenate([native[tag] for tag in ids]).astype(float)
    try:
        rv, tv, _ = method.pose(obj, img, fit["K"], fit["D"])
    except (ValueError, cv2.error):
        return None
    camera_points = obj @ cv2.Rodrigues(rv)[0].T + tv
    if not np.isfinite(camera_points).all() or np.min(camera_points[:, 2]) <= 1e-6:
        return None
    return rv, tv


def detect_assisted(bundle: dict, board: dict, detector,
                    stride: int | tuple[int, ...] | list[int], cache_path: Path,
                    native_records: list[dict], preliminary: list[dict]):
    signature = _cache_signature(bundle, board, stride, "severe", preliminary)
    cached = _load_cache(cache_path, signature)
    if cached is not None:
        return (*cached, True)
    from full_board_recovery import FullBoardRecovery

    recovery = [FullBoardRecovery(board, detector) for _ in (0, 1)]
    records = [{}, {}]
    counters = [Counter(), Counter()]
    internal = [Counter(), Counter()]
    origin = int(bundle["stamps"][0][0])
    for camera in (0, 1):
        stamps = bundle["stamps"][camera]

        def consume(frame: int, image: np.ndarray) -> None:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            native = native_records[camera][frame]["tags"]
            accepted, recovery_audit = recovery[camera].recover(
                gray, native, preliminary[camera]
            )
            tags = dict(native)
            tags.update(accepted)
            counters[camera]["images"] += 1
            counters[camera]["native_tags"] += len(native)
            counters[camera]["inverse_candidates"] += int(
                recovery_audit.get("missing_visible_candidates", 0)
            )
            counters[camera]["accepted_inverse_tags"] += len(accepted)
            counters[camera]["rejected_inverse_tags"] += max(
                0, int(recovery_audit.get("missing_visible_candidates", 0)) - len(accepted)
            )
            internal[camera].update(recovery_audit)
            records[camera][frame] = {
                "session": bundle["label"], "frame": frame, "camera": camera,
                "time": float((int(stamps[frame]) - origin) * 1e-9), "tags": tags,
                "native_tags": native,
                "accepted_inverse_tags": sorted(accepted),
                "rejected_inverse_tags": [],
            }

        _read_selected(bundle["info"][f"cam{camera}"]["videos"], bundle["wanted"][camera], consume)
    audit = {
        "mode": "severe", "inverse_method": "full_board_plane_rectification",
        "canvas_size_px": 900, "geometry_gate_px": 5.0,
        "cam0": dict(counters[0]), "cam1": dict(counters[1]),
        "full_board_internal": [dict(item) for item in internal],
    }
    _write_cache(cache_path, signature, records, audit)
    return records, audit, False


def enrich_groups(record_groups: list[list[dict]], board: dict, size: tuple[int, int]):
    return [
        [[row for frame in sorted(records[camera])
          if (row := method.enrich(records[camera][frame], board, size)) is not None]
         for camera in (0, 1)]
        for records in record_groups
    ]


def training_records(records: list[dict]) -> list[dict]:
    return [row for row in records if not 7.2 <= row["time"] % 20 < 12.8]


def heldout_records(records: list[dict]) -> list[dict]:
    return [row for row in records if 8 <= row["time"] % 20 < 12]


def even_sample(records: list[dict], count: int) -> list[dict]:
    if len(records) <= count:
        return list(records)
    indices = np.linspace(0, len(records) - 1, count).round().astype(int)
    return [records[index] for index in indices]


def balance_groups(groups: list[list[dict]], maximum_total: int | None = None,
                   minimum_total: int = 1) -> tuple[list[dict], dict]:
    if not groups or any(not group for group in groups):
        raise ValueError(f"every session must contribute usable training observations: {[len(g) for g in groups]}")
    if maximum_total is not None and maximum_total < 1:
        raise ValueError("maximum_total must be positive")
    if minimum_total < 1:
        raise ValueError("minimum_total must be positive")

    group_count = len(groups)
    equal_capacity = min(map(len, groups)) * group_count
    selected_total = min(equal_capacity, maximum_total) if maximum_total is not None else equal_capacity
    if selected_total < group_count:
        raise ValueError(
            f"balanced sampling needs at least one observation per session; "
            f"{selected_total} slots are available for {group_count} sessions"
        )
    base, remainder = divmod(selected_total, group_count)
    counts = [base + (index < remainder) for index in range(group_count)]
    selected = [row for group, count in zip(groups, counts) for row in even_sample(group, count)]
    if len(selected) < minimum_total:
        raise ValueError(
            f"only {len(selected)} balanced observations are available; at least {minimum_total} are required"
        )
    return selected, {
        "available_by_session": [len(group) for group in groups],
        "maximum_total": maximum_total,
        "selected_by_session": counts,
        "selected_per_session": base if remainder == 0 else None,
        "selected_total": len(selected),
    }


def robust_limit(values, floor: float, sigma_multiplier: float = 4.0):
    values = np.asarray(values, float)
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    return median, mad, max(floor, median + sigma_multiplier * 1.4826 * mad)


def fit_mono_two_pass(records: list[dict], size: tuple[int, int], prior=None):
    # The first fit must remain inspectable even when a few bad views lift its
    # aggregate RMS above the publication threshold.
    first = method.fit_mono(records, size, prior, max_rms=None)
    first_errors = np.asarray([np.sqrt(np.mean(errors ** 2)) for errors in first["errors"]], float)
    median, mad, limit = robust_limit(first_errors, 2.0)
    keep = first_errors <= limit
    removed = [
        {"session": row.get("session"), "frame": row["frame"], "rms_px": float(error),
         "limit_px": float(limit)}
        for row, error, accepted in zip(records, first_errors, keep) if not accepted
    ]
    retained = [row for row, accepted in zip(records, keep) if accepted]
    if len(retained) < 20:
        raise ValueError(f"only {len(retained)} mono views remain after robust cleanup")
    fit = method.fit_mono(retained, size, prior) if removed else first
    if fit["rms"] > 5.0:
        raise ValueError(f"KB4 fit RMS {fit['rms']:.2f} px remains unusable after robust cleanup")
    final_errors = np.asarray([np.sqrt(np.mean(errors ** 2)) for errors in fit["errors"]], float)
    fit["view_rms_px"] = final_errors
    fit["outlier_limit_px"] = float(limit)
    return fit, {
        "rule": "whole-view first-fit RMS <= max(2 px, median + 4 * 1.4826 * MAD)",
        "first_fit_median_px": median, "first_fit_mad_px": mad, "limit_px": float(limit),
        "first_fit_views": len(records), "retained_views": len(retained), "removed_views": removed,
    }


def all_tag_observation(row: dict, board: dict):
    ids = sorted(row["tags"])
    return (np.concatenate([method.object_for(tag, board) for tag in ids]),
            np.concatenate([row["tags"][tag] for tag in ids]).astype(float))


def build_pair_groups(bundles: list[dict], record_groups: list[list[dict]], board: dict,
                      size: tuple[int, int]):
    result = []
    for bundle, records in zip(bundles, record_groups):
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
            if cv2.contourArea(cv2.convexHull(img0.astype("float32"))) <= size[0] * size[1] * .012:
                continue
            obj0, all0 = all_tag_observation(left, board)
            obj1, all1 = all_tag_observation(right, board)
            pairs.append({
                "session": bundle["label"], "obj": obj, "img0": img0, "img1": img1,
                "obj0": obj0, "all0": all0, "obj1": obj1, "all1": all1,
                "time": left["time"], "i0": left_frame, "i1": right_frame,
                "delta_ms": skew_ms, "shared_tags": len(shared),
            })
        result.append(pairs)
    return result


def fit_stereo_two_pass(records: list[dict], fits: list[dict]):
    params, first_errors, first_diagnostics = method.fit_stereo(records, *fits)
    median, mad, limit = robust_limit(first_errors, 2.0)
    keep = first_errors <= limit
    removed = [
        {"session": row.get("session"), "cam0_frame": row["i0"], "cam1_frame": row["i1"],
         "rms_px": float(error), "limit_px": float(limit)}
        for row, error, accepted in zip(records, first_errors, keep) if not accepted
    ]
    retained = [row for row, accepted in zip(records, keep) if accepted]
    if len(retained) < 12:
        raise ValueError(f"only {len(retained)} stereo pairs remain after robust cleanup")
    if removed:
        params, final_errors, diagnostics = method.fit_stereo(retained, *fits)
    else:
        final_errors, diagnostics = first_errors, first_diagnostics
    return params, retained, {
        "rule": "whole-pair first-fit RMS <= max(2 px, median + 4 * 1.4826 * MAD)",
        "first_fit_median_px": median, "first_fit_mad_px": mad, "limit_px": float(limit),
        "first_fit_pairs": len(records), "retained_pairs": len(retained), "removed_pairs": removed,
        "final_view_rms_px": method.stats(final_errors), "optimizer": diagnostics,
    }


def _reference_pair_pose(row: dict, priors: list[dict]):
    poses, rms_values, corner_errors = [], [], []
    for camera in (0, 1):
        try:
            rv, tv, delta = method.pose(
                row[f"obj{camera}"], row[f"all{camera}"], priors[camera]["K"], priors[camera]["D"]
            )
        except (ValueError, cv2.error):
            return None
        camera_points = row[f"obj{camera}"] @ cv2.Rodrigues(rv)[0].T + tv
        if not np.isfinite(camera_points).all() or np.min(camera_points[:, 2]) <= 1e-6:
            return None
        errors = np.linalg.norm(delta, axis=1)
        poses.append((rv, tv))
        corner_errors.append(errors)
        rms_values.append(float(np.sqrt(np.mean(errors ** 2))))
    r0, r1 = (cv2.Rodrigues(pose[0])[0] for pose in poses)
    relative_rotation = r1 @ r0.T
    relative_translation = poses[1][1] - relative_rotation @ poses[0][1]
    shared_errors = []
    for camera in (0, 1):
        predicted = method.project(row["obj"], poses[camera][0], poses[camera][1],
                                   priors[camera]["K"], priors[camera]["D"])
        shared_errors.append(np.linalg.norm(predicted - row[f"img{camera}"], axis=1))
    return rms_values, relative_rotation, relative_translation, poses, corner_errors, shared_errors


def _rotation_mean(rotations: list[np.ndarray]) -> np.ndarray:
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(np.asarray(rotations)).mean().as_matrix()


def _tag_mask(errors, threshold_px: float = 5.0):
    errors = np.asarray(errors, float)
    accepted = np.max(errors.reshape(-1, 4), axis=1) <= threshold_px
    return np.repeat(accepted, 4)


def build_evaluation_gate(pairs: list[dict], priors: list[dict]):
    candidates = []
    invalid = 0
    for index, row in enumerate(pairs):
        result = _reference_pair_pose(row, priors)
        if result is None:
            invalid += 1
            continue
        rms, rotation, translation, poses, self_errors, shared_errors = result
        candidates.append({"index": index, "rms": rms, "rotation": rotation,
                           "translation": translation, "poses": poses,
                           "self_errors": self_errors, "shared_errors": shared_errors})
    if len(candidates) < 3:
        raise ValueError(f"only {len(candidates)} held-out pairs have valid reference poses")
    limits = [robust_limit([row["rms"][cam] for row in candidates], 5.0, 6.0) for cam in (0, 1)]
    self_good = [row for row in candidates
                 if all(row["rms"][cam] <= limits[cam][2] for cam in (0, 1))]
    if len(self_good) < 3:
        raise ValueError(f"only {len(self_good)} held-out pairs pass the reference self-pose gate")
    mean_rotation = _rotation_mean([row["rotation"] for row in self_good])
    median_translation = np.median([row["translation"] for row in self_good], axis=0)
    for row in self_good:
        row["rotation_delta_deg"] = math.degrees(float(np.linalg.norm(cv2.Rodrigues(
            row["rotation"] @ mean_rotation.T)[0])))
        row["translation_delta_m"] = float(np.linalg.norm(row["translation"] - median_translation))
    rotation_limit = robust_limit([row["rotation_delta_deg"] for row in self_good], 2.0, 6.0)
    translation_limit = robust_limit([row["translation_delta_m"] for row in self_good], .02, 6.0)
    transform_good = [row for row in self_good
                      if row["rotation_delta_deg"] <= rotation_limit[2]
                      and row["translation_delta_m"] <= translation_limit[2]]
    accepted = {}
    rejected_corner = 0
    removed = Counter()
    for row in transform_good:
        self_masks = [_tag_mask(row["self_errors"][camera]) for camera in (0, 1)]
        shared_mask = _tag_mask(row["shared_errors"][0]) & _tag_mask(row["shared_errors"][1])
        removed["cam0_total"] += len(self_masks[0]); removed["cam0_removed"] += len(self_masks[0]) - int(self_masks[0].sum())
        removed["cam1_total"] += len(self_masks[1]); removed["cam1_removed"] += len(self_masks[1]) - int(self_masks[1].sum())
        removed["shared_total"] += len(shared_mask); removed["shared_removed"] += len(shared_mask) - int(shared_mask.sum())
        if min(int(self_masks[0].sum()), int(self_masks[1].sum())) < 16 or int(shared_mask.sum()) < 32:
            rejected_corner += 1
            continue
        accepted[row["index"]] = {
            "self0": self_masks[0], "self1": self_masks[1], "shared": shared_mask,
            "reference_pose0": row["poses"][0], "reference_pose1": row["poses"][1],
        }
    summary = {
        "available_pairs": len(pairs), "reference_pose_valid_pairs": len(candidates),
        "invalid_reference_pose_pairs": invalid,
        "self_gate_rejected_pairs": len(candidates) - len(self_good),
        "rig_transform_gate_rejected_pairs": len(self_good) - len(transform_good),
        "corner_quality_rejected_pairs": rejected_corner, "accepted_pairs": len(accepted),
        "self_pose_gate": {
            f"cam{cam}": {"median_px": limits[cam][0], "mad_px": limits[cam][1], "limit_px": limits[cam][2]}
            for cam in (0, 1)
        },
        "rig_rotation_gate": {"median_deg": rotation_limit[0], "mad_deg": rotation_limit[1], "limit_deg": rotation_limit[2]},
        "rig_translation_gate": {"median_m": translation_limit[0], "mad_m": translation_limit[1], "limit_m": translation_limit[2]},
        "tag_gate_px": 5.0, "minimum_tags_per_camera": 4, "minimum_shared_tags": 8,
        "corner_counts": dict(removed),
    }
    if len(accepted) < 3:
        raise ValueError(f"only {len(accepted)} held-out pairs pass the fixed reference evaluation gate")
    return accepted, summary


def _refine_pose(fit: dict, obj: np.ndarray, img: np.ndarray, reference_pose):
    initial = np.r_[np.asarray(reference_pose[0]).ravel(), np.asarray(reference_pose[1]).ravel()]
    fitted = least_squares(
        lambda value: (method.project(obj, value[:3], value[3:], fit["K"], fit["D"]) - img).ravel(),
        initial, max_nfev=30, ftol=1e-9, xtol=1e-9, gtol=1e-8,
    )
    camera_points = obj @ cv2.Rodrigues(fitted.x[:3])[0].T + fitted.x[3:]
    if not fitted.success or not np.all(np.isfinite(fitted.x)) \
            or not np.isfinite(camera_points).all() or np.min(camera_points[:, 2]) <= 1e-6:
        return None
    return fitted.x[:3], fitted.x[3:]


def evaluate(pairs: list[dict], accepted: dict, fits: list[dict], stereo_params: np.ndarray,
             image_size: tuple[int, int] | None = None):
    rotation = cv2.Rodrigues(stereo_params[:3])[0]
    translation = stereo_params[3:6]
    centers = [np.asarray([fit["K"][0, 2], fit["K"][1, 2]]) for fit in fits]
    image_center = None if image_size is None else np.asarray(image_size, dtype=float) / 2
    metric_camera = {"cam0_self": 0, "cam1_self": 1, "cam0_to_cam1": 1, "cam1_to_cam0": 0}
    overall = defaultdict(list)
    radial = defaultdict(list)
    radial_image_center = defaultdict(list)
    spatial_grid = defaultdict(list)
    evaluated = 0
    failed = 0
    for index, row in enumerate(pairs):
        masks = accepted.get(index)
        if masks is None:
            continue
        obj0, img0 = row["obj0"][masks["self0"]], row["all0"][masks["self0"]]
        obj1, img1 = row["obj1"][masks["self1"]], row["all1"][masks["self1"]]
        shared_obj = row["obj"][masks["shared"]]
        shared0, shared1 = row["img0"][masks["shared"]], row["img1"][masks["shared"]]
        pose0 = _refine_pose(fits[0], obj0, img0, masks["reference_pose0"])
        pose1 = _refine_pose(fits[1], obj1, img1, masks["reference_pose1"])
        if pose0 is None or pose1 is None:
            failed += 1
            continue
        r0, t0 = cv2.Rodrigues(pose0[0])[0], pose0[1]
        r1, t1 = cv2.Rodrigues(pose1[0])[0], pose1[1]
        predictions = {
            "cam0_self": method.project(obj0, pose0[0], t0, fits[0]["K"], fits[0]["D"]),
            "cam1_self": method.project(obj1, pose1[0], t1, fits[1]["K"], fits[1]["D"]),
            "cam0_to_cam1": method.project(shared_obj, cv2.Rodrigues(rotation @ r0)[0].ravel(),
                                             rotation @ t0 + translation, fits[1]["K"], fits[1]["D"]),
            "cam1_to_cam0": method.project(shared_obj, cv2.Rodrigues(rotation.T @ r1)[0].ravel(),
                                             rotation.T @ (t1 - translation), fits[0]["K"], fits[0]["D"]),
        }
        observed = {"cam0_self": img0, "cam1_self": img1,
                    "cam0_to_cam1": shared1, "cam1_to_cam0": shared0}
        for metric, predicted in predictions.items():
            errors = np.linalg.norm(predicted - observed[metric], axis=1)
            overall[metric].extend(errors.tolist())
            camera = metric_camera[metric]
            radii = np.linalg.norm(observed[metric] - centers[camera], axis=1)
            for radius, error in zip(radii, errors):
                radial[(metric, int(max(0, radius) // 10))].append(float(error))
            if image_center is not None:
                frame_radii = np.linalg.norm(observed[metric] - image_center, axis=1)
                for radius, error in zip(frame_radii, errors):
                    radial_image_center[(metric, int(max(0, radius) // 10))].append(float(error))
                width, height = map(float, image_size)
                for point, error in zip(observed[metric], errors):
                    column = min(7, max(0, int(float(point[0]) * 8 / width)))
                    row_grid = min(7, max(0, int(float(point[1]) * 8 / height)))
                    spatial_grid[(metric, row_grid, column)].append(float(error))
        evaluated += 1
    metrics = {metric: method.stats(values) for metric, values in overall.items()}
    def radial_rows(bins):
        return [{
            "metric": metric, "radius_start_px": bin_index * 10,
            "radius_end_px": (bin_index + 1) * 10, "radius_center_px": bin_index * 10 + 5,
            "corners": len(values), "mean_error_px": float(np.mean(values)),
            "p95_error_px": float(np.percentile(values, 95)),
        } for (metric, bin_index), values in sorted(bins.items())]

    result = {"evaluated_pairs": evaluated, "pose_refinement_failed_pairs": failed,
              "metrics": metrics, "radial_10px": radial_rows(radial)}
    if image_center is not None:
        result["radial_image_center_origin_px"] = image_center.tolist()
        result["radial_image_center_10px"] = radial_rows(radial_image_center)
        result["spatial_grid_8x8"] = [{
            "metric": metric, "row": row_grid, "column": column,
            "x_start_px": column * image_size[0] / 8,
            "x_end_px": (column + 1) * image_size[0] / 8,
            "y_start_px": row_grid * image_size[1] / 8,
            "y_end_px": (row_grid + 1) * image_size[1] / 8,
            **method.stats(values),
        } for (metric, row_grid, column), values in sorted(spatial_grid.items())]
    return result
