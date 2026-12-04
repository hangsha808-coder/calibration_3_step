"""Step1: joint multi-session KB4 stereo camera calibration."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import math
import multiprocessing
import os
from pathlib import Path
import re
import sys
import time

import cv2
import numpy as np

from common import (board_config, check_matrix, choose_result_directory, default_identifier,
                    device_serial, result_directory, validate_camera, validate_session, write_yaml)
from device_prior_cache import DEFAULT_ROOT as DEFAULT_DEVICE_PRIOR_ROOT
from device_prior_cache import find_prior as find_device_prior
from device_prior_cache import register_prior as register_device_prior
import step1_pipeline as pipeline
import stereo_method as method


FIXED_STRIDE = 12
FALLBACK_STRIDE = 7
MAX_MONO_VIEWS = 120
MAX_STEREO_PAIRS = 120
DEFAULT_WORKERS = max(1, min(4, os.cpu_count() or 1))


def _native_detection_job(task):
    bundle, board, stride, cache_path, existing_records = task
    detector = method.detector(board["tag_border_bits"], board["tag_family"])
    return pipeline.detect_native(
        bundle, board, detector, stride, cache_path, existing_records=existing_records
    )


def _assisted_detection_job(task):
    bundle, board, stride, cache_path, native_records, preliminary = task
    detector = method.detector(board["tag_border_bits"], board["tag_family"])
    return pipeline.detect_assisted(
        bundle, board, detector, stride, cache_path, native_records, preliminary
    )


def _run_detection_jobs(function, tasks: list[tuple], workers: int):
    if workers <= 1 or len(tasks) <= 1:
        return [function(task) for task in tasks]
    count = min(int(workers), len(tasks))
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=count, mp_context=context) as executor:
        return list(executor.map(function, tasks))


def choose_gui():
    import tkinter as tk
    from tkinter import filedialog, messagebox

    root = tk.Tk()
    root.withdraw()
    sessions = []
    while True:
        folder = filedialog.askdirectory(
            title="Step1: select a stereo recording folder", parent=root,
            initialdir=str(sessions[-1].parent if sessions else Path.cwd()),
        )
        if not folder:
            if not sessions:
                root.destroy()
                return None
            break
        path = Path(folder).resolve()
        if path not in sessions:
            sessions.append(path)
        if not messagebox.askyesno(
            "Step1 training data", f"Selected {len(sessions)} recording group(s). Add another group?", parent=root
        ):
            break

    output = choose_result_directory("camera", sessions[0], root)
    if output is None:
        root.destroy()
        return None

    choice = tk.Toplevel(root)
    choice.title("Camera distortion")
    choice.resizable(False, False)
    value = tk.StringVar(value="severe")
    tk.Label(choice, text="Select camera distortion", padx=20, pady=12).pack()
    tk.Radiobutton(choice, text="Normal: native AprilTag detection", variable=value, value="normal").pack(anchor="w", padx=20)
    tk.Radiobutton(
        choice,
        text="Severe: native + full-board-plane inverse recovery",
        variable=value,
        value="severe",
    ).pack(anchor="w", padx=20)
    chosen = []
    tk.Button(choice, text="Continue", command=lambda: (chosen.append(value.get()), choice.destroy())).pack(pady=15)
    choice.protocol("WM_DELETE_WINDOW", choice.destroy)
    choice.grab_set()
    root.wait_window(choice)
    if not chosen:
        root.destroy()
        return None

    recorded = {}
    try:
        recorded = board_config.resolve(sessions[0])
    except (ValueError, FileNotFoundError):
        pass
    defaults = {"rows": 6, "cols": 6, "tag_size": .088, "tag_spacing": .3,
                "tag_border_bits": 2, "tag_family": "t36h11"}
    if all(recorded.get(key) is not None for key in defaults):
        board = board_config.normalize(recorded)
        root.destroy()
        return sessions, chosen[0], board, output
    values = {}
    window = tk.Toplevel(root)
    window.title("AprilGrid dimensions")
    window.resizable(False, False)
    fields = (("rows", "Tag rows"), ("cols", "Tag columns"),
              ("tag_size", "Black outer tag edge (m)"), ("tag_spacing", "Gap / tag edge"),
              ("tag_border_bits", "Black border bits"), ("tag_family", "Tag family"))
    for index, (key, label) in enumerate(fields):
        tk.Label(window, text=label).grid(row=index, column=0, sticky="w", padx=12, pady=5)
        variable = tk.StringVar(value=str(recorded.get(key, defaults[key])))
        tk.Entry(window, textvariable=variable, width=22).grid(row=index, column=1, padx=12, pady=5)
        values[key] = variable
    result = []

    def accept():
        try:
            board = board_config.normalize({key: variable.get() for key, variable in values.items()})
            if recorded:
                board_config.assert_same(recorded, board)
            result.append(board)
            window.destroy()
        except Exception as exc:
            messagebox.showerror("Board dimensions", str(exc), parent=window)

    tk.Button(window, text="Start calibration", command=accept).grid(
        row=len(fields), column=0, columnspan=2, pady=15
    )
    window.protocol("WM_DELETE_WINDOW", window.destroy)
    window.grab_set()
    root.wait_window(window)
    root.destroy()
    return (sessions, chosen[0], result[0], output) if result else None


def infer_flip_x(record_groups: list[list[dict]], board: dict):
    if record_groups and isinstance(record_groups[0], dict):
        record_groups = [record_groups]
    examples = sorted(
        (row for records in record_groups for camera in records for row in camera.values() if len(row["tags"]) >= 8),
        key=lambda row: len(row["tags"]), reverse=True,
    )[:24]
    if not examples:
        raise ValueError("no board views with enough native tags to determine tag layout")
    scores = {}
    for flipped in (False, True):
        candidate = dict(board, flip_x=flipped)
        errors = []
        for record in examples:
            ids = sorted(record["tags"])
            obj = np.concatenate([method.object_for(tag, candidate) for tag in ids])[:, :2]
            img = np.concatenate([record["tags"][tag] for tag in ids]).astype(float)
            homography, _ = cv2.findHomography(obj, img, 0)
            if homography is not None:
                projected = cv2.perspectiveTransform(obj.reshape(-1, 1, 2), homography).reshape(-1, 2)
                errors.extend(np.linalg.norm(projected - img, axis=1))
        scores[flipped] = float(np.median(errors)) if errors else math.inf
    if not any(math.isfinite(value) for value in scores.values()):
        raise ValueError("cannot determine board tag layout")
    return scores[True] < scores[False], scores


def observations(session, info, board, detector, stride, assisted=None):
    """Legacy read-only extraction API retained for repository diagnostics."""
    bundle = pipeline.make_bundle("legacy", Path(session), info, stride, [])
    origin = int(bundle["stamps"][0][0])
    records = [{}, {}]
    counts = [dict(native=0, recovered=0), dict(native=0, recovered=0)]
    for camera in (0, 1):
        stamps = bundle["stamps"][camera]

        def consume(frame, image):
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            native = method.native_tags(gray, detector, board)
            tags = native
            if assisted is not None and len(native) < board["rows"] * board["cols"]:
                _, points, ids = assisted[camera].detect(gray, assisted[2], detector)
                refined = {int(tag): points.reshape(-1, 4, 2)[index].astype(float)
                           for index, tag in enumerate(ids)}
                tags = dict(native)
                tags.update(refined)
            counts[camera]["native"] += len(native)
            counts[camera]["recovered"] += len(set(tags) - set(native))
            records[camera][frame] = {
                "session": "legacy", "frame": frame, "camera": camera,
                "time": float((int(stamps[frame]) - origin) * 1e-9), "tags": tags,
            }

        pipeline._read_selected(info[f"cam{camera}"]["videos"], bundle["wanted"][camera], consume)
    return records, bundle["pairs"], counts


def usable(records, board, size):
    return [[row for raw in records[camera].values()
             if (row := method.enrich(raw, board, size)) is not None] for camera in (0, 1)]


def pair_records(records, matched, board, size):
    bundle = {"label": "legacy", "pairs": matched}
    return pipeline.build_pair_groups([bundle], [records], board, size)[0]


def _safe_cache_name(index: int, session: Path) -> str:
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", session.name).strip("._") or "session"
    return f"{index + 1:02d}_{stem}"


def _board_from_sessions(sessions: list[Path], requested: dict) -> dict:
    board = dict(requested)
    for session in sessions:
        try:
            saved = board_config.resolve(session)
        except (ValueError, FileNotFoundError):
            continue
        board_config.assert_same(saved, board)
        if "flip_x" in saved:
            if "flip_x" in board and bool(board["flip_x"]) != bool(saved["flip_x"]):
                raise ValueError(f"{session}: flip_x differs from the requested board")
            board["flip_x"] = bool(saved["flip_x"])
    return board


def _input_summary(bundles: list[dict]) -> list[dict]:
    return [{
        "label": bundle["label"], "path": str(bundle["session"]),
        "sampling_strides": bundle.get("sampling_strides", []),
        "image_size": list(bundle["size"]), "synchronized_sampled_pairs": len(bundle["pairs"]),
        "files": bundle["files"],
    } for bundle in bundles]


def _balanced_capacity(groups: list[list[dict]]) -> int:
    return min(map(len, groups), default=0) * len(groups) if groups else 0


def _training_availability(bundles: list[dict], record_groups: list[list[dict]],
                           enriched: list[list[list[dict]]], board: dict,
                           size: tuple[int, int]) -> dict:
    mono = {}
    for camera in (0, 1):
        groups = [pipeline.training_records(rows[camera]) for rows in enriched]
        mono[f"cam{camera}"] = {
            "available_by_session": [len(group) for group in groups],
            "balanced_capacity": _balanced_capacity(groups),
        }
    pair_groups = pipeline.build_pair_groups(bundles, record_groups, board, size)
    stereo_groups = [pipeline.training_records(rows) for rows in pair_groups]
    return {
        "mono": mono,
        "stereo": {
            "available_by_session": [len(group) for group in stereo_groups],
            "balanced_capacity": _balanced_capacity(stereo_groups),
        },
    }


def _sampling_shortfalls(availability: dict) -> list[str]:
    shortages = []
    for camera in ("cam0", "cam1"):
        if availability["mono"][camera]["balanced_capacity"] < MAX_MONO_VIEWS:
            shortages.append(camera)
    if availability["stereo"]["balanced_capacity"] < MAX_STEREO_PAIRS:
        shortages.append("stereo")
    return shortages


def _external_inverse_priors(path: Path, size: tuple[int, int], board: dict,
                             serials: set[str]) -> list[dict]:
    source = validate_camera(path)
    if source["board"] != board:
        raise ValueError(f"inverse prior board differs from requested board: {path}")
    prior_serial = source.get("device_serial")
    if prior_serial and serials and prior_serial not in serials:
        raise ValueError(
            f"inverse prior device serial {prior_serial} differs from input {sorted(serials)}"
        )
    priors = []
    for camera in (0, 1):
        block = source["camera"][f"cam{camera}"]
        if block["distortion_model"] != "equidistant":
            raise ValueError("inverse prior must use the KB4 equidistant model")
        if tuple(map(int, block["resolution"])) != size:
            raise ValueError(
                f"inverse prior cam{camera} resolution {block['resolution']} differs from {size}"
            )
        fx, fy, cx, cy = map(float, block["intrinsics"])
        priors.append({
            "K": np.asarray([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], float),
            "D": np.asarray(block["distortion_coeffs"], float).reshape(4, 1),
        })
    return priors


def calibrate(sessions: list[Path] | Path, lens: str, board: dict, stride: int = FIXED_STRIDE,
              out: Path | None = None, inverse_prior_camera: Path | None = None,
              workers: int = DEFAULT_WORKERS, device_prior_root: Path = DEFAULT_DEVICE_PRIOR_ROOT,
              auto_device_prior: bool = True, allow_mixed_serials: bool = False):
    if isinstance(sessions, (str, Path)):
        sessions = [Path(sessions)]
    sessions = [Path(session).resolve() for session in sessions]
    if not sessions:
        raise ValueError("at least one recording group is required")
    if stride != FIXED_STRIDE:
        raise ValueError(f"production Step1 uses a fixed sampling stride of {FIXED_STRIDE}")
    workers = int(workers)
    if workers < 1:
        raise ValueError("workers must be at least 1")
    out = result_directory("camera", out)
    out.mkdir(parents=True, exist_ok=True)
    cache_dir = out / "detection_cache"
    started = time.time()

    infos = [validate_session(session, cameras=True, imu=False) for session in sessions]
    sizes = [tuple(info["cam0"]["size"]) for info in infos]
    if any(tuple(info["cam1"]["size"]) != size for info, size in zip(infos, sizes)):
        raise ValueError("left/right video resolutions differ")
    if len(set(sizes)) != 1:
        raise ValueError(f"recording groups use different image sizes: {sizes}")
    size = sizes[0]
    board = _board_from_sessions(sessions, board)
    if board["tag_family"] != "t36h11":
        raise ValueError("the production detector is validated for t36h11 only")
    serials = {value for session in sessions if (value := device_serial(session))}
    if len(serials) > 1 and not allow_mixed_serials:
        raise ValueError(f"recording groups have different device serials: {sorted(serials)}")

    print("Step1: hashing and validating input files", flush=True)
    manifests = [pipeline.file_manifest(session, info) for session, info in zip(sessions, infos)]
    bundles = [
        pipeline.make_bundle(f"S{index + 1:02d}", session, info, stride, files)
        for index, (session, info, files) in enumerate(zip(sessions, infos, manifests))
    ]
    native_tasks = []
    for index, bundle in enumerate(bundles):
        name = _safe_cache_name(index, bundle["session"])
        native_tasks.append((
            bundle, board, stride, cache_dir / f"{name}_native.json.gz", None,
        ))
    print(
        f"Step1: native AprilTag detection ({min(workers, len(native_tasks))} process(es))",
        flush=True,
    )
    native_results = _run_detection_jobs(_native_detection_job, native_tasks, workers)
    native_groups = [item[0] for item in native_results]
    native_audits = [dict(item[1], cache_reused=item[2]) for item in native_results]

    if "flip_x" not in board:
        board["flip_x"], layout_scores = infer_flip_x(native_groups, board)
        print(f"Step1: board flip_x={board['flip_x']} (layout residuals {layout_scores})", flush=True)
    else:
        layout_scores = None

    native_enriched = pipeline.enrich_groups(native_groups, board, size)
    primary_availability = _training_availability(
        bundles, native_groups, native_enriched, board, size
    )
    fallback_reasons = _sampling_shortfalls(primary_availability)
    fallback_triggered = bool(fallback_reasons)
    if fallback_triggered:
        print(
            "Step1: balanced usable data below 120 for " + ", ".join(fallback_reasons) +
            f"; supplementing stride {FALLBACK_STRIDE} frames",
            flush=True,
        )
        sampling_strides = (stride, FALLBACK_STRIDE)
        bundles = [
            pipeline.make_bundle(
                f"S{index + 1:02d}", session, info, sampling_strides, files
            )
            for index, (session, info, files) in enumerate(zip(sessions, infos, manifests))
        ]
        expanded_tasks = []
        for index, (bundle, primary_records, primary_audit) in enumerate(
            zip(bundles, native_groups, native_audits)
        ):
            name = _safe_cache_name(index, bundle["session"])
            expanded_tasks.append((
                bundle, board, sampling_strides,
                cache_dir / f"{name}_native_stride12_plus_7.json.gz", primary_records,
            ))
        expanded_results = _run_detection_jobs(_native_detection_job, expanded_tasks, workers)
        expanded_groups = [item[0] for item in expanded_results]
        expanded_audits = [
            dict(item[1], primary_pass=primary_audit, cache_reused=item[2])
            for item, primary_audit in zip(expanded_results, native_audits)
        ]
        native_groups = expanded_groups
        native_audits = expanded_audits
        native_enriched = pipeline.enrich_groups(native_groups, board, size)
    else:
        sampling_strides = (stride,)
    final_native_availability = _training_availability(
        bundles, native_groups, native_enriched, board, size
    )
    sampling_suffix = "_stride12_plus_7" if fallback_triggered else ""
    severe_cache_paths = [
        cache_dir / f"{_safe_cache_name(index, bundle['session'])}_severe{sampling_suffix}.json.gz"
        for index, bundle in enumerate(bundles)
    ]
    inverse_prior_camera = (Path(inverse_prior_camera).resolve()
                            if inverse_prior_camera is not None else None)
    if inverse_prior_camera is not None and lens != "severe":
        raise ValueError("--inverse-prior-camera requires --lens severe")
    serial = next(iter(serials), None) if len(serials) == 1 else None
    auto_prior_hit = False
    if inverse_prior_camera is None and auto_device_prior and lens == "severe":
        inverse_prior_camera = find_device_prior(device_prior_root, serial, size, board)
        auto_prior_hit = inverse_prior_camera is not None
        if auto_prior_hit:
            print(f"Step1: automatic same-device KB4 prior: {inverse_prior_camera}", flush=True)
    preliminary = (_external_inverse_priors(inverse_prior_camera, size, board, serials)
                   if inverse_prior_camera is not None else None)
    preliminary_source = (f"external inverse-projection prior: {inverse_prior_camera}"
                          if inverse_prior_camera is not None else None)
    if preliminary is None and lens == "severe":
        preliminary = pipeline.cached_assisted_priors(
            severe_cache_paths, bundles, board, sampling_strides
        )
        if preliminary is not None:
            preliminary_source = "validated complete inverse-projection cache signature"
    preliminary_audit = {}
    if preliminary is not None:
        print(f"Step1: using {preliminary_source}; native-only preliminary fit skipped", flush=True)
        for camera, fit in enumerate(preliminary):
            preliminary_audit[f"cam{camera}"] = {
                "source": preliminary_source,
                "intrinsics": fit["K"].tolist(),
                "distortion_coeffs": fit["D"].ravel().tolist(),
            }
    else:
        preliminary = []
        print("Step1: preliminary native-only KB4 fit", flush=True)
        for camera in (0, 1):
            groups = [pipeline.training_records(rows[camera]) for rows in native_enriched]
            selected, balance = pipeline.balance_groups(
                groups, maximum_total=MAX_MONO_VIEWS, minimum_total=20
            )
            fit, cleanup = pipeline.fit_mono_two_pass(selected, size)
            preliminary.append(fit)
            preliminary_audit[f"cam{camera}"] = {
                "balance": balance, "cleanup": cleanup, "training_rms_px": fit["rms"],
                "intrinsics": fit["K"].tolist(), "distortion_coeffs": fit["D"].ravel().tolist(),
            }

    if lens == "severe":
        print(
            "Step1: full-board-plane square rectification and native-pose-gated recovery",
            flush=True,
        )
        assisted_tasks = []
        for index, (bundle, native) in enumerate(zip(bundles, native_groups)):
            name = _safe_cache_name(index, bundle["session"])
            assisted_tasks.append((
                bundle, board, sampling_strides, severe_cache_paths[index], native, preliminary,
            ))
        assisted_results = _run_detection_jobs(_assisted_detection_job, assisted_tasks, workers)
        record_groups = [item[0] for item in assisted_results]
        detection_audits = [
            dict(item[1], native_pass=native_audit, cache_reused=item[2])
            for item, native_audit in zip(assisted_results, native_audits)
        ]
    else:
        record_groups = native_groups
        detection_audits = native_audits

    enriched = pipeline.enrich_groups(record_groups, board, size)
    fits = []
    mono_reports = []
    print("Step1: balanced joint KB4 fit and whole-view cleanup", flush=True)
    for camera in (0, 1):
        train_groups = [pipeline.training_records(rows[camera]) for rows in enriched]
        selected, balance = pipeline.balance_groups(
            train_groups, maximum_total=MAX_MONO_VIEWS, minimum_total=20
        )
        fit, cleanup = pipeline.fit_mono_two_pass(selected, size, preliminary[camera])
        fits.append(fit)
        mono_reports.append({
            "training_views": len(fit["records"]), "training_rms_px": fit["rms"],
            "solver": fit.get("solver", "unknown"),
            "optimizer_evaluations": fit.get("optimizer_evaluations"),
            "training_view_rms_px": method.stats(fit["view_rms_px"]),
            "training_outlier_limit_px": fit["outlier_limit_px"],
            "heldout_views": 0, "heldout_px": None,
            "group_balance": balance, "robust_cleanup": cleanup,
            "removed_views": cleanup["removed_views"],
        })

    pair_groups = pipeline.build_pair_groups(bundles, record_groups, board, size)
    train_pair_groups = [pipeline.training_records(rows) for rows in pair_groups]
    selected_pairs, pair_balance = pipeline.balance_groups(
        train_pair_groups, maximum_total=MAX_STEREO_PAIRS, minimum_total=12
    )
    print("Step1: fixed-intrinsic stereo fit and whole-pair cleanup", flush=True)
    stereo_params, stereo_train, stereo_cleanup = pipeline.fit_stereo_two_pass(selected_pairs, fits)

    heldout_pairs = [row for group in pair_groups for row in pipeline.heldout_records(group)]
    print("Step1: fixed reference-gate held-out evaluation", flush=True)
    accepted, gate_report = pipeline.build_evaluation_gate(heldout_pairs, preliminary)
    robust_evaluation = pipeline.evaluate(heldout_pairs, accepted, fits, stereo_params, size)
    metrics = robust_evaluation["metrics"]
    required = ("cam0_self", "cam1_self", "cam0_to_cam1", "cam1_to_cam0")
    if any(metric not in metrics or int(metrics[metric].get("n", 0)) < 64 for metric in required):
        raise ValueError("held-out evaluation has fewer than 64 corners for one or more metrics")
    mono_reports[0]["heldout_views"] = robust_evaluation["evaluated_pairs"]
    mono_reports[0]["heldout_px"] = metrics["cam0_self"]
    mono_reports[1]["heldout_views"] = robust_evaluation["evaluated_pairs"]
    mono_reports[1]["heldout_px"] = metrics["cam1_self"]

    rotation = cv2.Rodrigues(stereo_params[:3])[0]
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = stereo_params[3:6]
    check_matrix(transform, "T_cam1_cam0")
    chain = {}
    for camera, fit in enumerate(fits):
        intrinsic = fit["K"]
        chain[f"cam{camera}"] = {
            "camera_model": "pinhole", "distortion_model": "equidistant",
            "intrinsics": [float(intrinsic[0, 0]), float(intrinsic[1, 1]),
                           float(intrinsic[0, 2]), float(intrinsic[1, 2])],
            "distortion_coeffs": fit["D"].ravel().tolist(), "resolution": list(size),
            "rostopic": f"/cam{camera}/image_raw",
        }
    chain["cam0"]["T_cn_cnm1"] = np.eye(4).tolist()
    chain["cam1"]["T_cn_cnm1"] = transform.tolist()
    yaml_result = {
        "schema_version": 1, "device_serial": serial,
        "board": {**{key: board[key] for key in (
            "board_type", "rows", "cols", "tag_size", "tag_spacing", "tag_family", "tag_border_bits"
        )}, "flip_x": bool(board.get("flip_x", False))},
        "camera": chain,
        "stereo": {"T_cam1_cam0": transform.tolist(),
                   "T_cam0_cam1": np.linalg.inv(transform).tolist(),
                   "baseline_m": float(np.linalg.norm(transform[:3, 3]))},
    }
    cross = {
        "cam0_pose_to_cam1_px": metrics["cam0_to_cam1"],
        "cam1_pose_to_cam0_px": metrics["cam1_to_cam0"],
    }
    session_counts = Counter(row["session"] for row in stereo_train)
    evaluation = {
        "schema_version": 2,
        "method": "joint balanced KB4 stereo; native tags" +
                  (" plus full-board-plane inverse recovery" if lens == "severe" else ""),
        "sessions": [str(session) for session in sessions],
        "input_device_serials": sorted(serials),
        "mixed_device_serials_allowed": bool(allow_mixed_serials and len(serials) > 1),
        "session": str(sessions[0]),
        "input_sources": _input_summary(bundles), "image_size": list(size),
        "sample_stride": stride, "sample_strides_used": list(sampling_strides),
        "timestamp_pair_tolerance_ms": 2.0,
        "training_policy": {
            "joint_model": True,
            "group_balance": "equal recording-group contribution; deterministic one-sample remainder",
            "sampling": {
                "primary_stride": stride,
                "fallback_stride": FALLBACK_STRIDE,
                "fallback_rule": "supplement stride-7 frames when balanced native training capacity is below target",
                "fallback_triggered": fallback_triggered,
                "fallback_reasons": fallback_reasons,
                "primary_availability": primary_availability,
                "final_native_availability": final_native_availability,
            },
            "maximum_mono_views_total_per_camera": MAX_MONO_VIEWS,
            "maximum_stereo_pairs_total": MAX_STEREO_PAIRS,
            "mono_model": "pinhole + KB4 equidistant (four coefficients)",
            "mono_solver": "block-sparse full-view bundle adjustment for large seeded fits",
            "inverse_projection_method": (
                "full-board plane to one padded 900x900 square canvas; raw-pixel refinement"
                if lens == "severe" else None
            ),
            "inverse_projection_prior": (str(inverse_prior_camera)
                                         if inverse_prior_camera is not None else "dataset preliminary fit/cache"),
            "native_only_preliminary_fit_skipped": inverse_prior_camera is not None,
            "tangential_parameters": False, "explicit_ippe_branch_selection": False,
            "outlier_cleanup": "first fit, remove whole outlier views/pairs, then refit once",
        },
        "compute": {
            "detection_processes_requested": workers,
            "detection_processes_used": min(workers, len(bundles)),
        },
        "device_prior_cache": {
            "enabled": bool(auto_device_prior),
            "root": str(Path(device_prior_root).resolve()),
            "device_serial": serial,
            "automatic_hit": auto_prior_hit,
            "source": str(inverse_prior_camera) if inverse_prior_camera is not None else None,
        },
        "board_layout_residuals": layout_scores,
        "detections": {bundle["label"]: audit for bundle, audit in zip(bundles, detection_audits)},
        "detection_cache": str(cache_dir.resolve()),
        "preliminary_native_only": preliminary_audit,
        "mono": {"cam0": mono_reports[0], "cam1": mono_reports[1]},
        "stereo": {
            "synchronized_pairs": sum(len(bundle["pairs"]) for bundle in bundles),
            "usable_pairs": sum(map(len, pair_groups)), "training_pairs": len(stereo_train),
            "training_pairs_by_session": dict(session_counts),
            "heldout_pairs": robust_evaluation["evaluated_pairs"],
            "group_balance": pair_balance, "training": stereo_cleanup,
            "removed_training_pairs": stereo_cleanup["removed_pairs"],
            "heldout_cross_projection": cross,
        },
        "heldout_evaluation": {
            "selection": "fixed reference intrinsics and poses; final-model error never removes observations",
            "pose_refinement": "local optimization initialized from the accepted reference pose",
            "gate": gate_report, **robust_evaluation,
        },
        "seconds": round(time.time() - started, 2),
    }
    write_yaml(out / "camera.yaml", yaml_result)
    (out / "camera_evaluation.json").write_text(
        json.dumps(evaluation, ensure_ascii=False, indent=2, default=pipeline.json_default) + "\n",
        encoding="utf-8",
    )
    validate_camera(out / "camera.yaml")
    registered_prior = register_device_prior(
        device_prior_root, out / "camera.yaml", out / "camera_evaluation.json"
    )
    if registered_prior is not None:
        print(f"Step1: registered same-device KB4 prior: {registered_prior}", flush=True)
    print(f"Step1 complete: {out}", flush=True)
    return out


def _load_config(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError("Step1 config root must be an object")
    return value


def _resolve_cli(args, parser):
    config = _load_config(args.config) if args.config else {}
    base = args.config.resolve().parent if args.config else Path.cwd()
    raw_sessions = args.session or config.get("sessions") or ([] if config.get("session") is None else [config["session"]])
    sessions = [Path(value) if Path(value).is_absolute() else base / value for value in raw_sessions]
    lens = args.lens or config.get("lens")
    output_value = args.output if args.output is not None else config.get("output")
    output = None if output_value is None else Path(output_value)
    if output is not None and not output.is_absolute():
        output = base / output
    inverse_prior_value = (args.inverse_prior_camera if args.inverse_prior_camera is not None
                           else config.get("inverse_prior_camera"))
    inverse_prior_camera = None if inverse_prior_value is None else Path(inverse_prior_value)
    if inverse_prior_camera is not None and not inverse_prior_camera.is_absolute():
        inverse_prior_camera = base / inverse_prior_camera
    prior_root_value = (args.device_prior_cache if args.device_prior_cache is not None
                        else config.get("device_prior_cache", DEFAULT_DEVICE_PRIOR_ROOT))
    device_prior_root = Path(prior_root_value)
    if not device_prior_root.is_absolute():
        device_prior_root = base / device_prior_root
    workers = int(args.workers if args.workers is not None
                  else config.get("workers", DEFAULT_WORKERS))
    auto_device_prior = not args.no_auto_device_prior and bool(
        config.get("auto_device_prior", True)
    )
    board_values = dict(config.get("board") or {})
    overrides = {
        "rows": args.tag_rows, "cols": args.tag_cols, "tag_size": args.tag_size,
        "tag_spacing": args.tag_spacing, "tag_border_bits": args.tag_border_bits,
        "tag_family": args.tag_family,
    }
    defaults = {"rows": 6, "cols": 6, "tag_spacing": .3, "tag_border_bits": 2, "tag_family": "t36h11"}
    for key, value in overrides.items():
        if value is not None:
            board_values[key] = value
        elif key not in board_values and key in defaults:
            board_values[key] = defaults[key]
    if args.flip_x:
        board_values["flip_x"] = True
    if not sessions:
        return None
    if not lens or board_values.get("tag_size") is None:
        parser.error("CLI/config input requires lens and measured board.tag_size")
    board = board_config.normalize(board_values)
    if "flip_x" in board_values:
        board["flip_x"] = bool(board_values["flip_x"])
    return (sessions, lens, board, output, inverse_prior_camera, workers,
            device_prior_root, auto_device_prior)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, action="append",
                        help="recording folder; repeat for multiple joint-training groups")
    parser.add_argument("--config", type=Path, help="JSON config containing sessions, output, lens and board")
    parser.add_argument("--lens", choices=("normal", "severe"))
    parser.add_argument("--tag-rows", type=int)
    parser.add_argument("--tag-cols", type=int)
    parser.add_argument("--tag-size", type=float)
    parser.add_argument("--tag-spacing", type=float)
    parser.add_argument("--tag-border-bits", type=int)
    parser.add_argument("--tag-family")
    parser.add_argument("--flip-x", action="store_true", help="board tag columns run right-to-left")
    parser.add_argument("--stride", type=int, choices=(FIXED_STRIDE,), default=FIXED_STRIDE,
                        help="primary production stride (must be 12; stride 7 supplements shortages)")
    parser.add_argument("--out", "--output", dest="output", type=Path,
                        help="final camera output directory")
    parser.add_argument("--identifier", help="device/data identifier used under result/")
    parser.add_argument("--inverse-prior-camera", type=Path,
                        help="existing KB4 camera.yaml used only for inverse Tag recovery and initialization")
    parser.add_argument("--workers", type=int, default=None,
                        help=f"parallel recording-group detection processes (default: {DEFAULT_WORKERS})")
    parser.add_argument("--device-prior-cache", type=Path,
                        help="device-keyed KB4 prior registry")
    parser.add_argument("--no-auto-device-prior", action="store_true",
                        help="disable automatic same-device KB4 prior lookup")
    parser.add_argument("--strict-frame-filter", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    try:
        values = _resolve_cli(args, parser)
        if values is None:
            gui_values = choose_gui()
            if gui_values is not None and args.output is not None:
                gui_values = (*gui_values[:3], args.output)
            values = None if gui_values is None else (
                *gui_values, args.inverse_prior_camera, args.workers or DEFAULT_WORKERS,
                args.device_prior_cache or DEFAULT_DEVICE_PRIOR_ROOT,
                not args.no_auto_device_prior,
            )
        if values:
            (sessions, lens, board, output, inverse_prior_camera, workers,
             device_prior_root, auto_device_prior) = values
            if output is None:
                output = result_directory("camera", identifier=args.identifier or default_identifier(sessions[0]))
            calibrate(sessions, lens, board, stride=args.stride, out=output,
                      inverse_prior_camera=inverse_prior_camera, workers=workers,
                      device_prior_root=device_prior_root,
                      auto_device_prior=auto_device_prior)
        return 0
    except Exception as exc:
        print(f"Step1 failed: {exc}", file=sys.stderr)
        if not args.session and not args.config:
            from tkinter import messagebox
            messagebox.showerror("Step1 failed", str(exc))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
