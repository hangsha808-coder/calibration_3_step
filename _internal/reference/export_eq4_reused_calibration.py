"""Publish the verified E_data_test ABC calibration for byte-identical eq_4 data."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import check_matrix, validate_camera, write_yaml  # noqa: E402


EQ4 = Path(r"C:\Work\E1\Data\eq_4\camera")
SOURCE = Path(r"C:\WorkData\frame\DataProcess\experiment\data\E_data_test")
SOURCE_RESULT = SOURCE / "result"
OUTPUT = EQ4 / "result"
TRAIN = ("session_20261120_174336", "session_20261120_175217", "session_20261120_180627")
TEST = "session_20261120_181524"
CAMERA_FILES = ("cam0_000.mp4", "cam1_000.mp4", "cam0.csv", "cam1.csv")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def csv_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def stats_payload(robust: dict, metric: str, rms: float) -> dict:
    key = {
        "cam0_self": "cam0_self",
        "cam1_self": "cam1_self",
        "cam0_to_cam1": "cam0_to_cam1",
        "cam1_to_cam0": "cam1_to_cam0",
    }[metric]
    return {
        "n": int(robust[f"{key}_corners"]),
        "mean": float(robust[f"{key}_mean_px"]),
        "rms": float(rms),
        "median": None,
        "p95": float(robust[f"{key}_p95_px"]),
        "max": None,
        "rms_source": "same ABC native+inverse parameter on D; 1380-pair robust-PnP evaluation",
    }


def build() -> Path:
    parameter_path = SOURCE_RESULT / "source_parameter_evaluation" / "parameters" / "parameter_ABC.json"
    parameter = json.loads(parameter_path.read_text(encoding="utf-8-sig"))
    if tuple(parameter["sources"]) != TRAIN:
        raise ValueError(f"unexpected ABC parameter sources: {parameter['sources']}")

    provenance_files = []
    for session in (*TRAIN, TEST):
        for name in CAMERA_FILES:
            eq4_file = EQ4 / session / name
            source_file = SOURCE / session / name
            if eq4_file.stat().st_size != source_file.stat().st_size:
                raise ValueError(f"size differs: {eq4_file} vs {source_file}")
            eq4_hash = sha256(eq4_file)
            source_hash = sha256(source_file)
            if eq4_hash != source_hash:
                raise ValueError(f"SHA-256 differs: {eq4_file} vs {source_file}")
            provenance_files.append({
                "session": session,
                "file": name,
                "eq4_path": str(eq4_file.resolve()),
                "source_path": str(source_file.resolve()),
                "bytes": eq4_file.stat().st_size,
                "sha256": eq4_hash,
                "identical": True,
            })

    fits = parameter["fits"]
    stereo = np.asarray(parameter["stereo_params"], float)
    transform = np.eye(4)
    transform[:3, :3] = cv2.Rodrigues(stereo[:3])[0]
    transform[:3, 3] = stereo[3:6]
    check_matrix(transform, "T_cam1_cam0")
    cameras = {}
    for camera, fit in enumerate(fits):
        intrinsic = np.asarray(fit["K"], float)
        cameras[f"cam{camera}"] = {
            "camera_model": "pinhole",
            "distortion_model": "equidistant",
            "intrinsics": [float(intrinsic[0, 0]), float(intrinsic[1, 1]),
                           float(intrinsic[0, 2]), float(intrinsic[1, 2])],
            "distortion_coeffs": np.asarray(fit["D"], float).ravel().tolist(),
            "resolution": [1920, 1280],
            "rostopic": f"/cam{camera}/image_raw",
        }
    cameras["cam0"]["T_cn_cnm1"] = np.eye(4).tolist()
    cameras["cam1"]["T_cn_cnm1"] = transform.tolist()
    camera_yaml = {
        "schema_version": 1,
        "device_serial": "E1-000000",
        "board": {
            "board_type": "apriltag", "rows": 6, "cols": 6,
            "tag_size": 0.088, "tag_spacing": 0.3,
            "tag_family": "t36h11", "tag_border_bits": 2, "flip_x": True,
        },
        "camera": cameras,
        "stereo": {
            "T_cam1_cam0": transform.tolist(),
            "T_cam0_cam1": np.linalg.inv(transform).tolist(),
            "baseline_m": float(np.linalg.norm(transform[:3, 3])),
        },
    }

    robust_rows = csv_rows(
        SOURCE_RESULT / "source_parameter_evaluation" / "robust_optical_axis_mean_p95" /
        "evaluation_summary.csv"
    )
    robust = next(row for row in robust_rows if row["model"] == "ABC" and row["evaluation"] == "D")
    rms_rows = csv_rows(
        SOURCE_RESULT / "native_inverse_training_comparison_stride6_robust_pnp" /
        "evaluation_summary.csv"
    )
    rms = next(row for row in rms_rows if row["variant"] == "native_plus_inverse")
    gate = json.loads((
        SOURCE_RESULT / "dynamic_stride_ippe_tangential_ablation" / "experiment_config.json"
    ).read_text(encoding="utf-8-sig"))["same_evaluation_gate_for_all_variants"]
    diagnostics = parameter["diagnostics"]
    cam0_metric = stats_payload(robust, "cam0_self", rms["cam0_self_rms_px"])
    cam1_metric = stats_payload(robust, "cam1_self", rms["cam1_self_rms_px"])
    forward_metric = stats_payload(robust, "cam0_to_cam1", rms["cam0_to_cam1_rms_px"])
    backward_metric = stats_payload(robust, "cam1_to_cam0", rms["cam1_to_cam0_rms_px"])
    stereo_diag = diagnostics["stereo"]
    retained_pairs = int(stereo_diag["selected_pairs"]) - len(stereo_diag["removed_pairs"])
    evaluation = {
        "schema_version": 2,
        "method": "verified E ABC stride6 KB4; native tags plus 5 px gated inverse recovery; reference-pose evaluation",
        "reuse": {
            "reason": "eq_4 camera A/B/C/D files are byte-identical to E_data_test",
            "parameter_source": str(parameter_path.resolve()),
            "hash_manifest": str((OUTPUT / "reuse_provenance.json").resolve()),
            "recomputed": False,
        },
        "sessions": [str((EQ4 / name).resolve()) for name in TRAIN],
        "session": str((EQ4 / TRAIN[0]).resolve()),
        "independent_evaluation_session": str((EQ4 / TEST).resolve()),
        "image_size": [1920, 1280],
        "sample_stride": 6,
        "timestamp_pair_tolerance_ms": 2.0,
        "training_policy": {
            "sources": list(TRAIN),
            "evaluation": TEST,
            "mono_model": "pinhole + KB4 equidistant (four coefficients)",
            "native_plus_inverse": True,
            "inverse_geometry_gate_px": 5.0,
            "reference_pose_local_refinement": True,
            "tangential_parameters": False,
            "explicit_ippe_branch_selection": False,
        },
        "mono": {
            "cam0": {
                "training_views": int(diagnostics["mono"]["cam0"]["selected_views"]),
                "training_rms_px": float(fits[0]["rms"]),
                "heldout_views": int(robust["evaluated_pairs"]),
                "heldout_px": cam0_metric,
                "removed_views": diagnostics["mono"]["cam0"]["removed_views"],
            },
            "cam1": {
                "training_views": int(diagnostics["mono"]["cam1"]["selected_views"]),
                "training_rms_px": float(fits[1]["rms"]),
                "heldout_views": int(robust["evaluated_pairs"]),
                "heldout_px": cam1_metric,
                "removed_views": diagnostics["mono"]["cam1"]["removed_views"],
            },
        },
        "stereo": {
            "synchronized_pairs": int(stereo_diag["input_pairs"]),
            "training_pairs": retained_pairs,
            "heldout_pairs": int(robust["evaluated_pairs"]),
            "training": {
                "rms_pixel_distance_both_cameras": float(stereo_diag["rms_pixel_distance_both_cameras"]),
                "solver": stereo_diag["solver"],
            },
            "removed_training_pairs": stereo_diag["removed_pairs"],
            "heldout_cross_projection": {
                "cam0_pose_to_cam1_px": forward_metric,
                "cam1_pose_to_cam0_px": backward_metric,
            },
        },
        "heldout_evaluation": {
            "gate": gate,
            "evaluated_pairs": int(robust["evaluated_pairs"]),
            "pose_refinement_failed_pairs": int(robust["model_pose_failed_pairs"]),
            "metrics": {
                "cam0_self": cam0_metric,
                "cam1_self": cam1_metric,
                "cam0_to_cam1": forward_metric,
                "cam1_to_cam0": backward_metric,
            },
            "mean_of_four_means_px": float(robust["mean_of_four_means_px"]),
            "mean_of_four_p95_px": float(robust["mean_of_four_p95_px"]),
            "mean_of_four_rms_px": float(rms["mean_four_rms_px"]),
        },
    }

    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_yaml(OUTPUT / "camera.yaml", camera_yaml)
    (OUTPUT / "camera_evaluation.json").write_text(
        json.dumps(evaluation, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    provenance = {
        "schema": "eq4-calibration-reuse/v1",
        "decision": "reuse verified ABC calibration because every camera input is byte-identical",
        "training_sessions": list(TRAIN),
        "independent_evaluation_session": TEST,
        "source_parameter": str(parameter_path.resolve()),
        "files": provenance_files,
    }
    (OUTPUT / "reuse_provenance.json").write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    evidence = OUTPUT / "evidence"
    evidence.mkdir(exist_ok=True)
    copies = {
        parameter_path: "parameter_ABC.json",
        SOURCE_RESULT / "source_parameter_evaluation" / "robust_optical_axis_mean_p95" /
            "evaluation_summary.csv": "evaluation_summary.csv",
        SOURCE_RESULT / "source_parameter_evaluation" / "robust_optical_axis_mean_p95" /
            "comparison" / "eval_D_mean.png": "D_radial_mean_10px.png",
        SOURCE_RESULT / "source_parameter_evaluation" / "robust_optical_axis_mean_p95" /
            "comparison" / "eval_D_p95.png": "D_radial_p95_10px.png",
        SOURCE_RESULT / "native_inverse_training_comparison_stride6_robust_pnp" /
            "evaluation_summary.csv": "native_inverse_evaluation_summary.csv",
        SOURCE_RESULT / "native_inverse_training_comparison_stride6_robust_pnp" /
            "metric_comparison.png": "native_inverse_metric_comparison.png",
    }
    for source, name in copies.items():
        shutil.copy2(source, evidence / name)
    validate_camera(OUTPUT / "camera.yaml")
    return OUTPUT


if __name__ == "__main__":
    print(build())
