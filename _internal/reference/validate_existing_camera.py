"""Evaluate an existing KB4 stereo calibration on a Step1 fixed held-out set."""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import cv2
import numpy as np
import yaml

import step1_pipeline as pipeline
from common import validate_session


def _fit(block):
    fx, fy, cx, cy = map(float, block["intrinsics"])
    return {"K": np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], float),
            "D": np.asarray(block["distortion_coeffs"], float).reshape(4, 1)}


def run(reference, new_camera, new_evaluation, output):
    reference_path = Path(reference).resolve()
    reference = yaml.safe_load(reference_path.read_text(encoding="utf-8-sig"))
    new_camera = yaml.safe_load(Path(new_camera).read_text(encoding="utf-8-sig"))
    report = json.loads(Path(new_evaluation).read_text(encoding="utf-8-sig"))
    board = new_camera["board"]
    sessions = [Path(value) for value in report["sessions"]]
    strides = report["sample_strides_used"]
    bundles = []
    records = []
    cache_dir = Path(new_evaluation).parent / "detection_cache"
    for index, session in enumerate(sessions):
        info = validate_session(session, cameras=True, imu=False)
        manifest = pipeline.file_manifest(session, info)
        bundle = pipeline.make_bundle(f"S{index + 1:02d}", session, info, strides, manifest)
        suffix = "_stride12_plus_7" if len(strides) > 1 else ""
        cache = cache_dir / f"{index + 1:02d}_{session.name}_severe{suffix}.json.gz"
        with gzip.open(cache, "rt", encoding="utf-8") as stream:
            records.append(pipeline._deserialize_records(json.load(stream)["records"]))
        bundles.append(bundle)
    size = tuple(report["image_size"])
    pairs = [row for group in pipeline.build_pair_groups(bundles, records, board, size)
             for row in pipeline.heldout_records(group)]
    preliminary = []
    for camera in (0, 1):
        block = report["preliminary_native_only"][f"cam{camera}"]
        preliminary.append({"K": np.asarray(block["intrinsics"], float),
                            "D": np.asarray(block["distortion_coeffs"], float).reshape(4, 1)})
    accepted, gate = pipeline.build_evaluation_gate(pairs, preliminary)
    fits = [_fit(reference[f"cam{camera}"]) for camera in (0, 1)]
    transform = np.asarray(reference["cam1"]["T_cn_cnm1"], float)
    params = np.r_[cv2.Rodrigues(transform[:3, :3])[0].ravel(), transform[:3, 3]]
    evaluation = pipeline.evaluate(pairs, accepted, fits, params, size)
    result = {"schema_version": 1, "source": str(reference_path),
              "validation_dataset": report["sessions"], "board_used_for_validation": board,
              "note": "existing parameters evaluated on the exact new-Step1 held-out observations",
              "image_size": list(size), "gate": gate, "heldout_evaluation": evaluation}
    output = Path(output); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--new-camera", type=Path, required=True)
    parser.add_argument("--new-evaluation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(run(args.reference, args.new_camera, args.new_evaluation, args.output))


if __name__ == "__main__":
    main()
