"""Prepare eq_4 camera/IMU motion data without modifying the raw recording.

The eq_4 cam0 timestamp table contains seven adjacent frames that were assigned
the same capture timestamp after a capture stall.  Keep both video frames and
move the first timestamp in each equal pair back by one nominal frame period.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import validate_session  # noqa: E402


SOURCE = Path(r"C:\Work\E1\Data\eq_4\relative_pose\session_19700101_000026")
OUTPUT = Path(r"C:\Work\E1\Data\eq_4\relative_pose\result\sanitized_session")
EXPECTED_EQUAL_PAIRS = 7


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def hardlink_or_copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if target.stat().st_size == source.stat().st_size:
            return
        raise FileExistsError(f"refusing to replace existing file: {target}")
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def patch_cam0(source: Path, target: Path) -> list[dict]:
    with source.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fieldnames = reader.fieldnames
        rows = list(reader)
    if not fieldnames or "timestamp_ns" not in fieldnames:
        raise ValueError("cam0.csv is missing timestamp_ns")

    stamps = np.asarray([int(row["timestamp_ns"]) for row in rows], dtype=np.int64)
    positive = np.diff(stamps)
    nominal_ns = int(np.median(positive[positive > 0]))
    equal_second_rows = (np.flatnonzero(positive == 0) + 1).tolist()
    if len(equal_second_rows) != EXPECTED_EQUAL_PAIRS:
        raise ValueError(
            f"expected {EXPECTED_EQUAL_PAIRS} equal timestamp pairs, found {len(equal_second_rows)}"
        )
    if np.any(positive < 0):
        raise ValueError("cam0.csv also contains a backward timestamp jump")

    changes = []
    for second_row in equal_second_rows:
        first_row = second_row - 1
        old_stamp = int(rows[first_row]["timestamp_ns"])
        previous_stamp = int(rows[first_row - 1]["timestamp_ns"])
        replacement = old_stamp - nominal_ns
        if replacement <= previous_stamp:
            replacement = previous_stamp + max(1, (old_stamp - previous_stamp) // 2)
        rows[first_row]["timestamp_ns"] = str(replacement)
        changes.append({
            "frame_index": int(rows[first_row]["frame_index"]),
            "old_timestamp_ns": old_stamp,
            "new_timestamp_ns": replacement,
            "following_frame_index": int(rows[second_row]["frame_index"]),
            "following_timestamp_ns": int(rows[second_row]["timestamp_ns"]),
        })

    patched = np.asarray([int(row["timestamp_ns"]) for row in rows], dtype=np.int64)
    if np.any(np.diff(patched) <= 0):
        raise ValueError("patched timestamps are not strictly increasing")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return changes


def main() -> int:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    changes = patch_cam0(SOURCE / "cam0.csv", OUTPUT / "cam0.csv")
    for name in ("cam0_000.mp4", "cam1_000.mp4", "cam1.csv", "imu_000.csv", "manifest.json"):
        hardlink_or_copy(SOURCE / name, OUTPUT / name)

    info = validate_session(OUTPUT, cameras=True, imu=True)
    provenance = {
        "schema": "eq4-relative-pose-timestamp-repair/v1",
        "source": str(SOURCE.resolve()),
        "output": str(OUTPUT.resolve()),
        "reason": "seven adjacent cam0 frames shared timestamps after capture stalls",
        "policy": "move the first timestamp in each equal pair back by one median positive frame interval",
        "raw_cam0_csv_sha256": digest(SOURCE / "cam0.csv"),
        "patched_cam0_csv_sha256": digest(OUTPUT / "cam0.csv"),
        "changes": changes,
        "validated": True,
        "validated_counts": {
            "cam0_frames": info["cam0"]["frames"],
            "cam0_timestamps": len(info["cam0"]["stamps"]),
            "cam1_frames": info["cam1"]["frames"],
            "cam1_timestamps": len(info["cam1"]["stamps"]),
            "imu_samples": info["imu"]["samples"],
        },
    }
    (OUTPUT / "timestamp_repair.json").write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(OUTPUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
