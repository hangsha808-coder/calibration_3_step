"""Device-keyed KB4 prior registry for the standalone calibration tools."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil

from common import read_yaml, validate_camera


DEFAULT_ROOT = Path(__file__).resolve().parent / "device_parameter_cache" / "kb4"
BOARD_FIELDS = (
    "board_type", "rows", "cols", "tag_size", "tag_spacing",
    "tag_family", "tag_border_bits", "flip_x",
)


def _normalized_board(board: dict) -> dict:
    return {field: board.get(field) for field in BOARD_FIELDS}


def cache_key(serial: str, resolution: tuple[int, int] | list[int], board: dict) -> str:
    payload = {
        "schema": "standalone-kb4-device-prior/v1",
        "serial": str(serial).strip(),
        "resolution": list(map(int, resolution)),
        "board": _normalized_board(board),
        "camera_model": "pinhole",
        "distortion_model": "equidistant",
    }
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:20]


def prior_path(root: Path, serial: str, resolution, board: dict) -> Path:
    safe_serial = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(serial).strip()) or "unknown"
    return Path(root).resolve() / safe_serial / cache_key(serial, resolution, board) / "camera.yaml"


def find_prior(root: Path, serial: str | None, resolution, board: dict) -> Path | None:
    if not serial:
        return None
    path = prior_path(root, serial, resolution, board)
    if not path.is_file():
        return None
    data = validate_camera(path)
    if data.get("device_serial") != serial:
        return None
    if _normalized_board(data.get("board") or {}) != _normalized_board(board):
        return None
    for camera in ("cam0", "cam1"):
        block = data["camera"][camera]
        if list(map(int, block["resolution"])) != list(map(int, resolution)):
            return None
        if block["camera_model"] != "pinhole" or block["distortion_model"] != "equidistant":
            return None
    return path


def register_prior(root: Path, camera_file: Path, evaluation_file: Path | None = None) -> Path | None:
    camera_file = Path(camera_file).resolve()
    data = validate_camera(camera_file)
    serial = data.get("device_serial")
    if not serial:
        return None
    resolution = data["camera"]["cam0"]["resolution"]
    board = data.get("board") or {}
    destination = prior_path(root, serial, resolution, board)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".yaml.tmp")
    shutil.copy2(camera_file, temporary)
    temporary.replace(destination)
    metadata = {
        "schema": "standalone-kb4-device-prior/v1",
        "registered_at": datetime.now(timezone.utc).isoformat(),
        "device_serial": serial,
        "resolution": list(map(int, resolution)),
        "board": _normalized_board(board),
        "source_camera": str(camera_file),
        "source_camera_sha256": hashlib.sha256(camera_file.read_bytes()).hexdigest(),
    }
    if evaluation_file is not None and Path(evaluation_file).is_file():
        evaluation_file = Path(evaluation_file).resolve()
        metadata["source_evaluation"] = str(evaluation_file)
        metadata["source_evaluation_sha256"] = hashlib.sha256(evaluation_file.read_bytes()).hexdigest()
    (destination.parent / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return destination

