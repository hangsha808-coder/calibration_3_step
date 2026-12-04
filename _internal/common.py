"""SOL capture adapters and validation shared by the three launchers."""
from __future__ import annotations

import csv
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ROOT = PROJECT_ROOT / "_internal" / "runtime"
DIST = ROOT / "dist"
CALIB = DIST / "tools" / "calib"
KALIBR = DIST / "tools" / "kalibr"
for folder in (str(DIST), str(CALIB), str(KALIBR)):
    if folder not in sys.path:
        sys.path.insert(0, folder)

import board_config  # noqa: E402


def result_directory(stage: str, output=None, identifier: str | None = None) -> Path:
    if output is not None:
        return Path(output).resolve()
    if not identifier:
        raise ValueError("必须提供设备/数据唯一标识")
    from reporting import safe_identifier
    return PROJECT_ROOT / "result" / safe_identifier(identifier) / stage


def default_identifier(session: Path) -> str:
    return device_serial(Path(session)) or Path(session).name


def choose_result_directory(stage: str, session: Path, parent) -> Path | None:
    from tkinter import filedialog, simpledialog
    from reporting import safe_identifier
    identifier = simpledialog.askstring(
        "输出唯一标识", "设备/数据唯一标识：",
        initialvalue=default_identifier(session), parent=parent,
    )
    if identifier is None:
        return None
    identifier = safe_identifier(identifier)
    root = filedialog.askdirectory(
        title="选择结果根目录（默认 result）", parent=parent,
        initialdir=str(PROJECT_ROOT / "result"), mustexist=False,
    )
    if not root:
        return None
    return Path(root).resolve() / identifier / stage


def read_yaml(path: Path) -> dict:
    import yaml
    value = yaml.safe_load(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"{path}: YAML root must be a mapping")
    return value


def write_yaml(path: Path, value: dict) -> None:
    import yaml
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(value, sort_keys=False, allow_unicode=True), encoding="utf-8")


def check_matrix(value, label: str):
    import numpy as np
    m = np.asarray(value, dtype=float)
    if m.shape != (4, 4) or not np.isfinite(m).all() or not np.allclose(m[3], [0, 0, 0, 1], atol=1e-8):
        raise ValueError(f"{label}: invalid 4x4 homogeneous transform")
    r = m[:3, :3]
    if not np.allclose(r.T @ r, np.eye(3), atol=0.02) or np.linalg.det(r) < 0.98:
        raise ValueError(f"{label}: rotation is not orthogonal")
    return m


def validate_camera(path: Path) -> dict:
    import numpy as np
    data = read_yaml(path)
    board = board_config.normalize(data.get("board") or {})
    blocks = data.get("camera")
    if not isinstance(blocks, dict) or set(blocks) != {"cam0", "cam1"}:
        raise ValueError("camera YAML requires camera.cam0 and camera.cam1")
    sizes = []
    models = []
    for key in ("cam0", "cam1"):
        cam = blocks[key]
        model = (cam.get("camera_model"), cam.get("distortion_model"))
        if model not in (("pinhole", "equidistant"), ("pinhole", "radtan")):
            raise ValueError(f"{key}: unsupported camera/distortion model {model}")
        intr = np.asarray(cam.get("intrinsics"), float)
        dist = np.asarray(cam.get("distortion_coeffs"), float)
        size = cam.get("resolution")
        if intr.shape != (4,) or not np.isfinite(intr).all() or min(intr[:2]) <= 0:
            raise ValueError(f"{key}: invalid intrinsics")
        if dist.shape != ((4,) if model[1] == "equidistant" else (5,)) or not np.isfinite(dist).all():
            raise ValueError(f"{key}: invalid distortion coefficients")
        if not isinstance(size, list) or len(size) != 2 or any(int(v) <= 0 for v in size):
            raise ValueError(f"{key}: invalid resolution")
        sizes.append(tuple(map(int, size)))
        models.append(model)
    if models[0] != models[1]:
        raise ValueError("both cameras must use the same distortion model")
    check_matrix(blocks["cam1"].get("T_cn_cnm1"), "T_cam1_cam0")
    return data


def validate_imu(path: Path) -> dict:
    import numpy as np
    data = read_yaml(path)
    if int(data.get("schema_version") or 0) != 2:
        raise ValueError("IMU YAML must have schema_version: 2")
    gyro, accel = data.get("gyroscope") or {}, data.get("accelerometer") or {}
    gb, ab = np.asarray(gyro.get("bias_rad_s"), float), np.asarray(accel.get("bias_m_s2"), float)
    matrix = np.asarray(accel.get("correction_matrix"), float)
    if any(v.shape != (3,) or not np.isfinite(v).all() for v in (gb, ab)):
        raise ValueError("IMU biases must be finite 3-vectors")
    if accel.get("status") != "ok" or matrix.shape != (3, 3) or not np.isfinite(matrix).all() or np.linalg.det(matrix) <= 0:
        raise ValueError("IMU accelerometer correction was not solved")
    static = data.get("static") or {}
    if not static.get("has_static") or float(static.get("seconds") or 0) < 5:
        raise ValueError("IMU requires at least 5 s of qualified static data")
    return data


def video_info(path: Path) -> tuple[int, int, int]:
    import cv2
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"cannot decode {path}")
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if min(width, height, count) <= 0:
            raise ValueError(f"invalid video properties: {path}")
        return width, height, count
    finally:
        cap.release()


def camera_times(path: Path) -> list[int]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "timestamp_ns" not in reader.fieldnames:
            raise ValueError(f"{path}: timestamp_ns column missing")
        stamps = [int(row["timestamp_ns"]) for row in reader]
    if len(stamps) < 20 or any(b <= a for a, b in zip(stamps, stamps[1:])):
        raise ValueError(f"{path}: too few or nonmonotonic camera timestamps")
    # Newer E1 recordings can use device-boot-relative nanoseconds. Step1 only
    # needs a shared monotonic camera clock; absolute Unix time is not required.
    deltas = [b-a for a,b in zip(stamps,stamps[1:])]
    median_delta = sorted(deltas)[len(deltas)//2]
    if stamps[0] < 0 or not 100_000 <= median_delta <= 10_000_000_000:
        raise ValueError(f"{path}: camera timestamps are not plausible nanoseconds")
    return stamps


def raw_imu_files(session: Path) -> list[Path]:
    files = sorted(session.glob("imu_[0-9][0-9][0-9].csv"))
    if not files:
        raise ValueError(f"{session}: missing imu_NNN.csv")
    return files


def device_serial(session: Path) -> str | None:
    manifest=Path(session)/"manifest.json"
    if manifest.is_file():
        data=json.loads(manifest.read_text(encoding="utf-8-sig"))
        value=(data.get("device") or {}).get("serial")
        return str(value).strip() if value else None
    bundle=Path(session).parent/"bundle.json"
    if bundle.is_file():
        data=json.loads(bundle.read_text(encoding="utf-8-sig"))
        value=data.get("serial") or data.get("sn")
        return str(value).strip() if value else None
    return None


def validate_session(session: Path, cameras=True, imu=True) -> dict:
    session = Path(session)
    if not session.is_dir():
        raise ValueError(f"folder does not exist: {session}")
    result = {}
    if cameras:
        sol_rgb=all((session/name).is_file() for name in
                    ("rgb_left_camera.mp4","rgb_right_camera.mp4",
                     "rgb_left_camera.csv","rgb_right_camera.csv"))
        for index in (0, 1):
            if sol_rgb:
                channel="rgb_left_camera" if index==0 else "rgb_right_camera"
                files=[session/f"{channel}.mp4"]
                stamps=camera_times(session/f"{channel}.csv")
            else:
                files = sorted(session.glob(f"cam{index}_[0-9][0-9][0-9].mp4"))
                stamps = camera_times(session / f"cam{index}.csv")
            if not files:
                raise ValueError(f"missing cam{index}_NNN.mp4 or rgb_{'left' if index==0 else 'right'}_camera.mp4")
            infos = [video_info(p) for p in files]
            if len(set((w, h) for w, h, _ in infos)) != 1:
                raise ValueError(f"cam{index}: mixed video resolutions")
            count = sum(n for _, _, n in infos)
            if abs(count - len(stamps)) > max(2, int(count * .01)):
                raise ValueError(f"cam{index}: {count} video frames but {len(stamps)} timestamps")
            result[f"cam{index}"] = {"videos": files, "stamps": stamps, "size": infos[0][:2], "frames": count}
        if len(result["cam0"]["stamps"]) < 20 or len(result["cam1"]["stamps"]) < 20:
            raise ValueError("both cameras require timestamped frames")
    if imu:
        files = raw_imu_files(session)
        previous = 0
        first = None
        count = 0
        for file in files:
            with file.open(encoding="utf-8-sig", newline="") as handle:
                for row in csv.reader(handle):
                    if not row:
                        continue
                    try:
                        stamp = int(row[0])
                    except ValueError:
                        continue
                    if len(row) < 7 or stamp <= previous or not all(math.isfinite(float(x)) for x in row[1:7]):
                        raise ValueError(f"{file}: malformed or nonmonotonic IMU row")
                    if first is None:
                        first=stamp
                    previous = stamp
                    count += 1
        if count < 100:
            raise ValueError("IMU recording has fewer than 100 samples")
        result["imu"] = {"files": files, "samples": count, "first_ns": first,"last_ns":previous}
    if cameras and imu:
        start=max(result["cam0"]["stamps"][0],result["cam1"]["stamps"][0],result["imu"]["first_ns"])
        end=min(result["cam0"]["stamps"][-1],result["cam1"]["stamps"][-1],result["imu"]["last_ns"])
        if end-start<5_000_000_000:
            raise ValueError("camera and IMU timestamps overlap for less than 5 seconds")
    return result


def link_or_copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        target.unlink()
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def prepare_video(files: list[Path], target: Path) -> None:
    if len(files) == 1:
        link_or_copy(files[0], target)
        return
    ffmpeg = ffmpeg_executable()
    if not ffmpeg:
        raise RuntimeError("multi-segment video needs ffmpeg on PATH")
    target.parent.mkdir(parents=True, exist_ok=True)
    # concat demuxer with a text list can mis-handle Windows non-ASCII paths;
    # concat protocol is also unsuitable for MP4. Use the demuxer pipe instead.
    listing = "".join("file '" + p.resolve().as_posix().replace("'", "'\\''") + "'\n" for p in files)
    proc = subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0",
                           "-i", "pipe:0", "-c", "copy", str(target)], input=listing, text=True, capture_output=True)
    if proc.returncode:
        raise RuntimeError(f"ffmpeg concat failed: {proc.stderr[-500:]}")


def ffmpeg_executable() -> str | None:
    command = shutil.which("ffmpeg")
    if command:
        return command
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError,RuntimeError):
        return None


def prepare_camera(session: Path, folder: Path, info: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    frame_counts=[info[f"cam{i}"]["frames"] for i in (0,1)]
    minimum=min(min(info[f"cam{i}"]["frames"],len(info[f"cam{i}"]["stamps"])) for i in (0,1))
    if max(frame_counts)-minimum>max(3,int(minimum*.001)):
        raise ValueError(f"camera video/timestamp count difference is too large: {frame_counts}")
    for index in (0, 1):
        cam = info[f"cam{index}"]
        name = "rgb_left_camera" if index == 0 else "rgb_right_camera"
        target=folder / f"{name}.mp4"
        prepare_video(cam["videos"], target)
        if cam["frames"]>minimum:
            ffmpeg=ffmpeg_executable()
            if not ffmpeg:
                raise RuntimeError("unequal camera frame counts require ffmpeg for lossless tail trim")
            trimmed=folder / f"{name}.trim.mp4"
            proc=subprocess.run([ffmpeg,"-hide_banner","-loglevel","error","-y","-i",str(target),
                "-frames:v",str(minimum),"-c:v","copy",str(trimmed)],capture_output=True,text=True)
            if proc.returncode or video_info(trimmed)[2]!=minimum:
                raise RuntimeError(f"lossless tail trim failed for {name}: {proc.stderr[-300:]}")
            target.unlink()
            trimmed.replace(target)
        with (folder / f"{name}.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(("frame_index", "timestamp_ns"))
            writer.writerows((i, t) for i, t in enumerate(cam["stamps"][:minimum]))


def prepare_imu(folder: Path, info: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "gyro_head.csv").open("w", encoding="utf-8", newline="") as ghandle, \
         (folder / "acc_head.csv").open("w", encoding="utf-8", newline="") as ahandle:
        gyro, acc = csv.writer(ghandle), csv.writer(ahandle)
        gyro.writerow(("timestamp_ns", "gyro_x", "gyro_y", "gyro_z"))
        acc.writerow(("timestamp_ns", "acc_x", "acc_y", "acc_z"))
        for path in info["imu"]["files"]:
            with path.open(encoding="utf-8-sig", newline="") as handle:
                for row in csv.reader(handle):
                    if not row:
                        continue
                    try:
                        int(row[0])
                    except ValueError:
                        continue
                    gyro.writerow((row[0], row[4], row[5], row[6]))
                    acc.writerow((row[0], row[1], row[2], row[3]))
