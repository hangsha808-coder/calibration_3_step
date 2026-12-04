"""Package a capture session into a ROS1 bag, without installing ROS.

Why this exists: Kalibr (and every ROS-based calibration stack) only reads
rosbags, never a folder of MP4s. ``make_euroc.py`` covers the EuRoC layout,
this covers the ROS1 bag layout that Kalibr's two commands expect::

    /cam0/image_raw ... /cam6/image_raw   sensor_msgs/Image, mono8
    /imu0                                 sensor_msgs/Imu

Parsing rules (channel prefix matching, timestamp unit sniffing, acc/gyro
merge) are imported from ``make_euroc`` on purpose: a session that exports to
EuRoC and to a bag must produce identical timings, otherwise camera and IMU
results cannot be compared.

Usage::

    python tools/make_rosbag.py --args spec.json

spec.json::

    {"session_dir": "...", "out_bag": ".../session.bag", "fps": 10,
     "max_frames": 0,
     "cameras": [{"camera_id": 0, "name": "rgb_left"}, ...]}

Prints one JSON line describing what was written.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# The tools live in sub-packages now (calib/ check/ kalibr/ live/ selftest/ setup/),
# but they still import each other by bare module name. _paths.install() puts every
# one of those folders on sys.path, so `import frame_times` keeps working from here.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _paths import install as _install_tool_dirs  # noqa: E402
_install_tool_dirs()

from make_euroc import (  # noqa: E402
    IMAGE_EXTS,
    VIDEO_EXTS,
    _align_to,
    _find,
    _is_number,
    _load_triplet,
    _merge_imu,
    _ns_column,
    _read_rows,
    _scale_from_header,
)


def _frame_times(session: Path, channel: str) -> list[int] | None:
    """Per-frame timestamps from ``<channel>.csv``, in decode order, as ns.

    The capture logs a row per frame (``frame_index,timestamp_ns,...``). Using
    these instead of a synthetic 10 fps grid keeps two things that matter for
    calibration: the real sub-millisecond offset between cameras, and dropped
    frames (one camera starting at index 45 means it missed the first 45). On a
    synthetic grid both are silently erased and Kalibr bakes the error into the
    extrinsics and the time shift.
    """
    path = next((p for p in _find(session, channel, {".csv"}) if p.stem == channel), None)
    if not path:
        return None
    header, rows = _read_rows(path)
    col = next((i for i, h in enumerate(header) if "timestamp" in h.strip().lower()), None)
    if col is None:
        return None
    scale = _scale_from_header(path) or 1.0
    start = 1 if any(not _is_number(c) for c in header[:2]) else 0
    out: list[int] = []
    for row in rows[start:]:
        try:
            out.append(int(float(row[col]) * scale))
        except (IndexError, ValueError):
            continue
    return out or None


def _header_factory(typestore):
    Header = typestore.types["std_msgs/msg/Header"]
    Time = typestore.types["builtin_interfaces/msg/Time"]

    def header(stamp_ns: int, frame_id: str):
        sec, nsec = divmod(int(stamp_ns), 1_000_000_000)
        kw = {"stamp": Time(sec=sec, nanosec=nsec), "frame_id": frame_id}
        if "seq" in Header.__dataclass_fields__:  # ROS1 keeps seq on the wire
            kw["seq"] = 0
        return Header(**kw)

    return header


def _gray_steps(files: list[Path], fps: float, max_frames: int, t0_ns: int,
                skip_frames: int = 0, duration_s: float = 0.0,
                times: list[int] | None = None):
    """Yield (timestamp_ns, grayscale uint8 image) for one channel.

    ``skip_frames`` / ``duration_s`` trim the source while decoding, so a
    2-minute slice of a 10-minute take never touches the other 8 minutes.
    Without this the bag is written in full and only trimmed by Kalibr's
    ``--bag-from-to``, which on 7x1360px streams means tens of gigabytes of
    throwaway data.

    ``times`` holds per-frame timestamps from the capture log, already shifted
    onto the common clock. It wins over the synthetic grid whenever it covers
    the frame index.
    """
    import cv2  # noqa: PLC0415

    step_ns = int(1e9 / max(fps, 0.01))
    limit_ns = int(duration_s * 1e9) if duration_s else 0
    emitted = 0

    def stamp(src_index: int) -> int:
        if times and 0 <= src_index < len(times):
            return times[src_index]
        return t0_ns + emitted * step_ns

    def exhausted(ts: int) -> bool:
        return bool(limit_ns) and ts - t0_ns >= limit_ns

    if files and files[0].suffix.lower() in IMAGE_EXTS:
        for src_index, src in enumerate(sorted(files, key=lambda p: p.name)):
            if src_index < skip_frames:
                continue
            ts = stamp(src_index)
            if exhausted(ts):
                return
            img = cv2.imread(str(src), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            yield ts, img
            emitted += 1
            if max_frames and emitted >= max_frames:
                return
        return

    for clip in files:
        cap = cv2.VideoCapture(str(clip))
        if not cap.isOpened():
            cap.release()
            continue
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        stride = max(1, int(round(src_fps / max(fps, 0.01))))
        skip = skip_frames or 0
        if skip:
            cap.set(cv2.CAP_PROP_POS_FRAMES, skip)
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            src_index = skip + idx
            if idx % stride == 0:
                ts = stamp(src_index)
                if exhausted(ts):
                    cap.release()
                    return
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                yield ts, gray
                emitted += 1
                if max_frames and emitted >= max_frames:
                    cap.release()
                    return
            idx += 1
        cap.release()


def build(spec: dict) -> dict:
    import numpy as np  # noqa: PLC0415
    from rosbags.rosbag1 import Writer  # noqa: PLC0415
    from rosbags.typesys import Stores, get_typestore  # noqa: PLC0415

    session = Path(spec["session_dir"])
    out_bag = Path(spec["out_bag"])
    if not session.is_dir():
        raise SystemExit(f"session_dir not found: {session}")
    out_bag.parent.mkdir(parents=True, exist_ok=True)

    fps = float(spec.get("fps", 10.0))
    max_frames = int(spec.get("max_frames", 0))
    start_s = float(spec.get("start_s", 0.0) or 0.0)
    duration_s = float(spec.get("duration_s", 0.0) or 0.0)

    t0_ns = int(1_700_000_000 * 1e9)
    for p in session.glob("*"):
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS:
            t0_ns = int(p.stat().st_mtime * 1e9)
            break
    win_lo = t0_ns + int(start_s * 1e9)

    # --- gather every source before writing ---------------------------------
    # Cameras and IMU must share ONE clock offset. Shifting each stream to the
    # window start independently would erase the very offsets the calibration
    # is supposed to measure.
    sources = []
    for cam in spec.get("cameras") or []:
        cid = int(cam["camera_id"])
        name = cam.get("name") or f"cam{cid}"
        files = _find(session, cam.get("channel") or name, IMAGE_EXTS | VIDEO_EXTS)
        sources.append({"cid": cid, "name": name, "files": files,
                        "times": _frame_times(session, cam.get("channel") or name) if files else None})

    acc_files = _find(session, "acc", {".csv", ".txt"}) or \
        _find(session, f"{spec.get('imu_channel', 'imu')}_acc", {".csv"})
    gyro_files = _find(session, "gyro", {".csv", ".txt"}) or \
        _find(session, f"{spec.get('imu_channel', 'imu')}_gyro", {".csv"})

    acc_raw, gyro_raw = [], []
    for f in acc_files:
        acc_raw.extend(_ns_column(_load_triplet(f), _scale_from_header(f)))
    for f in gyro_files:
        gyro_raw.extend(_ns_column(_load_triplet(f), _scale_from_header(f)))
    acc_raw.sort(key=lambda r: r[0])
    imu_rows = _merge_imu(acc_raw, gyro_raw) if acc_raw else []

    firsts = [s["times"][0] for s in sources if s["times"]]
    if imu_rows:
        firsts.append(imu_rows[0][0])
    anchor = min(firsts) if firsts else t0_ns
    shift = t0_ns - anchor

    typestore = get_typestore(Stores.ROS1_NOETIC)
    Image = typestore.types["sensor_msgs/msg/Image"]
    Imu = typestore.types["sensor_msgs/msg/Imu"]
    Vector3 = typestore.types["geometry_msgs/msg/Vector3"]
    Quaternion = typestore.types["geometry_msgs/msg/Quaternion"]
    header = _header_factory(typestore)

    result = {"bag": str(out_bag), "cameras": {}, "imu": None, "warnings": []}

    if any(s["times"] for s in sources):
        # report the real inter-camera offsets instead of hiding them; a large
        # delta means one camera started late and its stream is shorter
        result["camera_start_offset_ms"] = {
            s["name"]: round((s["times"][0] - anchor) / 1e6, 3)
            for s in sources if s["times"]}

    # reruns must overwrite; rosbags refuses to clobber an existing bag
    for stale in (out_bag, out_bag.with_suffix(".bag.active")):
        if stale.exists():
            stale.unlink()

    writer = Writer(out_bag)
    # Uncompressed mono8 image streams are huge (a 1360px frame is 1.8 MB, so
    # 2 minutes of 7 cameras at 10 fps exceeds 15 GB). LZ4 shrinks that 5-10x
    # and Kalibr decompresses transparently. Must be set before the bag opens,
    # i.e. before entering the context manager.
    comp = str(spec.get("compression", "lz4")).lower()
    order = ([comp] if comp != "none" else []) + (["bz2"] if comp == "lz4" else [])
    for name in order:
        try:
            writer.set_compression(getattr(Writer.CompressionFormat, name.upper()))
            break
        except Exception as exc:  # noqa: BLE001 - optional codec missing
            result["warnings"].append(f"compression {name} unavailable ({exc})")
    result["compression"] = writer.compression_format

    with writer:
        for src in sources:
            cid, name, files = src["cid"], src["name"], src["files"]
            topic = f"/cam{cid}/image_raw"
            if not files:
                result["warnings"].append(f"{name}: no source material, topic {topic} skipped")
                continue

            times = [int(t + shift) for t in src["times"]] if src["times"] else None
            skip_frames = 0
            if times:
                while skip_frames < len(times) and times[skip_frames] < win_lo:
                    skip_frames += 1
            elif start_s:
                src_fps = 30.0
                try:
                    import cv2  # noqa: PLC0415

                    cap = cv2.VideoCapture(str(files[0]))
                    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
                    cap.release()
                except Exception:  # noqa: BLE001
                    pass
                skip_frames = int(round(start_s * src_fps))

            conn = writer.add_connection(topic, Image.__msgtype__, typestore=typestore)
            count = 0
            for ts, img in _gray_steps(files, fps, max_frames, win_lo, skip_frames,
                                       duration_s, times):
                h, w = img.shape[:2]
                msg = Image(
                    header=header(ts, f"cam{cid}"),
                    height=h,
                    width=w,
                    encoding="mono8",
                    is_bigendian=0,
                    step=w,
                    data=img.reshape(-1),
                )
                writer.write(conn, ts, typestore.serialize_ros1(msg, Image.__msgtype__))
                count += 1

            result["cameras"][f"cam{cid}"] = {"channel": name, "topic": topic,
                                              "frames": count,
                                              "clock": "capture log" if times else "synthetic"}
            if count < 10:
                result["warnings"].append(f"{name}: only {count} frames, calibration "
                                          "will most likely not converge")

        if acc_files:
            rows = [(r[0] + shift, *r[1:]) for r in imu_rows]
            if start_s or duration_s:
                # keep half a second on each side: Kalibr interpolates the gyro
                # at every image timestamp, so the IMU must bracket the images
                lo = win_lo - int(0.5e9)
                hi = win_lo + int(duration_s * 1e9) + int(0.5e9) if duration_s else None
                rows = [r for r in rows if r[0] >= lo and (hi is None or r[0] <= hi)]

            conn = writer.add_connection("/imu0", Imu.__msgtype__, typestore=typestore)
            # covariance fields are float64[9] on the wire, a plain list is rejected
            zero_cov = np.zeros(9, dtype=np.float64)
            for ts, wx, wy, wz, ax, ay, az in rows:
                msg = Imu(
                    header=header(int(ts), "imu0"),
                    orientation=Quaternion(x=0.0, y=0.0, z=0.0, w=1.0),
                    orientation_covariance=zero_cov,
                    angular_velocity=Vector3(x=wx, y=wy, z=wz),
                    angular_velocity_covariance=zero_cov,
                    linear_acceleration=Vector3(x=ax, y=ay, z=az),
                    linear_acceleration_covariance=zero_cov,
                )
                writer.write(conn, int(ts), typestore.serialize_ros1(msg, Imu.__msgtype__))

            span = (rows[-1][0] - rows[0][0]) / 1e9 if len(rows) > 1 else 0.0
            result["imu"] = {"topic": "/imu0", "rows": len(rows),
                             "rate_hz": round(len(rows) / span, 1) if span > 0 else None,
                             "acc_files": [f.name for f in acc_files][:3],
                             "gyro_files": [f.name for f in gyro_files][:3]}
            if not gyro_files:
                result["warnings"].append("no gyroscope data: angular rates are zero, "
                                          "cam-imu calibration degenerates")
        else:
            result["warnings"].append("no acc/gyro data: only camera calibration is possible")

    result["size_mb"] = round(out_bag.stat().st_size / 1048576, 2) if out_bag.exists() else 0
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--args", required=True, help="path to the argument JSON")
    args = ap.parse_args(argv)
    spec = json.loads(Path(args.args).read_text(encoding="utf-8"))
    print(json.dumps(build(spec), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
