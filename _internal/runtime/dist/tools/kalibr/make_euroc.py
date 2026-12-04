"""Export SOL capture artifacts into the EuRoC / ASL directory layout (mav0/...).

``mvis cam-imu`` only accepts ros1 / ros2 / euroc input, never raw video. With this
converter you can run camera-IMU joint calibration without installing ROS:

    <out_dir>/mav0/cam0/data/*.png + data.csv
    <out_dir>/mav0/imu0/data.csv

Note: timestamps are derived from each channel's own time column; when a file has no
time column they are synthesized at equal intervals from the frame order, in which case
the camera-IMU time offset (td) is only a relative hint, not an absolute value.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import sys
from pathlib import Path

# Tools live in sub-packages now; _paths.install() makes every one importable by
# bare module name, which is how they refer to each other.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _paths import install as _install_tool_dirs  # noqa: E402
_install_tool_dirs()
from compatibility.imu_csv import clean_header, samples

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}
VIDEO_EXTS = {".mp4", ".mkv", ".avi", ".mov"}


def _find(session: Path, prefix: str, exts: set[str]) -> list[Path]:
    if not session.exists():
        return []
    hit = [p for p in session.iterdir() if p.is_file()
           and p.suffix.lower() in exts and p.stem.startswith(prefix)]
    if hit:
        return sorted(hit)
    sub = session / prefix
    if sub.is_dir():
        return sorted(p for p in sub.rglob("*") if p.suffix.lower() in exts)
    return []


def _read_rows(path: Path) -> tuple[list[str], list[list[str]]]:
    with open(path, "r", encoding="utf-8", errors="replace", newline="") as fh:
        sample = fh.read(4096)
        fh.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t ")
        except csv.Error:
            dialect = csv.excel
        reader = csv.reader(fh, dialect)
        rows = [r for r in reader if r and any(c.strip() for c in r)]
    return (rows[0] if rows else []), rows


def _pick(header: list[str], candidates: tuple[str, ...], default: int | None) -> int | None:
    for i, name in enumerate(header):
        low = name.strip().lower().lstrip("#").strip()
        if any(c in low for c in candidates):
            return i
    return default


def _axis_pick(header: list[str], axis: str, default: int) -> int:
    """Column of one axis, matched as an *axis*, not as a substring.

    "y" as a plain substring matches "gyro_x" (the y is inside "gyro"), which
    silently loaded the x column twice and made every gyro/accel vector
    degenerate. Only suffixes ("_y", "[y]", "(y)"), whole names ("y", "wy",
    "ay") and standalone tokens count.
    """
    a = axis.lower()
    whole = {a, "w" + a, "a" + a, "g" + a}
    for i, name in enumerate(header[:1] if False else header):
        low = name.strip().lower().lstrip("#").strip()
        if low in whole:
            return i
        if low.endswith(("_" + a, "[" + a + "]", "(" + a + ")", " " + a)):
            return i
    for i, name in enumerate(header):
        toks = [t for t in re.split(r"[^a-z0-9]+", name.strip().lower()) if t]
        if a in toks:
            return i
    return default


def _is_number(text: str) -> bool:
    try:
        float(text)
        return True
    except Exception:  # noqa: BLE001
        return False


def _load_triplet(path: Path) -> list[tuple[float, float, float, float]]:
    """Read one (t, x, y, z) CSV, skipping a header automatically."""
    header, rows = _read_rows(path)
    if any(clean_header(h) in ('timestamp_ns', 'timestamp[ns]') for h in header):
        out = [(t, *(float(v) for v in values)) for t, values in samples(path)]
        out.sort(key=lambda r: r[0])
        return out
    start = 1 if any(not _is_number(c) for c in header[:2]) else 0
    ti = _pick(header, ("time", "stamp", "t", "sec"), 0) if start else 0
    xi = _axis_pick(header, "x", 1) if start else 1
    yi = _axis_pick(header, "y", 2) if start else 2
    zi = _axis_pick(header, "z", 3) if start else 3
    out = []
    for row in rows[start:]:
        try:
            out.append((float(row[ti]), float(row[xi]), float(row[yi]), float(row[zi])))
        except (IndexError, ValueError):
            continue
    out.sort(key=lambda r: r[0])
    return out


def _to_ns(values: list[float]) -> float:
    """Guess the time unit from the magnitude and normalize to nanoseconds.

    Only used as a fallback: magnitude is ambiguous. A device that logs its own
    uptime in nanoseconds reports values around 2.5e13 after 7 hours, which the
    magnitude test below reads as milliseconds -- a 10^6 error that silently
    destroys the IMU sample spacing. Prefer ``_scale_from_header``.
    """
    if not values:
        return 1e9
    top = max(abs(v) for v in values)
    if top > 1e17:      # already ns
        return 1.0
    if top > 1e14:      # us (1e14 us is around 1973)
        return 1e3
    if top > 1e11:      # ms
        return 1e6
    return 1e9          # seconds


_TIME_UNITS = {"ns": 1.0, "us": 1e3, "\u00b5s": 1e3, "ms": 1e6, "sec": 1e9, "s": 1e9}


def _scale_from_header(path: Path) -> float | None:
    """Read the time unit declared in a CSV header, e.g. ``#timestamp[ns]``.

    Returns the multiplier that converts the column to nanoseconds, or ``None``
    when the header says nothing usable.
    """
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            head = fh.readline()[:400].lower()
    except OSError:
        return None
    m = re.search(r"\[\s*(ns|us|\u00b5s|ms|sec|s)\s*\]", head)
    if not m:
        m = re.search(r"timestamp[_\s]?(ns|us|\u00b5s|ms|sec)\b", head)
    if not m:
        m = re.search(r"timestamp[^,;\s]*\s*[\s(\[]\s*(ns|us|\u00b5s|ms|sec)\b", head)
    return _TIME_UNITS[m.group(1)] if m else None


def _ns_column(rows: list[tuple[float, float, float, float]],
               scale: float | None = None) -> list[tuple[float, float, float, float]]:
    s = scale if scale else _to_ns([r[0] for r in rows])
    return [(r[0] if s == 1 else r[0] * s, r[1], r[2], r[3]) for r in rows]


# Wall-clock nanoseconds before this value mean the channel logged a relative
# clock (seconds since start) rather than an absolute timestamp.
EPOCH_FLOOR_NS = 1.5e18  # ~2017-07


def _align_to(rows, t0_ns: float, ref_ns: float | None = None):
    """Shift a relative clock onto the capture time base.

    Camera and IMU streams are only associable when they share an origin. If a
    channel's timestamps are relative (they start near 0) we rebase them onto
    ``ref_ns`` (default ``t0_ns``); absolute timestamps are left untouched.
    """
    if not rows or rows[0][0] >= EPOCH_FLOOR_NS:
        return rows
    target = t0_ns if ref_ns is None else ref_ns
    shift = target - rows[0][0]
    return [(r[0] + shift, *r[1:]) for r in rows]


def _merge_imu(acc: list, gyro: list) -> list[tuple[float, float, float, float, float, float, float]]:
    gyro = sorted(gyro, key=lambda r: r[0])
    if not gyro:
        return [(a[0], 0.0, 0.0, 0.0, a[1], a[2], a[3]) for a in acc]
    merged, j = [], 0
    for a in sorted(acc, key=lambda r: r[0]):
        while j + 1 < len(gyro) and abs(gyro[j + 1][0] - a[0]) <= abs(gyro[j][0] - a[0]):
            j += 1
        g = gyro[j]
        merged.append((a[0], g[1], g[2], g[3], a[1], a[2], a[3]))
    return merged


def _export_camera(files: list[Path], cam_dir: Path, fps: float, max_frames: int,
                   t0_ns: float) -> int:
    data_dir = cam_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    if files and files[0].suffix.lower() in IMAGE_EXTS:
        names = sorted(files, key=lambda p: p.name)
        step_ns = 1e9 / max(fps, 0.01)
        rows = []
        for i, src in enumerate(names[:max_frames] if max_frames else names):
            ts = t0_ns + int(i * step_ns)
            dst = data_dir / f"{ts}.png"
            dst.write_bytes(src.read_bytes())
            rows.append((ts, f"data/{dst.name}"))
        with open(cam_dir / "data.csv", "w", newline="", encoding="utf-8") as fh:
            fh.write("#timestamp [ns],filename\n")
            csv.writer(fh).writerows(rows)
        return len(rows)

    try:
        import cv2  # noqa: PLC0415
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"OpenCV missing, cannot decode video: {exc}") from exc

    step_ns = int(1e9 / max(fps, 0.01))
    rows = []
    index = 0
    for clip in files:
        cap = cv2.VideoCapture(str(clip))
        if not cap.isOpened():
            cap.release()
            continue
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        step = max(1, int(round(src_fps / max(fps, 0.01))))
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % step == 0:
                ts = t0_ns + index * step_ns
                name = f"{ts}.png"
                cv2.imwrite(str(data_dir / name), frame)
                rows.append((ts, f"data/{name}"))
                index += 1
                if max_frames and index >= max_frames:
                    break
            idx += 1
        cap.release()
        if max_frames and index >= max_frames:
            break

    with open(cam_dir / "data.csv", "w", newline="", encoding="utf-8") as fh:
        fh.write("#timestamp [ns],filename\n")
        csv.writer(fh).writerows(rows)
    return len(rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--args", required=True, help="path to the argument JSON")
    args = ap.parse_args(argv)
    spec = json.loads(Path(args.args).read_text(encoding="utf-8"))

    session = Path(spec["session_dir"])
    out = Path(spec["out_dir"])
    fps = float(spec.get("fps", 10.0))
    max_frames = int(spec.get("max_frames", 0))
    mav0 = out / "mav0"
    mav0.mkdir(parents=True, exist_ok=True)

    t0_ns = int(1_700_000_000 * 1e9)
    for p in session.glob("*"):
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS:
            t0_ns = int(p.stat().st_mtime * 1e9)
            break

    result = {"mav0": str(mav0), "cameras": {}, "imu": None, "warnings": []}
    for cam in spec.get("cameras") or []:
        name = cam.get("name") or f"cam{cam['camera_id']}"
        cam_dir = mav0 / f"cam{int(cam['camera_id'])}"
        files = _find(session, cam.get("channel") or name, IMAGE_EXTS | VIDEO_EXTS)
        if not files:
            result["warnings"].append(f"{name}: no source material found, skipped")
            continue
        count = _export_camera(files, cam_dir, fps, max_frames, t0_ns)
        result["cameras"][f"cam{cam['camera_id']}"] = {"channel": name, "frames": count,
                                                       "source": [f.name for f in files][:3]}
        if count < 10:
            result["warnings"].append(f"{name}: only {count} frames, calibration will most likely not converge")

    imu_channel = spec.get("imu_channel", "imu")
    acc_files = _find(session, "acc", {".csv", ".txt"}) or _find(session, f"{imu_channel}_acc", {".csv"})
    gyro_files = _find(session, "gyro", {".csv", ".txt"}) or _find(session, f"{imu_channel}_gyro", {".csv"})
    if acc_files:
        acc, gyro = [], []
        for f in acc_files:
            acc.extend(_load_triplet(f))
        for f in gyro_files:
            gyro.extend(_load_triplet(f))
        acc_ns = _align_to(_ns_column(acc, _scale_from_header(acc_files[0])), t0_ns)
        gyro_ns = _align_to(_ns_column(gyro, _scale_from_header(gyro_files[0]) if gyro_files else None),
                            t0_ns, ref_ns=acc_ns[0][0] if acc_ns else None)
        rows = _merge_imu(acc_ns, gyro_ns)
        imu_dir = mav0 / "imu0"
        imu_dir.mkdir(parents=True, exist_ok=True)
        with open(imu_dir / "data.csv", "w", newline="", encoding="utf-8") as fh:
            fh.write("#timestamp [ns],w_RS_S_x [rad s^-1],w_RS_S_y [rad s^-1],"
                     "w_RS_S_z [rad s^-1],a_RS_S_x [m s^-2],a_RS_S_y [m s^-2],"
                     "a_RS_S_z [m s^-2]\n")
            csv.writer(fh).writerows([(int(r[0]), *r[1:]) for r in rows])
        result["imu"] = {"rows": len(rows), "acc_files": [f.name for f in acc_files][:3],
                         "gyro_files": [f.name for f in gyro_files][:3],
                         "rate_hz": round(len(rows) / max(1.0, (rows[-1][0] - rows[0][0]) / 1e9), 1)
                         if len(rows) > 1 else None}
        if not gyro_files:
            result["warnings"].append("no gyroscope data: angular rates are written as 0, "
                                      "cam-imu degenerates and is unusable")
    else:
        result["warnings"].append("no acc/gyro data found, only camera calibration is possible")

    (out / "meta.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                   encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
