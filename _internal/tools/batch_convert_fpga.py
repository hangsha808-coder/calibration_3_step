#!/usr/bin/env python3
"""Convert FPGA side-by-side TS recordings to the common stereo/IMU layout."""

from __future__ import annotations

import csv
import importlib.util
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg


ROOT = Path(__file__).resolve().parents[2]
SOURCE_ROOT = ROOT / "data" / "Datasets"
OUTPUT_ROOT = ROOT / "data" / "Datasets_decode"
DECODER_FILE = Path(__file__).resolve().with_name("fpga_barcode_decode_current(1).py")
G0 = 9.80665


def load_decoder():
    spec = importlib.util.spec_from_file_location("fpga_decoder_current", DECODER_FILE)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load decoder: {DECODER_FILE}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # This capture format is fixed by the current FPGA protocol.  Avoid requiring
    # a separate ffprobe executable; the bundled imageio binary contains ffmpeg.
    module._probe_dimensions = lambda *_args: (3840, 1176)
    return module


class U32Clock:
    def __init__(self):
        self.epoch = 0
        self.previous_raw = None

    def unwrap(self, raw: int) -> int:
        raw = int(raw) & 0xFFFFFFFF
        if self.previous_raw is not None and raw < self.previous_raw - 0x80000000:
            self.epoch += 1 << 32
        self.previous_raw = raw
        return self.epoch + raw


def decode_session(decoder, session: Path, sources: list[Path], ffmpeg: str):
    camera_clock = U32Clock()
    imu_clock = U32Clock()
    camera_rows = []
    imu_rows = []
    segment_counts = []
    last_imu_us = -1
    sequence = 0
    quality = {"frames": 0, "valid_imu_samples": 0, "duplicate_imu_samples": 0}

    for segment, source in enumerate(sources):
        count = 0
        print(f"[decode] {session.name} / {source.name}", flush=True)
        for luma in decoder.iter_video_barcode_luma(source, ffmpeg=ffmpeg):
            decoded = decoder.decode_frame(luma)
            frame = decoded["frame"]
            camera_us = camera_clock.unwrap(frame["exp_start_us_raw32"])
            camera_rows.append((len(camera_rows), segment, camera_us * 1000))
            for sample in decoded["imu"]:
                if not sample["valid"]:
                    continue
                imu_us = imu_clock.unwrap(sample["timestamp_us_raw32"])
                if imu_us <= last_imu_us:
                    quality["duplicate_imu_samples"] += 1
                    continue
                last_imu_us = imu_us
                acc = sample["acc_mg"]
                gyro = sample["gyro_dps"]
                imu_rows.append((
                    imu_us * 1000,
                    acc["x"] * G0 / 1000.0,
                    acc["y"] * G0 / 1000.0,
                    acc["z"] * G0 / 1000.0,
                    math.radians(gyro["x"]),
                    math.radians(gyro["y"]),
                    math.radians(gyro["z"]),
                    sequence,
                ))
                sequence += 1
            count += 1
        if count == 0:
            raise RuntimeError(f"no decodable frames: {source}")
        segment_counts.append(count)
        quality["frames"] += count
        print(f"  decoded {count} frames", flush=True)

    quality["valid_imu_samples"] = len(imu_rows)
    if any(b[2] <= a[2] for a, b in zip(camera_rows, camera_rows[1:])):
        raise RuntimeError(f"non-monotonic camera timestamps in {session}")
    if any(b[0] <= a[0] for a, b in zip(imu_rows, imu_rows[1:])):
        raise RuntimeError(f"non-monotonic IMU timestamps in {session}")
    return camera_rows, imu_rows, segment_counts, quality


def encode_segment(ffmpeg: str, source: Path, left: Path, right: Path):
    command = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
        "-f", "mpegts", "-probesize", "100M", "-analyzeduration", "30M",
        "-i", str(source),
        "-filter_complex",
        "[0:v:0]crop=1920:1080:0:0[left];[0:v:0]crop=1920:1080:1920:0[right]",
        "-map", "[left]", "-an", "-c:v", "h264_nvenc", "-preset", "p4",
        "-tune", "hq", "-rc", "vbr", "-cq", "20", "-b:v", "0",
        "-pix_fmt", "yuv420p", str(left),
        "-map", "[right]", "-an", "-c:v", "h264_nvenc", "-preset", "p4",
        "-tune", "hq", "-rc", "vbr", "-cq", "20", "-b:v", "0",
        "-pix_fmt", "yuv420p", str(right),
    ]
    completed = subprocess.run(command, text=True, capture_output=True)
    if completed.returncode:
        raise RuntimeError(f"video conversion failed for {source}: {completed.stderr[-1000:]}")


def write_outputs(session: Path, sources: list[Path], camera_rows, imu_rows, counts, quality, ffmpeg: str):
    output = OUTPUT_ROOT / session.name
    output.mkdir(parents=True, exist_ok=True)

    for index, source in enumerate(sources):
        left = output / f"cam0_{index:03d}.mp4"
        right = output / f"cam1_{index:03d}.mp4"
        if left.is_file() and right.is_file() and left.stat().st_size and right.stat().st_size:
            print(f"[video] reuse {left.name}, {right.name}", flush=True)
            continue
        print(f"[video] {session.name} / segment {index:03d}", flush=True)
        encode_segment(ffmpeg, source, left, right)

    for camera in (0, 1):
        with (output / f"cam{camera}.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("frame_index", "segment", "timestamp_ns"))
            writer.writerows(camera_rows)

    with (output / "imu_000.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        for row in imu_rows:
            writer.writerow(row[:7])

    manifest = {
        "schema": "fpga-stereo-imu-conversion/v1",
        "device": {"serial": "0000126102000088"},
        "source_session": str(session),
        "decoder": str(DECODER_FILE),
        "decoder_version": "4.2.1",
        "camera_timestamp": "FPGA exposure start, unwrapped uint32 microseconds converted to ns",
        "imu_timestamp": "FPGA sample time, unwrapped uint32 microseconds converted to ns",
        "imu_units": {"acceleration": "m/s^2", "angular_velocity": "rad/s"},
        "segments": [{"source": p.name, "frames": n} for p, n in zip(sources, counts)],
        "quality": quality,
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return output


def main() -> int:
    if not SOURCE_ROOT.is_dir():
        raise FileNotFoundError(SOURCE_ROOT)
    if not DECODER_FILE.is_file():
        raise FileNotFoundError(DECODER_FILE)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    decoder = load_decoder()
    sessions = sorted(p for p in SOURCE_ROOT.iterdir() if p.is_dir())
    if not sessions:
        raise RuntimeError("no recording folders found")
    results = []
    for session in sessions:
        sources = sorted(session.glob("*.ts"))
        if not sources:
            continue
        camera_rows, imu_rows, counts, quality = decode_session(decoder, session, sources, ffmpeg)
        results.append(str(write_outputs(
            session, sources, camera_rows, imu_rows, counts, quality, ffmpeg
        )))
    print(json.dumps({"converted": results}, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
