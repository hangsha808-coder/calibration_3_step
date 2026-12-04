#!/usr/bin/env python3
"""Decode the current 3840x1176 FPGA IMU/barcode protocol."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path
from typing import Dict, Iterator, Optional, Sequence, Tuple

import numpy as np


DECODER_VERSION = "4.2.1"
# MPEG-TS 没有 MP4 那种容器级宽高，必须扫到 VPS/SPS。3840x1176 高码率
# 下默认 5MB/5s 经常扫不到第一帧 IDR，ffprobe 会成功但宽高为空。
_INPUT_PROBE_ARGS = ("-probesize", "100M", "-analyzeduration", "30M")
_TS_SUFFIXES = {".ts", ".m2ts", ".mts", ".mpegts"}
_VIDEO_SIZE_RE = re.compile(
    r"Video:\s*.*?(\d{2,5})x(\d{2,5})",
    re.IGNORECASE | re.DOTALL,
)
BARCODE_HEIGHT = 96
DATA_START_X = 8
DATA_END_X = 1032
FRAME_ID_START_X = 1032
FRAME_ID_END_X = 1288
ERROR_EXTENSION_START_X = 1288
ERROR_EXTENSION_END_X_V1 = 2568
ERROR_EXTENSION_END_X_V2 = 3592
ERROR_EXTENSION_END_X = ERROR_EXTENSION_END_X_V2
ERROR_EXTENSION_MAGIC_V1 = 0x45525231
ERROR_EXTENSION_MAGIC_V2 = 0x45525232
ERROR_EXTENSION_MAGIC = ERROR_EXTENSION_MAGIC_V2
TAG_DIAGNOSTIC_MAGIC = 0x54414733
TIMING_DIAGNOSTIC_MAGIC = 0x54494D33
STROBE_STATS_MAGIC = 0x53544333
FULL_SAMPLE_VALID_MASK = 0x7FF
PROTOCOL_MARKER = 0x2B

ACC_MG_PER_LSB = 1000.0 / 8192.0  # +/-4 g
GYRO_DPS_PER_LSB = 1000.0 / 32768.0  # +/-1000 dps


class BarcodeDecodeError(RuntimeError):
    """Raised when a frame does not contain a valid current-protocol barcode."""


def _creation_flags() -> int:
    return getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _u32_be(data: bytes) -> int:
    return int.from_bytes(data, byteorder="big", signed=False)


def _s16_be(data: bytes) -> int:
    return int.from_bytes(data, byteorder="big", signed=True)


def _s32_word(value: int) -> int:
    return value - (1 << 32) if value & 0x80000000 else value


def _cell_means(
    barcode: np.ndarray,
    *,
    row: int,
    start_x: int,
    bit_count: int,
) -> np.ndarray:
    cells = np.empty(bit_count, dtype=np.float64)
    y0 = row * 8
    for index in range(bit_count):
        x0 = start_x + index * 8
        cells[index] = float(barcode[y0 : y0 + 8, x0 : x0 + 8].mean())
    return cells


def _threshold_levels(values: np.ndarray) -> Tuple[float, float, float]:
    if values.size == 0:
        raise BarcodeDecodeError("条码没有可用于判决的单元格")
    low = float(np.percentile(values, 10.0))
    high = float(np.percentile(values, 90.0))
    if high <= low:
        low = float(values.min())
        high = float(values.max())
    for _ in range(12):
        threshold = (low + high) * 0.5
        low_values = values[values <= threshold]
        high_values = values[values > threshold]
        if low_values.size == 0 or high_values.size == 0:
            break
        next_low = float(low_values.mean())
        next_high = float(high_values.mean())
        if abs(next_low - low) < 0.01 and abs(next_high - high) < 0.01:
            low, high = next_low, next_high
            break
        low, high = next_low, next_high
    separation = high - low
    if separation < 8.0:
        raise BarcodeDecodeError(
            f"条码黑白电平间距不足：{separation:.2f}，无法可靠判决"
        )
    return low, high, (low + high) * 0.5


def _decode_payload(groups: np.ndarray, threshold: float) -> bytes:
    payload = bytearray()
    for group in range(12):
        bits = groups[group] > threshold
        for byte_index in range(16):
            value = 0
            for bit_index in range(8):
                if bool(bits[byte_index * 8 + bit_index]):
                    value |= 1 << bit_index
            payload.append(value)
    return bytes(payload)


def _decode_barcode_word(cells: np.ndarray, threshold: float) -> int:
    if cells.size != 32:
        raise ValueError("32-bit barcode word requires exactly 32 cells")
    value = 0
    for cell_index, cell in enumerate(cells):
        byte_index = cell_index // 8
        bit_in_byte = cell_index % 8
        decoded_bit = (3 - byte_index) * 8 + bit_in_byte
        if float(cell) > threshold:
            value |= 1 << decoded_bit
    return value


def _parse_payload(payload: bytes, frame_id: int) -> Dict[str, object]:
    if len(payload) != 192:
        raise BarcodeDecodeError(f"payload长度为{len(payload)}，期望192")
    if payload[13] != PROTOCOL_MARKER:
        raise BarcodeDecodeError(
            f"协议标识为0x{payload[13]:02X}，期望0x{PROTOCOL_MARKER:02X}"
        )

    status = payload[12]
    sample_mask = ((payload[14] & 0x07) << 8) | payload[15]
    exp_start = _u32_be(payload[0:4])
    exp_end = _u32_be(payload[4:8])
    sync_error = _s16_be(payload[10:12])
    flags = {
        "left_image_bad": bool(status & 0x01),
        "sync_error_valid": bool(status & 0x02),
        "imu_300hz_ready": bool(status & 0x04),
        "right_image_bad": bool(status & 0x08),
        "imu_invalid_sample_seen": bool(status & 0x10),
        "timestamp_overflow_seen": bool(status & 0x20),
        "packet_samples_ok": bool(status & 0x40),
        "frame_sync_qualified": bool(status & 0x80),
    }
    frame = {
        "frame_id": frame_id,
        "exp_start_us_raw32": exp_start,
        "exp_end_us_raw32": exp_end,
        "exposure_us": (exp_end - exp_start) & 0xFFFFFFFF,
        "imu_temp_raw": _s16_be(payload[8:10]),
        "sync_error_us": sync_error,
        "sync_within_50us": flags["sync_error_valid"] and abs(sync_error) <= 50,
        "status_flags_raw": status,
        "status_flags": flags,
        "sample_valid_mask_raw": sample_mask,
        "protocol_version": payload[13] >> 4,
        "imu_group_count": payload[13] & 0x0F,
    }

    imu = []
    for group_index in range(11):
        offset = 16 + group_index * 16
        acc_raw = {
            "x": _s16_be(payload[offset + 4 : offset + 6]),
            "y": _s16_be(payload[offset + 6 : offset + 8]),
            "z": _s16_be(payload[offset + 8 : offset + 10]),
        }
        gyro_raw = {
            "x": _s16_be(payload[offset + 10 : offset + 12]),
            "y": _s16_be(payload[offset + 12 : offset + 14]),
            "z": _s16_be(payload[offset + 14 : offset + 16]),
        }
        imu.append(
            {
                "valid": bool(sample_mask & (1 << group_index)),
                "timestamp_us_raw32": _u32_be(payload[offset : offset + 4]),
                "acc_raw": acc_raw,
                "gyro_raw": gyro_raw,
                "acc_mg": {
                    axis: value * ACC_MG_PER_LSB for axis, value in acc_raw.items()
                },
                "gyro_dps": {
                    axis: value * GYRO_DPS_PER_LSB
                    for axis, value in gyro_raw.items()
                },
            }
        )
    return {"frame": frame, "imu": imu}


def decode_frame(luma: np.ndarray) -> Dict[str, object]:
    """Decode one full-frame or bottom-barcode luma array."""
    image = np.asarray(luma)
    if image.ndim != 2:
        raise BarcodeDecodeError("输入帧必须是二维亮度数组")
    if image.shape[0] < BARCODE_HEIGHT or image.shape[1] < FRAME_ID_END_X:
        raise BarcodeDecodeError(
            f"输入尺寸{image.shape[1]}x{image.shape[0]}不足以容纳条码"
        )
    barcode = image[-BARCODE_HEIGHT:, :]

    payload_groups = np.vstack(
        [
            _cell_means(barcode, row=row, start_x=DATA_START_X, bit_count=128)
            for row in range(12)
        ]
    )
    frame_id_cells = _cell_means(
        barcode, row=0, start_x=FRAME_ID_START_X, bit_count=32
    )
    threshold_inputs = [payload_groups.reshape(-1), frame_id_cells]

    extension_cells: Optional[np.ndarray] = None
    diagnostic_rows: Dict[int, np.ndarray] = {}
    if barcode.shape[1] >= ERROR_EXTENSION_END_X_V1:
        extension_bit_count = (
            288 if barcode.shape[1] >= ERROR_EXTENSION_END_X_V2 else 160
        )
        extension_cells = _cell_means(
            barcode,
            row=0,
            start_x=ERROR_EXTENSION_START_X,
            bit_count=extension_bit_count,
        )
        threshold_inputs.append(extension_cells)
        if barcode.shape[1] >= ERROR_EXTENSION_END_X_V2:
            for row in (1, 2, 3):
                diagnostic_rows[row] = _cell_means(
                    barcode,
                    row=row,
                    start_x=ERROR_EXTENSION_START_X,
                    bit_count=288,
                )
                threshold_inputs.append(diagnostic_rows[row])

    all_cells = np.concatenate(threshold_inputs)
    low, high, threshold = _threshold_levels(all_cells)
    payload = _decode_payload(payload_groups, threshold)
    frame_id = _decode_barcode_word(frame_id_cells, threshold)
    decoded = _parse_payload(payload, frame_id)

    counters: Dict[str, object] = {"supported": False}
    if extension_cells is not None:
        words = [
            _decode_barcode_word(extension_cells[index * 32 : (index + 1) * 32], threshold)
            for index in range(len(extension_cells) // 32)
        ]
        if words[0] == ERROR_EXTENSION_MAGIC_V1:
            counters = {
                "supported": True,
                "format_version": 1,
                "magic": words[0],
                "left_sensor_error_total": words[1],
                "right_sensor_error_total": words[2],
                "left_rx_error_total": words[1],
                "right_rx_error_total": words[2],
                "left_output_error_total": words[3],
                "right_output_error_total": words[4],
            }
        elif words[0] == ERROR_EXTENSION_MAGIC_V2 and len(words) >= 9:
            rx_detail = words[6]
            output_detail = words[8]
            counters = {
                "supported": True,
                "format_version": 2,
                "magic": words[0],
                "left_sensor_error_total": words[1],
                "right_sensor_error_total": words[2],
                "left_rx_error_total": words[1],
                "right_rx_error_total": words[2],
                "left_output_error_total": words[3],
                "right_output_error_total": words[4],
                "last_rx_error_frame_id": words[5],
                "last_rx_error_detail": rx_detail,
                "last_rx_left_code": rx_detail & 0xFF,
                "last_rx_right_code": (rx_detail >> 8) & 0xFF,
                "last_rx_error_flags": (rx_detail >> 16) & 0xFF,
                "last_output_error_frame_id": words[7],
                "last_output_error_detail": output_detail,
                "last_output_error_reason": output_detail & 0xFF,
            }
            tag_words = [
                _decode_barcode_word(
                    diagnostic_rows[1][index * 32 : (index + 1) * 32],
                    threshold,
                )
                for index in range(9)
            ]
            timing_words = [
                _decode_barcode_word(
                    diagnostic_rows[2][index * 32 : (index + 1) * 32],
                    threshold,
                )
                for index in range(9)
            ]
            stats_words = [
                _decode_barcode_word(
                    diagnostic_rows[3][index * 32 : (index + 1) * 32],
                    threshold,
                )
                for index in range(9)
            ]
            if tag_words[0] == TAG_DIAGNOSTIC_MAGIC:
                counters.update(
                    {
                        "tag_diagnostic_supported": True,
                        "tag_mismatch_count": tag_words[1],
                        "tag_attempt": tag_words[2],
                        "tag_left_start": tag_words[3],
                        "tag_right_start": tag_words[4],
                        "tag_left_strobe": tag_words[5],
                        "tag_right_strobe": tag_words[6],
                        "tag_left_delta": _s32_word(tag_words[7]),
                        "tag_right_delta": _s32_word(tag_words[8]),
                    }
                )
            if (timing_words[0] == TIMING_DIAGNOSTIC_MAGIC and
                    stats_words[0] == STROBE_STATS_MAGIC):
                left_anomaly = stats_words[7]
                right_anomaly = stats_words[8]
                counters.update(
                    {
                        "strobe_timing_supported": True,
                        "strobe_timing_frame_id": timing_words[1],
                        "left_trigger_to_rise_cycles": timing_words[2],
                        "right_trigger_to_rise_cycles": timing_words[3],
                        "left_exposure_cycles": timing_words[4],
                        "right_exposure_cycles": timing_words[5],
                        "strobe_rise_skew_cycles": _s32_word(timing_words[6]),
                        "strobe_fall_skew_cycles": _s32_word(timing_words[7]),
                        "strobe_timing_status": timing_words[8],
                        "strobe_timing_valid": bool(timing_words[8] & 0x01),
                        "left_strobe_period_cycles": stats_words[1],
                        "right_strobe_period_cycles": stats_words[2],
                        "left_strobe_rise_count": stats_words[3],
                        "right_strobe_rise_count": stats_words[4],
                        "left_strobe_fall_count": stats_words[5],
                        "right_strobe_fall_count": stats_words[6],
                        "left_strobe_missing_count": (left_anomaly >> 16) & 0xFFFF,
                        "left_strobe_extra_count": left_anomaly & 0xFFFF,
                        "right_strobe_missing_count": (right_anomaly >> 16) & 0xFFFF,
                        "right_strobe_extra_count": right_anomaly & 0xFFFF,
                    }
                )
    decoded["frame"]["error_counters"] = counters
    decoded["decode_quality"] = {
        "zero_level": low,
        "one_level": high,
        "level_separation": high - low,
        "threshold": threshold,
    }
    return decoded


def _run_media_tool(command: Sequence[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        list(command),
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=_creation_flags(),
    )


def _input_format_args(video: Path) -> Tuple[str, ...]:
    if video.suffix.lower() in _TS_SUFFIXES:
        return ("-f", "mpegts")
    return ()


def _parse_positive_pair(*values: object) -> Optional[Tuple[int, int]]:
    numbers: list[int] = []
    for value in values:
        try:
            number = int(str(value).strip())
        except (TypeError, ValueError):
            continue
        if number > 0:
            numbers.append(number)
    if len(numbers) >= 2:
        return numbers[0], numbers[1]
    return None


def _parse_dimension_text(text: str) -> Optional[Tuple[int, int]]:
    for raw_line in text.replace("\r", "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if "x" in line:
            parsed = _parse_positive_pair(*line.split("x", 1))
            if parsed:
                return parsed
        if "," in line:
            parsed = _parse_positive_pair(*line.split(","))
            if parsed:
                return parsed
    return None


def _probe_stream_dimensions(video: Path, ffprobe: str) -> Optional[Tuple[int, int]]:
    completed = _run_media_tool(
        [
            ffprobe,
            "-v",
            "error",
            *_INPUT_PROBE_ARGS,
            *_input_format_args(video),
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,coded_width,coded_height",
            "-of",
            "csv=p=0",
            str(video),
        ]
    )
    if completed.returncode:
        return None
    return _parse_dimension_text(completed.stdout)


def _probe_frame_dimensions(video: Path, ffprobe: str) -> Optional[Tuple[int, int]]:
    completed = _run_media_tool(
        [
            ffprobe,
            "-v",
            "error",
            *_INPUT_PROBE_ARGS,
            *_input_format_args(video),
            "-select_streams",
            "v:0",
            "-read_intervals",
            "%+#3",
            "-show_entries",
            "frame=width,height",
            "-of",
            "csv=s=x:p=0",
            str(video),
        ]
    )
    if completed.returncode:
        return None
    return _parse_dimension_text(completed.stdout)


def _probe_ffmpeg_banner(video: Path, ffmpeg: str) -> Optional[Tuple[int, int]]:
    completed = _run_media_tool(
        [
            ffmpeg,
            "-hide_banner",
            *_INPUT_PROBE_ARGS,
            *_input_format_args(video),
            "-i",
            str(video),
        ]
    )
    banner = f"{completed.stdout}\n{completed.stderr}"
    match = _VIDEO_SIZE_RE.search(banner)
    if not match:
        return None
    return _parse_positive_pair(match.group(1), match.group(2))


def _probe_dimensions(video: Path, ffprobe: str, ffmpeg: str) -> Tuple[int, int]:
    for probe in (
        lambda: _probe_stream_dimensions(video, ffprobe),
        lambda: _probe_frame_dimensions(video, ffprobe),
        lambda: _probe_ffmpeg_banner(video, ffmpeg),
    ):
        dimensions = probe()
        if dimensions:
            return dimensions
    raise RuntimeError("ffprobe没有返回有效视频尺寸")


def iter_video_barcode_luma(
    video: Path | str,
    *,
    ffmpeg: str = "ffmpeg",
    max_frames: Optional[int] = None,
) -> Iterator[np.ndarray]:
    """Yield the bottom 96 luma rows of each decoded video frame."""
    path = Path(video).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    ffmpeg_path = shutil.which(ffmpeg) or ffmpeg
    ffprobe_name = "ffprobe.exe" if Path(ffmpeg_path).suffix.lower() == ".exe" else "ffprobe"
    sibling_probe = Path(ffmpeg_path).with_name(ffprobe_name)
    ffprobe_path = str(sibling_probe) if sibling_probe.is_file() else (
        shutil.which("ffprobe") or "ffprobe"
    )
    width, height = _probe_dimensions(path, ffprobe_path, ffmpeg_path)
    if height < BARCODE_HEIGHT:
        raise RuntimeError(f"视频高度{height}不足，至少需要{BARCODE_HEIGHT}")

    command = [
        ffmpeg_path,
        "-v",
        "error",
        *_INPUT_PROBE_ARGS,
        *_input_format_args(path),
        "-fflags",
        "+genpts",
        "-i",
        str(path),
        "-vf",
        f"crop=iw:{BARCODE_HEIGHT}:0:ih-{BARCODE_HEIGHT},format=gray",
    ]
    if max_frames is not None:
        command.extend(["-frames:v", str(max_frames)])
    command.extend(
        ["-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    )

    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=_creation_flags(),
    )
    assert process.stdout is not None
    frame_bytes = width * BARCODE_HEIGHT
    try:
        while True:
            raw = process.stdout.read(frame_bytes)
            if not raw:
                break
            if len(raw) != frame_bytes:
                raise RuntimeError("FFmpeg输出了不完整的视频帧")
            yield np.frombuffer(raw, dtype=np.uint8).reshape(BARCODE_HEIGHT, width)
    finally:
        process.stdout.close()
        if process.poll() is None:
            process.terminate()
        process.wait(timeout=5)
