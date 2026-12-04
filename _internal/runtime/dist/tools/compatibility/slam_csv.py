"""Detect capture CSV schemas and normalize SLAM wire inputs without editing sources.

New camera CSV: timestamp_ns; legacy: frame_index,timestamp_ns.
IMU uses the calibration adapter's legacy #timestamp[ns] schema (SI units).
Generated frame indices are decoded row ordinals, never recovered device counters.
"""
import csv
import io
from pathlib import Path

from .imu_csv import clean_header, timestamp_ns, write_upload_file as write_imu


def camera_rows(source):
    with Path(source).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.reader(stream)
        header = [clean_header(v) for v in next(reader, [])]
        if header.count('timestamp_ns') != 1:
            raise ValueError(f'{source}: expected one timestamp_ns column')
        if header.count('frame_index') > 1:
            raise ValueError(f'{source}: duplicate frame_index')
        ti = header.index('timestamp_ns')
        fi = header.index('frame_index') if 'frame_index' in header else None
        previous_t = previous_i = None
        count = 0
        for line, row in enumerate(reader, 2):
            if not row or not any(v.strip() for v in row):
                continue
            try:
                t = timestamp_ns(row[ti])
                index = timestamp_ns(row[fi]) if fi is not None else count
                if previous_t is not None and (t <= previous_t or index <= previous_i):
                    raise ValueError('non-monotonic timestamp or frame index')
            except (ValueError, IndexError) as exc:
                raise ValueError(f'{source}: invalid camera row {line}: {exc}') from exc
            yield index, t
            previous_t, previous_i = t, index
            count += 1
        if count < 2:
            raise ValueError(f'{source}: fewer than two camera samples')


def write_upload_file(archive, source, arcname):
    """SLAM upload adapter; sensor conversion is shared with calibration."""
    source = Path(source)
    if source.suffix.lower() != '.csv' or not source.stem.lower().endswith('_camera'):
        return write_imu(archive, source, arcname)
    with archive.open(arcname, 'w', force_zip64=True) as member:
        with io.TextIOWrapper(member, encoding='utf-8', newline='') as stream:
            writer = csv.writer(stream, lineterminator='\n')
            writer.writerow(['frame_index', 'timestamp_ns'])
            writer.writerows(camera_rows(source))
