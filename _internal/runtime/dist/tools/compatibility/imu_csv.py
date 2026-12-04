"""Capture IMU CSV compatibility; upload always uses the legacy wire schema."""
import csv
import io
import math
from decimal import Decimal, InvalidOperation
from pathlib import Path


def clean_header(value):
    return value.strip().lstrip('\ufeff').lstrip('#').strip().lower()


def layout(header):
    names = [clean_header(v) for v in header]
    times = [i for i, v in enumerate(names) if v in ('timestamp_ns', 'timestamp[ns]')]
    if len(times) != 1:
        raise ValueError('IMU CSV requires one timestamp_ns or timestamp[ns] column')
    for sensor in ('gyro', 'acc'):
        axes = [sensor + '_' + a for a in 'xyz']
        if all(names.count(a) == 1 for a in axes):
            return times[0], [names.index(a) for a in axes], axes
    raise ValueError('IMU CSV requires gyro_x/y/z or acc_x/y/z columns')


def timestamp_ns(value):
    try:
        number = Decimal(value.strip())
        if not number.is_finite() or number != number.to_integral_value():
            raise ValueError('timestamp must be integral nanoseconds')
        return int(number)
    except InvalidOperation as exc:
        raise ValueError('invalid IMU timestamp') from exc


def samples(path):
    """Yield exact integer time and original axis text, retaining capture order."""
    with Path(path).open('r', encoding='utf-8-sig', newline='') as stream:
        reader = csv.reader(stream)
        header = next(reader, [])
        ti, axes, _ = layout(header)
        for line, row in enumerate(reader, 2):
            if not row or not any(v.strip() for v in row):
                continue
            try:
                t = timestamp_ns(row[ti])
                values = tuple(row[i].strip() for i in axes)
                if not all(math.isfinite(float(v)) for v in values):
                    raise ValueError('nonfinite IMU axis')
            except (ValueError, IndexError) as exc:
                raise ValueError(f'{path}: invalid IMU row {line}: {exc}') from exc
            yield t, values


def write_upload_file(archive, source, arcname):
    """Normalize only sensor CSV members; never rewrite source recordings."""
    source = Path(source)
    if source.name.lower() not in ('gyro_head.csv', 'acc_head.csv'):
        archive.write(source, arcname)
        return
    with source.open('r', encoding='utf-8-sig', newline='') as stream:
        _, _, axes = layout(next(csv.reader(stream), []))
    with archive.open(arcname, 'w', force_zip64=True) as member:
        with io.TextIOWrapper(member, encoding='utf-8', newline='') as stream:
            writer = csv.writer(stream, lineterminator='\n')
            writer.writerow(['#timestamp[ns]', *axes])
            for t, values in samples(source):
                writer.writerow([t, *values])
