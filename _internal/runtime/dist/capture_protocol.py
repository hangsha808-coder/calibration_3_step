"""Versioned operator instructions and timestamp labels; labels are not coverage gates."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

PROTOCOL_FILE = Path(__file__).parent / 'tools/web/camera_protocol.json'
SIDECAR = 'capture_protocol.json'


def camera() -> dict:
    data = json.loads(PROTOCOL_FILE.read_text(encoding='utf-8'))
    data['sha256'] = hashlib.sha256(PROTOCOL_FILE.read_bytes()).hexdigest()
    return data


def relative() -> dict:
    path = PROTOCOL_FILE.with_name('relative_protocol.json')
    data = json.loads(path.read_text(encoding='utf-8'))
    data['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    return data


def imu() -> dict:
    path = PROTOCOL_FILE.with_name('imu_protocol.json')
    data = json.loads(path.read_text(encoding='utf-8'))
    data['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    data['segments'] = []
    for i, face in enumerate(data['faces']):
        for phase, offset, duration in [('settle', 0, 3), ('hold', 3, 22)]:
            settling = phase == 'settle'
            data['segments'].append({
                'id': f"{face['id']}_{phase}", 'start_s': i * 25 + offset,
                'end_s': i * 25 + offset + duration,
                'position': face['id'], 'depth': '',
                'motion': 'transition' if settling else 'static',
                'zh': face['zh'] + (' · 调整放稳' if settling else ' · 静止勿动'),
                'en': face['en'] + (': settle' if settling else ': hold still'),
                'say_zh': face['zh'] + ('，轻放稳住。' if settling else '，保持静止，不要动。'),
                'say_en': face['en'] + ('. Gently settle.' if settling else '. Keep still.'),
            })
    return data


def snapshot(started: str, host_ns: int, clock: dict | None = None,
             command_s: float = 0.0, kind: str = 'camera') -> dict:
    data = {'camera': camera, 'imu': imu, 'relative': relative}[kind]()
    data.update(started=started, host_start_ns=host_ns, labels_are='planned_instructions',
                physical_coverage_verified=False)
    clock = clock or {}
    if clock.get('ok'):
        data['timing'] = {
            'basis': 'device_clock_at_guidance_ready',
            'origin_ns': int(clock['uptime_s'] * 1e9) + host_ns - int(clock['host_mid_ns']),
            'uncertainty_s': float(clock.get('rtt_ms', 0)) / 2000 + .01,
            'capture_start_confirmation_s': command_s,
            'note': 'Planned host guidance clock mapped to device time; browser/audio delivery delay is unmeasured.',
        }
    else:
        data['timing'] = {'basis': 'shared_first_camera_timestamp', 'origin_ns': None,
                          'uncertainty_s': None,
                          'note': 'Approximate: startup delay is unknown; never reset each camera independently.'}
        if kind == 'imu':
            data['timing'] = {'basis': 'unavailable_device_clock', 'origin_ns': None,
                              'uncertainty_s': None,
                              'note': 'Planned host times are saved; actual IMU stability must be measured.'}
        elif kind == 'relative':
            data['timing'] = {'basis': 'shared_first_camera_timestamp', 'origin_ns': None,
                              'uncertainty_s': None,
                              'note': 'Approximate start; retain original camera and IMU timestamps.'}
    return data


def segment_at(protocol: dict, elapsed_s: float) -> dict | None:
    if not math.isfinite(elapsed_s):
        return None
    return next((s for s in protocol['segments'] if s['start_s'] <= elapsed_s < s['end_s']), None)


def label(protocol: dict, timestamp_s: float) -> dict:
    timing = protocol.get('timing') or {}
    origin = timing.get('origin_ns')
    if origin is None or not math.isfinite(timestamp_s):
        return {'segment_id': 'unassigned', 'elapsed_s': None, 'boundary_uncertain': True}
    elapsed = timestamp_s - origin / 1e9
    seg = segment_at(protocol, elapsed)
    uncertainty = timing.get('uncertainty_s')
    uncertain = uncertainty is None or any(abs(elapsed - b) <= uncertainty
        for s in protocol['segments'] for b in (s['start_s'], s['end_s']))
    return {'elapsed_s': elapsed, 'segment_id': seg['id'] if seg else 'outside_protocol',
            'position': seg['position'] if seg else '', 'depth': seg['depth'] if seg else '',
            'motion': seg['motion'] if seg else '', 'boundary_uncertain': uncertain}


def read(session: Path) -> dict | None:
    p = session / SIDECAR
    return json.loads(p.read_text(encoding='utf-8')) if p.is_file() else None


def write(session: Path, protocol: dict) -> Path:
    p = session / SIDECAR
    p.write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding='utf-8')
    return p


def index_session(session: Path, out: Path | None = None) -> dict:
    """Index original video frames by common device time, without rewriting video.

    Imports OpenCV/numpy only in the extraction worker, never the capture server.
    Missing timestamps remain unassigned; original frame indices are preserved.
    """
    protocol = read(session)
    if not protocol:
        return {'status': 'no_protocol', 'streams': {}}
    import cv2
    sys.path.insert(0, str(Path(__file__).parent / 'tools/check'))
    import frame_times
    out = out or session / 'capture_segments'
    out.mkdir(parents=True, exist_ok=True)
    streams = []
    for video in sorted(session.rglob('*')):
        if video.suffix.lower() not in {'.mp4', '.mkv', '.avi', '.mov'}:
            continue
        csv_path = video.with_suffix('.csv')
        cap = cv2.VideoCapture(str(video))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.isOpened() else 0
        cap.release()
        if n <= 0:
            continue
        parsed = frame_times.parse_csv(csv_path, exact=True) if csv_path.is_file() else {}
        times = [None] * n
        if parsed.get('ok'):
            times, _ = frame_times.place(parsed['rows'], n, parsed['index_col'], exact=True)
        channel = video.relative_to(session).with_suffix('').as_posix().replace('/', '__')
        streams.append((channel, video, times))
    timing = protocol['timing']
    if timing.get('origin_ns') is None:
        known = [t for _, _, ts in streams for t in ts if t is not None]
        if known:
            timing['origin_ns'] = min(known)
            write(session, protocol)
    summary = {'protocol_id': protocol['id'], 'protocol_sha256': protocol['sha256'],
               'timing': timing, 'labels_are': 'planned_instructions', 'streams': {}}
    fields = ['frame_index', 'timestamp_ns', 'elapsed_s', 'segment_id', 'position',
              'depth', 'motion', 'boundary_uncertain']
    for channel, video, times in streams:
        counts = {s['id']: 0 for s in protocol['segments']}
        with (out / (channel + '.csv')).open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fields)
            writer.writeheader()
            for i, stamp in enumerate(times):
                row = label(protocol, stamp / 1e9 if stamp is not None else float('nan'))
                counts[row['segment_id']] = counts.get(row['segment_id'], 0) + 1
                writer.writerow({'frame_index': i, 'timestamp_ns': stamp, **row})
        summary['streams'][channel] = {'video': str(video.relative_to(session)),
                                       'frames': len(times), 'segments': counts}
    (out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    return summary


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Index original camera frames by capture segment')
    ap.add_argument('--session', type=Path, required=True)
    ap.add_argument('--out', type=Path)
    args = ap.parse_args()
    print(json.dumps(index_session(args.session, args.out), ensure_ascii=False))
