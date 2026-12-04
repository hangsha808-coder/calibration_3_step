"""Export model-independent Relative_pose AprilTag observations under local/."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import threading
import time

import cv2
import numpy as np

import calibrate_windows as cw
import board_config

CHANNELS = ('rgb_left_camera', 'rgb_right_camera')
SCHEMA = 1
BOARD_KEYS = ('board_type', 'rows', 'cols', 'tag_size', 'tag_spacing', 'tag_family', 'tag_border_bits')
_PRINT_LOCK = threading.Lock()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def emit(event):
    with _PRINT_LOCK:
        print(json.dumps(event, ensure_ascii=True, allow_nan=False), flush=True)


@contextmanager
def cache_lock(path):
    """OS releases the lock after a crash; no stale PID files to guess about."""
    with path.open('a+b') as handle:
        if path.stat().st_size == 0:
            handle.write(b'0')
            handle.flush()
        deadline = time.monotonic() + 1800
        while True:
            try:
                handle.seek(0)
                if os.name == 'nt':
                    import msvcrt
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError('another local corner extraction is still running')
                time.sleep(.25)
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == 'nt':
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _sources(bundle):
    take = bundle / 'Relative_pose'
    if not take.is_dir():
        raise ValueError('bundle has no Relative_pose take')
    sources = {}
    for channel in CHANNELS:
        video = next((take / (channel + ext) for ext in ('.mp4', '.avi', '.mov')
                      if (take / (channel + ext)).is_file()), None)
        csv = take / (channel + '.csv')
        if video is None or not csv.is_file():
            raise ValueError('missing Relative_pose video/timestamps: ' + channel)
        sources[channel] = {'video': video, 'timestamps': csv}
    return sources


def _identity(bundle, board, sources, max_fps):
    files = {channel: {kind: {'file': path.relative_to(bundle).as_posix(),
                              'bytes': path.stat().st_size, 'sha256': digest(path)}
                       for kind, path in pair.items()} for channel, pair in sources.items()}
    return {'schema_version': SCHEMA, 'take': 'Relative_pose', 'board': board,
            'sources': files, 'sampling': {'target_fps': max_fps, 'rule': 'frame_index % max(1, round(source_fps/target_fps)) == 0'},
            'detector': {'library': 'OpenCV aruco AprilTag + subpixel refinement',
                         'opencv_version': cv2.__version__,
                         'refinement': 'native-subpix-then-quality-subpix-v1',
                         'rejection_unit': 'whole-tag', 'upscale_detection': False,
                         'code_sha256': {p.name: digest(p) for p in
                            (Path(__file__), Path(cw.__file__), Path(cw.__file__).with_name('corner_refinement.py'), Path(cw.frame_times.__file__), Path(board_config.__file__))}}}


def _reusable(destination, fingerprint, identity):
    try:
        manifest = json.loads((destination / 'manifest.json').read_text(encoding='utf-8'))
        if manifest.get('fingerprint') != fingerprint or manifest.get('schema_version') != SCHEMA:
            return None
        if any(manifest.get(key) != value for key, value in identity.items()):
            return None
        if set(manifest['streams']) != set(CHANNELS):
            return None
        for stream in manifest['streams'].values():
            path = destination / stream['file']
            if path.parent != destination or path.stat().st_size != stream['bytes'] or digest(path) != stream['sha256']:
                return None
        return manifest
    except (OSError, KeyError, ValueError, TypeError):
        return None


def _extract_stream(channel, source, board, output, max_fps):
    started = time.monotonic()
    cap = cv2.VideoCapture(str(source['video']))
    if not cap.isOpened():
        raise ValueError('cannot decode ' + str(source['video']))
    try:
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if n <= 0 or not math.isfinite(fps) or fps <= 0 or min(width, height) <= 0:
            raise ValueError('invalid video metadata: ' + channel)
        parsed = cw.frame_times.parse_csv(source['timestamps'], exact=True)
        if not parsed['ok'] or parsed['bad_rows']:
            raise ValueError('invalid camera timestamps: ' + channel)
        stamps, placed = cw.frame_times.place(parsed['rows'], n, parsed['index_col'], exact=True)
        present = [stamp for stamp in stamps if stamp is not None]
        if not present or any(b <= a for a, b in zip(present, present[1:])):
            raise ValueError('camera timestamps must increase strictly: ' + channel)
        stride = max(1, int(round(fps / max_fps)))
        grid = cw.AprilGrid(board['rows'], board['cols'], board['tag_size'], board['tag_spacing'])
        detector = cw.make_detector(board['tag_border_bits'], board['tag_family'])
        filename = channel + '.jsonl.gz'
        index, sampled, detected, corners, missing, empty = 0, 0, 0, 0, 0, 0
        last_progress = 0.
        with gzip.open(output / filename, 'wt', encoding='utf-8', newline='\n') as handle:
            while True:
                ok, image = cap.read()
                if not ok:
                    break
                if index >= n:
                    raise ValueError('decoded frame count exceeds header: ' + channel)
                if image.shape[:2] != (height, width):
                    raise ValueError('decoded frame resolution changed: ' + channel)
                if index % stride == 0:
                    stamp = stamps[index]
                    tags = []
                    if stamp is not None:
                        _, points, ids = cw.detect_grid(image, grid, detector, need_pts=24)
                        points = points.reshape(-1, 4, 2)
                        if not np.isfinite(points).all() or len(set(ids)) != len(ids):
                            raise ValueError('invalid detector observations: ' + channel)
                        for tag_id, pixel in sorted(zip(ids, points), key=lambda item: item[0]):
                            tags.append({'id': int(tag_id), 'corners_px': pixel.tolist()})
                    status = 'missing_timestamp' if stamp is None else 'detected' if tags else 'no_tags'
                    entry = {'frame_index': index, 'timestamp_ns': stamp, 'status': status, 'tags': tags}
                    handle.write(json.dumps(entry, separators=(',', ':'), allow_nan=False) + '\n')
                    sampled += 1
                    detected += bool(tags)
                    corners += len(tags) * 4
                    missing += stamp is None
                    empty += status == 'no_tags'
                index += 1
                now = time.monotonic()
                if now - last_progress >= 2:
                    emit({'event': 'progress', 'camera': channel, 'decoded': index, 'total': n,
                          'detected_frames': detected, 'corners': corners})
                    last_progress = now
        if index != n:
            raise ValueError('video ended early: %s decoded %s of %s' % (channel, index, n))
        return {'file': filename, 'bytes': (output / filename).stat().st_size,
                'sha256': digest(output / filename), 'resolution': [width, height],
                'source_fps': fps, 'stride': stride, 'sampled_fps': fps / stride,
                'video_frames': index, 'sampled_frames': sampled, 'detected_frames': detected,
                'no_tag_frames': empty, 'missing_timestamp_frames': missing,
                'corner_observations': corners, 'timestamp_range_ns': [present[0], present[-1]],
                'timestamps_placed_by_order': int(np.count_nonzero(placed == 2)),
                'timestamps_placed_by_index': int(np.count_nonzero(placed == 1)),
                'seconds': round(time.monotonic() - started, 3)}
    finally:
        cap.release()


def extract(bundle, *, max_fps=20., force=False):
    bundle = Path(bundle).resolve()
    max_fps = float(max_fps)
    if not math.isfinite(max_fps) or max_fps <= 0:
        raise ValueError('target fps must be positive')
    board = {key: value for key, value in board_config.resolve(bundle).items() if key in BOARD_KEYS}
    sources = _sources(bundle)
    parent = bundle / 'calibration/local/corners'
    parent.mkdir(parents=True, exist_ok=True)
    destination = parent / 'Relative_pose'
    with cache_lock(parent / '.Relative_pose.lock'):
        identity = _identity(bundle, board, sources, max_fps)
        fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        cached = _reusable(destination, fingerprint, identity) if not force else None
        if cached:
            return {'ok': True, 'reused': True, 'manifest': str(destination / 'manifest.json'),
                    'streams': cached['streams']}
        started = time.monotonic()
        with tempfile.TemporaryDirectory(prefix='.Relative_pose-', dir=parent) as scratch:
            staging = Path(scratch) / 'output'
            staging.mkdir()
            # Each stream owns its detector and decoder; both models share the resulting pixels.
            with ThreadPoolExecutor(max_workers=2) as pool:
                tasks = {channel: pool.submit(_extract_stream, channel, sources[channel], board, staging, max_fps)
                         for channel in CHANNELS}
                streams = {channel: future.result() for channel, future in tasks.items()}
            if _identity(bundle, board, sources, max_fps) != identity:
                raise ValueError('recording changed while extracting corners; cache was not published')
            board_config.assert_same(board, board_config.resolve(bundle))
            manifest = dict(identity, fingerprint=fingerprint, bundle=bundle.name,
                            created_at=datetime.now().isoformat(timespec='seconds'),
                            seconds=round(time.monotonic() - started, 3), streams=streams,
                            shared_models=['omni-radtan', 'equidistant'],
                            coordinates={'image': 'original decoded pixels; u right, v down; no undistortion',
                                         'corner_index': ['canonical_top_left', 'canonical_top_right', 'canonical_bottom_right', 'canonical_bottom_left'],
                                         'timestamp': 'exact integer nanoseconds from recorded camera CSV; no epoch shift',
                                         'object_origin': 'center of tag 0; +X tag columns, +Y tag rows, Z=0',
                                         'tag_center_m': '[column*tag_size*(1+tag_spacing), row*tag_size*(1+tag_spacing), 0]'},
                            scope='2D detections only; no model-specific board pose or camera-IMU solution',
                            cloud_consumption='not connected; the current Kalibr entry still detects from images')
            (staging / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
            lines = ['# Relative_pose 本地角点', '', '两种相机模型共享原始二维角点；本文件不是 camera–IMU 求解结果。', '',
                     '板子：%s×%s，Tag %.2f mm，净间距 %.2f mm，%s，黑边 %s 格。' %
                     (board['rows'], board['cols'], board['tag_size']*1000,
                      board['tag_size']*board['tag_spacing']*1000, board['tag_family'], board['tag_border_bits']), '',
                     '| 相机 | 视频帧 | 检测采样帧 | 有 Tag 的帧 | 角点观测数 | 缺时间戳帧 |', '|---|---:|---:|---:|---:|---:|']
            for channel, stream in streams.items():
                lines.append('| %s | %s | %s | %s | %s | %s |' % (channel, stream['video_frames'], stream['sampled_frames'],
                             stream['detected_frames'], stream['corner_observations'], stream['missing_timestamp_frames']))
            lines += ['', 'manifest.json 记录板子、抽帧规则、检测器版本、源文件和输出哈希。',
                      '每个 jsonl.gz 解压后每行对应一帧：frame_index、timestamp_ns、status、tags。',
                      'tags 中每项含 id、corners_px；四角编号 0/1/2/3 为 Tag 编码朝向下的左上/右上/右下/左下，不是旋转后图像中的包围框顺序。',
                      '像素为原始分辨率，不去畸变；时间戳保留 CSV 整数纳秒，不做浮点转换或重新起算。',
                      '采样使用目标 %.3f Hz 和整数帧步长；实际采样率见 manifest 的 sampled_fps。' % max_fps,
                      '这份缓存覆盖视频采样帧；云端未来读取时仍需按 IMU 时间覆盖范围和求解窗口筛选。',
                      '无 Tag 和缺时间戳的采样帧也保留状态；检测完成不等于标定精度通过。',
                      '当前云端尚未接入此缓存读取，现有 Kalibr 仍从图像检测；此处不宣称已经加速云端。', '']
            (staging / 'README.md').write_text('\n'.join(lines), encoding='utf-8')
            if destination.exists():
                history = bundle / 'calibration/history' / ('corners-Relative_pose-' + datetime.now().strftime('%Y%m%dT%H%M%S.%f'))
                history.parent.mkdir(parents=True, exist_ok=True)
                destination.replace(history)
            else:
                history = None
            try:
                staging.replace(destination)
            except OSError:
                if history is not None and not destination.exists():
                    history.replace(destination)
                raise
        return {'ok': True, 'reused': False, 'manifest': str(destination / 'manifest.json'), 'streams': streams}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', required=True, type=Path)
    parser.add_argument('--fps', type=float, default=20.)
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
    cv2.setNumThreads(2)
    try:
        result = extract(args.bundle, max_fps=args.fps, force=args.force)
        emit(dict(event='complete', **result))
        return 0
    except Exception as exc:
        emit({'event': 'error', 'error': '%s: %s' % (type(exc).__name__, exc)})
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
