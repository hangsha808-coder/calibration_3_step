"""Recorded target geometry shared by capture, local solving and upload."""
import json
import math
from datetime import datetime
from pathlib import Path

FAMILIES = {'t36h11': 'DICT_APRILTAG_36h11', 't25h9': 'DICT_APRILTAG_25h9',
            't16h5': 'DICT_APRILTAG_16h5', 't36h10': 'DICT_APRILTAG_36h10'}


def normalize(board):
    b = dict(board)
    required = ('rows', 'cols', 'tag_size', 'tag_spacing', 'tag_family', 'tag_border_bits')
    missing = [key for key in required if key not in b or b[key] is None]
    if missing:
        raise ValueError('saved board is incomplete; missing: ' + ', '.join(missing))
    kind = str(b.get('board_type') or 'apriltag').lower()
    if kind not in ('apriltag', 'aprilgrid'):
        raise ValueError('local/cloud camera calibration does not support recorded board_type=' + kind)
    b['board_type'] = 'apriltag'
    if any(float(b[key]) != int(b[key]) for key in ('rows', 'cols', 'tag_border_bits')):
        raise ValueError('board rows, columns and black border must be integers')
    b['rows'], b['cols'] = int(b['rows']), int(b['cols'])
    b['tag_size'], b['tag_spacing'] = float(b['tag_size']), float(b['tag_spacing'])
    b['tag_family'] = str(b.get('tag_family') or 't36h11').lower().replace('tag', 't')
    b['tag_border_bits'] = int(b['tag_border_bits'])
    if not (b['rows'] > 0 and b['cols'] > 0 and math.isfinite(b['tag_size']) and b['tag_size'] > 0
            and math.isfinite(b['tag_spacing']) and b['tag_spacing'] >= 0):
        raise ValueError('invalid recorded AprilGrid dimensions')
    if b['tag_family'] not in FAMILIES or b['tag_border_bits'] not in (1, 2):
        raise ValueError('unsupported AprilTag family or black border width')
    return b


def assert_same(recorded, submitted):
    a, b = normalize(recorded), normalize(submitted)
    for key in ('rows', 'cols', 'tag_family', 'tag_border_bits', 'tag_size', 'tag_spacing'):
        equal = math.isclose(a[key], b[key], abs_tol=1e-10, rel_tol=1e-10) if key in ('tag_size', 'tag_spacing') else a[key] == b[key]
        if not equal:
            raise ValueError('board mismatch for ' + key + ': saved=' + str(a[key]) + ', submitted=' + str(b[key]))


def resolve(session, fallback=None):
    """The recording's bundle metadata wins over current UI/default settings."""
    session = Path(session).resolve()
    for directory in (session, session.parent):
        for name in ('bundle.json', 'manifest.json'):
            path = directory / name
            if not path.is_file():
                continue
            data = json.loads(path.read_text(encoding='utf-8-sig'))
            if isinstance(data.get('board'), dict) and data['board']:
                board = normalize(data['board'])
                board['source_file'] = str(path)
                return board
    if fallback:
        return normalize(fallback)
    raise ValueError('recording has no saved board geometry')


def complete_recording(session, supplied=None):
    """Persist missing legacy fields from an explicitly supplied matching target.

    Complete recorded targets always win. Never replace a recorded measurement
    or infer a border width from a default. Preserve the original metadata.
    """
    session = Path(session).resolve()
    for directory in (session, session.parent):
        for name in ('bundle.json', 'manifest.json'):
            path = directory / name
            if not path.is_file():
                continue
            original = path.read_bytes()
            data = json.loads(original.decode('utf-8-sig'))
            recorded = data.get('board')
            if not isinstance(recorded, dict) or not recorded:
                continue
            keys = ('rows', 'cols', 'tag_size', 'tag_spacing', 'tag_family', 'tag_border_bits')
            missing = [key for key in keys if recorded.get(key) is None]
            if not missing:
                return resolve(session)
            if not supplied:
                return resolve(session)
            explicit = normalize(supplied)
            merged = normalize(dict(explicit, **{k: v for k, v in recorded.items() if v is not None}))
            assert_same(merged, explicit)
            stamp = datetime.now().strftime('%Y%m%dT%H%M%S.%f')
            backup = directory / 'calibration/history' / ('board-metadata-' + stamp) / path.name
            backup.parent.mkdir(parents=True, exist_ok=True)
            backup.write_bytes(original)
            # Only missing fields are added; source_file is derived by resolve.
            data['board'] = dict(recorded, **{key: explicit[key] for key in missing})
            data.setdefault('board_completions', []).append({
                'at': datetime.now().isoformat(timespec='seconds'), 'fields': missing,
                'source': 'calibration request target; existing recorded fields matched',
                'original_metadata': str(backup)})
            temporary = path.with_name(path.name + '.board.tmp')
            temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
            temporary.replace(path)
            return resolve(session)
    return resolve(session, supplied)
