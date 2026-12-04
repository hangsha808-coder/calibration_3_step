"""Normalize capture media through an explicitly configured vendor converter."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import tempfile
import shutil
import sys

TEMP_ROOT = ((Path(sys.executable).resolve().parent / 'tools' / 'compatibility' / 'temp')
             if getattr(sys, 'frozen', False) else Path(__file__).resolve().parent / 'temp')


def cleanup(result):
    """Remove staged originals only after the entire take passes validation."""
    for name in result.get('source_files', []):
        Path(name).unlink(missing_ok=True)
    for name in result.get('staged_originals', []):
        path = Path(name).resolve()
        path.relative_to(TEMP_ROOT.resolve())
        path.unlink(missing_ok=True)
        try:
            path.parent.rmdir()
        except OSError:
            pass
    result['raw_preserved'] = False
    result['temporary_cleaned'] = True


def prepare(folder, cfg=None):
    folder = Path(folder)
    options = (cfg or {}).get('capture_format', {})
    command = options.get('nrc_converter_argv') or []
    sources = sorted(folder.glob('*.mp4.nrc')) + sorted(folder.glob('*.wav.nrc'))
    result = {'format': 'nrc' if sources else 'standard', 'ok': True,
              'converted': [], 'blockers': [], 'raw_preserved': True,
              'staged_originals': []}
    if not sources:
        return result
    # The original encrypted bytes are never renamed or overwritten.
    if not isinstance(command, list) or not command or not all(isinstance(x, str) for x in command):
        result.update(ok=False, blockers=[
            'NRC capture detected: vendor converter is required. Configure '
            'capture_format.nrc_converter_argv with {input} and {output}; '
            'raw files are preserved. Renaming .nrc is not conversion.'])
        return result
    if not all(any(token in arg for arg in command) for token in ('{input}', '{output}')):
        result.update(ok=False, blockers=['NRC converter must specify {input} and {output}.'])
        return result
    TEMP_ROOT.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=folder.name + '_', dir=TEMP_ROOT))
    for source in sources:
        destination = source.with_suffix('')
        receipt = folder / (source.name + '.conversion.json')
        temporary = None
        try:
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            if destination.exists() and receipt.exists():
                previous = json.loads(receipt.read_text(encoding='utf-8'))
                if (previous.get('source_sha256') == digest and
                        previous.get('output_sha256') == hashlib.sha256(destination.read_bytes()).hexdigest()):
                    staged = work / source.name
                    shutil.copy2(source, staged)
                    result['staged_originals'].append(str(staged))
                    result.setdefault('source_files', []).append(str(source.resolve()))
                    continue
            if destination.exists():
                raise ValueError('existing output has no matching conversion receipt; refusing overwrite')
            fd, name = tempfile.mkstemp(prefix='nrc_', suffix=destination.suffix, dir=work)
            os.close(fd)
            temporary = Path(name)
            argv = [arg.replace('{input}', str(source.resolve())).replace('{output}', str(temporary.resolve())) for arg in command]
            subprocess.run(argv, check=True, capture_output=True,
                           timeout=float(options.get('timeout_s', 600)),
                           creationflags=0x08000000 if os.name == 'nt' else 0)
            with temporary.open('rb') as stream:
                header = stream.read(12)
            if destination.suffix == '.mp4':
                from take_verify import mp4_info
                info = mp4_info(temporary)
                if info.get('error') or not info.get('moov') or info.get('truncated'):
                    raise ValueError('converter output is not a finalized MP4')
            elif header[:4] != b'RIFF' or header[8:12] != b'WAVE':
                raise ValueError('converter output is not WAV')
            output_digest = hashlib.sha256(temporary.read_bytes()).hexdigest()
            temporary.replace(destination)
            receipt.write_text(json.dumps({'source_sha256': digest, 'output_sha256': output_digest}, indent=2), encoding='utf-8')
            result['converted'].append(destination.name)
            staged = work / source.name
            shutil.copy2(source, staged)
            result['staged_originals'].append(str(staged))
            result.setdefault('source_files', []).append(str(source.resolve()))
        except Exception as exc:
            result['ok'] = False
            result['blockers'].append(f'{source.name}: NRC conversion failed ({type(exc).__name__}: {exc})')
            break
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    try:
        work.rmdir()
    except OSError:
        pass
    return result
