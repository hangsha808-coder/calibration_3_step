"""Check — and if needed repair — a pulled take before it is calibrated.

    python tools/verify_take.py input/20261103_141726
    python tools/verify_take.py input/*/                    # every take
    python tools/verify_take.py input/20261103_141726 --repair
    python tools/verify_take.py input/20261103_141726 --json

Why this exists
---------------
The capture app writes the mp4 index (``moov``) only after the recording stops.
A pull that runs a moment too early gives you files that are 95 % there: the
frame data is present, the index is not. cv2 then answers "moov atom not found"
- from the outside that reads as "the video is broken", with nothing that says
which file, which channel, or whether the phone still has a good copy. That is
what this tool answers.

``--repair`` re-pulls only the files whose size does not match the device's own
``stat`` and then checks again. It needs the phone still connected and the
session still on it; if the session was deleted, the take has to be re-recorded.

Exit code: 0 when every take is usable, 1 otherwise.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]        # repo root: app.py, config.json, dist/
# The tools live in sub-packages now (calib/ check/ kalibr/ live/ selftest/ setup/),
# but they still import each other by bare module name. _paths.install() puts every
# one of those folders on sys.path, so `import take_verify` keeps working from here.
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # tools/
from _paths import install as _install_tool_dirs  # noqa: E402
_install_tool_dirs()

import take_verify  # noqa: E402


def _cfg():
    import device_link
    path = ROOT / "config.json"
    cfg = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    cfg.setdefault("source_dir", str(ROOT / "input"))
    return cfg


def remote_sizes(cfg, name: str) -> tuple[str | None, dict]:
    """Find this take on the device by folder name and stat its files."""
    try:
        import device_link
    except Exception:  # noqa: BLE001
        return None, {}
    res = device_link.list_sessions(cfg)
    for s in res.get("sessions") or []:
        if s.get("name") == name:
            return s.get("path"), device_link.remote_file_sizes(cfg, s["path"])
    return None, {}


def repair(cfg, folder: Path, sizes: dict) -> int:
    """Pull the files that are missing or short; returns how many were re-pulled."""
    import device_link
    remote, _ = remote_sizes(cfg, folder.name)
    if not remote:
        print(f"  ! {folder.name} is not on the device any more - cannot repair")
        return 0
    want = sizes or device_link.remote_file_sizes(cfg, remote)
    short = [n for n, w in want.items()
             if not (folder / n).is_file() or (folder / n).stat().st_size != w]
    if not short:
        print("  sizes already match the device; nothing to re-pull")
        return 0
    print(f"  re-pulling {len(short)} file(s): {', '.join(short)}")
    errs = device_link._pull_missing(cfg, remote, short, folder)
    for e in errs:
        print("  !", e)
    return len(short) - len(errs)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("folders", nargs="+", help="take folder(s) to check")
    ap.add_argument("--json", action="store_true", help="machine readable output")
    ap.add_argument("--repair", action="store_true",
                    help="re-pull files that are short, then check again")
    ap.add_argument("--device", action="store_true",
                    help="compare sizes against the device (implies a connection)")
    ap.add_argument("--strict", action="store_true",
                    help="treat warnings (missing csv, count drift) as failures")
    args = ap.parse_args(argv)

    cfg = _cfg() if (args.repair or args.device) else None
    bad = 0
    reports = []
    targets: list[Path] = []
    for pattern in args.folders:
        hits = sorted(glob.glob(pattern)) if any(c in pattern for c in "*?[") else [pattern]
        targets.extend(Path(h) for h in hits)
    for folder in targets:
        if not folder.is_dir():
            print(f"skip (not a folder): {folder}")
            continue
        sizes = {}
        if cfg:
            remote, sizes = remote_sizes(cfg, folder.name)
            if args.device and not remote:
                print(f"  ~ {folder.name}: not found on the device")
        res = take_verify.check_dir(folder, remote_sizes=sizes or None,
                                    strict=not args.strict)
        if args.repair and not res["ok"]:
            print(take_verify.summary_md(res))
            repair(cfg, folder, sizes)
            remote, sizes = remote_sizes(cfg, folder.name)
            res = take_verify.check_dir(folder, remote_sizes=sizes or None,
                                        strict=not args.strict)
        reports.append(res)
        if not res["ok"]:
            bad += 1
        if not args.json:
            print(take_verify.summary_md(res))
            print()

    if args.json:
        print(json.dumps(reports, indent=1, ensure_ascii=False))
    elif len(reports) > 1:
        print(f"{len(reports) - bad}/{len(reports)} take(s) usable")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
