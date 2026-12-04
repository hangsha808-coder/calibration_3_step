"""Put every tools/ sub-package on sys.path, so a moved script still imports by name.

Why this exists
---------------
The tool scripts were one flat directory for two years and import each other by
bare module name -- ``calibrate_windows`` imports ``frame_times``, ``imu_audit``
imports ``calibrate_imu``; camera helpers share ``prepare_kalibr``.
Sorting them into ``calib/ check/ kalibr/ live/ selftest/ setup/`` must not
change how those imports are spelled: ``import frame_times`` still has to work
from a script that now lives in another folder.

``install()`` is the single place that knows the layout. Every entry point calls
it once, right after putting the tools root on ``sys.path``:

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from _paths import install as _install_tool_dirs   # noqa: E402
    _install_tool_dirs()

Known sub-directories are listed explicitly rather than globbed: a stray
``__pycache__`` or a future data folder must not be importable, and an explicit
list is what lets a missing folder be a silent no-op instead of a crash.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

SUBDIRS = ("calib", "check", "kalibr", "live", "selftest", "setup", "docker", "datetest")
# Where each script lives now, for a caller that has a bare module name in hand
# (build scripts, the packager, and the "which python runs this" helpers).
BY_NAME = {
    # calibrating
    "calibrate_windows": "calib",
    "calibrate_imu": "calib",
    "calibrate_imu_attitude": "calib",
    "calib_batch": "calib",
    "calib_capture_check": "calib",
    "calib_check": "calib",
    # checking / measuring
    "verify_take": "check",
    "imu_audit": "check",
    "frame_times": "check",
    "probe_live": "check",
    "test_pull_gate": "check",
    # pre-flight gates run before an upload (datetest)
    "Test_Slam": "datetest",
    "Test_kalib": "datetest",
    # talking to Kalibr / the server
    "prepare_kalibr": "kalibr",
    "make_rosbag": "kalibr",
    "make_euroc": "kalibr",
    "compare_calib": "kalibr",
    "undistort_preview": "kalibr",
    "extract_frames": "kalibr",
    # live preview
    "live_preview": "live",
    # proving the code, with no device
    "selftest_geometry": "selftest",
    "selftest_imu": "selftest",
    # machine setup
    "get_platform_tools": "setup",
}


def install() -> Path:
    """Make every tool module importable; returns the tools root."""
    for d in (ROOT,) + tuple(ROOT / s for s in SUBDIRS):
        if d.is_dir() and str(d) not in sys.path:
            sys.path.insert(0, str(d))
    return ROOT


def find(name: str) -> Path | None:
    """Absolute path of a tool script, wherever it now lives; None if absent."""
    stem = name[:-3] if name.endswith(".py") else name
    for cand in (ROOT / BY_NAME.get(stem, "") / f"{stem}.py", ROOT / f"{stem}.py"):
        if cand.is_file():
            return cand
    hits = sorted(ROOT.glob(f"*/{stem}.py")) + sorted(ROOT.glob(f"{stem}.py"))
    return hits[0] if hits else None


def scripts() -> list[Path]:
    """Every tool script, for the packager and the exe build manifest."""
    return sorted(p for p in ROOT.glob("*/*.py") if p.name != "__init__.py") + \
        sorted(p for p in ROOT.glob("*.py") if p.name not in ("__init__.py", "_paths.py"))
