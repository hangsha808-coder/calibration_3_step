"""Offline test for the pull gate: no device, no adb, just the failure modes.

Run:  ./envs/dataprocess/python.exe tools/test_pull_gate.py
"""
from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]        # repo root: app.py, config.json, dist/
# The tools live in sub-packages now (calib/ check/ kalibr/ live/ selftest/ setup/),
# but they still import each other by bare module name. _paths.install() puts every
# one of those folders on sys.path, so `import take_verify` keeps working from here.
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # tools/
from _paths import install as _install_tool_dirs  # noqa: E402
_install_tool_dirs()

import device_link as dl          # noqa: E402
import take_verify as tv          # noqa: E402

GOOD = ROOT / "dist" / "input" / "20261103_141726"


def _fake_adb(remote_dir: Path, truncate_first: bool):
    """Return (_adb_base, _run) fakes that behave like adb pull."""
    calls = {"pulls": 0, "truncated": truncate_first}

    def _base(cfg):
        return ["adb"], None

    def _run(cmd, timeout=25.0):
        if cmd[0] != "adb":
            return 1, "", "unexpected"
        if cmd[1] == "pull":
            calls["pulls"] += 1
            src, dst = Path(cmd[2].replace("/REMOTE/", str(remote_dir) + "/")), Path(cmd[3])
            if src.is_dir():
                if dst.exists():
                    shutil.rmtree(dst)
                shutil.copytree(src, dst)
                if calls["truncated"]:
                    # first folder pull stops mid-write: the mp4 lost its tail
                    for mp4 in dst.glob("*.mp4"):
                        b = mp4.read_bytes()
                        mp4.write_bytes(b[: int(len(b) * 0.95)])
                    calls["truncated"] = False
            else:
                shutil.copy2(src, dst)
            return 0, "1 file pulled", ""
        return 1, "", "unsupported"

    return _base, _run, calls


def run_case(truncate_first: bool) -> dict:
    tmp = Path(tempfile.mkdtemp(prefix="pullgate_"))
    remote = tmp / "REMOTE"
    shutil.copytree(GOOD, remote / GOOD.name)
    dest = tmp / "input"
    dest.mkdir()

    saved = (dl._adb_base, dl._run, dl.record_control, dl.remote_root,
             dl.remote_file_sizes, dl.time.sleep, dl.wait_until_written)
    base_fn, run_fn, calls = _fake_adb(remote, truncate_first)
    dl._adb_base = base_fn
    dl._run = run_fn
    dl.record_control = lambda cfg, action: {"ok": True, "state": "idle"}
    dl.remote_root = lambda cfg, ttl=30.0, force=False: "/REMOTE"
    dl.time.sleep = lambda s: None
    dl.wait_until_written = lambda cfg, r, **kw: {
        "sizes": {p.name: p.stat().st_size for p in (remote / GOOD.name).glob("*") if p.is_file()},
        "idle": True, "seconds": 0.0, "gave_up": False, "samples": 3}
    try:
        res = dl.pull_session({"source_dir": str(dest)}, f"/REMOTE/{GOOD.name}",
                              dest_dir=str(dest))
    finally:
        (dl._adb_base, dl._run, dl.record_control, dl.remote_root,
         dl.remote_file_sizes, dl.time.sleep, dl.wait_until_written) = saved
    res["_calls"] = calls
    res["_dir"] = dest / GOOD.name
    shutil.rmtree(tmp, ignore_errors=True)
    return res


def main() -> int:
    if not GOOD.is_dir():
        print("SKIP: sample take missing:", GOOD)
        return 0
    fails = 0

    r = run_case(truncate_first=False)
    print("[clean pull] ok=%s repull=%s" % (r["ok"], r["repull"]))
    if not r["ok"]:
        print("  ! expected ok, got:", r.get("error"))
        fails += 1

    r = run_case(truncate_first=True)
    print("[truncated first pull] ok=%s pulls=%d" % (r["ok"], r["_calls"]["pulls"]))
    print("  repull log:", r["repull"])
    if not r["ok"]:
        print("  ! retry did not repair:", r.get("error"))
        fails += 1
    if r["_calls"]["pulls"] < 2:
        print("  ! no re-pull attempted")
        fails += 1
    print("  verify:", {k: r["verify"][k] for k in ("ok", "stereo_skew_ms")})

    # a take that stayed short must be rejected, not accepted
    tmp = Path(tempfile.mkdtemp(prefix="pullgate_bad_"))
    bad = tmp / "take"
    bad.mkdir()
    data = (GOOD / "mono_left_camera1.mp4").read_bytes()
    (bad / "mono_left_camera1.mp4").write_bytes(data[: len(data) // 2])
    res = tv.check_dir(bad, remote_sizes={"mono_left_camera1.mp4": len(data)})
    print("[half file] ok=%s" % res["ok"])
    for b in res["blockers"]:
        print("   -", b)
    if res["ok"]:
        fails += 1
    shutil.rmtree(tmp, ignore_errors=True)

    # a take the device is still recording must be refused, not copied
    tmp = Path(tempfile.mkdtemp(prefix="pullgate_rec_"))
    remote = tmp / "REMOTE" / GOOD.name
    shutil.copytree(GOOD, remote)
    dest = tmp / "input"
    dest.mkdir()
    saved = (dl._adb_base, dl._run, dl.remote_root, dl.wait_until_written)
    base_fn, run_fn, calls = _fake_adb(tmp / "REMOTE", False)
    dl._adb_base = base_fn
    dl._run = run_fn
    dl.remote_root = lambda cfg, ttl=30.0, force=False: "/REMOTE"
    dl.wait_until_written = lambda cfg, r, **kw: {
        "sizes": {}, "idle": False, "recording": True, "gave_up": True,
        "seconds": 90.0, "samples": 0}
    try:
        res = dl.pull_session({"source_dir": str(dest)}, f"/REMOTE/{GOOD.name}",
                              dest_dir=str(dest))
    finally:
        (dl._adb_base, dl._run, dl.remote_root, dl.wait_until_written) = saved
    print("[still recording] ok=%s pulls=%d" % (res["ok"], calls["pulls"]))
    if res["ok"] or calls["pulls"]:
        print("  ! a running take was pulled")
        fails += 1
    shutil.rmtree(tmp, ignore_errors=True)

    print("FAILURES:", fails)
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
