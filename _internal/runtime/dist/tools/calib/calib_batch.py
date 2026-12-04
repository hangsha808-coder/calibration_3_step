"""Run tools/calibrate_windows.py over several capture sessions in one job.

The web UI lets the user tick one or many sessions; the backend writes a
manifest and hands it here so the whole batch is a single job (the job manager
only allows one running calibration at a time). Each session is executed in its
own subprocess -- a native crash in one session must not kill the batch.

Manifest format (JSON):
    {
      "tag_size": 0.088, "tag_rows": 6, "tag_cols": 6, "tag_spacing": 0.3,
      "fps": 10.0, "max_frames": 200, "models": [...] | null,
      "only": ["rgb_left_camera", "rgb_right_camera"] | null,
      "entries": [{"session": "C:/abs/path", "out": "C:/abs/out_dir"}, ...]
    }

Writes <batch_dir>/batch_summary.json with per-session status and exits 0 only
if at least one session succeeded.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]          # repo root: app.py, take_verify.py, config.json
CALIB = Path(__file__).resolve().parent / "calibrate_windows.py"
sys.path.insert(0, str(BASE))
# The tools live in sub-packages now (calib/ check/ kalibr/ live/ selftest/ setup/),
# but they still import each other by bare module name. _paths.install() puts every
# one of those folders on sys.path, so `import take_verify` keeps working from here.
#
# The folder to add is tools/ itself, which is parents[1] from tools/calib/.
# This used to walk one level too far (parent.parent.parent = the run layer), so
# `from _paths import install` failed with ModuleNotFoundError and every local
# calibration died before opening a frame - the batch manifest was written and
# nothing else ever happened.
TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
from _paths import install as _install_tool_dirs  # noqa: E402
_install_tool_dirs()

try:
    import take_verify
except Exception:  # noqa: BLE001 - a batch must still run without the checker
    take_verify = None


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print("usage: calib_batch.py <manifest.json>")
        return 2
    manifest = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    entries = manifest.get("entries") or []
    if not entries:
        print("[batch] manifest has no entries")
        return 2

    common = []
    for key in ('reuse_camera_dir', 'reuse_imu_report'):
        if manifest.get(key):
            common += ['--' + key.replace('_', '-'), str(manifest[key])]
    for key in ("tag_size", "tag_rows", "tag_cols", "tag_spacing", "tag_border_bits", "tag_family",
                "fps", "max_frames", "min_points", "select_views"):
        if manifest.get(key) is not None:
            common += [f"--{key.replace('_', '-')}", str(manifest[key])]
    if manifest.get("models"):
        common += ["--models", *manifest["models"]]
    if manifest.get("only"):
        # empty/absent means "everything in the take"; a list narrows the run to
        # those channels (fisheyes only, one camera, ...) without touching the
        # other files in a perfectly good take
        common += ["--only", *[str(c) for c in manifest["only"]]]
    if manifest.get("ref"):
        common += ["--ref", str(manifest["ref"])]

    results = []
    for i, e in enumerate(entries, 1):
        src, out = Path(e["session"]), Path(e["out"])
        print(f"== [{i}/{len(entries)}] {src.name} -> {out}")
        out.mkdir(parents=True, exist_ok=True)
        # Refuse to solve a take whose video never got its mp4 index. Without it
        # cv2 fails deep inside the frame loop ("moov atom not found") after the
        # batch has already spent minutes on the other channels, and the message
        # that reaches the page says nothing about which file is broken.
        # Checked here because this is the entry point both the UI and the
        # batch/remote jobs use.
        if take_verify is not None and not manifest.get('reuse_camera_dir'):
            pre = take_verify.check_dir(src, only=manifest.get("only"))
            if not pre["ok"]:
                print(take_verify.summary_md(pre))
                print(f"== [{i}/{len(entries)}] {src.name}: unusable "
                      f"(no calibration attempted)")
                results.append({"session": str(src), "out": str(out),
                                "status": "unusable", "exit": None, "seconds": 0,
                                "blockers": pre["blockers"]})
                continue
        t0 = time.time()
        solver = CALIB if manifest.get("models") else CALIB.with_name("dual_calibration.py")
        cmd = [sys.executable, "-u", "-X", "faulthandler", str(solver),
               "--session", str(src), "--out", str(out), *common]
        # Each take measures one thing and the rig records them separately: the
        # sweep has the board, the still take has the six faces, the rotating take
        # has the angular rate a camera-IMU fit needs. Passing one session to all
        # three stages is what produced a T_cam_imu solved from a 3 deg/s sweep.
        for key, flag in (("imu_session", "--imu-session"),
                          ("rel_session", "--rel-session")):
            if e.get(key):
                extra = Path(e[key])
                if not extra.is_absolute():
                    extra = (Path(manifest.get("_root") or src.parent) / extra).resolve()
                if extra.is_dir() and extra.resolve() != src.resolve():
                    cmd += [flag, str(extra.resolve())]
        proc = subprocess.run(cmd, cwd=str(BASE), text=True,
                              encoding="utf-8", errors="replace")
        dt = time.time() - t0
        status = "succeeded" if proc.returncode == 0 else "failed"
        print(f"== [{i}/{len(entries)}] {src.name}: {status} "
              f"(exit {proc.returncode}, {dt:.0f}s)")
        results.append({"session": str(src), "out": str(out),
                        "status": status, "exit": proc.returncode,
                        "seconds": round(dt, 1)})

    summary = {"results": results,
               "ok": sum(1 for r in results if r["status"] == "succeeded"),
               "failed": sum(1 for r in results if r["status"] != "succeeded"),
               "unusable": sum(1 for r in results if r["status"] == "unusable")}
    out_root = Path(entries[0]["out"]).parent
    (out_root / "batch_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"== batch done: {summary['ok']} ok, {summary['failed']} failed; "
          f"summary: {out_root / 'batch_summary.json'}")
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
