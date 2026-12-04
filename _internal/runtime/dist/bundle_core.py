"""Shared foundation for the two job kinds: the bundle, the job, the wire.

This module holds only what the SLAM chain and the calibration chain both need
and neither owns: where a bundle is, how a job reports progress, and how bytes
reach the server. It knows nothing about trajectories or Kalibr, which is why
both can import it without importing each other.

Why the split (2026-11-08)
--------------------------
Everything used to live in ``bundle_jobs.py``, so the calibration path imported
the SLAM module for its job framework: 31 private names, including ``_job``,
``_flow``, ``_post_multipart`` and the ``calib_*`` path helpers. That coupling is
what let the two chains drift apart without anyone noticing - the calibration
upload named its archive ``imucam.zip`` while the SLAM upload named it after the
bundle, and the poll address follows the archive name, so one chain worked and
the other spun on 404 for an hour.

The rule now:

    bundle_core   the bundle, the job, two progress layers, the HTTP client
    bundle_jobs   SLAM only            (upload, download, delete, data check)
    calib_local   calibration, locally (camera intrinsics + six-face IMU)
    calib_jobs    calibration, remote  (Kalibr, then calibration/result/)

Both job modules ``import bundle_core as core``; neither imports the other.

The two progress layers
-----------------------
``transport`` is what this machine can measure exactly (packing, bytes on the
wire). ``compute`` is what the far end reports: a phase and, when it has one, a
frame counter. They are separate because they answer different questions - "has
it arrived" and "is it being solved" - and squashing them into one number is what
made the old bar jump from "uploading" to "calculating" without ever saying which
end was stuck.
"""
from __future__ import annotations

import http.client
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import uuid
import zipfile
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

_TOOLS_DIR = Path(__file__).resolve().parent / "tools"
if _TOOLS_DIR.is_dir() and str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))
    try:
        from _paths import install as _install_tool_dirs
        _install_tool_dirs()
    except Exception:  # noqa: BLE001 - a broken tools tree must not stop the shelf
        pass

# ---------------------------------------------------------------------------
# the server contract, in one place
# ---------------------------------------------------------------------------


SERVICE_DEFAULT = {
    "protocol": "http",
    "host": "124.174.2.37",
    "port": 8001,
    "health_path": "/health",
    "jobs_path": "/v1/slam/jobs",
    "batches_path": "/v1/slam/batches",
    "poll_s": 5,
    "request_timeout_s": 60,
    "process_timeout_s": 3600,
    # Off by default: a finished job's inputs and outputs are deleted from the
    # solver host once the desktop app has downloaded them. A 2 TB host filled to
    # 87% on exactly this kind of leftover, and the operator's copy is already on
    # local disk by then - so keeping a second one costs space for nothing.
}

# What each profile needs inside the archive. Names are the capture app's own:
# the server matches on these basenames, so they are not ours to rename.


PROFILES = {
    "stereo-imu": {
        "zh": "双目鱼眼 + IMU",
        "en": "Stereo fisheye + IMU",
        # The RGB fisheye pair only. This profile used to require the mono
        # cam2 pair and additionally ship rgb - which is how the SLAM job ended up
        # staging mono videos while its calibration named rgb0/rgb1, so the
        # solver never found a camera to open. rgb0/rgb1 is the fisheye this
        # project calibrates: 1360x1360, 121 deg, equidistant.
        "required": [
            "rgb_left_camera.mp4", "rgb_left_camera.csv",
            "rgb_right_camera.mp4", "rgb_right_camera.csv",
            "gyro_head.csv", "acc_head.csv",
        ],
        "needs_yaml": True,
        "cameras": ["rgb_left_camera", "rgb_right_camera"],
    },
    "full": {
        "zh": "全量处理（整包）",
        "en": "Full bundle",
        "required": [],
        "needs_yaml": False,
        "cameras": [],
    },
}


PROFILE_KEYS = list(PROFILES)

# Which take feeds the solver, for the whole archive at once. A SLAM run consumes
# video AND imu, so both have to come from ONE recording - and it has to be the
# one with motion: the ``camera`` take is a slow board sweep, and ORB-SLAM3's
# inertial init spends it saying "not enough acceleration" and exits without
# initialising IMU. ``Relative_pose`` is the 1-3 Hz rotation take: same sensors,
# same clock, enough excitation to initialise.


CALIB_DIR = "calibration"


CALIB_LOCAL = "local"


CALIB_KALIBR = "kalibr"


CALIB_RESULT = "result"


SLAM_DIR = "slam"
# Read fallbacks, newest-first: the current layout, then the flat layout older
# bundles used, then the pre-split ``annotation/`` name. Readers accept all three
# so data written before the split keeps working.


_LEGACY_ANN = "annotation"
# Directories that belong to this program, not to the capture: they must never be
# listed as a take, packed into the archive, or counted as capture steps.
# "internal" holds the datetest report and the pull's own quality note.


_HIDDEN_DIRS = {CALIB_DIR, SLAM_DIR, _LEGACY_ANN, "internal"}


INTERNAL_DIR = "internal"

# A data check measured 14 s on a 2565-frame take; the ceiling below only exists to
# retire a marker left behind by a killed process or a reboot.
CHECKING_TIMEOUT_S = 300


_LOCK = threading.RLock()


JOBS: dict[str, dict] = {}


CTX: dict = {}


_SIZE_CACHE: dict[str, tuple] = {}


class _Cancelled(RuntimeError):
    """The user stopped waiting.

    Not a failure: the server has no cancel endpoint (``POST .../cancel`` is 404,
    ``DELETE`` answers 501), so a job already accepted keeps running to its end.
    Recording it as "failed" would both lie about the bundle and hide that the
    server may still deliver a result.
    """


def configure(**kw) -> None:
    """Wired once from app.py - no adb, no HTTP, no solver is called directly."""
    CTX.update(kw)


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def log(msg: str) -> None:
    fn = CTX.get("log")
    if fn:
        try:
            fn(msg)
        except Exception:  # noqa: BLE001
            pass


def roots() -> tuple[Path, Path]:
    root = Path(CTX.get("root") or ".")
    return root, root / "calib_bundles"


def bundles_dir() -> Path:
    """Where the shelf lives. Configurable so a rig can keep captures on a data
    disk; by default it is calib_bundles/ beside the program."""
    d = Path(CTX.get("bundles_dir") or roots()[1])
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------------------
# upload staging
# ---------------------------------------------------------------------------
# Uploading and downloading is part of the minimum runtime (it is how a capture
# reaches the server at all), so its scratch space belongs with the data rather
# than next to the source: everything under dist/ is what a machine needs to run,
# everything outside it is what a machine needs to build. A staging tree in the
# repo root mixed the two, and 53 abandoned folders (7.4 GB) accumulated there
# because each run only removes its own folder and a killed process removes none.
#
# One bundle archive is up to ~1.8 GB and a batch packs several, so this is the
# second-largest thing on disk after the captures themselves. STAGING_TTL_H keeps
# a crashed run's leftovers from becoming permanent: on the first upload after a
# restart, anything older than a day goes.


STAGING_TTL_H = 24


def staging_root() -> Path:
    """Scratch space for uploads: ``<root>/upload_tmp``.

    In a source run ``root`` is the repo, so the tree lands in ``dist/upload_tmp``
    (config.json points bundles_dir there, and this follows the same rule); in the
    frozen build ``root`` is the exe's folder and it lands beside the exe. Either
    way the operator's source tree stays clean.
    """
    raw = str(CTX.get("staging_dir") or "").strip()
    if raw:
        d = Path(raw)
    else:
        shelf = bundles_dir()
        # calib_bundles sits beside the data; keep the scratch space next to it so
        # both move together when a rig points them at a data disk
        d = shelf.parent / "upload_tmp"
    d.mkdir(parents=True, exist_ok=True)
    return d


def sweep_staging(ttl_h: float = STAGING_TTL_H) -> dict:
    """Delete staging folders older than ``ttl_h``; returns what was removed.

    Called once before an upload starts. Cheap (one scandir over a few dozen
    entries) and idempotent, so calling it more often costs nothing.
    """
    root = staging_root()
    now = time.time()
    removed, freed = [], 0
    with _LOCK:
        active_ids = {j['id'] for j in JOBS.values() if j.get('status') == 'running'}
    try:
        entries = list(root.iterdir())
    except OSError:
        return {"removed": removed, "freed_mb": 0}
    for p in entries:
        if p.name in active_ids:
            continue
        if not p.is_dir():
            continue
        try:
            age_h = (now - p.stat().st_mtime) / 3600.0
        except OSError:
            continue
        if age_h < ttl_h:
            continue
        try:
            size = sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
        except OSError:
            size = 0
        if shutil.rmtree(p, ignore_errors=True):
            continue
        # rmtree with ignore_errors has no return value; check it is actually gone
        if not p.exists():
            removed.append(p.name)
            freed += size
    if removed:
        log(f"staging: swept {len(removed)} folder(s) older than {ttl_h}h "
            f"({freed / 1073741824:.1f} GB) from {root}")
    return {"removed": removed, "freed_mb": round(freed / 1048576, 1)}


def job_staging(job_id: str) -> Path:
    """This job's own scratch folder, removed in the job's ``finally``."""
    d = staging_root() / str(job_id)
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------------------
# listing
# ---------------------------------------------------------------------------


def _meta(bundle: Path) -> dict:
    try:
        data = json.loads((bundle / "bundle.json").read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _sn_from_name(name: str) -> str:
    m = re.match(r"^(.*?)_\d{8}-\d{6}", name)
    return (m.group(1) if m else name).strip("_- ")


def _tree_size(d: Path) -> tuple[int, int]:
    """(files, bytes). Memoised on the bundle.json mtime: the page polls this and
    a 465 MB tree walk every two seconds is pure waste."""
    try:
        stamp = (d / "bundle.json").stat().st_mtime
    except OSError:
        stamp = 0.0
    key = str(d)
    hit = _SIZE_CACHE.get(key)
    if hit and hit[0] == stamp:
        return hit[1], hit[2]
    files = 0
    size = 0
    for p in d.rglob("*"):
        try:
            if p.is_file():
                files += 1
                size += p.stat().st_size
        except OSError:
            continue
    _SIZE_CACHE[key] = (stamp, files, size)
    return files, size


def _dir_files(d: Path) -> list[str]:
    out = []
    try:
        for p in sorted(d.rglob("*")):
            if p.is_file():
                out.append(p.relative_to(d).as_posix())
    except OSError:
        pass
    return out


def _find_in(bundle: Path, name: str, prefer: tuple[str, ...] = ("camera", "Relative_pose", "imu")) -> Path | None:
    """The file the server expects, searched in a predictable order.

    Two takes can carry the same basename (every take records mono_*), so the
    order is fixed instead of "whatever rglob returns first" - otherwise a
    repeated run could upload a different take than the one it annotated.
    """
    for sub in prefer:
        p = bundle / sub / name
        if p.is_file():
            return p
    for p in sorted(bundle.rglob(name)):
        if p.is_file():
            return p
    return None


def _camera_take(bundle: Path) -> Path | None:
    cand = bundle / "camera"
    if cand.is_dir():
        return cand
    for p in sorted(bundle.iterdir()):
        if p.is_dir() and any(p.glob("mono_*_camera*.mp4")):
            return p
    return None


def _take_dir(bundle: Path, name: str) -> Path | None:
    """A named take inside the bundle (``imu`` / ``Relative_pose``), or None."""
    cand = bundle / name
    return cand if cand.is_dir() else None


def _imu_csvs(bundle: Path) -> tuple[Path | None, Path | None]:
    for sub in ("imu", "camera", "Relative_pose"):
        g = bundle / sub / "gyro_head.csv"
        a = bundle / sub / "acc_head.csv"
        if g.is_file() and a.is_file():
            return g, a
    return _find_in(bundle, "gyro_head.csv"), _find_in(bundle, "acc_head.csv")


def _read_annotation(bundle: Path) -> dict:
    """The annotation record: per-camera RMS, IMU six-face check, board.

    Lives in calibration/ now (it is calibration data), but older bundles keep it
    in annotation/ - read both so a pre-split bundle still opens.
    """
    for rel in (f"{CALIB_DIR}/{CALIB_LOCAL}/annotations.json",
                f"{CALIB_DIR}/annotations.json", "annotations.json",
                f"{_LEGACY_ANN}/annotations.json"):
        p = bundle / rel
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            continue
    return {}


def _precheck_path(bundle: Path, source: str = "") -> Path:
    """Where the datetest gate writes its verdict for this shelf.

    Raw pulls are SLAM material, bundles are calibration material, so the report
    lives with the thing it judges: ``input/<bundle>/internal/`` and
    ``calib_bundles/<bundle>/calibration/``.
    """
    if source == "raw":
        return bundle / INTERNAL_DIR / "slam_quality_detail.yaml"
    return bundle / CALIB_DIR / "kalib_quality_detail.yaml"


def _checking_marker_path(bundle: Path) -> Path:
    """Where a running data check announces itself.

    The check takes ~14 s. That is short, but it happens right after a capture
    finishes, when the operator is standing at the rig and likely to reload the
    page. Without a file on disk the row would read "not checked" during those
    seconds, and a reload would erase the only evidence that a check was ever
    started.
    """
    return bundle / CALIB_DIR / ".checking.json"


def _read_checking_marker(bundle: Path) -> dict:
    """The running check for this bundle, or {} if there is none or it is stale.

    Two ways a marker outlives its job: the process was killed, or the machine
    rebooted mid-check. Both leave a file that would otherwise pin the row on
    "checking" forever, so a marker past its deadline - or whose pid is gone - is
    treated as debris. The deadline is generous: a check measured 14 s on a
    2565-frame take, and a slow disk could triple that.
    """
    p = _checking_marker_path(bundle)
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(raw, dict):
        return {}
    started = str(raw.get("started_at") or "")
    if not started:
        return {}
    try:
        began = datetime.strptime(started, "%Y-%m-%dT%H:%M:%S")
    except ValueError:
        return {}
    age = (datetime.now() - began).total_seconds()
    if age < 0 or age > CHECKING_TIMEOUT_S:
        return {}
    pid = raw.get("pid")
    if isinstance(pid, int) and pid > 0 and not _pid_alive(pid):
        return {}
    return raw


def _pid_alive(pid: int) -> bool:
    """Whether a process id is still running, without importing psutil.

    Windows has no signal 0, so this asks the kernel through ctypes. A false
    negative here only means a stale marker lingers until the timeout, which is
    the safe direction to fail in.
    """
    if sys.platform == "win32":
        try:
            import ctypes
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            handle = ctypes.windll.kernel32.OpenProcess(
                PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
            if not handle:
                return False
            try:
                code = ctypes.c_ulong()
                ok = ctypes.windll.kernel32.GetExitCodeProcess(
                    handle, ctypes.byref(code))
                # STILL_ACTIVE == 259
                return bool(ok) and code.value == 259
            finally:
                ctypes.windll.kernel32.CloseHandle(handle)
        except Exception:  # noqa: BLE001 - absence of ctypes is not a verdict
            return True
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except Exception:  # noqa: BLE001 - EPERM means it exists but is not ours
        return True


def _read_precheck(bundle: Path, source: str = "") -> dict:
    """The gate's verdict from disk, shaped for the row.

    Read on every listing on purpose: the report is the only durable record, and
    a row must keep saying "data check failed" after the page is reloaded.
    """
    path = _precheck_path(bundle, source)

    # A running check outranks whatever report is on disk.
    #
    # _run_auto_precheck renames the old report to .yaml.prev before starting, so
    # in the normal flow there is nothing here to be misled by. But between the
    # marker appearing and that rename - and for any caller that starts a check
    # without rotating the file - the previous verdict would be served as if it
    # were current. Answering "checking" whenever a live marker exists closes that
    # window and is also the truthful answer: a check IS in progress.
    mark = _read_checking_marker(bundle)
    if mark:
        return {"running": True,
                "started_at": mark.get("started_at"),
                "kind": mark.get("kind") or "auto"}

    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return {}
    data: dict = {}
    try:
        import yaml
        data = yaml.safe_load(text) or {}
    except Exception:  # noqa: BLE001
        try:
            data = json.loads(text)      # JSON is valid YAML; PyYAML may be absent
        except Exception:  # noqa: BLE001
            return {}
    if not isinstance(data, dict) or not data.get("overall"):
        return {}
    return {"overall": data.get("overall"),
            "ok": str(data.get("overall")) != "failed",
            "at": data.get("checked_at"),
            "path": str(path),
            "why": str(data.get("first_problem") or ""),
            "action": str(data.get("first_action") or ""),
            "summary": data.get("summary") or {}}


def _run_precheck(bundle: Path, source: str, strict: bool = False) -> dict:
    """Run the datetest gate for one bundle before any bytes are packed.

    A gate that cannot run is not a data failure: it must not block an upload the
    operator needs. It is reported as "skipped" instead, loudly, so a broken gate
    is visible rather than silently permissive.

    ``strict=True`` reverses that for the calibration path, where a broken gate is
    a bug in this build rather than a property of the data, and letting the run go
    ahead would spend 25 minutes of solver time on an input nothing checked.
    """
    name = "Test_Slam" if source == "raw" else "Test_kalib"
    try:
        # A long-running server must never reuse a retired checker from sys.modules.
        script = _TOOLS_DIR / 'datetest' / (name + '.py')
        if not script.is_file():
            script = Path(__import__(name).__file__)
        python = CTX.get('python_for_tools')
        executable = python() if python else sys.executable
        completed = subprocess.run([str(executable), '-B', str(script), str(Path(bundle).resolve()), '--print'],
            capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=300)
        if completed.returncode not in (0, 1):
            raise RuntimeError((completed.stderr or completed.stdout or 'checker failed')[-1200:])
        report = json.loads(completed.stdout)
        if report.get('bundle') != Path(bundle).name or report.get('kind') != ('slam' if source == 'raw' else 'kalib'):
            raise RuntimeError('checker returned a report for another input')
        if completed.returncode == 1 and report.get('ok'):
            raise RuntimeError('checker exit code conflicts with its report')
    except Exception as exc:  # noqa: BLE001
        detail = f"{type(exc).__name__}: {exc}"
        if strict:
            return {"ok": False, "ran": False,
                    "why": f"数据检查无法运行（{detail}）",
                    "action": "检查 tools/datetest 是否完整；这一步不通过不会上传"}
        return {"ok": True, "ran": False,
                "note": f"pre-check skipped ({detail})"}
    ok = bool(report.get("ok"))
    if ok:
        summary = report.get("summary") or {}
        return {"ok": True, "ran": True,
                "note": "data check %s (%s passed, %s warned)" % (
                    report.get("overall"), summary.get("passed", 0),
                    summary.get("warned", 0))}
    return {"ok": False, "ran": True,
            "why": report.get("first_problem") or "data check failed",
            "action": report.get("first_action") or "",
            "path": str(report.get("report") or "")}


def missing_for(bundle: Path, profile: str, calib_run: str = "") -> list[str]:
    """Which of the profile's required basenames are absent (empty = ready).

    ``calib_run`` mirrors the upload's own choice: when the operator picked one
    of this device's filed calibrations, the yaml is on the shelf rather than in
    the bundle, so demanding one inside the bundle would refuse an upload that
    is perfectly ready.

    With no explicit choice the upload defaults to the newest calibration on the
    device's shelf, so a shelf entry counts as "has a yaml" too - otherwise a
    bundle whose take was pruned would be refused for a file it does not need.
    The check is deliberately presence-only; the uploader re-resolves the actual
    file and can report per row when it is missing or unreadable.
    """
    spec = PROFILES.get(profile) or {}
    out = []
    for name in spec.get("required") or []:
        if not _find_in(bundle, name):
            out.append(name)
    if spec.get("needs_yaml") and not calib_run:
        if not _find_in(bundle, "camera_param_%s.yaml" % _serial(bundle)):
            if not list(bundle.rglob("camera_param_*.y*ml")):
                # No yaml of its own. That is fine when the device already has a
                # calibration filed - the upload will carry that one.
                import calib_local as _cl  # noqa: PLC0415 - avoid an import cycle
                if not _cl.latest_run(_serial(bundle)):
                    out.append("camera_param_*.yaml")
    return out


def _serial(bundle: Path) -> str:
    meta = _meta(bundle)
    if meta.get("serial"):
        return str(meta["serial"])
    # A raw pull carries no bundle.json, so fall back to the device's own yaml:
    # its name IS the serial the server matches cameras against. The folder name
    # is a capture timestamp, and sending that as "sn" made the far end treat a
    # known device as an unknown one.
    for y in sorted(bundle.glob("camera_param_*.y*ml")):
        return y.stem.replace("camera_param_", "")
    return _sn_from_name(bundle.name)


def source_dirs() -> dict:
    """The two shelves an operator can read bundles from.

    Both come from config.json so a rig can keep captures on a data disk and
    move the program without editing code:

      raw     source_dir    - folders pulled straight off the device. They are
                              not annotated and cannot be calibrated here; the
                              device yaml travels with them.
      bundle  bundles_dir   - calib_bundles/, the three-take bundles the local
                              annotate/calibrate steps work on.

    A source that is not configured simply is not offered.
    """
    out: dict[str, str] = {}
    raw = CTX.get("source_dir")
    if raw:
        p = Path(str(raw))
        if not p.is_absolute():
            p = Path(CTX.get("root") or ".") / p
        out["raw"] = str(p)
    out["bundle"] = str(bundles_dir())
    return out


def _last_job() -> dict | None:
    with _LOCK:
        for j in reversed(list(JOBS.values())):
            return j
    return None


# ---------------------------------------------------------------------------
# service config
# ---------------------------------------------------------------------------


def service_cfg(cfg: dict | None = None) -> dict:
    src = dict(SERVICE_DEFAULT)
    src.update({k: v for k, v in (cfg or {}).items() if v not in (None, "")})
    proto = str(src.get("protocol") or "http").strip().lower()
    src["protocol"] = "https" if proto.startswith("https") else "http"
    try:
        src["port"] = int(src.get("port") or 0)
    except (TypeError, ValueError):
        src["port"] = 0
    return src


def base_url(svc: dict) -> str:
    port = int(svc.get("port") or 0)
    default = 443 if svc.get("protocol") == "https" else 80
    tail = "" if port in (0, default) else f":{port}"
    return f"{svc.get('protocol') or 'http'}://{svc.get('host')}{tail}"


def _conn(svc: dict, timeout: float | None = None):
    cls = http.client.HTTPSConnection if svc.get("protocol") == "https" else http.client.HTTPConnection
    return cls(str(svc.get("host") or ""), int(svc.get("port") or 0),
               timeout=timeout or float(svc.get("request_timeout_s") or 60))


def _get_json(svc: dict, path: str, timeout: float | None = None) -> tuple[int, dict, str]:
    try:
        conn = _conn(svc, timeout)
        conn.request("GET", path, headers={"Connection": "close", "Accept": "application/json"})
        r = conn.getresponse()
        body = r.read()
        conn.close()
        text = body.decode("utf-8", "replace")
        try:
            data = json.loads(text) if text.strip() else {}
        except Exception:
            data = {"raw": text[:2000]}
        return r.status, data if isinstance(data, dict) else {"data": data}, text
    except Exception as e:  # noqa: BLE001 - reachability is the answer, not a traceback
        return 0, {"error": f"{type(e).__name__}: {e}"}, str(e)


def _post_json(svc: dict, path: str, payload: dict | None = None,
               timeout: float | None = None) -> tuple[int, dict, str]:
    """POST a small JSON body. Used for control calls (release), not uploads."""
    try:
        conn = _conn(svc, timeout)
        blob = json.dumps(payload or {}).encode("utf-8")
        conn.request("POST", path, body=blob,
                     headers={"Connection": "close", "Accept": "application/json",
                              "Content-Type": "application/json",
                              "Content-Length": str(len(blob))})
        r = conn.getresponse()
        body = r.read()
        conn.close()
        text = body.decode("utf-8", "replace")
        try:
            data = json.loads(text) if text.strip() else {}
        except Exception:
            data = {"raw": text[:2000]}
        return r.status, data if isinstance(data, dict) else {"data": data}, text
    except Exception as e:  # noqa: BLE001
        return 0, {"error": f"{type(e).__name__}: {e}"}, str(e)


def probe(svc: dict) -> dict:
    """GET /health - the one cheap question before a 500 MB upload."""
    host = str(svc.get("host") or "").strip()
    if not host or not int(svc.get("port") or 0):
        return {"ok": False, "error": "host and port are required"}
    t0 = time.time()
    try:
        with socket.create_connection((host, int(svc["port"])),
                                      timeout=min(6.0, float(svc.get("request_timeout_s") or 6))):
            pass
    except OSError as e:
        return {"ok": False, "error": f"cannot reach {host}:{svc['port']} ({e})",
                "ms": int((time.time() - t0) * 1000)}
    status, data, text = _get_json(svc, str(svc.get("health_path") or "/health"), timeout=8)
    ok = status == 200 and (str(data.get("status") or "").lower() in ("ok", "healthy", "up")
                            or str(data.get("service") or "").lower() == "slam")
    return {"ok": bool(ok), "status": status, "ms": int((time.time() - t0) * 1000),
            "body": data if data else text[:300],
            "base": base_url(svc)}


# ---------------------------------------------------------------------------
# annotation: the local half
# ---------------------------------------------------------------------------


def _blank_flow() -> dict:
    """The two progress layers a row can carry.

    ``transport`` is what this machine can measure exactly (packing + bytes on
    the wire). ``compute`` is what the server reports: a phase, and - when it has
    something countable - a frame counter. They are separate because they answer
    different questions: "has it arrived" and "is it being solved". Squashing
    both into one number is what made the old bar jump from "uploading" to
    "calculating" without ever saying which was stuck.
    """
    return {
        "transport": {"state": "idle", "pct": 0.0, "sent": 0, "total": 0},
        "compute": {"state": "idle", "pct": 0.0, "phase": "", "frames": None,
                    "iter": None, "eta_s": None, "local": True},
    }


def _job(kind: str, names: list[str], **extra) -> dict:
    items = {}
    for name in names:
        item = {"status": "queued", "pct": 0, "message": ""}
        item.update(_blank_flow())
        items[name] = item
    job = {"id": f"{kind[:2]}{int(time.time() * 1000):x}-{uuid.uuid4().hex[:6]}", "kind": kind, "status": "running",
           "total": len(names), "done": 0, "pct": 0, "current": None, "message": "",
           "items": items,
           "started": _now(), "finished": None, "error": None, "cancel": False}
    job.update(_blank_flow())
    job.update(extra)
    return job


def _item_patch(job: dict, name: str, **kw) -> None:
    with _LOCK:
        it = job.setdefault("items", {}).setdefault(name, {"status": "queued", "pct": 0, "message": ""})
        it.update(kw)


def _flow(job: dict, name: str | None, layer: str, **kw) -> None:
    """Update one progress layer on the batch and on the row that produced it.

    The batch value is the row's value for the bundle currently running; with
    several bundles selected the row keeps its own last value, which is what the
    table shows and what the operator can act on.
    """
    if layer not in ("transport", "compute"):
        raise ValueError(f"unknown progress layer: {layer}")
    # None means "this tick had nothing to say about that field" - a poll that
    # carries no frame counter must not erase the last one.
    clean = {key: value for key, value in kw.items() if value is not None}
    if not clean:
        return
    with _LOCK:
        job.setdefault(layer, {}).update(clean)
        if name:
            item = job.setdefault("items", {}).setdefault(
                name, {"status": "queued", "pct": 0, "message": ""})
            item.setdefault(layer, {}).update(clean)


def _overall(job: dict) -> None:
    items = list((job.get("items") or {}).values())
    if not items:
        return
    job["done"] = sum(1 for i in items if i.get("status") in
                      ("done", "failed", "precheck_failed", "deleted"))
    job["pct"] = round(sum(float(i.get("pct") or 0) for i in items) / len(items), 1)
    for layer in ("transport", "compute"):
        values = [float((i.get(layer) or {}).get("pct") or 0) for i in items]
        job.setdefault(layer, {})["pct"] = round(sum(values) / len(values), 1)


# Kinds that must not make the rest of the shelf wait. See _guard().


_BACKGROUND_KINDS = ("annotate",)


def active_job(exclude: tuple[str, ...] = ()) -> dict | None:
    with _LOCK:
        for j in reversed(list(JOBS.values())):
            if j.get("status") != "running":
                continue
            if exclude and j.get("kind") in exclude:
                continue
            return j
    return None


def running_jobs() -> list[dict]:
    with _LOCK:
        return [j for j in JOBS.values() if j.get('status') == 'running']


def claim_upload(kind: str, names: list[str], devices: list[str], **extra) -> tuple[dict, bool]:
    """Atomically reuse an active device task; completed history never blocks a new one."""
    requested = set(devices)
    with _LOCK:
        for previous in running_jobs():
            if previous.get('kind') == 'delete':
                raise RuntimeError('data deletion is running; wait for it to finish')
            if previous.get('kind') not in ('upload', 'calibrate'):
                continue
            occupied = set(previous.get('devices') or [])
            if requested & occupied:
                if requested <= occupied:
                    return previous, True
                raise RuntimeError('some selected devices already have an active upload/calibration task')
        job = _job(kind, list(dict.fromkeys(names)), devices=sorted(requested), **extra)
        JOBS[job['id']] = job
        return job, False


def job_status(job_id: str | None = None) -> dict:
    with _LOCK:
        if job_id:
            return {"ok": job_id in JOBS, "job": JOBS.get(job_id)}
        return {"ok": True, "job": active_job(), "jobs": list(JOBS.values())[-10:]}


def _guard() -> None:
    """Refuse a second device/solver operation - but not the background ones.

    The local solve runs by itself the moment a bundle is assembled, and it can
    take minutes. Treating it like an upload would make the whole shelf wait for
    a job nobody asked for; what actually must not overlap is two operations on
    the same resource (the device, the server, the staging folder), and the
    annotate job takes its own lock for the calibrator.
    """
    busy = active_job(exclude=_BACKGROUND_KINDS)
    if busy:
        raise RuntimeError(f"another bundle job is running ({busy.get('kind')}); wait for it to finish")


def _bundle_dir(name: str) -> Path:
    """Resolve one bundle name to a directory, refusing anything that escapes."""
    base = bundles_dir().resolve()
    p = (base / str(name)).resolve()
    try:
        p.relative_to(base)
    except ValueError:
        raise RuntimeError(f"not a bundle in this folder: {name}")
    if p == base or not p.is_dir():
        raise RuntimeError(f"bundle not found: {name}")
    return p


def _resolve_bundle(name: str, source: str | None = None) -> Path:
    """Resolve a row name against the shelf the page is reading.

    The two shelves live in two folders, and a name means a folder in the shelf
    it was listed from - never in the other one. Calibration is only ever
    allowed on ``calib_bundles/`` (it needs the three-take layout), so it keeps
    calling ``_bundle_dir``; the upload path is the one that can also address a
    raw pull, and it says so with ``source="raw"``.

    Without this, pressing "run SLAM" on the input/ shelf listed fine and then
    failed on the server call with "bundle not found" - the name was real, just
    looked up in the wrong folder.
    """
    src = str(source or "").strip().lower()
    if src != "raw":
        return _bundle_dir(name)
    root = source_dirs().get("raw")
    if not root:
        raise RuntimeError("no raw source configured (source_dir in config.json)")
    base = Path(root).resolve()
    p = (base / str(name)).resolve()
    try:
        p.relative_to(base)
    except ValueError:
        raise RuntimeError(f"not a capture in {base}: {name}")
    if p == base or not p.is_dir():
        raise RuntimeError(f"capture not found: {name} (looked in {base})")
    return p


# --- calibration layout -----------------------------------------------------
#
# Three folders, one question each: did this machine measure it (local/), did
# the server compute it (kalibr/), and what is the answer (result/). Every
# reader and writer goes through these helpers so the layout is stated once.


def calib_dir(bundle: Path) -> Path:
    return Path(bundle) / CALIB_DIR


def calib_local(bundle: Path, create: bool = False) -> Path:
    d = calib_dir(bundle) / CALIB_LOCAL
    if create:
        d.mkdir(parents=True, exist_ok=True)
    return d


def calib_kalibr(bundle: Path, create: bool = False) -> Path:
    d = calib_dir(bundle) / CALIB_KALIBR
    if create:
        d.mkdir(parents=True, exist_ok=True)
    return d


def calib_result(bundle: Path, create: bool = False) -> Path:
    d = calib_dir(bundle) / CALIB_RESULT
    if create:
        d.mkdir(parents=True, exist_ok=True)
    return d


def _local_artifact(bundle: Path, name: str) -> Path | None:
    """A file the local solve wrote, accepting the pre-split flat layout.

    Bundles made before the local/ split kept camera_param_<sn>.yaml, the IMU
    yaml and calibration_report.json directly under calibration/. Reading both
    spots means an older bundle still calibrates instead of reporting "no local
    solve" and redoing 20 minutes of work.
    """
    for cand in (calib_local(bundle) / name, calib_dir(bundle) / name):
        if cand.is_file():
            return cand
    return None


def _local_glob(bundle: Path, pattern: str) -> list[Path]:
    hits = sorted(calib_local(bundle).glob(pattern))
    if not hits:
        # flat layout, but never reach into result/ (those are the deliverables)
        hits = sorted(p for p in calib_dir(bundle).glob(pattern) if p.is_file())
    return hits


# --- annotate ---------------------------------------------------------------

# --- delete -----------------------------------------------------------------


def _int(v):
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return None


def _float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _atomic_json(path: Path, data) -> None:
    """Write a small JSON file so a reader never sees half of it.

    Every consumer of these records (the data-check gate, the shelf listing, the
    page poll) runs concurrently with whatever wrote them, and a truncated read
    is indistinguishable from "no such record" - which makes the system redo work
    instead of failing loudly.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _release_remote(svc: dict, job_id: str, receipt: dict | None = None) -> dict | None:
    """Ask the server to drop a finished job's bulk. Best effort by design.

    A failure here must never fail the upload job: the results are already on the
    local disk, and the only cost of a missed release is disk on the far end. It
    is logged so a silently-growing server stays visible.
    """
    if not receipt or receipt.get("published") is not True or not receipt.get("artifacts"):
        log("server release refused locally: verified publication receipt missing")
        return None
    path = f"{str(svc['jobs_path']).rstrip('/')}/{job_id}/release"
    try:
        status, data, txt = _post_json(svc, path, receipt,
                                       timeout=float(svc.get("request_timeout_s") or 60))
    except Exception as e:  # noqa: BLE001
        log(f"server release of {job_id} failed (results are already local): {e}")
        return None
    if status and status < 300 and isinstance(data, dict):
        freed = int(data.get("freed_bytes") or 0)
        if freed:
            log(f"server released {job_id}: {freed / 1048576:.1f} MB freed")
        return data
    log(f"server release of {job_id} returned {status}: {(txt or '')[:200]}")
    return None


def _post_multipart(svc: dict, path: str, fields: dict,
                    files: list[tuple[str, str]], progress=None,
                    timeout: float | None = None, _attempt: int = 0) -> tuple[int, dict, str]:
    """Stream N files as multipart/form-data, reporting bytes as they go out.

    http.client rather than requests: the packaged app ships no third-party HTTP
    stack and a 465 MB body must be streamed, never read into memory.
    """
    boundary = "----dp" + uuid.uuid4().hex
    chunks: list[bytes] = []
    for k, v in (fields or {}).items():
        chunks.append((f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n"
                       f"{v}\r\n").encode("utf-8"))
    file_heads: list[tuple[bytes, Path, str]] = []
    total = sum(len(c) for c in chunks)
    for src, arc in files:
        p = Path(src)
        head = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"bundle\"; "
                f"filename=\"{Path(arc).name}\"\r\n"
                f"Content-Type: application/zip\r\n\r\n").encode("utf-8")
        file_heads.append((head, p, arc))
        total += len(head) + p.stat().st_size + 2
    # Each part already ends in CRLF. A second CRLF becomes part of the ZIP.
    tail = f"--{boundary}--\r\n".encode("utf-8")
    total += len(tail)

    conn = _conn(svc, timeout)
    try:
        try:
            conn.putrequest("POST", path)
            conn.putheader("Content-Type", f"multipart/form-data; boundary={boundary}")
            conn.putheader("Content-Length", str(total))
            conn.putheader("Connection", "close")
            conn.endheaders()
            for c in chunks:
                conn.send(c)
            sent = 0
            chunk = 1 << 20
            for head, p, _arc in file_heads:
                conn.send(head)
                sent += len(head)
                with p.open("rb") as fh:
                    while True:
                        buf = fh.read(chunk)
                        if not buf:
                            break
                        conn.send(buf)
                        sent += len(buf)
                        if progress:
                            progress(sent, total)
                conn.send(b"\r\n")
                sent += 2
            conn.send(tail)
            r = conn.getresponse()
            body = r.read()
            code = r.status
        except OSError as e:
            # Auto-resume through outages (user requirement): a dropped link
            # mid-upload is transient, not fatal. The server never creates a job
            # from a truncated body (Content-Length mismatch), so re-sending the
            # whole archive is safe and idempotent. Backoff 2s..60s, bounded by
            # NET_RETRY_MAX_S (default: a full day of patience).
            cap = float(os.getenv("NET_RETRY_MAX_S", "86400"))
            if _attempt * 2 >= cap:
                raise RuntimeError(f"cannot reach {svc.get('host')}:{svc.get('port')} "
                                   f"({e}) after {cap}s of retries")
            wait = min(60.0, 2.0 * (2 ** min(_attempt, 5)))
            log(f"net: upload interrupted ({e}); retrying in {wait:.0f}s "
                f"(attempt {_attempt + 1})")
            time.sleep(wait)
            return _post_multipart(svc, path, fields, files, progress, timeout,
                                  _attempt + 1)
    finally:
        try:
            conn.close()
        except Exception:  # noqa: BLE001
            pass
    text = body.decode("utf-8", "replace")
    try:
        data = json.loads(text) if text.strip() else {}
    except Exception:
        data = {"raw": text[:2000]}
    return code, data if isinstance(data, dict) else {"data": data}, text


def _read_server(bundle: Path) -> dict:
    """Last server-side outcome for this bundle.

    Two files, one meaning: server_result.json is a finished job, upload_state.json
    is the failure that never got that far. Without the second one a refused
    upload would leave the row reading "not sent" again, which hides the reason.

    Both can be on disk at once - a bundle succeeds, is re-sent, and fails - so the
    newest file wins. Giving server_result.json priority would let a stale success
    hide a fresh failure.
    """
    best: tuple[float, dict] = (-1.0, {})
    for rel in (f"{SLAM_DIR}/server_result.json",
                f"{SLAM_DIR}/upload_state.json",
                "server_result.json", "upload_state.json",
                f"{_LEGACY_ANN}/server_result.json",
                f"{_LEGACY_ANN}/upload_state.json"):
        p = bundle / rel
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        try:
            stamp = p.stat().st_mtime
        except OSError:
            stamp = 0.0
        if stamp >= best[0]:
            best = (stamp, data)
    return best[1]


def _failure_hint(detail: dict) -> str:
    """Say whose fault it probably is, when the evidence allows it.

    ``format_valid`` means the server looked inside our archive and found every
    file the profile needs. Dying seconds later is then the solver host, not the
    recording - that difference is what a user needs before re-recording a session.
    """
    if not isinstance(detail, dict):
        return ""
    v = (detail.get("validation") or {}).get("status")
    ran = detail.get("ran_s")
    if v in ("format_valid", "valid", "ok") and isinstance(ran, (int, float)) and ran < 10:
        return f"format accepted, solver host failed after {ran:.1f} s - not the bundle"
    return ""


def _failure_hint_zh(detail: dict) -> str:
    """_failure_hint 的中文版，判据完全一致。

    两份文案由同一个判据驱动，而不是各自重写一遍规则：哪天判据要改，改一处
    两边就都跟着变。翻译只发生在措辞层。
    """
    if not isinstance(detail, dict):
        return ""
    v = (detail.get("validation") or {}).get("status")
    ran = detail.get("ran_s")
    if v in ("format_valid", "valid", "ok") and isinstance(ran, (int, float)) and ran < 10:
        return f"格式校验已通过，是解算机在 {ran:.1f} 秒后挂掉的 —— 不是这个包的问题，直接重传"
    return ""


def _shape_server(srv: dict) -> dict:
    """The row-level view of one server record.

    Both shelves keep the same two files (``slam/server_result.json`` for a
    finished job, ``slam/upload_state.json`` for one that stopped earlier), so
    the shaping lives here: the raw shelf used to return an empty dict and the
    bundle shelf a full one, which is why one of them said "not sent" no matter
    what had actually happened.
    """
    if not srv:
        return {}
    val = _validation_of(srv)
    return {
        "job_id": srv.get("job_id") or srv.get("batch_id") or srv.get("id"),
        "status": srv.get("status") or srv.get("state"),
        "at": srv.get("at"),
        "message": srv.get("message") or srv.get("error"),
        "files": [f.get("name") if isinstance(f, dict) else f
                  for f in (srv.get("files") or [])][:20],
        "url": srv.get("url"),
        # what the server made of the archive: its verdict and the counts it
        # got by actually opening the files (frames, imu rows, cameras)
        "format": val.get("status"),
        "frames": val.get("frame_count"),
        "cameras": val.get("camera_count"),
        # Why it stopped, in the terms a person can act on. ``detail`` is what
        # _write_upload_state() kept at the moment of failure (the server's own
        # validation verdict, the command it ran, how long it ran for), and
        # ``hint`` is the attribution computed from it. Without these the row
        # could only say "upload failed", which does not tell an operator whether
        # to re-record a take or just press send again.
        "detail": srv.get("detail") if isinstance(srv.get("detail"), dict) else {},
        "hint": srv.get("hint") or "",
        "upload_name": srv.get("upload_name") or "",
        "finished_at": srv.get("finished_at") or srv.get("at") or "",
    }


def _validation_of(info: dict) -> dict:
    """The format verdict, wherever the caller's record keeps it.

    A live poll carries ``validation`` at the top level; a saved
    ``server_result.json`` wraps the whole answer under ``result``.
    """
    if not isinstance(info, dict):
        return {}
    val = info.get("validation")
    if not isinstance(val, dict):
        val = (info.get("result") or {}).get("validation")
    return val if isinstance(val, dict) else {}


def _item(bundle: Path) -> dict:
    files, size = _tree_size(bundle)
    meta = _meta(bundle)
    ann = _read_annotation(bundle)
    srv = _read_server(bundle)
    sn = str(meta.get("serial") or _sn_from_name(bundle.name))
    # Only the capture takes. The output directories are ours, not capture steps -
    # listing them made every row read "annotation · internal", which looks like a
    # capture the operator never performed. Includes the pre-split name so an old
    # bundle does not suddenly show "annotation" as a take.
    takes = ([d.name for d in sorted(bundle.iterdir())
              if d.is_dir() and d.name not in _HIDDEN_DIRS and not d.name.startswith(".")]
             if bundle.is_dir() else [])
    ready = {}
    for key in PROFILE_KEYS:
        ready[key] = not missing_for(bundle, key)
    cam = ann.get("camera") or {}
    imu = ann.get("imu") or {}
    with _LOCK:
        local_jobs = [j for j in JOBS.values()
                      if j.get('kind') == 'annotate' and j.get('status') == 'running'
                      and bundle.name in (j.get('items') or {})]
        local_job = dict(local_jobs[-1]['items'][bundle.name]) if local_jobs else None
    return {
        "local_job": local_job,
        "name": bundle.name,
        "dir": str(bundle),
        "serial": sn,
        "created": meta.get("created") or datetime.fromtimestamp(
            (bundle / "bundle.json").stat().st_mtime if (bundle / "bundle.json").exists()
            else bundle.stat().st_mtime).strftime("%Y-%m-%dT%H:%M:%S"),
        "files": files,
        "bytes": size,
        "mb": round(size / 1048576.0, 1),
        "takes": takes,
        "label": str(meta.get("label") or ""),
        "annotation": {
            "done": (bool(ann) and ann.get('ok', True)
                     and cam.get('status') not in ('failed', 'missing')
                     and imu.get('status') not in ('failed', 'missing', 'pending')
                     and (ann.get('corners') or {}).get('status') != 'failed'
                     and not (calib_local(bundle) / 'invalidated.json').exists()),
            "at": ann.get("created"),
            "verdict": ann.get("verdict"),
            "camera": {"status": cam.get("status"), "source": cam.get("source"),
                       "rms_px": cam.get("rms_px")},
            "imu": {"status": imu.get("status"), "rate_hz": imu.get("rate_hz"),
                    "six_faces": imu.get("six_faces"),
                    "positions": imu.get("segment_count"), "g": imu.get("g_true_mps2"),
                    "residual": (imu.get("solved") or {}).get("residual_after_mps2")},
            "notes": ann.get("notes") or [],
        },
        "ready": ready,
        # A bundle assembled after the second take is not uploadable yet: the
        # folder is valid and its local solves can already run, but the third take
        # is what goes to the server. The shelf greys the button instead of letting
        # the operator find out through a data check.
        "partial": bool(meta.get("partial")),
        "missing": {k: missing_for(bundle, k) for k in PROFILE_KEYS},
        "server": _shape_server(srv),
        "precheck": _read_precheck(bundle, "bundle"),
    }


def list_bundles(source: str | None = None) -> dict:
    base = bundles_dir()
    if source == "raw":
        # Raw pulls: one folder per capture session, straight from the device.
        # There is nothing to annotate yet, so every row reports that honestly
        # rather than pretending to be a bundle.
        raw = source_dirs().get("raw")
        if not raw:
            return {"ok": True, "dir": "", "bundles": [], "job": active_job() or _last_job(),
                    "history": [], "source": "raw", "sources": source_dirs(),
                    "error": "no raw source configured (source_dir in config.json)"}
        base = Path(raw)
        if not base.is_dir():
            return {"ok": True, "dir": str(base), "bundles": [], "job": active_job() or _last_job(),
                    "history": [], "source": "raw", "sources": source_dirs(),
                    "error": f"raw source is missing: {base}"}
        items = []
        for p in sorted(base.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
            # dp_pull_* is this program's own download staging, not a capture. The
            # newest-session helper already skips it; the list has to agree or a
            # half-finished pull shows up as a bundle with no streams in it.
            if not p.is_dir() or p.name.startswith(".") or p.name.startswith("dp_pull_"):
                continue
            try:
                items.append(_raw_item(p))
            except Exception as e:  # noqa: BLE001
                items.append({"name": p.name, "dir": str(p), "serial": "", "raw": True,
                              "error": f"{type(e).__name__}: {e}", "mb": 0, "files": 0,
                              "takes": [], "ready": {}, "missing": {}, "annotation": {},
                              "server": {}})
        return {"ok": True, "dir": str(base), "bundles": items,
                "job": active_job() or _last_job(), "source": "raw",
                "sources": source_dirs(),
                "history": [j for j in list(JOBS.values())[-8:] if j.get("status") != "running"]}
    items = []
    for p in sorted(base.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
        if not p.is_dir() or p.name.startswith("."):
            continue
        try:
            items.append(_item(p))
        except Exception as e:  # noqa: BLE001 - one unreadable bundle must not blank the shelf
            items.append({"name": p.name, "dir": str(p), "serial": "", "error": f"{type(e).__name__}: {e}",
                          "mb": 0, "files": 0, "takes": [], "ready": {}, "missing": {},
                          "annotation": {}, "server": {}})
    return {"ok": True, "dir": str(base), "bundles": items,
            # the finished job is returned too: a failed upload must stay readable
            # on the page instead of vanishing the moment the poll sees "not running"
            "job": active_job() or _last_job(), "source": "bundle",
            "sources": source_dirs(),
            "history": [j for j in list(JOBS.values())[-8:] if j.get("status") != "running"]}


def _raw_item(p: Path) -> dict:
    """One device pull, described in the same shape the table already reads."""
    files = [x for x in p.iterdir() if x.is_file()]
    total = sum(x.stat().st_size for x in files)
    names = {x.name for x in files}
    streams = sorted({n.split(".")[0] for n in names if n.endswith(".mp4")})
    yaml_name = next((n for n in names if n.startswith("camera_param")), None)
    return {
        "name": p.name,
        "dir": str(p),
        "raw": True,
        "serial": (yaml_name or p.name).replace("camera_param_", "").replace(".yaml", ""),
        "mb": round(total / 1048576, 1),
        "files": len(files),
        "takes": streams[:6],
        "created": datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec="seconds"),
        "ready": {},
        "missing": {},
        "annotation": {"status": "not-a-bundle",
                       "note": "raw device pull; annotate/calibrate need the three-take layout"},
        # The SLAM upload speaks for the server on this shelf, and it writes into
        # the capture's own slam/ folder. Returning {} here made every pull read
        # "not sent" even when its trajectory was already downloaded.
        "server": _shape_server(_read_server(p)),
        "precheck": _read_precheck(p, "raw"),
    }
