"""Local camera/IMU calibration and shared motion-take corner observations.

This is the part that runs on this machine, by itself, as soon as a bundle has
both of its first two takes. It needs no server, no GPU and no Kalibr - which is
exactly why it is its own module: it writes ``calibration/local/*`` and the upload
later carries those numbers. Once Relative_pose arrives, its raw 2D corners are
also cached here for both models. That cache does not fit camera-IMU poses.

What it writes, all under ``calibration/``:

  local/camera_param_<sn>.yaml   intrinsics, distortion, stereo extrinsics, in the
                                 factory's own schema so anything that reads the
                                 vendor file reads this one
  local/annotations.json         what the upload sends as its ``annotations``
  local/calibration_report.json  the solver's own numbers and verdicts
  local/corners/Relative_pose/   shared raw 2D corners, exact timestamps and provenance
  result/01-factory.yaml         the vendor baseline, copied byte for byte
  result/02-ours.yaml            this rig, same schema
  result/03-compare.yaml         the two side by side

It used to sit in ``bundle_jobs.py`` beside the SLAM upload, so a change to the
trajectory path could break the camera solve. The two now share only
``bundle_core``.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import bundle_core as core
import board_config
from compatibility.imu_csv import samples
from bundle_core import (
    CALIB_DIR, CTX, JOBS, PROFILES, PROFILE_KEYS, _Cancelled, _HIDDEN_DIRS, _LOCK,
    _atomic_json, _bundle_dir, _camera_take, _find_in, _imu_csvs, _item_patch, _job,
    _meta, _now, _overall, _read_annotation, _serial, _take_dir, calib_dir,
    calib_local, calib_result, log, missing_for,
)

def _num(x, digits=6):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    if v != v or v in (float("inf"), float("-inf")):
        return None
    return round(v, digits)


def _read_sensor_csv(path: Path, cols: int = 3) -> dict:
    """One pass over a capture-app sensor csv: timestamps in ns + N floats.

    Plain csv, no numpy: the packaged exe has no numpy and an annotation that
    needs the bundled env would fail on exactly the machine that needs it most.
    """
    ts: list[int] = []
    rows: list[tuple[float, ...]] = []
    try:
        for t, values in samples(path):
            ts.append(t)
            rows.append(tuple(float(v) for v in values[:cols]))
    except (OSError, ValueError) as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}
    n = len(ts)
    if n < 10:
        return {"ok": False, "error": f"only {n} samples", "samples": n}
    dts = [(ts[i + 1] - ts[i]) / 1e6 for i in range(n - 1)]  # ms
    dts_sorted = sorted(dts)
    dur = (ts[-1] - ts[0]) / 1e9
    rate = (n - 1) / dur if dur > 0 else 0.0
    median = dts_sorted[len(dts_sorted) // 2]
    mean = sum(dts) / len(dts)
    var = sum((d - mean) ** 2 for d in dts) / len(dts)
    means = [sum(r[i] for r in rows) / n for i in range(cols)]
    stds = []
    for i in range(cols):
        m = means[i]
        stds.append((sum((r[i] - m) ** 2 for r in rows) / n) ** 0.5)
    nonmono = sum(1 for d in dts if d <= 0)
    return {"ok": True, "samples": n, "duration_s": _num(dur, 3), "rate_hz": _num(rate, 3),
            "dt_median_ms": _num(median, 4), "dt_jitter_ms": _num(var ** 0.5, 4),
            "max_gap_ms": _num(dts_sorted[-1], 2), "non_monotonic": nonmono,
            "mean": [_num(v) for v in means], "std": [_num(v, 5) for v in stds],
            "_ts": ts, "_rows": rows}


# Native calibrate_imu.py owns the numerical solve; this layer publishes it.

def _imu_annotation(bundle: Path, sn: str, write=True) -> dict:
    """Annotate the canonical native IMU solve; never fit a second, different model."""
    report = _report_of(bundle).get("imu_intrinsics") or {}
    if report.get("schema_version", 0) < 2:
        return {"status": "pending", "method": "canonical native IMU calibration",
                "error": "rerun local calibration to generate schema_version 2 IMU results"}
    acc = report.get("accel_scale_misalignment") or {}
    static = report.get("static") or {}
    after = acc.get("gravity_rms_m_s2")
    solved = {"acc_scale": acc.get("scale"), "acc_bias": report.get("accel_bias"),
              "residual_after_mps2": after, "factory_prior_in_objective": False}
    ok = acc.get("status") == "ok" and after is not None and after < .12
    res = {"status": "ok" if ok else "warn", "schema_version": 2,
           "method": "canonical native IMU calibration; fixed gravity reference",
           "rate_hz": (report.get("rate_hz") or {}).get("gyro"),
           "duration_s": report.get("duration_s"), "settled_s": static.get("seconds"),
           "segments": report.get("static_segments", []),
           "segment_count": static.get("windows"), "six_faces": acc.get("orientations"),
           "g_true_mps2": report.get("gravity_reference_m_s2"), "solved": solved,
           "gyro_bias_rad_s": report.get("gyro_bias"), "allan": report.get("allan"),
           "warnings": report.get("warnings", [])}
    out = calib_local(bundle, create=True) / "imu_calib.yaml"
    lines = ["# Canonical native result; a_true = M @ (raw - bias); gyro units rad/s",
             f"sn: {sn}", "schema_version: 2",
             f"g_true: {report.get('gravity_reference_m_s2')}"]
    for key, value in (("Imu.acc_scale", acc.get("scale")),
                       ("Imu.acc_bias", report.get("accel_bias")),
                       ("Imu.gyro_bias", report.get("gyro_bias"))):
        lines.append(key + ": " + json.dumps(value))
    if write:
        out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    res["yaml"] = str(out)
    return res


def _smooth(col: list[float], win: int) -> list[float]:
    """Box filter. Zero-crossing counting on a raw 1 kHz gyro counts sensor noise,
    not the operator's rotation, and reports a confident wrong frequency."""
    win = max(1, int(win))
    if win <= 1:
        return list(col)
    out = []
    acc = 0.0
    for i, v in enumerate(col):
        acc += v
        if i >= win:
            acc -= col[i - win]
        out.append(acc / min(i + 1, win))
    return out


def _motion(g: dict) -> dict:
    """Is this take actually exercising all three axes at 1-3 Hz?

    Zero crossings of the smoothed, mean-removed gyro signal give the dominant
    frequency without an FFT; the per-axis standard deviation says whether an
    axis moved at all (a take that only waves about x cannot identify the other
    two).
    """
    rows = g.get("_rows") or []
    dur = float(g.get("duration_s") or 0)
    rate = float(g.get("rate_hz") or 0)
    if len(rows) < 60 or dur <= 0:
        return {"ok": False, "error": "not enough samples"}
    win = max(3, int(rate * 0.01)) if rate else 3
    axes = []
    for k in range(3):
        raw = [r[k] for r in rows]
        m = sum(raw) / len(raw)
        sd = (sum((v - m) ** 2 for v in raw) / len(raw)) ** 0.5
        col = _smooth(raw, win)
        zc = sum(1 for i in range(1, len(col)) if (col[i - 1] - m) * (col[i] - m) < 0)
        freq = zc / (2.0 * dur)
        axes.append({"axis": "xyz"[k], "std_dps": _num(sd, 3),
                     "peak_dps": _num(max(abs(v - m) for v in raw), 3),
                     "freq_hz": _num(freq, 3), "moving": bool(sd > 0.5)})
    moving = sum(1 for a in axes if a["moving"])
    in_band = sum(1 for a in axes if 0.6 <= (a["freq_hz"] or 0) <= 4.0 and a["moving"])
    return {"ok": moving >= 2 and in_band >= 2, "axes": axes,
            "moving_axes": moving, "in_band_axes": in_band}


def _report_of(bundle: Path) -> dict:
    for p in (calib_local(bundle) / "calibration_report.json",
              bundle / CALIB_DIR / "calibration_report.json",
              bundle / "camera" / "calibration_report.json"):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            continue
    return {}


def _camera_annotation(report: dict) -> dict:
    cams = report.get("cameras") or {}
    qual = report.get("qualification") or {}
    per = {}
    rms = []
    for name, c in cams.items():
        q = qual.get(name) or {}
        r = _num(c.get("rms_px"), 4)
        if r is not None:
            rms.append(r)
        per[name] = {"rms_px": r, "rms_p95_px": _num(c.get("rms_p95_px"), 4),
                     "coverage": _num(100.0 * float(c.get("coverage_frac") or 0), 1),
                     "verdict": q.get("verdict") or c.get("verdict"),
                     "model": c.get("model"),
                     "intrinsics_source": c.get("intrinsics_source")}
    ex = (report.get("extrinsics_table") or {}).get("rows") or []
    sampling = report.get('sampling_qualification')
    if sampling is not None and not sampling.get('qualified'):
        for row in per.values():row['verdict'] = 'fail'
    return {"channels": per, "extrinsics": ex[:12], "sampling_qualification": sampling,
            "rms_px": _num(max(rms), 4) if rms else None,
            "verdict": "ok" if per and all((v.get("verdict") or "pass").lower()
                                           not in ("fail", "failed") for v in per.values())
            else ("warn" if per else "unknown")}


def _solve_camera(bundle: Path, cam: Path, board: dict, cameras: list, job: dict, name: str,
                  sn: str, timeout_s: float = 1800) -> dict:
    """Run the native calibrator on this take and wait for its report.

    The calibrator is a subprocess managed by mvis_bridge; it is polled through
    the injected ``job_get`` so this module stays free of solver details.
    """
    run = CTX.get("win_calibrate")
    get = CTX.get("job_get")
    if not run:
        return {"ok": False, "error": "the local calibrator is not wired up"}
    if not board or not float(board.get("tag_size") or 0):
        return {"ok": False, "error": "no board geometry: fill in tag size first"}
    # Default to the RGB fisheye pair: it is the camera this project calibrates,
    # and a mono fallback here silently produced calibrations for cameras the rest
    # of the pipeline never asks about.
    cam_list = [c for c in (cameras or []) if c] or ["rgb_left_camera", "rgb_right_camera"]
    # The bundle holds three takes and each one measures something different:
    #   camera/        board sweep      -> intrinsics, distortion, extrinsics
    #   imu/           six still faces  -> IMU intrinsics (bias, Allan noise)
    #   Relative_pose/ three-axis turn  -> T_cam_imu, time offset, lever arm
    # Handing the sweep to all three stages is why T_cam_imu kept failing: the
    # sweep rotates at ~3 deg/s, the gate needs a real angular rate. Pass the
    # dedicated takes through so each stage reads the recording made for it.
    imu_take = _take_dir(bundle, "imu")
    rel_take = _take_dir(bundle, "Relative_pose")
    dirty = _dirty_steps(bundle)
    options = {"cameras": cam_list}
    if dirty and local_inputs_status(bundle, board, allow_invalidated=True)['ok']:
        if 'camera' not in dirty:
            options['reuse_camera_dir'] = str(calib_local(bundle))
        elif 'imu' not in dirty:
            options['reuse_imu_report'] = str(calib_local(bundle) / 'calibration_report.json')
    prefix = 'imu' if options.get('reuse_camera_dir') else 'camera'
    try:
        started = run([str(cam)], board, options,
                      imu_session=str(imu_take) if imu_take else None,
                      rel_session=str(rel_take) if rel_take else None)
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}
    jid = started.get("id")
    job['calibrator_job_id'] = jid
    jdir = Path(started.get("dir") or "")
    _item_patch(job, name, message=f"{prefix}: local calibrator {jid} started", pct=72 if prefix == 'imu' else 12)
    deadline = time.time() + float(timeout_s)
    status = "running"
    err = None
    while time.time() < deadline:
        if job.get("cancel"):
            import mvis_bridge
            mvis_bridge._ensure_jobs().cancel(jid)
            return {"ok": False, "error": "cancelled"}
        time.sleep(3)
        info = get(jid) if get else None
        if not info:
            continue
        status = str(info.get("status") or "running")
        # the job log interleaves [hb] heartbeats with tool output; the heartbeat
        # says "still alive", the tool line says what is actually happening
        tail = [x for x in (info.get("tail") or [])
                if str(x).strip() and not str(x).lstrip().startswith("[hb]")]
        if tail:
            _item_patch(job, name, message=f"{prefix}: {str(tail[-1])[:160]}")
        if status in ("succeeded", "failed", "cancelled", "canceled"):
            err = info.get("error")
            break
    if status != "succeeded":
        return {"ok": False, "error": err or f"calibrator ended as {status}"}

    res_dir = jdir / cam.name
    deadline = time.time() + 120
    while time.time() < deadline and not (res_dir / "calibration_report.json").is_file():
        time.sleep(2)
    if not (res_dir / "calibration_report.json").is_file():
        cands = sorted(jdir.glob("*/calibration_report.json"),
                       key=lambda p: p.stat().st_mtime) if jdir.is_dir() else []
        if not cands:
            return {"ok": False, "error": f"no calibration_report.json under {jdir}"}
        res_dir = cands[-1].parent

    _publish_local(bundle, res_dir, sn, _factory_of(bundle, sn))
    report = _report_of(bundle)
    return {"ok": True, "result_dir": str(res_dir), "job": jid,
            "camera": _camera_annotation(report),
            "yaml": str(calib_local(bundle) / f"camera_param_{sn}.yaml")}


def _publish_local(bundle: Path, res_dir: Path, sn: str, factory) -> dict:
    """Write a finished local solve into calibration/local/ and result/.

    Split out because two callers need exactly this: the full joint run (which
    then uploads) and the camera-only run (which stops here). Duplicating it is
    how the two modes drift - one would get the IMU intrinsics, the other the
    factory seed, and neither would say so.
    """
    out_local = calib_local(bundle, create=True)
    out_result = calib_result(bundle, create=True)
    done: dict = {"local": str(out_local), "result": str(out_result)}

    # The dual solver is the sole producer. Never substitute factory measurements.
    manifest = json.loads((res_dir / "model_runs.json").read_text(encoding="utf-8"))
    if not manifest.get("ok") or not all((manifest.get("models", {}).get(m) or {}).get("ok")
                                        for m in ("equidistant",)):
        raise ValueError("the equidistant camera model is required")
    recorded = _board_of(bundle)
    for model in ("equidistant",):
        report = json.loads((res_dir / "models" / model / "calibration_report.json").read_text(encoding="utf-8"))
        board_config.assert_same(recorded, report["target"])
    if (out_local / 'calibration_report.json').is_file():
        history = bundle / 'calibration/history' / ('local-' + datetime.now().strftime('%Y%m%dT%H%M%S.%f'))
        history.mkdir(parents=True, exist_ok=True)
        shutil.move(str(out_local), str(history / 'local'))
        if any(out_result.iterdir()):
            shutil.move(str(out_result), str(history / 'result'))
        out_local.mkdir(parents=True, exist_ok=True)
        out_result.mkdir(parents=True, exist_ok=True)
        # Keep invalidation until the entire local update has succeeded.
        if (history / 'local/invalidated.json').is_file():
            shutil.copy2(history / 'local/invalidated.json', out_local / 'invalidated.json')
        # Camera-model refits do not invalidate model-independent pixel observations.
        if (history / 'local/corners').is_dir():
            shutil.copytree(history / 'local/corners', out_local / 'corners')
    shutil.copytree(res_dir / "models", out_local / "models", dirs_exist_ok=True)
    for name in ("model_runs.json", "calibration_report.json", "imu0_intrinsics.yaml", "imu_summary.json"):
        source = res_dir / name
        if source.is_file():
            shutil.copy2(source, out_local / name)
    shutil.copy2(res_dir / "camera_param.yaml", out_local / f"camera_param_{sn}.yaml")
    shutil.copy2(res_dir / "camera_param.yaml", out_result / "02-ours.yaml")
    if factory and Path(factory).is_file():
        shutil.copy2(factory, out_result / "01-factory.yaml")
    import calib_jobs
    calib_jobs._publish_combined(bundle)

    # Publish the answer under the serial, after result/ is complete, so a
    # half-written set never lands in the serial shelf. The run is stamped with
    # the moment the solver finished - the report file's mtime, since the report
    # itself carries no timestamp field - rather than "now", so the folder name
    # answers "when were these numbers measured", and the joint run hours later
    # files under its own, later stamp instead of being mistaken for this one.
    try:
        report = res_dir / "calibration_report.json"
        at = (datetime.fromtimestamp(report.stat().st_mtime).strftime("%Y-%m-%dT%H:%M:%S")
              if report.is_file() else None)
        done["serial"] = archive_by_serial(bundle, at=at)
    except Exception as e:  # noqa: BLE001 - the bundle copy is the source of truth
        log(f"serial archive failed for {bundle.name}: {e}")
        done["serial_error"] = str(e)
    return done


def _factory_of(bundle: Path, sn: str) -> Path | None:
    """The device's own yaml inside this bundle: the prior the export compares to."""
    for p in sorted(bundle.rglob("camera_param*.y*ml")):
        if (p.is_file() and (not sn or sn in p.name)
                and not _HIDDEN_DIRS & set(p.parts)):
            return p
    d = Path(CTX.get("original_dir") or (Path(CTX.get("root") or ".") / "Original_result"))
    if sn and d.is_dir():
        hits = sorted(d.glob(f"{sn}_*.y*ml"))
        if hits:
            return hits[-1]
    return None


def seed_factory_result(bundle: Path) -> Path | None:
    """Put 01-factory.yaml in result/ as soon as the container exists.

    The vendor file is not something a solve produces - it arrives with the data.
    Waiting for a calibration run to copy it in meant result/ stayed empty for a
    bundle nobody had calibrated yet, which reads as "this device has no factory
    calibration" when the file has been sitting in the take all along.

    Byte-for-byte, no re-serialisation: the whole point of 01 is being the
    untouched reference that 02 and 03 are diffed against.

    Idempotent: a bundle whose factory file is later found differently (re-pull,
    re-flash) keeps the first one, because 02/03 may already refer to it.
    """
    dst = calib_result(bundle, create=True) / "01-factory.yaml"
    if dst.is_file():
        return dst
    src = _factory_of(bundle, _serial(bundle))
    if src is None or not Path(src).is_file():
        return None
    try:
        shutil.copy2(src, dst)
        return dst
    except OSError as e:
        log(f"seed 01-factory failed for {bundle.name}: {e}")
        return None


def serial_shelf(serial: str = "") -> Path:
    """Where one device's finished calibrations live: Calibration_results/<serial>.

    A different thing from the old Calibration_results/<timestamp>-wincalib-<id>/
    scratch runs, which only recorded *that a solve happened*. This shelf records
    *what the device's calibration is*, addressed by serial, so any bundle from
    the same device can be run against numbers that were measured on that very
    device.

    Layout inside one serial:

        <serial>/<Ymd-His>/01-factory.yaml ... source.json    one calibration
        <serial>/<Ymd-His>-2/...                             same second, second result
        <serial>/02-ours.yaml                                 pre-2026-11 flat layout

    Several entries per device on purpose. A device is calibrated more than once
    over its life (new lens, new board, a take that finally worked), and every
    one of those results stays: SLAM picks the one it wants from a list, so
    nothing here may be silently replaced or pruned.

    The root follows jobs_root (config's mvis.work_dir), so a machine that keeps
    its calibration output on another disk keeps it there.
    """
    root = Path(CTX.get("jobs_root") or (Path(CTX.get("root") or ".") / "Calibration_results"))
    return (root / serial) if serial else root


# The three (plus two) files that make up one calibration. 04/05 exist only for
# a joint solve, so they are optional at the shelf: their absence means "this
# entry is a camera-only result", which is a real thing the operator may pick.
SHELF_FILES = ("01-factory.yaml", "02-ours.yaml", "03-compare.yaml")


def _run_dir_has_calibration(d: Path) -> bool:
    """Whether this folder is a complete, usable calibration."""
    return (d / "02-ours.yaml").is_file()


def _stamp(at: str | None = None) -> str:
    """``2026-11-09T16:35:00`` -> ``20261109-163500`` (or now when absent).

    Folder names are the run ids and sort lexicographically = chronologically,
    which is what lets "the newest calibration" be a ``sorted()[-1]`` instead of
    a stat() race in which a touched file reorders the list.
    """
    text = str(at or "").strip()
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M",
                "%Y-%m-%d_%H-%M-%S", "%Y%m%d-%H%M%S"):
        try:
            return datetime.strptime(text, fmt).strftime("%Y%m%d-%H%M%S")
        except ValueError:
            continue
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def _fingerprint(d: Path) -> str:
    """Content hash of the deliverables, to recognise a re-archived identical set.

    Archiving the same result twice must not grow the shelf: the joint solve and
    the local solve both publish, and a re-run that produced byte-identical
    numbers is the same calibration, not a new one. Hashing the *content* (not
    mtime, not the name) is what makes that judgement stable.
    """
    h = hashlib.sha256()
    for name in SHELF_FILES:
        path = d / name
        h.update(name.encode("utf-8"))
        try:
            h.update(path.read_bytes() if path.is_file() else b"\0absent")
        except OSError:
            h.update(b"\0unreadable")
    return h.hexdigest()[:16]


def _has_cam_imu(d: Path) -> bool:
    """Whether 02-ours.yaml carries a live ``T_cam_imu``.

    A camera-only result keeps the field commented out ("withheld"), and a SLAM
    run against such a file fails on the inertial init. The picker marks these
    so the operator does not choose one and then wonder why the upload failed.
    """
    try:
        for line in (d / "02-ours.yaml").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lstrip().startswith("#"):
                continue
            if re.match(r"^\s*T_cam_imu\s*:", line):
                return True
    except OSError:
        return False
    return False


def _shelf_entry(d: Path, serial: str) -> dict | None:
    """One shelf row from a run folder, or None when it is not a calibration."""
    if not d.is_dir() or d.name.startswith(".") or not _run_dir_has_calibration(d):
        return None
    prov = {}
    try:
        prov = json.loads((d / "source.json").read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 - a hand-made entry has no provenance file
        pass
    at = str(prov.get("at") or prov.get("archived") or "")
    return {
        "id": d.name,
        "serial": serial,
        "dir": str(d),
        "at": at,
        "stamp": _stamp(at) if at else d.name,
        "bundle": prov.get("bundle"),
        "fingerprint": prov.get("fingerprint"),
        "kb": round(sum(p.stat().st_size for p in d.rglob("*")
                        if p.is_file()) / 1024.0, 1),
        "has_factory": (d / "01-factory.yaml").is_file(),
        "has_ours": True,
        "has_compare": (d / "03-compare.yaml").is_file(),
        "has_camchain": (d / "04-kalibr-camchain.yaml").is_file(),
        "has_cam_imu": _has_cam_imu(d),
    }


def shelf_runs(serial: str) -> list[dict]:
    """Every calibration this device has on the shelf, newest first.

    Both layouts are read: a timestamped subfolder (current) and the flat
    ``<serial>/02-ours.yaml`` written before 2026-11. The flat one appears as an
    entry whose id is its source.json stamp, so the list the SLAM picker shows is
    complete even for a shelf written by an older build.
    """
    sn = str(serial or "").strip()
    if not sn:
        return []
    root = serial_shelf(sn)
    if not root.is_dir():
        return []
    out: list[dict] = []
    for child in sorted(root.iterdir()):
        entry = _shelf_entry(child, sn)
        if entry is not None:
            out.append(entry)
    flat = _shelf_entry(root, sn)
    if flat is not None:
        # the folder itself holds the files; name the row after its stamp so it
        # sorts alongside the timestamped runs instead of landing at the bottom
        flat["id"] = flat["stamp"]
        out.append(flat)
    out.sort(key=lambda e: (e.get("stamp") or "", e.get("id") or ""), reverse=True)
    return out


def latest_run(serial: str) -> dict | None:
    """The newest calibration for this device, or None."""
    runs = shelf_runs(serial)
    return runs[0] if runs else None


def shelf_run(serial: str, run_id: str) -> dict | None:
    """One named calibration of this device, or None when it is not on the shelf."""
    rid = str(run_id or "").strip()
    if not rid:
        return latest_run(serial)
    for entry in shelf_runs(serial):
        if entry.get("id") == rid:
            return entry
    return None


def run_yaml(serial: str, run_id: str = "") -> Path | None:
    """``02-ours.yaml`` of one shelf run; the newest when ``run_id`` is empty."""
    sn = str(serial or "").strip()
    if not sn:
        return None
    rid = str(run_id or "").strip()
    if rid:
        for entry in shelf_runs(sn):
            if entry.get("id") == rid:
                p = Path(entry["dir"]) / "02-ours.yaml"
                return p if p.is_file() else None
        return None
    entry = latest_run(sn)
    if not entry:
        return None
    p = Path(entry["dir"]) / "02-ours.yaml"
    return p if p.is_file() else None


def archive_by_serial(bundle: Path, at: str | None = None) -> dict:
    """File a finished result/ set under Calibration_results/<serial>/<Ymd-His>/.

    Rules, in the order they are applied:

      * Identical content is not filed twice. The same solution reaches this
        function from two places (the local camera solve and the joint solve),
        and a re-run that reproduced the same bytes is the same calibration.
        Compared by content fingerprint, not by name or mtime, so a repeat is
        recognised however much time passed.
      * Different content always gets its own folder. No expiry, no "keep the
        last N", no overwrite: a device accumulates one folder per distinct
        result, forever. SLAM then chooses from that list.
      * Only a complete set is filed: 02-ours must exist and 01-factory is
        seeded first, because a calibration with nothing to compare against is
        a number without a reference.

    ``at`` is the run's own timestamp (the calibration's, not the archive
    moment) so the folder name matches when the numbers were produced.

    Returns what happened, for the job log.
    """
    sn = _serial(bundle)
    if not sn:
        return {"ok": False, "reason": "no serial"}
    src = calib_result(bundle)
    if not (src / "02-ours.yaml").is_file():
        return {"ok": False, "reason": "result/ has no 02-ours.yaml yet"}
    if not (src / "01-factory.yaml").is_file():
        # the vendor baseline is what makes the comparison meaningful; without it
        # the shelf entry would be a number with nothing to check it against
        seed_factory_result(bundle)
    fp = _fingerprint(src)
    for entry in shelf_runs(sn):
        # An entry written before fingerprints existed has no recorded hash; hash
        # it now so the first archive after an upgrade does not duplicate a
        # calibration that is already filed. Done here, not in _shelf_entry,
        # because that runs on every 1.5 s poll and this does not.
        known = entry.get("fingerprint") or _fingerprint(Path(entry["dir"]))
        if known == fp:
            return {"ok": True, "skipped": True, "serial": sn, "id": entry["id"],
                    "dir": entry["dir"], "fingerprint": fp,
                    "reason": "identical content is already on the shelf"}
    root = serial_shelf(sn)
    stamp = _stamp(at)
    # Same-second, different content: suffix instead of overwriting. Two solves
    # finishing inside one second is rare but not impossible, and losing one of
    # them silently is exactly what this shelf exists to prevent. Zero-padded so
    # the tenth run sorts after the second, not before it.
    name, n = stamp, 1
    while (root / name).exists():
        n += 1
        name = f"{stamp}-{n:02d}"
    dst = root / name
    staging = root / f".tmp-{name}"
    try:
        root.mkdir(parents=True, exist_ok=True)
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir(parents=True)
        copied = []
        for fname in SHELF_FILES:
            p = src / fname
            if p.is_file():
                shutil.copy2(p, staging / fname)
                copied.append(fname)
        # provenance: which bundle this calibration came from, and when. The
        # files alone cannot answer that, and "where did these numbers come from"
        # is the first question anyone asks of a stored result.
        (staging / "source.json").write_text(json.dumps({
            "serial": sn, "bundle": bundle.name, "bundle_dir": str(bundle),
            "at": at or _now(), "archived": _now(),
            "fingerprint": fp, "files": copied,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        # Atomic publish: a half-written set must never be visible as a run, or
        # the picker would offer a calibration whose 02-ours is truncated.
        os.replace(str(staging), str(dst))
        return {"ok": True, "skipped": False, "serial": sn, "id": name,
                "dir": str(dst), "at": at or _now(), "fingerprint": fp,
                "files": copied}
    except OSError as e:
        shutil.rmtree(staging, ignore_errors=True)
        return {"ok": False, "reason": f"{type(e).__name__}: {e}"}


def known_serials() -> list[dict]:
    """Every device on the shelf and the calibrations it holds.

    A directory listing, not a cache: a folder someone dropped in by hand is as
    valid as one this program wrote. Nothing is pruned or collapsed - the point
    of the list is that a device may have several, and the operator chooses.
    """
    root = serial_shelf()
    out: list[dict] = []
    if not root.is_dir():
        return out
    for d in sorted(root.iterdir()):
        if not d.is_dir() or d.name.startswith("."):
            continue
        runs = shelf_runs(d.name)
        if not runs:
            continue
        out.append({"serial": d.name, "dir": str(d), "runs": runs,
                    # the newest, for callers that just want "a" calibration
                    "latest": runs[0]})
    return out


def solve_local_camera(bundle: Path, opts: dict, job: dict, name: str) -> dict:
    """Camera-only: run the local solve and publish its result/, nothing else.

    This is the "camera only" calibration mode. It stops after the local half -
    no upload, no cam-IMU - which is the right answer for a rig whose camera
    geometry is all that is needed, and a useful first half otherwise (the joint
    run later reads exactly these files).

    It ends by doing what the full run does on success: 01-factory seeded, the
    three deliverables written, and the serial shelf updated. Anything less would
    leave a "calibrated" bundle whose result/ is half empty.
    """
    board = _board_of(bundle, opts)
    if not board or not float(board.get("tag_size") or 0):
        raise RuntimeError("no board geometry: fill in tag size first")
    return _local_solve(bundle, opts, job, name, board)


def _local_solve(bundle: Path, opts: dict, job: dict, name: str, board: dict) -> dict:
    """Run the local camera solve for one bundle and publish what came out of it.

    This is the camera-only mode. It deliberately does not touch IMU intrinsics,
    the six-face check or the rotating take: those are the joint run's business,
    and folding them in here would make "camera only" a slower synonym for "the
    whole thing".

    Failure is reported, not raised: one bundle in a batch of twenty must not
    take the rest down.
    """
    sn = _serial(bundle)
    cam_take = _camera_take(bundle)
    if cam_take is None:
        return {"ok": False, "error": "this bundle has no camera take"}
    cameras = opts.get("cameras") or PROFILES.get(str(opts.get("profile") or "stereo-imu"),
                                                  {}).get("cameras") or []
    _item_patch(job, name, pct=10, message="camera: calibrating locally")
    solved = _solve_camera(bundle, cam_take, board, cameras, job, name, sn,
                           timeout_s=float(opts.get("solve_timeout_s") or 1800))
    if not solved.get("ok"):
        return {"ok": False, "error": solved.get("error") or "camera solve failed"}
    res_dir = Path(solved.get("result_dir") or "")
    if not (res_dir / "calibration_report.json").is_file():
        return {"ok": False, "error": f"no report under {res_dir}"}
    _item_patch(job, name, pct=88, message="writing result/")
    pub = {"local": str(calib_local(bundle)), "result": str(calib_result(bundle))}
    cam = _camera_annotation(_report_of(bundle))
    rms = cam.get("rms_px")
    return {"ok": True, "result_dir": str(res_dir), "publish": pub, "camera": cam,
            "text": (f"camera solved{rms and f' (rms {rms} px)' or ''}" if rms
                     else "camera solved")}


def _board_of(bundle: Path, opts: dict | None = None) -> dict:
    """The AprilTag geometry for this bundle, preferring what is ON DISK.

    The caller's ``opts["board"]`` was the primary source until 2026-11-09, and
    that ordering is what broke the local camera solve. The capture flow starts
    this job from inside the very function that assembles the bundle, and at that
    moment its local ``board`` variable is still empty - the value only reaches
    bundle.json a few steps later. So every automatic solve handed us ``{}``,
    the fallback below then read bundle.json *before* it was written, and the
    calibrator aborted with "no board geometry: fill in tag size first".

    The observed result on a real capture: annotations.json recorded
    ``camera.status = failed`` while bundle.json two minutes later carried the
    correct ``tag_size: 0.055``. The report then said "board coverage 0 %, re-record
    the sweep" - blaming the operator for an ordering bug.

    bundle.json is the durable record of how this bundle was captured, so it wins.
    ``opts`` is only a fallback for the re-run button, where a caller may pass an
    edited board that has not been saved yet.
    """
    return board_config.complete_recording(bundle, (opts or {}).get("board") or None)


def local_inputs_status(bundle: Path, board: dict, models=None, allow_invalidated=False) -> dict:
    """A reusable local result must contain measured models, matching target and schema-2 IMU."""
    local = calib_local(bundle)
    if not allow_invalidated and (local / 'invalidated.json').is_file():
        return {'ok': False, 'reason': 're-recorded takes still require local processing'}
    models = models or ('equidistant',)
    try:
        for model in models:
            directory = local / 'models' / model
            for filename in ('calibration_report.json', 'camchain.yaml', 'camera_param.yaml'):
                if not (directory / filename).is_file():
                    raise ValueError(f'{model}: missing {filename}')
            report = json.loads((directory / 'calibration_report.json').read_text(encoding='utf-8'))
            board_config.assert_same(board, report.get('target') or {})
            expected = 'pinhole-equi' if model == 'equidistant' else model
            cameras = report.get('cameras') or {}
            if not cameras or any(c.get('model') != expected for c in cameras.values()):
                raise ValueError(f'{model}: independent model measurements are missing')
            if (report.get('imu_intrinsics') or {}).get('schema_version') != 2:
                raise ValueError(f'{model}: legacy or missing IMU calibration')
        if not (local / 'imu0_intrinsics.yaml').is_file():
            raise ValueError('missing imu0_intrinsics.yaml')
    except (OSError, ValueError, TypeError) as exc:
        return {'ok': False, 'reason': str(exc)}
    return {'ok': True}


def upload_inputs_status(bundle: Path, board: dict) -> dict:
    # Raw step3 videos are uploaded; the local corner cache is not a server input.
    if _dirty_steps(bundle) & {'camera', 'imu'}:
        return {'ok': False, 'reason': 'changed camera/IMU measurements are still pending'}
    return local_inputs_status(bundle, board, allow_invalidated=True)


def upload_annotation(bundle: Path) -> dict:
    if not upload_inputs_status(bundle, _board_of(bundle))['ok']:
        return {}
    return {'camera': _camera_annotation(_report_of(bundle)),
            'imu': _imu_annotation(bundle, _serial(bundle), write=False)}


def ensure_relative_corners(bundle: Path, job: dict | None = None, name: str | None = None,
                            opts: dict | None = None) -> dict:
    """Store motion-take detections locally without fitting either camera model."""
    if not (bundle / 'Relative_pose').is_dir():
        return {'status': 'not_available', 'reason': 'Relative_pose take has not been collected'}
    import mvis_bridge
    import queue
    import subprocess
    opts = opts or {}
    command = [mvis_bridge.python_for_tools(), '-u', str(mvis_bridge.tool_path('extract_corners')),
               '--bundle', str(bundle.resolve()), '--fps', str(float(opts.get('corner_fps') or 20.))]
    if opts.get('force_corners'):
        command.append('--force')
    started = time.monotonic()
    deadline = started + float(opts.get('corner_timeout_s') or 1800)
    events = queue.Queue()
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, encoding='utf-8', errors='replace',
                               creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    def read_output():
        try:
            for line in process.stdout:
                events.put(line)
        finally:
            events.put(None)
    reader = threading.Thread(target=read_output, daemon=True)
    reader.start()
    result, failure = None, None
    try:
        while True:
            if job and job.get('cancel'):
                raise _Cancelled('cancelled during local Relative_pose corner extraction')
            if time.monotonic() > deadline:
                raise TimeoutError('local Relative_pose corner extraction timed out')
            try:
                line = events.get(timeout=.5)
            except queue.Empty:
                continue
            if line is None:
                break
            try:
                event = json.loads(line)
            except ValueError:
                log('local corners: ' + line.strip())
                continue
            if event.get('event') == 'progress' and job is not None and name:
                _item_patch(job, name, message='local Relative_pose corners: %s %s/%s' %
                            (event['camera'], event['decoded'], event['total']))
            elif event.get('event') == 'complete':
                result = event
            elif event.get('event') == 'error':
                failure = event.get('error')
        code = process.wait(timeout=5)
        if code or not result or not result.get('ok'):
            raise RuntimeError(failure or 'local corner extractor exited %s without a complete cache' % code)
        return {'status': 'ready', 'manifest': result['manifest'], 'streams': result['streams']}
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        reader.join(timeout=2)
        process.stdout.close()


def _dirty_steps(bundle: Path) -> set:
    try:
        return set(json.loads((calib_local(bundle) / 'invalidated.json').read_text(encoding='utf-8'))['steps'])
    except (OSError, ValueError, KeyError, TypeError):
        return set()


def local_result(bundle: Path) -> dict:
    ann = _read_annotation(bundle)
    import calib_jobs
    detail = calib_jobs.result_detail(bundle,
        _data={'camera_model': 'equidistant', 'board': _board_of(bundle), 'local_only': True},
        _dest=calib_local(bundle) / '_display', _read_export=False)
    return {'annotation': ann, 'report': _report_of(bundle),
            'detail': detail,
            'invalidated': sorted(_dirty_steps(bundle)),
            'complete': bool(ann) and ann.get('ok', True) and not _dirty_steps(bundle)}


def write_display_result(bundle: Path) -> None:
    data = local_result(bundle)
    report = data['report']
    _atomic_json(calib_local(bundle) / 'display_result.json', {
        'measurements': {k: report.get(k) for k in ('cameras', 'imu_intrinsics')},
        'detail': data['detail']})


def annotate_one(bundle: Path, opts: dict, job: dict, name: str) -> dict:
    """Camera + IMU annotation for one bundle. Never raises: reports instead."""
    sn = _serial(bundle)
    force = bool(opts.get("force"))
    board = _board_of(bundle, opts)
    readiness = local_inputs_status(bundle, board, allow_invalidated=True)
    have = _read_annotation(bundle)
    dirty = _dirty_steps(bundle)
    if (have and not dirty and not force and readiness['ok'] and
            (have.get('imu') or {}).get('motion') and
            (have.get('camera') or {}).get('status') != 'failed' and
            (have.get('imu') or {}).get('status') not in ('failed', 'missing') and
            (calib_local(bundle) / "annotations.json").is_file()):
        try:
            corners = ensure_relative_corners(bundle, job, name, opts)
        except Exception as exc:
            return {'ok': False, 'annotation': have, 'error': 'local corners: ' + str(exc)}
        if have.get('corners') != corners:
            have['corners'] = corners
            _atomic_json(calib_local(bundle) / 'annotations.json', have)
        return {"ok": True, "skipped": True, "annotation": have}
    force = force or not readiness['ok'] or bool(dirty & {'camera', 'imu'})
    profile = str(opts.get("profile") or "stereo-imu")
    cameras = opts.get("cameras") or PROFILES.get(profile, {}).get("cameras") or []
    notes: list[str] = []

    _item_patch(job, name, status="running", pct=8, message="reading the takes")
    cam_take = _camera_take(bundle)
    report = _report_of(bundle)
    camera_res: dict = {}
    if report and not force:
        camera_res = _camera_annotation(report)
        camera_res["source"] = "cached report"
    elif cam_take:
        imu_only = bool(dirty and 'imu' in dirty and 'camera' not in dirty and readiness['ok'])
        _item_patch(job, name, message="imu: calibrating locally" if imu_only else "camera: calibrating locally",
                    pct=72 if imu_only else 15)
        solved = _solve_camera(bundle, cam_take, board, cameras, job, name, sn,
                               timeout_s=float(opts.get("solve_timeout_s") or 1800))
        if solved.get("ok"):
            camera_res = {**solved.get("camera", {}), "source": "solved here",
                          "result_dir": solved.get("result_dir")}
        else:
            notes.append(f"camera solve failed: {solved.get('error')}")
            camera_res = {"status": "failed", "source": "device yaml (local solve failed)",
                          "error": solved.get("error")}
    else:
        notes.append("no camera take in this bundle")
        camera_res = {"status": "missing", "source": None}

    if job.get('cancel'):
        raise _Cancelled('cancelled before IMU solve')
    # IMU: one continuous take, stable segments extracted, calibrated against the
    # prior that travelled inside this very bundle
    if dirty and 'imu' not in dirty and have.get('imu') and readiness['ok']:
        imu_res = dict(have['imu'])
    else:
        _item_patch(job, name, message="imu: extracting stable segments", pct=72)
        try:
            imu_res = _imu_annotation(bundle, sn)
        except Exception as e:  # noqa: BLE001
            imu_res = {"status": "failed", "error": f"{type(e).__name__}: {e}"}
    if imu_res.get("status") == "warn":
        notes.append("imu: " + (f"only {imu_res.get('six_faces')} distinct faces / "
                                f"{imu_res.get('segment_count')} stable segments"
                                if imu_res.get("segment_count") else "low-quality static data"))
    # the cam-IMU take is the one that has to move: say so with numbers
    rel = bundle / "Relative_pose"
    rg = _find_in(rel, "gyro_head.csv") if rel.is_dir() else None
    if rg:
        m = _motion(_read_sensor_csv(rg))
        imu_res["motion"] = m
        if not m.get("ok"):
            notes.append("camera-IMU take does not exercise all axes at 1-3 Hz")

    try:
        corners = ensure_relative_corners(bundle, job, name, opts)
    except Exception as exc:
        corners = {'status': 'failed', 'error': str(exc)}
        notes.append('local corners: ' + str(exc))

    verdict = "ok"
    if camera_res.get("status") == "failed" or imu_res.get("status") in ("failed", "missing"):
        verdict = "warn"
    if imu_res.get("status") == "warn":
        verdict = "warn"
    if corners.get('status') == 'failed':
        verdict = 'warn'

    # The annotation record is a *local* verdict (per-camera RMS from this
    # machine's solve, six-face IMU check), so it belongs with the other local
    # artifacts - not beside the server's camchain where the two would be read as
    # one statement.
    out = calib_local(bundle, create=True)
    ann = {
        "version": 2,
        "bundle": bundle.name,
        "sn": sn,
        "created": _now(),
        "profile": profile,
        "verdict": verdict,
        "camera": camera_res,
        "imu": imu_res,
        "corners": corners,
        "board": {k: board.get(k) for k in ("rows", "cols", "tag_size", "tag_spacing", "tag_family", "tag_border_bits")},
        "missing": {k: missing_for(bundle, k) for k in PROFILE_KEYS},
        "notes": notes,
    }
    # atomic: the data-check gate and the page both read this file, and the solve
    # that writes it now runs in the background. A half-written record would be
    # read as "no local solve" and start a second one.
    ok = (camera_res.get('status') not in ('failed', 'missing') and imu_res.get('status') not in ('failed', 'missing', 'pending')
          and corners.get('status') != 'failed')
    ann['ok'] = ok
    _atomic_json(out / "annotations.json", ann)
    _atomic_json(out / "imu_summary.json", imu_res)
    if ok and dirty and not (dirty & {'camera', 'imu'}):
        # step3 changed no measured intrinsics, but its old joint export was invalidated.
        import calib_jobs
        seed_factory_result(bundle)
        calib_jobs._publish_combined(bundle)
    if ok and not (_meta(bundle) or {}).get('partial'):
        (out / 'invalidated.json').unlink(missing_ok=True)
    if ok:
        write_display_result(bundle)
    return {"ok": ok, "annotation": ann, "error": '; '.join(notes) if not ok else None}


# ---------------------------------------------------------------------------
# the local half, as its own job
# ---------------------------------------------------------------------------

# One local solve at a time. The calibrator is a single native process reading
# tens of gigabytes from disk; two of them side by side do not go faster, they
# just take twice as long and fight for the page cache.


_ANNOTATE_LOCK = threading.Lock()


def _annotate_text(res: dict) -> str:
    """One line for the row: the two numbers the gate will judge."""
    ann = res.get("annotation") or {}
    cam = (ann.get("camera") or {})
    rms = cam.get("rms_px")
    chans = [v.get("rms_px") for v in (cam.get("channels") or {}).values()
             if isinstance(v, dict) and v.get("rms_px")]
    if rms is None and chans:
        rms = max(chans)
    imu = ann.get("imu") or {}
    faces = imu.get("six_faces")
    bits = ["local solve done"]
    if rms:
        bits.append(f"rms {rms} px")
    if faces:
        bits.append(f"imu {faces}/6 faces")
    if res.get("skipped"):
        bits.append("(already annotated)")
    return " · ".join(bits)


def _run_auto_precheck(bundle: Path) -> None:
    """Run the data check for a bundle whose local solves just finished.

    Why here, and not at upload time: the gate is the only thing that can tell the
    operator their take is unusable, and upload is minutes-to-hours away. Running
    it at assembly means the verdict exists while the rig is still on the bench -
    the one moment a re-record is cheap.

    Why AFTER the solve, and not in parallel: three of the twelve checks
    (local_camera_solve, local_camera_coverage, local_imu_six_face) read
    calibration/local/annotations.json, which is what the solve writes. Running
    first would report them as "skipped" and the operator would see a 9-item
    report instead of 12.

    ``strict=False`` on purpose: this is a post-capture physical, and a crash in
    the checker itself must not turn a good capture into a red job. The upload
    path still uses strict=True, where the same crash is a reason to refuse.
    """
    marker = core._checking_marker_path(bundle)
    old = core._precheck_path(bundle, "bundle")
    try:
        # Announce the check before touching the old report, so the row goes
        # "checking" rather than briefly flashing the previous verdict.
        core._atomic_json(marker, {"started_at": core._now(),
                                   "pid": os.getpid(), "kind": "auto"})
    except OSError:
        pass
    try:
        if old.is_file():
            # Keep the previous verdict as evidence but stop it being read as the
            # current one. Without this the ~14 s of re-checking would display the
            # OLD result, and a re-run that changes the outcome would look like
            # nothing happened.
            try:
                old.replace(old.with_suffix(".yaml.prev"))
            except OSError:
                pass
        core._run_precheck(bundle, "bundle", strict=False)
        log(f"auto precheck finished for {bundle.name}")
    except Exception as exc:  # noqa: BLE001 - a checker crash must not fail the capture
        log(f"auto precheck failed for {bundle.name}: {type(exc).__name__}: {exc}")
    finally:
        try:
            marker.unlink()
        except OSError:
            pass


def resume_pending(root: Path) -> list[dict]:
    """Resume only tasks explicitly checkpointed before a service update."""
    checkpoint = Path(root) / 'runtime/local_resume.json'
    if not checkpoint.is_file():
        return []
    try:
        records = json.loads(checkpoint.read_text(encoding='utf-8'))
        if not isinstance(records, list):
            raise ValueError('local resume checkpoint must be a list')
    except (OSError, ValueError) as exc:
        log(f'local resume checkpoint unavailable: {exc}')
        return []
    jobs, remaining = [], []
    for record in records:
        try:
            _bundle_dir(record['name'])
            job = start_annotate([record['name']], board=record.get('board'), force=False)
            jobs.append(job)
            import calib_flow
            with calib_flow._LOCK:
                flow = calib_flow.load(root)
                if (flow.get('bundle') or {}).get('name') == record['name']:
                    flow['local'] = {'job':job['id'], 'bundle':record['name'], 'auto':True,
                                     'status':'running', 'at':_now()}
                    calib_flow.save(root, flow)
        except Exception as exc:
            log(f'local task resume failed: {exc}')
            remaining.append(record)
    if remaining:
        _atomic_json(checkpoint, remaining)
    else:
        checkpoint.unlink(missing_ok=True)
    return jobs


def start_annotate(names: list[str], board: dict | None = None,
                   force: bool = False, profile: str = "stereo-imu") -> dict:
    """Solve the local half of a bundle: camera intrinsics + six-face IMU.

    This is the job the capture flow starts by itself once the second take lands,
    and the same one the "solve locally" button re-runs with ``force``. The
    upload no longer does this: annotation writes ``calibration/local/*`` and
    takes minutes, so doing it on the click meant the operator waited through a
    solve before a single byte was sent - and the gate that is supposed to judge
    those numbers ran before they existed.

    It does not take the shelf guard (see ``_guard``): it runs in the background,
    and the resource it needs is serialised by ``_ANNOTATE_LOCK`` instead.
    """
    names = [str(n) for n in (names or []) if str(n).strip()]
    if not names:
        raise RuntimeError("select at least one bundle")
    want = set(names)
    with _LOCK:
        # An identical solve already in flight is the answer, not a second job.
        for j in JOBS.values():
            if (j.get("kind") == "annotate" and j.get("status") == "running"
                    and want <= set(j.get("items") or {})):
                return j
    job = _job("annotate", names, profile=profile,
               board=dict(board or {}), force=bool(force))
    with _LOCK:
        JOBS[job["id"]] = job

    def work() -> None:
        try:
            with _ANNOTATE_LOCK:
                for name in names:
                    if job.get("cancel"):
                        raise _Cancelled("cancelled before the local solve")
                    job["current"] = name
                    try:
                        bundle = _bundle_dir(name)
                    except RuntimeError as exc:
                        _item_patch(job, name, status="failed", pct=0, message=str(exc))
                        _overall(job)
                        continue
                    _item_patch(job, name, status="running", pct=2,
                                message="reading the takes")
                    try:
                        res = annotate_one(bundle,
                                           {"board": job.get("board") or {},
                                            "profile": profile,
                                            "force": bool(force)}, job, name)
                    except Exception as exc:  # noqa: BLE001 - one bad bundle, not the run
                        res = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                    if res.get("ok"):
                        _item_patch(job, name, status="done", pct=100,
                                    message=_annotate_text(res))
                    else:
                        _item_patch(job, name, status="failed", pct=100,
                                    message=str(res.get("error") or "local solve failed")[:300])

                    # Check the take while the rig is still on the bench. Skip a
                    # partial bundle: with the third take missing the gate would
                    # report absent files, and "not captured yet" is not the same
                    # finding as "captured badly" - saying the latter would send
                    # the operator looking for a fault that is just a future step.
                    if not (_meta(bundle) or {}).get("partial"):
                        _item_patch(job, name, status="checking", pct=100,
                                    message="running the data check")
                        _run_auto_precheck(bundle)
                        _item_patch(job, name,
                                    status="done" if res.get("ok") else "failed",
                                    pct=100,
                                    message=_annotate_text(res) if res.get("ok")
                                            else str(res.get("error") or "")[:300])
                    _overall(job)
            job["status"] = "done"
        except _Cancelled as exc:
            job["status"] = "cancelled"
            log(f"annotate {job['id']}: {exc}")
        except Exception as exc:  # noqa: BLE001
            log(f"annotate {job['id']} failed: {exc}")
            job["status"] = "failed"
            cur = job.get("current")
            if cur:
                _item_patch(job, cur, status="failed", message=str(exc)[:300])
        finally:
            job["finished"] = _now()

    threading.Thread(target=work, name=f"annotate-{job['id']}", daemon=True).start()
    return job


# ---------------------------------------------------------------------------
# jobs: one at a time, so the shelf never runs two device/solver operations
# ---------------------------------------------------------------------------
