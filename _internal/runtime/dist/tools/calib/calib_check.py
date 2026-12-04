"""Accept or reject a calibration job, one row per criterion.

Why this exists
---------------
`calibration_report.json` already carries every number needed to decide whether a
take produced a usable calibration, but the numbers are spread across cameras,
extrinsics, the IMU block and a free-text `warnings` list. Read by a human, that
is a 90-second eyeball; read in a batch of twenty takes, it is nothing at all --
the interesting failure (one channel that never saw the board, one extrinsic
composed through a camera it should not have) disappears into a log.

So this walks a job directory, applies the same limits the calibrator uses, and
prints one verdict per criterion with the number that decided it. Exit code 0 =
every take passed, 1 = at least one FAIL, 2 = nothing to check.

Usage::

    python tools/calib_check.py Calibration_results/20261101-151352-wincalib-0d74
    python tools/calib_check.py Calibration_results/<job>/<session> --json out.json
    python tools/calib_check.py <batch> --strict     # WARN counts as FAIL
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# limits: (warn, fail). One place, so the report, the calibrator and this table
# cannot drift apart.
LIMITS = {
    "rms_px": (0.82, 0.95),        # strict Step-1 mean reprojection gate
    "fx_delta_pct": (2.0, 5.0),    # |fx - factory fx| / factory fx
    "pairs": (15, 5),              # co-observed frames behind an extrinsic
    "imu_residual_deg": (3.0, 12.0),
    "imu_corr": (0.90, 0.55),
    "time_offset_ms": (50.0, 250.0),
}
PASS, WARN, FAIL, UNKNOWN = "PASS", "WARN", "FAIL", "N/A"


def _row(name, value, unit, verdict, note=""):
    return {"criterion": name, "value": value, "unit": unit,
            "verdict": verdict, "note": note}


def _grade(value, warn, fail, higher_is_worse=True):
    if value is None:
        return UNKNOWN
    if higher_is_worse:
        if value >= fail:
            return FAIL
        return WARN if value >= warn else PASS
    if value <= fail:
        return FAIL
    return WARN if value <= warn else PASS


def _fmt(x, digits=2):
    if x is None:
        return "  -"
    if isinstance(x, str):
        return x
    try:
        return f"{float(x):.{digits}f}"
    except (TypeError, ValueError):
        return str(x)


def _factory_models(session: Path) -> dict:
    """(w, h) -> set of factory distortion models, for the model-vs-factory check."""
    out: dict[tuple[int, int], set] = {}
    if not session or not session.is_dir():
        return out
    for p in sorted(session.glob("camera_param*.yaml")):
        try:
            import prepare_kalibr as pk
            info = pk.parse_factory(p)
        except Exception:
            continue
        for (w, h), entry in (info.get("cameras") or {}).items():
            out.setdefault((int(w), int(h)), set()).add(str(entry.get("model", "")).lower())
    return out


def check_session(out_dir: Path) -> dict:
    """Every criterion for one calibrated session directory."""
    rep_path = out_dir / "calibration_report.json"
    if not rep_path.exists():
        return {"session": str(out_dir), "verdict": FAIL, "rows": [],
                "reason": "no calibration_report.json (the run did not finish)"}
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    session = Path(rep.get("session") or "")
    fm = _factory_models(session)

    rows = []
    cams = rep.get("cameras") or {}
    extr = rep.get("extrinsics_cam_from_ref") or {}
    imu = rep.get("imu") or {}
    imu_intr = rep.get("imu_intrinsics") or {}
    tcam = rep.get("time_offsets_cam") or {}
    ft = rep.get("frame_times") or {}
    order = rep.get("order") or []
    skipped = rep.get("skipped") or {}

    # ---- 1. intrinsics -----------------------------------------------------
    for n in order:
        c = cams.get(n)
        if not c:
            reason = (skipped.get(n) if isinstance(skipped, dict) else None) or "not calibrated"
            rows.append(_row(f"{n}.intrinsics", None, "px", FAIL, str(reason)[:90]))
            continue
        rows.append(_row(f"{n}.rms", c.get("rms_px"), "px",
                         _grade(c.get("rms_px"), *LIMITS["rms_px"]),
                         f"{c.get('n_frames')} views, p95 {_fmt(c.get('rms_p95_px'))} px"))
        # model: a 120-degree lens fitted with radtan is a different lens by the
        # rim, which is where the depth/stereo maths actually uses it
        fac_models = fm.get(tuple(c.get("resolution") or []), set())
        got = str(c.get("dist") or "")
        if fac_models:
            want_equi = fac_models == {"equidistant"}
            bad = (want_equi and got != "equi") or (not want_equi and got == "equi" and "radtan" in fac_models)
            rows.append(_row(f"{n}.model", f"{c.get('model')}", "-",
                             FAIL if bad else PASS,
                             "factory says " + "/".join(sorted(fac_models))))
        f = c.get("factory") or {}
        delta = f.get("delta_fx_pct")
        rows.append(_row(f"{n}.fx_vs_factory", delta, "%",
                         _grade(abs(delta) if delta is not None else None,
                                *LIMITS["fx_delta_pct"]),
                         (f"fx {_fmt(c.get('K', [[None]])[0][0], 1)} vs factory "
                          f"{_fmt(f.get('fx'), 1)}") if f else
                         "report carries no factory comparison (older build) -- rerun"))
        cov = c.get("coverage_frac")
        if cov is not None:
            rows.append(_row(f"{n}.board_coverage", cov * 100, "%",
                             PASS if cov >= 0.25 else (WARN if cov >= 0.12 else FAIL),
                             f"rim {_fmt(c.get('rim_deg'), 0)} deg"))
        # rolling shutter: no readout means the board skew was never measured, so
        # fast rotations will carry a systematic extrinsic error
        ro = c.get("readout") or {}
        ro_st = ro.get("status")
        ro_val = ro.get("readout_ms") if ro_st in ("ok", "fixed", "weak") else None
        rows.append(_row(f"{n}.readout", ro_val, "ms",
                         PASS if ro_st in ("ok", "fixed") else WARN,
                         ro.get("note") or ro_st or "not estimated (older build)"))

    # ---- 2. extrinsics -----------------------------------------------------
    for n in order:
        if n == rep.get("ref_camera"):
            continue
        e = extr.get(n)
        if e is None:
            rows.append(_row(f"{n}.extrinsic", None, "-", FAIL, "missing"))
            continue
        npairs = e.get("n_pairs")
        src = e.get("source") or ("direct" if (npairs or 0) else "missing")
        verdict = _grade(npairs, *LIMITS["pairs"], higher_is_worse=False)
        if src.startswith("via"):
            verdict = WARN if verdict == PASS else verdict
        t_mm = _norm(e.get("t_m"))
        note = (f"{src}, |t| {_fmt(t_mm * 1000 if t_mm is not None else None, 0)} mm")
        if not npairs:
            verdict = FAIL
            note = ("0 co-observed frames -- the identity in the file is a "
                    "placeholder, not a measurement")
        rows.append(_row(f"{n}.extrinsic", npairs, "pairs", verdict, note))

    # ---- 3. camera-IMU -----------------------------------------------------
    if imu:
        rows.append(_row("imu.rotation", imu.get("rot_residual_deg"), "deg",
                         _grade(imu.get("rot_residual_deg"), *LIMITS["imu_residual_deg"]),
                         f"corr {_fmt(imu.get('corr'), 3)}"))
        rows.append(_row("imu.corr", imu.get("corr"), "-",
                         _grade(imu.get("corr"), *LIMITS["imu_corr"], higher_is_worse=False),
                         f"{imu.get('n_pairs')} rotation pairs"))
        off_ms = (imu.get("time_offset_s") or 0) * 1000.0
        rows.append(_row("imu.time_offset", off_ms, "ms",
                         _grade(abs(off_ms), *LIMITS["time_offset_ms"]),
                         "should stay near the factory timeshift (<1 ms)"))
        rows.append(_row("imu.written", None, "-",
                         PASS if rep.get("imu", {}).get("written_to_camchain") else FAIL,
                         "imu0 block in the camchain"))
    else:
        rows.append(_row("imu.rotation", None, "-", FAIL,
                         "camera-IMU never fitted (no usable gyro overlap)"))

    # ---- 4. IMU intrinsics -------------------------------------------------
    la = (imu.get("lever_arm") or {}) if imu else {}
    acc = (imu_intr.get("accel_scale_misalignment") or {})
    rows.append(_row("imu.gyro_bias", None, "rad/s",
                     PASS if imu_intr.get("gyro_bias") is not None else WARN,
                     "needs >=1 s still at the head of the take"))
    rows.append(_row("imu.accel_scale", acc.get("status") or "missing", "-",
                     PASS if acc.get("status") == "ok" else WARN,
                     "needs still poses in >=6 orientations"))
    rows.append(_row("imu.allan", None, "-",
                     PASS if (imu_intr.get("allan") or {}).get("gyro") else WARN,
                     "noise density / random walk for the filter"))
    la_t = _norm(la.get("t_imu_cam_m"))
    rows.append(_row("imu.lever_arm", la.get("status") or "missing", "-",
                     PASS if la.get("status") == "ok" else WARN,
                     f"|t| {_fmt(la_t * 1000 if la_t is not None else None, 0)} mm"
                     if la_t is not None else "not observable from this take"))
    # full 6DoF hand-eye: AX=XB rotation + linear solve for the arm. Two
    # independent estimators agreeing (rotation_gap) is the strongest evidence
    # this take can give that T_cam_imu is right.
    he = (imu.get("hand_eye") or {}) if imu else {}
    he_ok = he.get("status") == "ok"
    rows.append(_row("imu.hand_eye_6dof", he.get("status") or "missing", "-",
                     PASS if he_ok else WARN,
                     (f"|t| {_fmt(he.get('t_norm_mm'), 0)} mm, residual "
                      f"{_fmt(he.get('residual_mm'), 1)} mm, g "
                      f"{_fmt(he.get('gravity_m_s2'), 2)} m/s2")
                     if he_ok else "; ".join(he.get("why") or [])[:110]
                     or "not fitted"))
    if he_ok:
        rows.append(_row("imu.axxb_vs_rate", he.get("rotation_gap_deg"), "deg",
                         _grade(he.get("rotation_gap_deg"), 2.0, 5.0),
                         "hand-eye rotation vs the angular-rate fit"))

    # ---- 5. time -----------------------------------------------------------
    if ft:
        v = ft.get("verdict") or {}
        rows.append(_row("time.frame_axis", None, "-",
                         PASS if v.get("ok") else FAIL,
                         str(v.get("reason") or "")[:100]))
        unknown = [n for n, o in tcam.items() if o.get("undetermined")]
        rows.append(_row("time.cam_offsets", len(tcam), "cameras",
                         PASS if not unknown else WARN,
                         ("undetermined: " + ", ".join(unknown)) if unknown else
                         "every camera has a resolvable offset"))
    else:
        rows.append(_row("time.frame_axis", None, "-", WARN,
                         "this run predates the frame_times export -- rerun to get it"))

    fails = [r for r in rows if r["verdict"] == FAIL]
    warns = [r for r in rows if r["verdict"] == WARN]
    return {"session": str(out_dir), "verdict": FAIL if fails else PASS,
            "n_fail": len(fails), "n_warn": len(warns), "rows": rows,
            "reason": (f"{len(fails)} criterion(s) failed: "
                       + ", ".join(r["criterion"] for r in fails[:4])
                       if fails else "every criterion within limits")}


def _norm(v):
    if v is None:
        return None
    try:
        return float(sum(float(x) ** 2 for x in v) ** 0.5)
    except (TypeError, ValueError):
        return None


def _expand(target: Path) -> list[Path]:
    """A batch root, a session dir, or nothing."""
    if (target / "calibration_report.json").exists():
        return [target]
    hits = sorted(p.parent for p in target.glob("*/calibration_report.json"))
    return hits


def _print(res: dict, show_rows=True) -> None:
    head = Path(res["session"]).name
    print(f"\n=== {head}: {res['verdict']}  ({res.get('n_fail', 0)} fail, "
          f"{res.get('n_warn', 0)} warn) -- {res.get('reason')}")
    if not show_rows:
        return
    print(f"  {'criterion':30s} {'value':>12s} {'verdict':8s} note")
    for r in res["rows"]:
        print(f"  {r['criterion']:30s} {_fmt(r['value']):>12s} {r['verdict']:8s} "
              f"{r['note']}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("target", help="job dir, batch dir or one <session> output dir")
    ap.add_argument("--json", default=None, help="write the full result here")
    ap.add_argument("--strict", action="store_true", help="a WARN fails the run")
    ap.add_argument("--quiet", action="store_true", help="only the verdict line")
    args = ap.parse_args(argv)

    target = Path(args.target).expanduser()
    if not target.exists():
        print(f"not found: {target}", file=sys.stderr)
        return 2
    dirs = _expand(target)
    if not dirs:
        print(f"no calibration_report.json under {target}", file=sys.stderr)
        return 2

    results = []
    for d in dirs:
        res = check_session(d)
        results.append(res)
        _print(res, show_rows=not args.quiet)

    bad = [r for r in results if r["verdict"] == FAIL
           or (args.strict and r.get("n_warn"))]
    print(f"\n{len(results)} take(s): {len(results) - len(bad)} accepted, "
          f"{len(bad)} rejected")
    if args.json:
        Path(args.json).write_text(json.dumps({"results": results}, indent=1,
                                              ensure_ascii=False), encoding="utf-8")
        print(f"written: {args.json}")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
