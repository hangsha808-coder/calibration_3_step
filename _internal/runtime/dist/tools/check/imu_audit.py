#!/usr/bin/env python3
"""Is this IMU calibration usable -- and if not, which link in the chain broke.

Why this exists
---------------
The camera side of this pipeline already refuses to publish a number it cannot
justify: a fit that fails its gate leaves the ``imu0`` block out of the camchain.
The IMU side did not. Every stage wrote its best guess to disk, the guesses
contradicted each other, and nothing compared them:

  * ``calibrate_imu`` said gyro bias is 3e-4 rad/s from still windows;
    ``fit_cam_imu`` said 2.8e-2 rad/s from the rate fit -- 100x apart, both
    written to disk, nobody noticed;
  * ``calibrate_imu`` declared gyro scale "deferred to cam-IMU"; the cam-IMU fit
    that was supposed to deliver it failed its gate, so nothing ever measured it,
    yet a 1.55 scale matrix still landed in ``imu0_intrinsics.yaml``;
  * the cam-IMU time offset came out 140 ms while the gyro-to-pose alignment
    proves both streams are within 20 ms of each other.

This tool is the missing comparison. It reads only what was written plus the
raw session, and classifies every number by HOW it can be trusted:

  sufficiency     does the take contain the information at all
                  (still seconds, still orientations, rotation-axis spread,
                   Allan tau reach)
  observability   is the parameter determined by the design matrix
                  (bias vs offset vs scale, lever arm vs noise, rank)
  consistency     do two independent estimates of one quantity agree
                  (bias: still windows vs rate fit; offset: |omega| correlation
                   vs 3-D rate residual vs gyro-to-pose; rotation: rate fit vs
                   AX=XB)
  physicality     could a real MEMS sensor produce this
                  (scale within a few percent, lever arm inside the box,
                   rotation near an axis permutation)

A check whose data is missing reports **skipped**, never **pass**. On this rig
the accelerometer scale test cannot run without six still orientations, and
calling that a pass is exactly how accel bias stayed ``null`` while the accel
was still being preintegrated in the 6-DoF solve.

Usage
-----
    python tools/imu_audit.py --out dist/Calibration_results/<job>/<session>
    python tools/imu_audit.py --out ... --session dist/input/<take> --json r.json
    python tools/imu_audit.py --out ... --strict      # exit 1 on any FAIL

Exit code: 0 all pass (skips allowed), 1 any FAIL, 2 nothing to audit.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

# The tools live in sub-packages now (calib/ check/ kalibr/ live/ selftest/ setup/),
# but they still import each other by bare module name. _paths.install() puts every
# one of those folders on sys.path, so `import frame_times` keeps working from here.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _paths import install as _install_tool_dirs  # noqa: E402
_install_tool_dirs()

GRAVITY = 9.80665

# Thresholds, each with the reason it is what it is -------------------------
# MEMS gyro scale error is 0.1-2 % on a consumer part, <5 % even on a bad one.
# A fitted 1.55 is not a scale, it is a fit that found a different minimum.
SCALE_TOL = 0.05                    # |diag(M) - 1|
SKEW_TOL = 0.02                     # |off-diag(M)|, rad
BIAS_TOL_ABS = 2.0e-3               # rad/s between the two bias estimates
BIAS_TOL_SIGMA = 3.0                # ... or this many segment spreads
OFFSET_AGREE_S = 0.020              # two offset estimates must agree
OFFSET_SIGMA_S = 0.020              # ... and be resolved tighter than this
MIN_STILL_S = 5.0
MIN_STILL_ORIENT_DEG = 30.0         # "a different orientation" for the accel fit
MIN_ORIENTATIONS = 6                # six faces down
AXIS_SPREAD_MIN = 0.15              # min/max eigenvalue of the omega direction
                                    # scatter; 1 = isotropic, 0 = one axis only
RATE_RESIDUAL_MAX_DEG = 12.0
ROT_AGREE_MAX_DEG = 5.0             # rate fit vs AX=XB
AXIS_MAP_MAX_DEG = 45.0             # nearest signed permutation
LEVER_MAX_M = 0.15                  # IMU sits inside a ~20 cm box
GRAVITY_TOL = 0.30                  # |g| from the solve vs the still |a|
NOISE_AXIS_RATIO_MAX = 3.0          # one chip, three axes
WHITE_SLOPE_TOL = 0.10              # -0.5 +/- this
TAU_REACH_MIN = 10.0                # tau_max / tau_of_interest
VIEW_GAP_MAX_S = 2.0                # view spacing the rate fit can average over


# ---------------------------------------------------------------------------
# tiny IO helpers (no yaml dependency: the files this reads are hand-written)


def _json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _matrix_after(text: str, key: str):
    """First 4-row ``- [ ... ]`` block that follows *key* in a hand-written yaml."""
    i = text.find(key)
    if i < 0:
        return None
    rows = []
    for line in text[i:].splitlines()[1:]:
        s = line.strip().lstrip("-").strip()
        if not s.startswith("["):
            if rows:
                break
            continue
        try:
            rows.append([float(x) for x in s.strip("[]").split(",")])
        except ValueError:
            break
        if len(rows) == 4:
            return np.array(rows)
    return None


def _read_series(path: Path):
    """(t seconds from first sample, Nx3) from one sensor csv, duplicate t dropped."""
    rows = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            p = line.replace(";", ",").split(",")
            try:
                rows.append((float(p[0]), float(p[1]), float(p[2]), float(p[3])))
            except (IndexError, ValueError):
                continue
    if len(rows) < 20:
        raise ValueError(f"{path.name}: {len(rows)} rows")
    a = np.asarray(rows, np.float64)
    t = a[:, 0] * 1e-9
    keep = np.concatenate([[True], np.diff(t) > 0])
    return t[keep] - t[keep][0], a[keep, 1:4]


def _find_first(session: Path, hint: str):
    cands = sorted(p for p in session.glob("*.csv") if hint in p.name.lower())
    return cands[0] if cands else None


# ---------------------------------------------------------------------------
# report


class Audit:
    LAYERS = ("sufficiency", "intrinsics", "sync", "extrinsics", "noise", "output")

    def __init__(self):
        self.rows = []

    def add(self, cid, layer, name, value, limit, ok, why="", action="",
            measured=True):
        self.rows.append({
            "id": cid, "layer": layer, "name": name,
            "value": value, "limit": limit,
            "ok": bool(ok) if measured else None,   # None == skipped
            "why": why, "action": action,
        })

    def counts(self):
        p = sum(1 for r in self.rows if r["ok"] is True)
        f = sum(1 for r in self.rows if r["ok"] is False)
        s = sum(1 for r in self.rows if r["ok"] is None)
        return p, f, s

    def fails(self):
        return [r for r in self.rows if r["ok"] is False]

    def blocked_by(self):
        """The first failing check in each layer: what to fix before the rest."""
        out, seen = [], set()
        for r in self.rows:
            if r["ok"] is False and r["layer"] not in seen:
                seen.add(r["layer"])
                out.append(r)
        return out


def _fmt(v):
    if v is None:
        return "n/a"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        a = abs(float(v))
        if a != 0 and (a < 1e-3 or a >= 1e5):
            return f"{v:.2e}"
        return f"{v:.3f}"
    return str(v)


# ---------------------------------------------------------------------------
# individual checks


def check_sufficiency(au, session, intr):
    """Does the take contain enough motion / stillness to determine anything."""
    if session is None:
        au.add("A1", "sufficiency", "raw session available", None,
               "required", False, measured=False,
               why="no --session given: sufficiency, Allan reach and axis spread "
                   "cannot be recomputed, only the written numbers are checked")
        return None, None, None

    gyro = _find_first(session, "gyro")
    acc = _find_first(session, "acc")
    if gyro is None or acc is None:
        au.add("A1", "sufficiency", "IMU streams present", None, "required",
               False, why=f"no gyro/acc csv in {session}")
        return None, None, None

    tg, w = _read_series(gyro)
    ta, a = _read_series(acc)
    a_on_g = np.column_stack([np.interp(tg, ta, a[:, k]) for k in range(3)])

    import calibrate_imu as ci
    runs = ci.static_windows(tg, w, a_on_g)
    still = float(sum(tg[min(b, len(tg) - 1)] - tg[a_] for a_, b in runs)) if runs else 0.0
    longest = max((tg[min(b, len(tg) - 1)] - tg[a_] for a_, b in runs), default=0.0)
    au.add("A1", "sufficiency", "still time for bias", still,
           f">= {MIN_STILL_S:.0f} s", still >= MIN_STILL_S,
           why=f"{len(runs)} still window(s), longest {longest:.1f} s",
           action="hold the rig still >= 5 s at the start of the take")

    # orientation spread: the accel multiposition fit needs >= 6 distinct poses
    ups = []
    for a_, b in runs:
        m = a_on_g[a_:b].mean(axis=0)
        n = np.linalg.norm(m)
        if n > 1e-6:
            ups.append(m / n)
    uniq = []
    for u in ups:
        if all(float(u @ v) < math.cos(math.radians(MIN_STILL_ORIENT_DEG))
               for v in uniq):
            uniq.append(u)
    au.add("A2", "sufficiency", "distinct still orientations", len(uniq),
           f">= {MIN_ORIENTATIONS}", len(uniq) >= MIN_ORIENTATIONS,
           why="accelerometer bias, scale and axis skew all come from the same "
               "multiposition fit; one pose leaves all three unmeasured",
           action="put the rig down on each of its six faces for >= 5 s each")

    # rotation-axis spread: this, not the rate magnitude, is what makes the gyro
    # scale matrix observable. A yaw-only take cannot separate scale from bias
    # along the yaw axis, and nothing constrains the off-diagonal terms.
    bias = np.zeros(3)
    if (intr or {}).get("gyro_bias"):
        bias = np.asarray(intr["gyro_bias"], np.float64)
    wm = w - bias
    mag = np.linalg.norm(wm, axis=1)
    moving = mag > 0.05
    if moving.sum() > 50:
        u = wm[moving] / mag[moving, None]
        S = (u.T @ u) / len(u)
        ev = np.sort(np.linalg.eigvalsh(S))
        spread = float(math.sqrt(max(ev[0], 0.0) / max(ev[-1], 1e-12)))
        au.add("A3", "sufficiency", "rotation-axis spread (isotropy)", spread,
               f">= {AXIS_SPREAD_MIN}", spread >= AXIS_SPREAD_MIN,
               why=f"omega direction scatter eigenvalues "
                   f"{np.round(ev, 4).tolist()} over {int(moving.sum())} moving "
                   f"samples; {1.0 / math.sqrt(3):.2f} would be isotropic",
               action="rotate about all three axes, not just yaw, or the gyro "
                      "scale/skew is unobservable and the fit invents one")
    else:
        au.add("A3", "sufficiency", "rotation-axis spread (isotropy)", None,
               f">= {AXIS_SPREAD_MIN}", False, measured=False,
               why="too few moving samples")

    p95 = float(np.percentile(mag, 95)) if len(mag) else 0.0
    au.add("A4", "sufficiency", "rotation rate reached (p95)", p95,
           ">= 0.30 rad/s", p95 >= 0.30,
           why="the cam-IMU rate fit needs motion well above the pose noise",
           action="1-3 Hz back-and-forth rotation with the board in view")

    tau_max = (longest * 1000.0) / 6.0 * 1.0 if longest else 0.0
    tau_max = longest / 6.0
    au.add("A5", "sufficiency", "Allan tau reach", tau_max,
           f">= {TAU_REACH_MIN * 100:.0f} s for random walk",
           tau_max >= TAU_REACH_MIN * 100,
           why=f"longest continuous still run {longest:.1f} s; overlapping Allan "
               f"only reaches tau = n/6, and the +1/2 (random walk) and the flat "
               f"(bias instability) regions both live past 100 s",
           action="record 10-30 min of the rig standing untouched on a solid "
                  "surface; a 95 s take can only give noise density")
    return tg, w, a_on_g


def check_intrinsics(au, intr, rep):
    gyro_bias_still = (intr or {}).get("gyro_bias")
    imu = (rep or {}).get("imu") or {}
    cam = (imu or {})
    b_fit = cam.get("gyro_bias")
    spread = (intr or {}).get("gyro_bias_spread_rad_s")

    if gyro_bias_still is None:
        au.add("B1", "intrinsics", "gyro bias measured", None, "required",
               False, measured=False,
               why="no still window: calibrate_imu reported null and the zeros "
                   "are placeholders")
    elif b_fit is None:
        au.add("B1", "intrinsics", "gyro bias cross-check", None, "required",
               False, measured=False, why="no cam-IMU fit to compare against")
    else:
        d = float(np.max(np.abs(np.asarray(b_fit, float)
                                - np.asarray(gyro_bias_still, float))))
        tol = max(BIAS_TOL_ABS, BIAS_TOL_SIGMA * float(spread or 0.0))
        au.add("B1", "intrinsics", "gyro bias: still vs rate fit", d, f"<= {tol:.4f} rad/s",
               d <= tol,
               why=f"still windows {np.round(gyro_bias_still, 6).tolist()} vs "
                   f"rate fit {np.round(b_fit, 6).tolist()} -- one physical "
                   f"quantity, two answers",
               action="the rate fit is absorbing its own error into bias; fix the "
                      "rotation/offset before trusting either")

    T = imu.get("gyro_scale_skew")
    if T is None:
        au.add("B2", "intrinsics", "gyro scale/skew present", None, "required",
               False, measured=False, why="not in the report")
        return
    T = np.asarray(T, np.float64)
    dev = float(np.max(np.abs(np.diag(T) - 1.0)))
    au.add("B2", "intrinsics", "gyro scale deviation", dev, f"<= {SCALE_TOL:.2f}",
           dev <= SCALE_TOL,
           why=f"diag {np.round(np.diag(T), 4).tolist()}; a consumer MEMS gyro is "
               f"0.1-2 % off, 5 % is already a bad part",
           action="do not correct with this matrix -- it is a fit artefact")

    off = float(np.max(np.abs(T - np.diag(np.diag(T)))))
    au.add("B3", "intrinsics", "gyro axis skew", off, f"<= {SKEW_TOL:.3f}",
           off <= SKEW_TOL,
           why=f"off-diagonal max {off:.4f}",
           action="axis misalignment above ~1 deg means the mount or the axis "
                  "map is wrong, not the sensor")

    lower = float(np.abs(np.tril(T, -1)).max())
    au.add("B4", "intrinsics", "parameterised as upper triangular", lower,
           "== 0", lower < 1e-6,
           why=("T is symmetric (|T - T'| = 0): it is the polar factor of A, i.e. "
                "M expressed in the *camera* frame, not the gyro's own scale. "
                "imu0_intrinsics.yaml documents omega_true = inv(T)(omega_raw - b), "
                "which applies it in the IMU frame -- the correction is applied in "
                "the wrong basis"),
           action="split A = M R by RQ (M upper triangular, R orthogonal) and "
                  "write M, or document the basis of T and use inv(R) * inv(T)")

    R = imu.get("R_imu_cam")
    if R is not None:
        R = np.asarray(R, np.float64)
        orth = float(np.abs(R.T @ R - np.eye(3)).max())
        det = float(np.linalg.det(R))
        au.add("B5", "intrinsics", "R_imu_cam is a rotation", orth, "<= 1e-6",
               orth <= 1e-6 and det > 0,
               why=f"orthogonality error {orth:.2e}, det {det:+.6f}")
        # nearest signed axis permutation: a wrong branch of the fit usually
        # lands on a "reflection-like" or 90-deg-off answer
        best = 180.0
        for perm in _signed_permutations():
            c = (np.trace(perm.T @ R) - 1.0) / 2.0
            best = min(best, math.degrees(math.acos(max(-1.0, min(1.0, c)))))
        au.add("B6", "intrinsics", "axis map near a permutation", best,
               f"<= {AXIS_MAP_MAX_DEG:.0f} deg", best <= AXIS_MAP_MAX_DEG,
               why="the nearest signed permutation of the body axes is "
                   f"{best:.1f} deg away",
               action="check the mounting drawing; a 45 deg + answer means the "
                      "fit picked a wrong branch")


def _signed_permutations():
    import itertools
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            M = np.zeros((3, 3))
            for r, c in enumerate(perm):
                M[r, c] = signs[r]
            out.append(M)
    return out


def check_sync(au, session, rep, intr):
    imu = (rep or {}).get("imu") or {}
    off = imu.get("time_offset_s")
    coarse = imu.get("coarse_offset_s")
    if off is None:
        au.add("C1", "sync", "cam-IMU time offset", None, "required", False,
               measured=False, why="no cam-IMU fit")
    else:
        if coarse is None:
            au.add("C1", "sync", "offset: coarse vs 3-D fit", None, "required",
                   False, measured=False, why="coarse offset missing")
        else:
            d = abs(float(off) - float(coarse))
            # The coarse correlation only seeds the refine, so the bar is the
            # refine window, not 20 ms. What must hold tightly is that the refined
            # offset agrees with the independent gyro-to-pose offset (C4).
            au.add("C1", "sync", "offset: refine stays in the coarse basin", d,
                   "<= 0.55 s", d <= 0.55,
                   why=f"|omega| correlation says {float(coarse) * 1000:+.0f} ms, "
                       f"the 3-D rate fit says {float(off) * 1000:+.0f} ms; the "
                       f"correlation is coarse by design, so a small difference is "
                       f"healthy -- a large one means the refine ran away",
                   action="if the refine sits at the edge of the window the "
                          "correlation is too weak to seed it; re-record with "
                          "faster rotation")

        # offset is only meaningful if fixing it actually fixes something
        resid = imu.get("rot_residual_deg")
        au.add("C2", "sync", "offset validated by the fit it came from", resid,
               f"<= {RATE_RESIDUAL_MAX_DEG:.0f} deg",
               resid is not None and resid <= RATE_RESIDUAL_MAX_DEG,
               why="the offset is chosen by minimising this residual; at "
                   f"{_fmt(resid)} deg the residual is larger than the motion "
                   "between views, so the offset carries no information",
               action="re-record with slow, large, multi-axis rotation so the "
                      "residual can drop below the ambiguity")

    # independent evidence: the gyro against the attitude the box publishes.
    # Both are on the device clock, so any real cam-side latency shows up here
    # as a disagreement with the cam-IMU offset.
    if session is None:
        au.add("C3", "sync", "gyro-to-pose alignment", None, "info", False,
               measured=False, why="no --session given")
        return
    try:
        import calibrate_imu_attitude as cia
        gyro_f = _find_first(session, "gyro")
        if gyro_f is None:
            raise FileNotFoundError("no gyro")
        tg, w = _read_series(gyro_f)
        pose = cia._load_pose(session)
        if not pose:
            raise FileNotFoundError("no head_pose.csv")
        bias = np.asarray((intr or {}).get("gyro_bias") or np.zeros(3), float)
        R = cia.integrate_gyro(tg, w - bias)
        t0 = tg[0] * 1e9 + (float(_first_ns(session, "gyro") or 0.0)) * 1e9 \
            if False else float(_first_ns(session, "gyro") or 0.0)
        p_t = pose["t"] - t0 if t0 else pose["t"] - pose["t"][0]
        keep = (p_t >= 0) & (p_t <= tg[-1])
        if keep.sum() < 20:
            raise ValueError("no overlap")
        idx0 = np.searchsorted(tg, p_t[keep]).clip(0, len(tg) - 1)
        qs = pose["quat"][keep]
        best, best_off = None, 0.0
        for ms in (-160, -120, -80, -40, 0, 40, 80, 120, 160):
            ii = np.clip(idx0 + int(round(ms / 1000.0 / max(1e-6, np.median(np.diff(tg))))),
                         0, len(tg) - 1)
            D = np.array([cia.quat_xyzw_to_R(q) @ R[k].T for q, k in zip(qs, ii)])
            ref = D[len(D) // 2]
            e = np.array([cia.rot_angle_deg(ref.T @ d) for d in D])
            p95 = float(np.percentile(e, 95))
            if best is None or p95 < best:
                best, best_off = p95, ms
        au.add("C3", "sync", "gyro-to-pose alignment", f"{best_off:+d} ms / p95 {best:.2f} deg",
               "<= 20 ms", abs(best_off) <= 20,
               why="the gyro integration and the published attitude share the "
                   "device clock; this is the only offset that is measured "
                   "without the cameras",
               action="if this is 0 ms and the cam-IMU offset is not, the offset "
                      "belongs to the camera link (encode/transfer latency), and "
                      "it must be measured on the camera, not absorbed here")
        if off is not None:
            gap = abs(float(off) * 1000.0 - best_off)
            au.add("C4", "sync", "cam-IMU offset vs gyro-pose offset", gap,
                   f"<= {OFFSET_AGREE_S * 1000:.0f} ms", gap <= OFFSET_AGREE_S * 1000,
                   why=f"cam-IMU {float(off) * 1000:+.0f} ms, gyro-pose "
                       f"{best_off:+d} ms; both streams claim the device clock",
                   action="resolve which link carries the delay before shipping "
                          "a timeshift_cam_imu")
    except Exception as exc:  # noqa: BLE001 - a missing pose file is not a failure
        au.add("C3", "sync", "gyro-to-pose alignment", None, "info", False,
               measured=False, why=f"skipped: {type(exc).__name__}: {exc}")

    # how far apart the views used by the rate fit actually are: a sparse
    # view set turns "relative rotation per frame" into "average rotation over
    # 1.4 s", and averaging then compared against an instantaneous gyro sample
    # is a model error no fit can remove
    foc = ((rep or {}).get("time_offsets_cam") or {})
    fps = [v.get("frame_s") for v in foc.values() if isinstance(v, dict)]
    gap = imu.get("view_gap_s")
    fs = None
    if gap is not None:
        au.add("C5", "sync", "view spacing used by the rate fit", gap,
               f"<= {VIEW_GAP_MAX_S:.1f} s", gap <= VIEW_GAP_MAX_S,
               why="each pair averages the camera rotation over this gap; the gyro "
                   "is now averaged over the same span, so the model is "
                   "consistent, but the pose error per pair grows with the gap "
                   "and 1/gap multiplies it into the rate",
               action="feed consecutive video frames to the cam-IMU stage instead "
                      "of the selected views: 30 fps gives 33 ms gaps")
    else:
        # frame_s is None whenever the per-camera clock offset was not resolved
        # (no overlap in the sweep), so this list can be all-None. max() on the
        # filtered list then raises "empty iterable" and takes the whole audit
        # down -- which is exactly the report a broken take produces.
        fs = max((float(f) for f in fps if f), default=None)
        if fs is None:
            au.add("C5", "sync", "view spacing used by the rate fit", None,
                   "<= 0.10 s", False, measured=False,
                   why="no camera clock offset was resolved, so the view spacing "
                       "behind the rate fit is unknown",
                   action="resolve the per-camera offset first (needs board poses "
                          "on both channels at the same instants)")
    if fs is not None:
        au.add("C5", "sync", "view spacing used by the rate fit", fs,
               "<= 0.10 s", fs <= 0.10,
               why="the rate fit compares a *mean* camera rate over the view gap "
                   "with an *instantaneous* gyro sample; at this spacing that is "
                   "an average over ~1.4 s",
               action="either feed consecutive video frames to the cam-IMU stage "
                      "(not the 60 selected views) or compare integrals, not "
                      "instantaneous rates")


def check_extrinsics(au, rep, intr):
    imu = (rep or {}).get("imu") or {}
    if not imu:
        au.add("D1", "extrinsics", "cam-IMU fit exists", None, "required", False,
               measured=False, why="no imu block in the report")
        return
    resid = imu.get("rot_residual_deg")
    au.add("D1", "extrinsics", "rate-fit residual", resid,
           f"<= {RATE_RESIDUAL_MAX_DEG:.0f} deg",
           resid is not None and resid <= RATE_RESIDUAL_MAX_DEG,
           why="median angle between predicted and measured rate over the pairs",
           action="no rotation reaches the camchain with this residual")
    au.add("D2", "extrinsics", "written to camchain", imu.get("written_to_camchain"),
           "expected false when unreliable",
           imu.get("reliable", True) or imu.get("written_to_camchain") is False,
           why="a rejected fit must not reach calibration_win.yaml")

    he = imu.get("hand_eye") or {}
    if he.get("status"):
        gap = he.get("rotation_gap_deg")
        if gap is not None:
            au.add("D3", "extrinsics", "rate fit vs AX=XB rotation", gap,
                   f"<= {ROT_AGREE_MAX_DEG:.0f} deg", gap <= ROT_AGREE_MAX_DEG,
                   why="two independent estimators of the same rotation",
                   action="their disagreement is the error bar on T_cam_imu")
        r = he.get("residual_mm")
        if r is not None:
            # machine-zero residual on a 3N-equation / 6+3n-unknown system means
            # the least-squares solution sits in a null space, not that the fit
            # is perfect: vel_i appears in one or two intervals, so its three
            # components are not pinned down.
            degenerate = r < 1e-6
            au.add("D4", "extrinsics", "hand-eye residual is not machine zero", r,
                   "> 1e-6 mm", not degenerate,
                   why="residual 8e-13 mm over a solve with 6+3n unknowns and "
                       "3 x intervals equations is a rank-deficient system, not a "
                       "good fit; the per-frame velocities are free variables "
                       "constrained by one interval each",
                   action="eliminate v_i (v_i = v_0 + sum dv from the preintegrated "
                          "accel) so the system has 9 unknowns, and reject when "
                          "rank < ncols")
        g = he.get("gravity_m_s2")
        if g is not None:
            d = abs(float(g) - GRAVITY)
            au.add("D5", "extrinsics", "gravity from the 6-DoF solve", g,
                   f"within {GRAVITY_TOL:.2f} of {GRAVITY:.2f}", d <= GRAVITY_TOL,
                   why="gravity is a nuisance unknown in the translation solve; a "
                       "wrong |g| means the accel stream entering it is not the "
                       "accel the rig sees (uncalibrated bias/scale)",
                   action="calibrate the accelerometer (six faces) before any "
                          "6-DoF hand-eye; do not let an uncalibrated accel "
                          "estimate gravity")
        t = he.get("t_norm_mm")
        if t is not None:
            au.add("D6", "extrinsics", "lever arm is physically possible", t / 1000.0,
                   f"<= {LEVER_MAX_M:.2f} m", t / 1000.0 <= LEVER_MAX_M,
                   why="the IMU and the cameras are in the same ~20 cm box",
                   action="a lever arm of this size means the translation block is "
                          "unconstrained and the solve returned its minimum-norm "
                          "answer")
    la = imu.get("lever_arm") or {}
    au.add("D7", "extrinsics", "lever arm independently measured",
           la.get("status"), "ok", la.get("status") == "ok",
           why="the centrifugal fit sees the arm only through omega^2; without "
               "1-3 Hz rotation it is starved",
           action="leave t = 0 and let VIO estimate it, or record fast turns")


def check_noise(au, intr):
    al = (intr or {}).get("allan") or {}
    per = al.get("per_axis") or {}
    if not per:
        au.add("E1", "noise", "Allan measured", None, "required", False,
               measured=False, why="no per-axis curve")
        return
    conf = al.get("confidence")
    au.add("E1", "noise", "Allan measured on still data", conf, "== measured",
           conf == "measured",
           why="on a moving take the shortest-tau deviation is sensor noise plus "
               "the motion's own high-frequency content",
           action="record a dedicated static take")
    for pre in ("g", "a"):
        vals = [(k, v.get("noise_density")) for k, v in per.items()
                if k.startswith(pre) and v.get("noise_density")]
        if len(vals) < 2:
            continue
        n = [v for _k, v in vals]
        ratio = max(n) / min(n)
        au.add(f"E2{pre}", "noise", f"{'gyro' if pre == 'g' else 'accel'} noise density across axes",
               ratio, f"<= {NOISE_AXIS_RATIO_MAX:.1f}", ratio <= NOISE_AXIS_RATIO_MAX,
               why=", ".join(f"{k}={v:.2e}" for k, v in vals)
                   + " -- one chip, three axes, expect them within a factor 2",
               action="a 7x spread means one axis was fitted on contaminated "
                      "still data (or on a slope that is not -0.5); report per "
                      "axis, do not take the median")

    slopes = [(k, v.get("white_slope")) for k, v in per.items()
              if v.get("white_slope") is not None]
    bad = [(k, s) for k, s in slopes if abs(s + 0.5) > WHITE_SLOPE_TOL]
    au.add("E3", "noise", "white-noise slope is -1/2",
           ", ".join(f"{k}:{s:+.2f}" for k, s in slopes),
           f"|slope + 0.5| <= {WHITE_SLOPE_TOL:.2f}",
           not bad,
           why="a slope away from -1/2 means the fitted tau window sits in a "
               "transition region, so the reported noise density is an "
               "extrapolation",
           action="fit N on tau < 0.1 s where the -1/2 region is flat")

    rw = [v.get("random_walk") for v in per.values()]
    has_rw = any(x is not None for x in rw)
    au.add("E4", "noise", "random walk measured", has_rw, "required",
           has_rw,
           why="random walk needs the +1/2 region past ~10-100 s; with the "
               "longest still run at ~38 s the Allan curve stops before it",
           action="Kalibr/VIO need this number for the process covariance; a nan "
                  "propagates into the filter, a made-up value makes the IMU look "
                  "better than it is")

    bi = [(k, v.get("bias_instability"), v.get("bias_instability_tau"))
          for k, v in per.items() if v.get("bias_instability")]
    if bi:
        earliest = min(t for _k, _v, t in bi if t)
        au.add("E5", "noise", "bias instability read past its plateau",
               f"tau={earliest:.1f} s", ">= 100 s", earliest >= 100.0,
               why="bias instability is the flat minimum of the curve, reached "
                   "at 10-100 s on a MEMS gyro; reading it at a few seconds "
                   "returns the tail of the white-noise slope",
               action="treat the number as noise, not as bias instability")


def check_outputs(au, out: Path, rep):
    imu = (rep or {}).get("imu") or {}
    reliable = imu.get("reliable")
    intr_yaml = out / "imu0_intrinsics.yaml"
    imu0 = out / "imu" / "imu0.yaml"
    chain = out / "calibration_win.yaml"

    txt_intr = intr_yaml.read_text(encoding="utf-8") if intr_yaml.exists() else ""
    txt_imu0 = imu0.read_text(encoding="utf-8") if imu0.exists() else ""
    txt_chain = chain.read_text(encoding="utf-8") if chain.exists() else ""

    if txt_intr:
        has_T = ("T_cam_imu:" in txt_intr
                 and "T_cam_imu: null" not in txt_intr)
        au.add("F1", "output", "rejected fit not written as a result",
               f"reliable={reliable} T_written={has_T}",
               "expected: reliable true, or no T",
               (reliable is not False) or not has_T,
               why="imu0_intrinsics.yaml carries T_cam_imu even though the fit "
                   "was rejected -- the file is the one a reader trusts",
               action="write T only when reliable; otherwise write the reason")

    if txt_imu0:
        T = _matrix_after(txt_imu0, "T_cam_imu:")
        ident = T is not None and np.allclose(T, np.eye(4), atol=1e-9)
        # an identity is fine when the file says out loud that it is a placeholder
        labelled = "PLACEHOLDER" in txt_imu0
        au.add("F2", "output", "imu/imu0.yaml does not claim a zero transform",
               "identity (labelled)" if (ident and labelled)
               else ("identity (unlabelled)" if ident else "measured"),
               "measured, or labelled as a placeholder",
               (not ident) or labelled,
               why="the standalone imu0.yaml writes T_cam_imu = I because it is "
                   "built before the cam-IMU stage; the real transform lives in "
                   "imu0_intrinsics.yaml, so the two files disagree",
               action="emit one imu0 block, after stage 3, and delete the "
                      "placeholder")
        nan = "nan" in txt_imu0.lower()
        au.add("F3", "output", "no nan in the imu0 block", nan, "no nan", not nan,
               why="nan is written on purpose when a value is unknown, but a "
                   "consumer building a covariance from it propagates nan",
               action="omit the whole block, or write a conservative bound with "
                      "the provenance")

    au.add("F4", "output", "camchain agrees with the gate",
           "imu0 present" if "imu0:" in txt_chain else "imu0 absent",
           "absent when unreliable",
           (reliable is not False) or ("imu0:" not in txt_chain),
           why="this one is done right: a rejected rotation never reaches the "
               "camchain")


# ---------------------------------------------------------------------------
# driver


def run(out: Path, session: Path | None = None, rep=None, intr=None, att=None):
    """Audit one run. *rep* / *intr* / *att* may be passed in memory: the
    pipeline calls this before calibration_report.json exists, and re-reading a
    file it is about to write would audit a previous run."""
    if rep is None:
        rep = _json(out / "calibration_report.json")
    if intr is None:
        intr = _json(out / "imu" / "imu_report.json")
    if att is None:
        att = _json(out / "imu_attitude" / "imu_attitude.json")
    au = Audit()

    if rep is None and intr is None:
        return au, {"error": f"nothing to audit in {out}"}

    check_sufficiency(au, session, intr)
    check_intrinsics(au, intr, rep)
    check_sync(au, session, rep, intr)
    check_extrinsics(au, rep, intr)
    check_noise(au, intr)
    check_outputs(au, out, rep)

    if att is not None:
        c = att.get("consistency_vs_pose") or {}
        au.add("G1", "consistency", "gyro vs published attitude", c.get("p95_deg"),
               "info (circular if head_pose uses this gyro)", True,
               why="a low p95 here proves the bias and the time alignment, NOT "
                   "the extrinsic: if head_pose is fused from the same gyro the "
                   "two agree by construction, and the constant rotation is "
                   "absorbed by construction too")
    p, f, s = au.counts()
    summary = {"pass": p, "fail": f, "skipped": s,
               "verdict": ", ".join(f"{r['id']} {r['name']}" for r in au.fails()) or "no failures"}
    return au, summary


def _print(au, summary):
    w = 46
    print("=" * 96)
    print("IMU calibration audit")
    print("=" * 96)
    for layer in Audit.LAYERS + ("consistency",):
        rows = [r for r in au.rows if r["layer"] == layer]
        if not rows:
            continue
        print(f"\n-- {layer}")
        for r in rows:
            tag = "PASS" if r["ok"] is True else ("FAIL" if r["ok"] is False else "SKIP")
            print(f"  [{tag}] {r['id']:<3} {r['name']:<{w}}"
                  f"{_fmt(r['value']):>16}  {r['limit']}")
            if r["ok"] is not True and r.get("why"):
                for line in _wrap("why: " + r["why"], 92):
                    print("         " + line)
            if r["ok"] is False and r.get("action"):
                for line in _wrap("fix: " + r["action"], 92):
                    print("         " + line)
    p, f, s = au.counts()
    print("\n" + "=" * 96)
    print(f"{p} pass, {f} fail, {s} skipped")
    blockers = au.blocked_by()
    if blockers:
        print("first failure per layer (fix in this order):")
        for r in blockers:
            print(f"  {r['layer']:<13} {r['id']} {r['name']}")
    print("=" * 96)


def _wrap(text, width):
    words, line, out = text.split(), "", []
    for wd in words:
        if len(line) + len(wd) + 1 > width:
            out.append(line)
            line = wd
        else:
            line = f"{line} {wd}".strip()
    if line:
        out.append(line)
    return out


def _first_ns(session: Path, hint: str):
    f = _find_first(session, hint)
    if f is None:
        return None
    try:
        with open(f, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if line.startswith("#") or not line.strip():
                    continue
                return float(line.split(",")[0]) / 1e9
    except (OSError, ValueError):
        return None
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="audit one IMU calibration")
    ap.add_argument("--out", required=True,
                    help="calibration output dir (has calibration_report.json)")
    ap.add_argument("--session", default="",
                    help="raw take dir; without it only the written numbers are checked")
    ap.add_argument("--json", default="", help="write the audit as json here")
    ap.add_argument("--strict", action="store_true", help="exit 1 on any FAIL")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if not out.is_dir():
        print(f"not a directory: {out}", file=sys.stderr)
        return 2
    session = Path(a.session) if a.session else None
    au, summary = run(out, session)
    _print(au, summary)
    if a.json:
        Path(a.json).write_text(
            json.dumps({"summary": summary, "checks": au.rows}, indent=2,
                       ensure_ascii=False, default=lambda o: o.tolist()
                       if hasattr(o, "tolist") else str(o)),
            encoding="utf-8")
        print(f"[json] {a.json}")
    if summary.get("error"):
        return 2
    return 1 if (summary["fail"] and a.strict) else 0


if __name__ == "__main__":
    raise SystemExit(main())
