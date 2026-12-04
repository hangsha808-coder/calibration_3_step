"""IMU attitude calibration: which way is up, which way is forward, and does the
gyro agree with the attitude the box itself reports.

Three separate questions, deliberately answered separately, because they fail for
different reasons:

  1. **Tilt (gravity)** -- the mean accelerometer vector while the rig is still
     points at the sky. That fixes roll and pitch of the IMU frame with no
     assumption about the rest of the rig. A wrong tilt here shows up later as a
     cam-IMU rotation that is "close but always leaning".
  2. **Heading (mag)** -- the horizontal part of the magnetometer vector gives
     yaw. This box reports an uncalibrated magnetometer, so the number is given
     with its own error bar and is allowed to be absent.
  3. **Self-consistency** -- integrating the bias-corrected gyro and comparing it
     with `head_pose.csv` (the attitude the capture app already publishes) says
     whether the gyro scale/skew we fitted can actually reproduce motion. If the
     two disagree by degrees per second of motion, the cam-IMU rotation is being
     built on a gyro that lies.

Nothing here writes a calibration; it produces `imu_attitude.yaml` plus a report
dict for calibrate_windows to embed.

CLI
---
    python tools/calibrate_imu_attitude.py --session <take dir> [--out dir]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

# The tools live in sub-packages now (calib/ check/ kalibr/ live/ selftest/ setup/),
# but they still import each other by bare module name. _paths.install() puts every
# one of those folders on sys.path, so `import frame_times` keeps working from here.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _paths import install as _install_tool_dirs  # noqa: E402
_install_tool_dirs()
import calibrate_imu as ci  # noqa: E402
import frame_times  # noqa: E402
from make_euroc import _find  # noqa: E402

GRAVITY = 9.80665
# below this many seconds of stillness the tilt is still usable but the gyro bias
# is not, and the report says which of the two it had to skip
MIN_STATIC_FOR_BIAS = 1.0
TILT_PASS_DEG = 0.5          # repeatability of the gravity estimate between windows
CONSISTENCY_PASS_DEG = 5.0   # gyro integration vs published attitude, p95
DRIFT_PASS_DEG_MIN = 60.0    # residual yaw/attitude drift per minute


# ---------------------------------------------------------------------------
# small SO(3) helpers (kept local: this module must stay importable on its own)


def exp_so3(v: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(v))
    if th < 1e-12:
        return np.eye(3)
    k = v / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def rot_angle_deg(R: np.ndarray) -> float:
    c = (np.trace(R) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def quat_xyzw_to_R(q) -> np.ndarray:
    x, y, z, w = np.asarray(q, float) / (np.linalg.norm(q) or 1.0)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def R_to_quat_xyzw(R: np.ndarray) -> list[float]:
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        w, x, y, z = 0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w, x, y, z = (R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w, x, y, z = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w, x, y, z = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s
    return [float(x), float(y), float(z), float(w)]


def integrate_gyro(t: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Cumulative rotation R(t) = R(t0) * prod exp(0.5 (w_k + w_k-1) dt)."""
    R = np.eye(3)
    out = np.empty((len(t), 3, 3))
    out[0] = R
    for i in range(1, len(t)):
        dt = t[i] - t[i - 1]
        if dt <= 0:
            out[i] = R
            continue
        R = R @ exp_so3(0.5 * (w[i] + w[i - 1]) * dt)
        out[i] = R
    return out


# ---------------------------------------------------------------------------


def _first_ns(session: Path, hint: str) -> float | None:
    files = _find(session, hint, {".csv"})
    if not files:
        return None
    parsed = frame_times.parse_csv(files[0])
    if not parsed.get("ok") or not parsed["rows"]:
        return None
    return parsed["rows"][0][1] / 1e9


def _load_pose(session: Path) -> dict | None:
    files = _find(session, "head_pose", {".csv"})
    if not files:
        return None
    rows = []
    text = files[0].read_text(encoding="utf-8", errors="replace").splitlines()
    head = [h.strip().lower().lstrip("#") for h in text[0].split(",")]
    try:
        i_t = next(i for i, h in enumerate(head) if "time" in h)
        i_q = next(i for i, h in enumerate(head) if h.startswith("quat"))
    except StopIteration:
        return None
    mult = 1e-9 if "ns" in head[i_t] else 1.0
    for line in text[1:]:
        p = line.replace(";", ",").split(",")
        try:
            t = float(p[i_t]) * mult
            q = [float(p[i_q + k]) for k in range(4)]
        except (IndexError, ValueError):
            continue
        rows.append((t, q))
    if len(rows) < 3:
        return None
    a = np.asarray(rows, dtype=object)
    return {"t": np.array([r[0] for r in rows], float),
            "quat": np.array([r[1] for r in rows], float),
            "file": files[0].name}


def _segments_mean(x: np.ndarray, runs) -> tuple[np.ndarray, np.ndarray]:
    if not runs:
        return np.zeros(3), np.zeros(3)
    mean = np.array([x[a:b].mean(axis=0) for a, b in runs])
    std = np.array([x[a:b].std(axis=0) for a, b in runs])
    return np.median(mean, axis=0), np.median(std, axis=0)


def run(session: Path, out: Path | None = None, quiet: bool = False) -> dict:
    session = Path(session)
    imu = ci.load_imu(session)
    tg, ag = imu["gyro_t"], imu["acc_t"]
    acc_on_gyro = np.column_stack([np.interp(tg, ag, imu["acc"][:, k]) for k in range(3)])
    runs = ci.static_windows(tg, imu["gyro"], acc_on_gyro)
    still_s = float(sum(tg[b - 1] - tg[a] for a, b in runs)) if runs else 0.0

    # -- gravity / tilt -------------------------------------------------------
    # a take with no long stop still has a quietest stretch; using it for tilt is
    # fine (gravity dominates any slow slide) but it is NOT used for the bias,
    # which would swallow the rotation rate of that slide
    if runs:
        g_body, g_std = _segments_mean(acc_on_gyro, runs)
        tilt_source = f"{len(runs)} still window(s), {still_s:.2f} s"
    else:
        n = min(len(tg), 300)
        mags = np.linalg.norm(acc_on_gyro, axis=1)
        a_idx = int(np.argmin(np.convolve(mags, np.ones(n) / n, mode="valid")))
        g_body = acc_on_gyro[a_idx:a_idx + n].mean(axis=0)
        g_std = acc_on_gyro[a_idx:a_idx + n].std(axis=0)
        tilt_source = f"quietest {n / 1000:.2f} s (no still window)"
    g_norm = float(np.linalg.norm(g_body))
    up = g_body / g_norm if g_norm else np.array([0.0, 0.0, 1.0])

    # heading reference: horizontal magnetometer, when it is trustworthy
    mag = imu.get("mag")
    heading_source, heading_deg, mag_norm = "none (yaw arbitrary)", None, None
    if mag is not None and len(mag) > 10:
        m = np.median(mag, axis=0)
        mag_norm = float(np.linalg.norm(m))
        horiz = m - np.dot(m, up) * up
        if np.linalg.norm(horiz) > 0.2 * max(mag_norm, 1e-9):
            north = horiz / np.linalg.norm(horiz)
            heading_source = "magnetometer (uncalibrated)"
        else:
            north = None
    else:
        north = None
    if north is None:
        x0 = np.array([1.0, 0.0, 0.0]) if abs(up[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        north = x0 - np.dot(x0, up) * up
        north /= np.linalg.norm(north)
    east = np.cross(up, north)
    east /= np.linalg.norm(east)
    north = np.cross(east, up)
    # R_world_imu: rows are the world axes expressed in the IMU frame, so
    # p_world = R_world_imu @ p_imu
    R_world_imu = np.vstack([north, east, up])
    roll = float(np.degrees(np.arctan2(-up[1], up[2])))
    pitch = float(np.degrees(np.arctan2(up[0], np.hypot(up[1], up[2]))))
    if heading_source.startswith("magnetometer"):
        # body +x expressed in world = R @ e1; heading is its bearing from north
        heading_deg = float(np.degrees(np.arctan2(R_world_imu[1, 0], R_world_imu[0, 0])))
    # which body axis points at the sky: this rig is Y-up, so "roll -91 deg" is
    # technically right and completely unreadable -- name the axis instead
    names = "XYZ"
    up_axis = int(np.argmax(np.abs(up)))
    up_sign = "+" if up[up_axis] > 0 else "-"
    up_axis_note = (f"body {up_sign}{names[up_axis]} is up, "
                    f"{np.degrees(np.arccos(min(1.0, abs(up[up_axis])))):.2f} deg from gravity")

    # -- gyro bias -----------------------------------------------------------
    bias = None
    bias_note = None
    if still_s >= MIN_STATIC_FOR_BIAS and runs:
        bias, _ = _segments_mean(imu["gyro"], runs)
        seg_bias = np.array([imu["gyro"][a:b].mean(axis=0) for a, b in runs])
        bias_spread = float(np.abs(seg_bias - bias).max())
        bias_note = f"{len(runs)} windows, spread {bias_spread * 1e3:.3f} mrad/s"
    else:
        bias_spread = None
        bias_note = (f"only {still_s:.2f} s still (need {MIN_STATIC_FOR_BIAS:.1f} s): "
                     f"bias taken as zero, so the consistency check absorbs it")
        bias = np.zeros(3)

    # -- gyro vs published attitude -----------------------------------------
    pose = _load_pose(session)
    consistency = None
    if pose is not None:
        # both streams are on the device clock; the pose file starts a fraction of
        # a second after the IMU, so compare on the IMU's own samples
        gyro_free = imu["gyro"] - bias
        t_rel = tg - tg[0]
        R_gyro = integrate_gyro(t_rel, gyro_free)
        t0_abs = _first_ns(session, "gyro")
        p_t = pose["t"] - (t0_abs if t0_abs is not None else 0.0)
        keep = (p_t >= 0) & (p_t <= t_rel[-1])
        if keep.sum() >= 5:
            idx = np.searchsorted(t_rel, p_t[keep]).clip(0, len(t_rel) - 1)
            D = np.array([quat_xyzw_to_R(q) @ R_gyro[i].T
                          for q, i in zip(pose["quat"][keep], idx)])
            # the two frames differ by one constant rotation; measure how constant
            ref = D[len(D) // 2]
            err = np.array([rot_angle_deg(ref.T @ d) for d in D])
            span = float(t_rel[idx][-1] - t_rel[idx][0]) or 1.0
            if span > 2:
                slope = np.polyfit(t_rel[idx], err, 1)[0]
            else:
                slope = 0.0
            consistency = {
                "source": pose["file"], "n": int(keep.sum()), "span_s": span,
                "median_deg": float(np.median(err)),
                "p95_deg": float(np.percentile(err, 95)),
                "max_deg": float(err.max()),
                "drift_deg_per_min": float(slope * 60.0),
                # the constant rotation between IMU and the published attitude
                # frame: yaw-free, so it is mostly the mounting tilt
                "R_ref_imu_quat_xyzw": R_to_quat_xyzw(ref),
            }

    # -- verdict -------------------------------------------------------------
    problems = []
    if g_std.max() > 0.12:
        problems.append(f"gravity estimate noisy ({g_std.max():.3f} m/s^2 spread)")
    if abs(g_norm - GRAVITY) > 0.15:
        problems.append(f"|a| = {g_norm:.3f} m/s^2, {abs(g_norm - GRAVITY):.3f} off gravity")
    if consistency and consistency["p95_deg"] > CONSISTENCY_PASS_DEG:
        problems.append(f"gyro vs {consistency['source']}: p95 "
                        f"{consistency['p95_deg']:.1f} deg (limit {CONSISTENCY_PASS_DEG})")
    if consistency and abs(consistency["drift_deg_per_min"]) > DRIFT_PASS_DEG_MIN:
        problems.append(f"attitude drift {consistency['drift_deg_per_min']:.0f} deg/min")

    rep = {
        "ok": not problems,
        "problems": problems,
        "tilt_source": tilt_source,
        "still_seconds": still_s,
        "gravity_body_m_s2": g_body.tolist(),
        "gravity_norm_m_s2": g_norm,
        "gravity_spread_m_s2": g_std.tolist(),
        "tilt_deg": {"roll": roll, "pitch": pitch,
                     "body_z_from_vertical": float(np.degrees(
                         np.arccos(np.clip(up[2], -1, 1)))),
                     "up_axis": f"{up_sign}{names[up_axis]}",
                     "up_axis_from_gravity_deg": float(np.degrees(
                         np.arccos(min(1.0, abs(up[up_axis]))))),
                     "note": up_axis_note},
        "R_world_imu": R_world_imu.tolist(),
        "R_world_imu_quat_xyzw": R_to_quat_xyzw(R_world_imu),
        "heading": {"source": heading_source, "deg": heading_deg,
                    "mag_norm_uT": mag_norm},
        "gyro_bias_rad_s": np.asarray(bias).tolist(),
        "gyro_bias_note": bias_note,
        "gyro_bias_segment_spread_rad_s": bias_spread,
        "consistency_vs_pose": consistency,
        "limits": {"consistency_p95_deg": CONSISTENCY_PASS_DEG,
                   "drift_deg_per_min": DRIFT_PASS_DEG_MIN},
    }
    if out:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        write_yaml(out / "imu_attitude.yaml", rep)
        (out / "imu_attitude.json").write_text(
            json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    if not quiet:
        print(f"  [imu-att] {up_axis_note}; |a| {g_norm:.3f} m/s^2 ({tilt_source})")
        if bias is not None:
            print(f"  [imu-att] gyro bias {np.round(bias, 6).tolist()} rad/s "
                  f"({bias_note})")
        if consistency:
            print(f"  [imu-att] vs {consistency['source']}: median "
                  f"{consistency['median_deg']:.2f}deg, p95 "
                  f"{consistency['p95_deg']:.2f}deg over {consistency['span_s']:.1f}s, "
                  f"drift {consistency['drift_deg_per_min']:+.1f} deg/min")
        print(f"  [imu-att] {'PASS' if rep['ok'] else 'FAIL'}"
              + ("" if rep["ok"] else ": " + "; ".join(problems)))
    return rep


def write_yaml(path: Path, rep: dict) -> None:
    """A tiny yaml, hand-written: numbers and lists only, no anchors."""
    def num(v):
        return f"{v:.9g}"

    def mat(R):
        return "\n".join("    - [" + ", ".join(num(v) for v in row) + "]" for row in R)

    lines = [
        "# IMU attitude reference, produced by tools/calibrate_imu_attitude.py",
        "# p_world = R_world_imu * p_imu; world is x=north, y=east, z=up",
        f"tilt_source: \"{rep['tilt_source']}\"",
        f"still_seconds: {num(rep['still_seconds'])}",
        f"gravity_body_m_s2: [{', '.join(num(v) for v in rep['gravity_body_m_s2'])}]",
        f"gravity_norm_m_s2: {num(rep['gravity_norm_m_s2'])}",
        f"tilt_deg: {{roll: {num(rep['tilt_deg']['roll'])}, "
        f"pitch: {num(rep['tilt_deg']['pitch'])}}}",
        f"gyro_bias_rad_s: [{', '.join(num(v) for v in rep['gyro_bias_rad_s'])}]",
        f"heading_source: \"{rep['heading']['source']}\"",
        "R_world_imu:",
        mat(rep["R_world_imu"]),
    ]
    c = rep.get("consistency_vs_pose")
    if c:
        lines += [
            "consistency_vs_pose:",
            f"  source: {c['source']}",
            f"  median_deg: {num(c['median_deg'])}",
            f"  p95_deg: {num(c['p95_deg'])}",
            f"  drift_deg_per_min: {num(c['drift_deg_per_min'])}",
        ]
    lines.append(f"ok: {'true' if rep['ok'] else 'false'}")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--session", required=True)
    ap.add_argument("--out", default=None, help="default: <session>/imu_attitude")
    args = ap.parse_args(argv)
    session = Path(args.session).expanduser()
    if not session.is_dir():
        raise SystemExit(f"session not found: {session}")
    rep = run(session, Path(args.out) if args.out else session / "imu_attitude")
    print(json.dumps({k: v for k, v in rep.items() if k != "R_world_imu"},
                     indent=2, ensure_ascii=False))
    return 0 if rep["ok"] else 2


if __name__ == "__main__":
    sys.exit(main())
