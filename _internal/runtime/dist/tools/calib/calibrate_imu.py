"""IMU intrinsic calibration -- the part a camera-only pipeline never touches.

WHAT "IMU CALIBRATION" MEANS ON THIS RIG
    The capture box logs gyro / accel / mag at 1000 / 1000 / 100 Hz. Four things
    have to be known before those numbers mean anything:

      bias            what the sensor reads when it is not moving. Slowly varying;
                      estimate it from the still parts of every take and let the
                      consumer refine it online.
      noise model     how much of the signal is white noise and how far the bias
                      wanders. This is what a VIO filter's process/measurement
                      covariance is built from (Allan variance: noise density N,
                      random walk K, bias instability B).
      scale + axes    a real sensor reports 1.03x on x with 0.5 deg of skew
                      against y. Left uncorrected it appears as a constant
                      rotation-rate bias that cam-IMU alignment then blames on
                      the extrinsic.
      magnetometer    hard-iron offset + soft-iron matrix, estimated from an
                      ellipsoid fit over the take.

    Gyro scale/misalignment cannot be measured without a reference rotation, so
    this tool leaves the 3x3 gyro matrix at identity and reports it as
    "not_observable_from_static". The cloud camera-IMU run uses the calibrated
    IMU model and does not estimate a gyro scale matrix.

STATIC SEGMENT DETECTION
    A window is "still" when the gyro rate stays below ~0.02 rad/s and the accel
    norm varies by less than a few mg. Detection is deliberately conservative:
    a false static window poisons the bias, a missed one only loses data.

USAGE
    envs\\dataprocess\\python.exe dist\\tools\\calib\\calibrate_imu.py ^
        --session input\\20260819_014549 --out Datacache\\imu
    (the calibration pipeline calls run_imu_calibration() directly)

OUTPUT
    imu_report.json   bias, Allan coefficients, scale/misalignment, mag, quality
    allan.png         the standard log-log Allan deviation plot (gyro + accel)
    imu0.yaml         Kalibr `imu0:` block, ready to paste into a camchain
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

# The tools live in sub-packages now (calib/ check/ kalibr/ live/ selftest/ setup/),
# but they still import each other by bare module name. _paths.install() puts every
# one of those folders on sys.path, so `import frame_times` keeps working from here.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _paths import install as _install_tool_dirs  # noqa: E402
_install_tool_dirs()
from make_euroc import _find, _load_triplet, _ns_column, _scale_from_header  # noqa: E402

GRAVITY = 9.80665

# a still window: gyro rate below this and accel norm this stable
STATIC_GYRO_RAD_S = 0.025
STATIC_ACC_STD = 0.035
STATIC_MIN_S = 0.20


# ---------------------------------------------------------------------------
# loading


def _read_series(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """(t_sec relative to first sample, Nx3 values) from one sensor CSV."""
    rows = _load_triplet(path)
    if len(rows) < 20:
        raise ValueError(f"{path.name}: only {len(rows)} rows")
    rows = _ns_column(rows, _scale_from_header(path))
    a = np.asarray(rows, np.float64)
    # Subtract the epoch before converting to float, retaining nanosecond spacing.
    origin = rows[0][0]
    t = np.asarray([(r[0] - origin) * 1e-9 for r in rows], np.float64)
    keep = np.concatenate([[True], np.diff(t) > 0])
    return t[keep] - t[keep][0], a[keep, 1:4]


def load_imu(session: Path, gyro_hint: str = "gyro", acc_hint: str = "acc",
             mag_hint: str = "mag") -> dict:
    """Every IMU stream this session has, on its own clock, in seconds."""
    def first(hint, exts=(".csv",)):
        files = _find(session, hint, set(exts))
        return files[0] if files else None

    out = {}
    g = first(gyro_hint)
    a = first(acc_hint)
    if g is None or a is None:
        raise FileNotFoundError(
            f"no IMU in {session}: need a *{gyro_hint}* and a *{acc_hint}* csv")
    out["gyro_t"], out["gyro"] = _read_series(g)
    out["acc_t"], out["acc"] = _read_series(a)
    m = first(mag_hint)
    if m is not None:
        try:
            out["mag_t"], out["mag"] = _read_series(m)
        except ValueError:
            pass
    out["files"] = {"gyro": g.name, "acc": a.name,
                    "mag": m.name if m else None}
    return out


# ---------------------------------------------------------------------------
# still (bias) windows


def stillness(t: np.ndarray, gyro: np.ndarray, acc: np.ndarray):
    """Per-sample stillness mask plus the quietest-window summary.

    Thresholds are absolute on purpose. A take that never stops yields "no still
    window", which is the truth and lets the caller say "bias unknown" instead of
    inventing one from slow motion: an adaptive percentile threshold would
    happily label a smooth pan as still and bake its rate into the bias.
    """
    n = min(len(t), len(gyro), len(acc))
    gw = np.linalg.norm(gyro[:n], axis=1)
    an = np.linalg.norm(acc[:n], axis=1)
    dt = float(np.median(np.diff(t[:n]))) if n > 2 else 0.001
    win = max(1, int(round(0.10 / dt)))
    k = np.ones(win) / win
    roll_g = np.convolve(gw, k, mode="same")
    # the accel norm is judged over 0.5 s: white noise averages out there, while
    # a slide or a slow turn still moves it by tens of mg
    win_a = max(1, int(round(0.50 / dt)))
    ka = np.ones(win_a) / win_a
    am = np.convolve(an, ka, mode="same")          # 0.5 s mean of |a|
    # how much that 0.5 s mean itself moves over 1 s: white noise averages out
    # inside the first window, a slide or a turn does not
    win_b = max(1, int(round(1.0 / dt)))
    kb = np.ones(win_b) / win_b
    mam = np.convolve(am, kb, mode="same")
    spread = np.sqrt(np.maximum(np.convolve(am * am, kb, mode="same") - mam ** 2, 0))
    # a pose change with no motion between poses (rig lifted and put down
    # quickly) keeps |a| constant but moves the vector: test the drift of the
    # 0.5 s mean against where it was a second ago
    lag = max(1, int(round(1.0 / dt)))
    a_mean = np.column_stack([np.convolve(acc[:n, k], ka, mode="same") for k in range(3)])
    drift_mag = np.zeros(len(a_mean))
    drift_mag[lag:] = np.linalg.norm(a_mean[lag:] - a_mean[:-lag], axis=1)
    mask = (roll_g < STATIC_GYRO_RAD_S) & (spread < STATIC_ACC_STD) & (drift_mag < 0.5)
    summary = {"quietest_gyro_rad_s": float(np.percentile(roll_g, 1)),
               "quietest_accel_spread": float(np.percentile(spread, 1)),
               "gyro_threshold": STATIC_GYRO_RAD_S,
               "accel_threshold": STATIC_ACC_STD}
    return mask, summary


def static_windows(t: np.ndarray, gyro: np.ndarray, acc: np.ndarray,
                   min_len: float = STATIC_MIN_S) -> list[tuple[int, int]]:
    """Runs of samples where the device was not moving (via stillness())."""
    mask, _ = stillness(t, gyro, acc)
    runs, start = [], None
    for i, s_ in enumerate(mask):
        if s_ and start is None:
            start = i
        elif not s_ and start is not None:
            if t[i] - t[start] >= min_len:
                runs.append((start, i))
            start = None
    if start is not None and t[-1] - t[start] >= min_len:
        runs.append((start, len(mask)))
    return runs


def _stats(x: np.ndarray, runs) -> tuple[np.ndarray, np.ndarray, int]:
    """Mean and per-window std of x over the still runs."""
    if not runs:
        return np.zeros(x.shape[1]), np.zeros(x.shape[1]), 0
    chunks, stds = [], []
    for a, b in runs:
        chunks.append(x[a:b])
        if b - a > 3:
            stds.append(x[a:b].std(axis=0))
    mean = np.concatenate(chunks).mean(axis=0)
    std = np.median(np.array(stds), axis=0) if stds else np.zeros(x.shape[1])
    return mean, std, len(runs)


# ---------------------------------------------------------------------------
# Allan variance


def allan_deviation(t: np.ndarray, x: np.ndarray, max_points: int = 60):
    """Overlapping Allan deviation of one axis; (tau, adev).

    AVAR(tau) = 1/(2 (N-2m+1)) * sum_k (theta_{k+m} - theta_k)^2 with theta the
    mean of m consecutive samples. Cluster means come from a cumulative sum, so
    the whole curve costs one pass per tau instead of N*m.
    """
    n = len(x)
    dt = float(np.median(np.diff(t)))
    csum = np.concatenate([[0.0], np.cumsum(x)])
    ms = np.unique(np.round(np.logspace(0, np.log10(max(2, n // 6)),
                                        max_points)).astype(int))
    taus, adev = [], []
    for m in ms:
        if m < 1 or 2 * m >= n:
            continue
        # theta_k = (csum[k+m] - csum[k]) / m
        theta = (csum[m:] - csum[:-m]) / m
        d = theta[m:] - theta[:-m]
        if d.size < 2:
            continue
        taus.append(m * dt)
        adev.append(math.sqrt(0.5 * float(np.mean(d * d))))
    return np.array(taus), np.array(adev)


def allan_deviation_runs(t_runs, x_runs, max_points: int = 60):
    """Allan deviation pooled across disjoint qualified static runs.

    Each run is evaluated independently so pose changes and gaps never create
    artificial differences.  At each cluster size, squared differences from
    every run are pooled before taking the square root.
    """
    valid = [(np.asarray(t, float), np.asarray(x, float))
             for t, x in zip(t_runs, x_runs) if len(t) >= 3 and len(t) == len(x)]
    if not valid:
        return np.array([]), np.array([])
    dt = float(np.median(np.concatenate([np.diff(t) for t, _x in valid])))
    max_n = max(len(x) for _t, x in valid)
    ms = np.unique(np.round(np.logspace(
        0, np.log10(max(2, max_n // 6)), max_points)).astype(int))
    taus, adev = [], []
    for m in ms:
        sum_sq = 0.0
        count = 0
        for _t, x in valid:
            if m < 1 or 2 * m >= len(x):
                continue
            csum = np.concatenate([[0.0], np.cumsum(x)])
            theta = (csum[m:] - csum[:-m]) / m
            delta = theta[m:] - theta[:-m]
            sum_sq += float(np.sum(delta * delta))
            count += int(delta.size)
        if count < 2:
            continue
        taus.append(m * dt)
        adev.append(math.sqrt(0.5 * sum_sq / count))
    return np.asarray(taus), np.asarray(adev)


def _fit_slope(tau, adev, target: float, span: float = 0.25):
    """Least-squares log-log fit on the tau range whose slope is closest to
    *target* (-0.5 white noise, +0.5 random walk); returns (value, slope, rms)."""
    if len(tau) < 6:
        return None
    lt, la = np.log10(tau), np.log10(np.maximum(adev, 1e-15))
    best = None
    w = max(3, int(len(lt) * span))
    for i in range(0, len(lt) - w):
        p = np.polyfit(lt[i:i + w], la[i:i + w], 1)
        res = float(np.sqrt(np.mean((np.polyval(p, lt[i:i + w]) - la[i:i + w]) ** 2)))
        if res > 0.25:                      # not a straight region
            continue
        score = abs(p[0] - target) + 2.0 * res
        if best is None or score < best[0]:
            best = (score, p, float(lt[i]), float(lt[i + w - 1]))
    if best is None:
        return None
    _score, p, lo, hi = best
    return {"slope": float(p[0]), "poly": p,
            "at_1s": float(10 ** np.polyval(p, 0.0)),
            "at_3s": float(10 ** np.polyval(p, math.log10(3.0))),
            "tau_range": [float(10 ** lo), float(10 ** hi)]}


def allan_coefficients(t, x, label="x") -> dict:
    """Noise density N, random walk K, bias instability B for one axis."""
    tau, adev = allan_deviation(t, x)
    if len(tau) < 6:
        return {}
    white = _fit_slope(tau, adev, -0.5)
    rw = _fit_slope(tau, adev, +0.5)
    out = {"tau": tau.tolist(), "adev": adev.tolist()}
    if white:
        # adev(tau) = N / sqrt(tau)  ->  N = adev * sqrt(tau) at tau = 1 s
        out["noise_density"] = white["at_1s"]
        out["white_slope"] = white["slope"]
        out["white_tau"] = white["tau_range"]
    if rw and rw["slope"] > 0.25 and rw["tau_range"][1] >= 2.0:
        # adev(tau) = K sqrt(tau/3): at tau = 3 s the value *is* K. Only trust it
        # when the +1/2 stretch reaches past 2 s -- otherwise the "slope" is the
        # noise floor wandering, and reporting it would tell a filter that the
        # bias walks 50x faster than it does.
        out["random_walk_candidate"] = rw["at_3s"]
        out["rw_slope"] = rw["slope"]
        out["rw_tau"] = rw["tau_range"]
        if rw['tau_range'][1] >= 100.:
            out['random_walk'] = rw['at_3s']
            out['random_walk_status'] = 'measured_long_static'
    if 'random_walk' not in out:
        # A short hold cannot resolve long-term bias drift. The last three
        # Allan points provide a conservative input bound, with explicit status.
        out['random_walk'] = float(np.max(adev[-3:] * np.sqrt(3. / tau[-3:])))
        out['random_walk_status'] = 'upper_bound_short_static'
    # bias instability: floor of the curve (ignoring the two outermost decades)
    i0 = int(len(tau) * 0.15)
    i1 = int(len(tau) * 0.85) + 1
    j = int(np.argmin(adev[i0:i1])) + i0
    out["bias_instability_candidate"] = float(adev[j] / 0.664)
    out["bias_instability"] = float(adev[j] / 0.664) if tau[j] >= 100. else None
    out["bias_instability_tau"] = float(tau[j])
    return out


def allan_coefficients_runs(t_runs, x_runs, label="x") -> dict:
    """Coefficients from all qualified runs without crossing run boundaries."""
    tau, adev = allan_deviation_runs(t_runs, x_runs)
    if len(tau) < 6:
        return {}
    # The shortest cluster is the direct adjacent-sample Allan estimate.  It is
    # the only point guaranteed not to contain a later seconds-scale drift
    # region, so use N = adev(tau)*sqrt(tau) rather than searching the full
    # curve for an arbitrary -1/2 slope window.
    out = {
        "tau": tau.tolist(),
        "adev": adev.tolist(),
        "noise_density": float(adev[0] * math.sqrt(tau[0])),
        "noise_density_method": "shortest_tau_pooled_qualified_static_runs",
        "noise_density_tau_s": float(tau[0]),
        "qualified_static_runs": int(len(t_runs)),
        "qualified_static_seconds": float(sum(t[-1] - t[0] for t in t_runs if len(t) > 1)),
    }
    rw = _fit_slope(tau, adev, +0.5)
    if rw and rw["slope"] > 0.25 and rw["tau_range"][1] >= 2.0:
        out["random_walk_candidate"] = rw["at_3s"]
        out["rw_slope"] = rw["slope"]
        out["rw_tau"] = rw["tau_range"]
        if rw["tau_range"][1] >= 100.0:
            out["random_walk"] = rw["at_3s"]
            out["random_walk_status"] = "measured_long_static"
    if "random_walk" not in out:
        out["random_walk"] = float(np.max(adev[-3:] * np.sqrt(3.0 / tau[-3:])))
        out["random_walk_status"] = "upper_bound_short_static"
    i0 = int(len(tau) * 0.15)
    i1 = int(len(tau) * 0.85) + 1
    j = int(np.argmin(adev[i0:i1])) + i0
    out["bias_instability_candidate"] = float(adev[j] / 0.664)
    out["bias_instability"] = float(adev[j] / 0.664) if tau[j] >= 100.0 else None
    out["bias_instability_tau"] = float(tau[j])
    return out


# ---------------------------------------------------------------------------
# scale + misalignment


def fit_accel_scale(acc_static: np.ndarray, gyro_static: np.ndarray | None = None,
                    g: float = GRAVITY):
    """Bias, scale and axis skew from still poses in several orientations.

    A still accelerometer reads exactly gravity, so every pose gives
    |M a + b| = g. Squaring that turns it into one ellipsoid equation
    a' A a + 2 d' a + c = 0 (A = M'M / g^2), which is linear in nine unknowns and
    solved by SVD exactly like the magnetometer -- no Gauss-Newton, no local
    minimum, no blow-up when the poses are nearly coplanar. The centre of the
    ellipsoid is the bias; A = M'M with M upper triangular (Cholesky) is the
    conventional gauge for scale + skew, the same one Kalibr reports.

    The rotation part of M stays free until cam-IMU alignment: only the *shape*
    of the ellipsoid is observable from a still sensor, never its orientation.
    """
    a = np.asarray(acc_static, np.float64)
    if len(a) < 6:
        return {"status": "insufficient_orientations", "orientations": len(a)}
    unit = a / np.maximum(1e-9, np.linalg.norm(a, axis=1))[:, None]
    uniq = []
    for v in unit:
        if all(float(v @ u) < 0.985 for u in uniq):
            uniq.append(v)
    if len(uniq) < 6:
        return {"status": "insufficient_orientations", "orientations": len(uniq),
                "note": "need still poses in at least six different orientations"}
    if len(uniq) < 9:
        # six faces is the classic set: enough for bias + three scale factors,
        # not enough for the six skew terms (10 unknowns, 6 equations)
        return _fit_accel_diagonal(a, g, len(uniq))

    x, y, z = a[:, 0], a[:, 1], a[:, 2]
    D = np.column_stack([x * x, y * y, z * z, 2 * x * y, 2 * x * z, 2 * y * z,
                         2 * x, 2 * y, 2 * z, np.ones(len(a))])
    _u, _sv, vt = np.linalg.svd(D, full_matrices=True)
    p = vt[-1]
    A = np.array([[p[0], p[3], p[4]],
                  [p[3], p[1], p[5]],
                  [p[4], p[5], p[2]]])
    d = p[6:9]
    c = p[9]
    if abs(np.linalg.det(A)) < 1e-12:
        return {"status": "degenerate"}
    b = -np.linalg.solve(A, d)
    r2 = float(b @ A @ b - c)                       # radius^2 in equation units
    if r2 <= 0:
        # the SVD eigenvector has an arbitrary sign; flipping it flips the whole
        # quadric, so take the orientation that makes the ellipsoid real
        A, d, c = -A, -d, -c
        b = -np.linalg.solve(A, d)
        r2 = float(b @ A @ b - c)
    if r2 <= 0 or float(np.min(np.linalg.eigvalsh(A))) <= 0:
        return {"status": "degenerate"}
    A = A * (g * g / r2)                            # now |sqrt(A) a + ...| = g
    # Cholesky of the symmetric positive definite A -> upper triangular M
    try:
        M = np.linalg.cholesky(A).T
    except np.linalg.LinAlgError:
        w, V = np.linalg.eigh(A)
        if float(np.min(w)) <= 0:
            return {"status": "degenerate"}
        M = V @ np.diag(np.sqrt(w)) @ V.T
    # M is the *correction*: true_accel = M (raw - bias)
    ga = (a - b) @ M.T
    resid = np.linalg.norm(ga, axis=1) - g
    return {
        "status": "ok",
        "orientations": len(uniq),
        "M": M, "bias": b,
        "scale": np.diag(M),
        "convention": "true_accel = M @ (raw - bias)",
        "misalignment_deg": np.degrees([M[0, 1] / M[1, 1], M[0, 2] / M[2, 2],
                                        M[1, 2] / M[2, 2]]),
        "gravity_rms_m_s2": float(np.sqrt(np.mean(resid ** 2))),
        "gravity_max_m_s2": float(np.max(np.abs(resid))),
        "rotation_gauge": ("M is upper triangular: the rotation part is fixed by "
                           "cam-IMU alignment, this tool reports shape only"),
    }


def robust_accel_pose_observations(acc_static: np.ndarray, cosine_threshold: float = 0.985):
    """Balance repeated still windows by pose and reject within-pose outliers.

    The stillness detector can split one physical hold into many windows. Feeding
    those fragments directly to the six-pose fit overweights long/noisy holds.
    Cluster by gravity direction, reject vector-distance outliers inside each
    cluster, and return one component-wise median observation per physical pose.
    """
    values = np.asarray(acc_static, np.float64)
    if not len(values):
        return values, {"clusters": [], "removed_window_indices": []}
    unit = values / np.maximum(1e-9, np.linalg.norm(values, axis=1))[:, None]
    clusters = []
    for index, direction in enumerate(unit):
        match = next((cluster for cluster in clusters
                      if float(direction @ cluster["direction"]) >= cosine_threshold), None)
        if match is None:
            clusters.append({"indices": [index], "direction": direction.copy()})
        else:
            match["indices"].append(index)
            directions = unit[match["indices"]]
            centre = np.median(directions, axis=0)
            match["direction"] = centre / max(1e-9, np.linalg.norm(centre))

    representatives = []
    audit = []
    removed = []
    for cluster_index, cluster in enumerate(clusters):
        indices = np.asarray(cluster["indices"], int)
        rows = values[indices]
        centre = np.median(rows, axis=0)
        distances = np.linalg.norm(rows - centre, axis=1)
        median = float(np.median(distances))
        mad = float(np.median(np.abs(distances - median)))
        limit = max(0.02, median + 4.0 * 1.4826 * mad)
        keep = distances <= limit
        if not np.any(keep):
            keep[int(np.argmin(distances))] = True
        accepted_indices = indices[keep]
        rejected_indices = indices[~keep]
        representative = np.median(values[accepted_indices], axis=0)
        representatives.append(representative)
        removed.extend(map(int, rejected_indices))
        audit.append({
            "cluster": cluster_index,
            "input_window_indices": list(map(int, indices)),
            "accepted_window_indices": list(map(int, accepted_indices)),
            "rejected_window_indices": list(map(int, rejected_indices)),
            "distance_median_m_s2": median,
            "distance_mad_m_s2": mad,
            "distance_limit_m_s2": limit,
            "representative_m_s2": representative.tolist(),
        })
    return np.asarray(representatives), {
        "rule": "cluster gravity directions at cosine >= 0.985; within each pose keep vector "
                "distance <= max(0.02 m/s^2, median + 4 * 1.4826 * MAD); fit one median per pose",
        "input_windows": len(values), "pose_clusters": len(clusters),
        "fit_observations": len(representatives),
        "removed_window_indices": sorted(removed), "clusters": audit,
    }


def six_face_accel_pose_observations(acc_static: np.ndarray, cosine_threshold: float = 0.985):
    """Learn six physical face directions and keep one robust row per face.

    A device's IMU axes need not be aligned with its enclosure. Consequently a
    valid physical face can be far from canonical sensor +/-X/Y/Z. The prior is
    that the capture contains six repeated, distinct gravity directions, not
    that those directions equal the sensor axes. Extra direction clusters are
    treated as transition/outlier holds after the six best-supported clusters.
    """
    values = np.asarray(acc_static, np.float64)
    representatives, base = robust_accel_pose_observations(values, cosine_threshold)
    candidates = list(base.get("clusters") or [])
    selected = sorted(
        range(len(candidates)),
        key=lambda index: (
            -len(candidates[index].get("accepted_window_indices") or []), index
        ),
    )[:6]
    selected_set = set(selected)
    removed = set(map(int, base.get("removed_window_indices") or []))
    for index, cluster in enumerate(candidates):
        if index not in selected_set:
            removed.update(map(int, cluster.get("accepted_window_indices") or []))

    chosen_rows = []
    audit = []
    for face_number, cluster_index in enumerate(sorted(selected), 1):
        cluster = dict(candidates[cluster_index])
        accepted = cluster.get("accepted_window_indices") or []
        representative = np.median(values[np.asarray(accepted, int)], axis=0)
        chosen_rows.append(representative)
        cluster["face"] = f"face_{face_number}"
        cluster["candidate_cluster"] = cluster_index
        audit.append(cluster)

    missing = [f"face_{index}" for index in range(len(chosen_rows) + 1, 7)]
    return np.asarray(chosen_rows, np.float64), {
        "rule": "cluster static gravity directions from data at cosine >= "
                f"{float(cosine_threshold):.3f}; keep the six best-supported physical faces; "
                "reject within-face MAD outliers and extra transition clusters; fit one median per face",
        "face_prior": True,
        "face_coordinate_system": "data-derived physical enclosure faces; not assumed to equal sensor axes",
        "input_windows": len(values),
        "candidate_clusters": len(candidates),
        "pose_clusters": len(chosen_rows),
        "fit_observations": len(chosen_rows),
        "removed_window_indices": sorted(removed),
        "off_axis_window_indices": sorted(
            index for index in removed
            if all(index not in (cluster.get("rejected_window_indices") or [])
                   for cluster in audit)
        ),
        "missing_faces": missing,
        "clusters": audit,
    }


def _fit_accel_diagonal(a: np.ndarray, g: float, orientations: int):
    """Bias + per-axis scale (no skew) from at least six still poses."""
    s = np.ones(3)
    b = np.zeros(3)
    lam = 1e-3
    for _ in range(60):
        ga = a * s + b
        n = np.linalg.norm(ga, axis=1)
        r = n - g
        u = ga / np.maximum(1e-9, n)[:, None]
        J = np.hstack([u * a, u])             # d r / d s , d r / d b
        A = J.T @ J + lam * np.eye(6)
        try:
            d = np.linalg.solve(A, -J.T @ r)
        except np.linalg.LinAlgError:
            break
        s = s + d[:3]
        b = b + d[3:]
        if np.linalg.norm(d) < 1e-12:
            break
    # The optimizer used a*s + offset. Export the raw bias for (a-bias)*s.
    b = -b / s
    ga = (a - b) * s
    resid = np.linalg.norm(ga, axis=1) - g
    u = ga / np.maximum(1e-9, np.linalg.norm(ga, axis=1))[:, None]
    J = np.hstack([u * (a-b), -u * s])
    singular = np.linalg.svd(J, compute_uv=False)
    rank = int(np.linalg.matrix_rank(J))
    if rank < 6 or not np.isfinite(s).all() or np.any(s <= 0):
        return {"status": "degenerate", "design_rank": rank, "orientations": orientations}
    return {"status": "ok",
            "convention": "true_accel = scale * (raw - bias)",
            "orientations": orientations,
            "M": np.diag(s), "bias": b, "scale": s,
            "misalignment_deg": [0.0, 0.0, 0.0],
            "skew_observable": False,
            "design_rank": rank,
            "design_condition": float(singular[0] / singular[-1]),
            "gravity_rms_m_s2": float(np.sqrt(np.mean(resid ** 2))),
            "gravity_max_m_s2": float(np.max(np.abs(resid))),
            "note": ("only 6-8 distinct still orientations: bias and scale are "
                     "solved, axis skew is not (needs >= 9)")}


def fit_mag(mag: np.ndarray):
    """Hard iron (offset) + soft iron (3x3) from an ellipsoid fit.

    |A (m - b)| = 1 is linear in the 9 entries of A^T A, so a plain
    least-squares solve followed by a Cholesky factorisation is enough; the
    spread of the fitted norm is the honest quality number.
    """
    m = np.asarray(mag, np.float64)
    if len(m) < 100:
        return None
    span = m.max(axis=0) - m.min(axis=0)
    if float(span.min()) < 0.15 * float(span.max()):
        return {"status": "not_enough_rotation",
                "span": span.tolist(),
                "note": "rotate the rig through all axes to fit hard/soft iron"}
    x, y, z = m[:, 0], m[:, 1], m[:, 2]
    D = np.column_stack([x * x, y * y, z * z, 2 * x * y, 2 * x * z, 2 * y * z,
                         2 * x, 2 * y, 2 * z, np.ones(len(m))])
    # solve D p = 0 with ||p|| = 1 -> smallest singular vector
    _u, _s, vt = np.linalg.svd(D, full_matrices=True)
    p = vt[-1]
    A = np.array([[p[0], p[3], p[4]],
                  [p[3], p[1], p[5]],
                  [p[4], p[5], p[2]]])
    if abs(np.linalg.det(A)) < 1e-12:
        return {"status": "degenerate"}
    b = -np.linalg.solve(A, p[6:9])
    k = float(b @ A @ b - p[9])
    if k <= 0:
        return {"status": "degenerate"}
    A = A / k
    # soft iron matrix S = sqrt(A) up to scale, normalised so the field is 1
    w, V = np.linalg.eigh(A)
    w = np.maximum(w, 1e-12)
    S = V @ np.diag(np.sqrt(w)) @ V.T
    field = np.linalg.norm((m - b) @ S.T, axis=1)
    center = b
    radius = float(field.mean())
    if float(span.min() / max(1e-9, span.max())) < 0.35:
        return {"status": "not_enough_rotation",
                "span": span.tolist(),
                "coverage_ratio": float(span.min() / max(1e-9, span.max())),
                "note": "field coverage too narrow: rotate the rig about all axes"}
    return {"status": "ok",
            "hard_iron": b,
            "soft_iron": S * radius,
            "field_norm_mean": radius,
            "field_norm_std": float(field.std()),
            "field_norm_spread_pct": float(field.std() / max(1e-9, radius) * 100),
            "coverage_ratio": float(span.min() / max(1e-9, span.max()))}


# ---------------------------------------------------------------------------
# plot (cv2 only: matplotlib is not in the shipped exe)


def allan_plot(path: Path, curves: dict, w=1100, h=560):
    """Log-log Allan deviation, one line per axis, axes drawn by hand."""
    img = np.full((h, w, 3), 255, np.uint8)
    pad_l, pad_b, pad_t, pad_r = 90, 70, 60, 210
    allt = np.concatenate([c["tau"] for c in curves.values()])
    alla = np.concatenate([c["adev"] for c in curves.values()])
    ok = (np.asarray(alla) > 0)
    if not ok.any():
        return None
    lt = np.log10(np.asarray(allt)[ok])
    la = np.log10(np.asarray(alla)[ok])
    x0, x1 = float(lt.min()), float(lt.max())
    y0, y1 = float(la.min()) - 0.15, float(la.max()) + 0.15

    def px(t, a):
        u = (math.log10(t) - x0) / max(1e-9, x1 - x0)
        v = (math.log10(a) - y0) / max(1e-9, y1 - y0)
        return (int(pad_l + u * (w - pad_l - pad_r)),
                int(h - pad_b - v * (h - pad_b - pad_t)))

    for e in range(int(math.floor(x0)), int(math.ceil(x1)) + 1):
        cv2.line(img, px(10 ** e, 10 ** y0), px(10 ** e, 10 ** y1), (232, 232, 232), 1)
        cv2.putText(img, f"1e{e}", (px(10 ** e, 10 ** y0)[0] - 14, h - pad_b + 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (90, 90, 90), 1)
    for e in range(int(math.floor(y0)), int(math.ceil(y1)) + 1):
        cv2.line(img, px(10 ** x0, 10 ** e), px(10 ** x1, 10 ** e), (232, 232, 232), 1)
        cv2.putText(img, f"1e{e}", (14, px(10 ** x0, 10 ** e)[1] + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (90, 90, 90), 1)
    cv2.rectangle(img, (pad_l, pad_t), (w - pad_r, h - pad_b), (60, 60, 60), 1)

    colors = {"gx": (40, 40, 200), "gy": (30, 150, 40), "gz": (200, 90, 30),
              "ax": (120, 40, 200), "ay": (20, 140, 180), "az": (170, 130, 20)}
    for i, (k, c) in enumerate(curves.items()):
        pts = np.array([px(t, a) for t, a in zip(c["tau"], c["adev"]) if a > 0], np.int32)
        cv2.polylines(img, [pts], False, colors.get(k, (0, 0, 0)), 2)
        cv2.putText(img, f"{k}  N={c.get('noise_density', float('nan')):.2e}",
                    (w - pad_r + 12, pad_t + 22 + 20 * i),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, colors.get(k, (0, 0, 0)), 1)
    cv2.putText(img, "Allan deviation  (log-log)", (pad_l, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (30, 30, 30), 2)
    cv2.putText(img, "tau [s]", (w // 2 - 30, h - 20), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (30, 30, 30), 1)
    cv2.putText(img, "adev", (18, pad_t - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (30, 30, 30), 1)
    return cv2.imwrite(str(path), img)


# ---------------------------------------------------------------------------
# driver


def run_imu_calibration(session: Path, out: Path | None = None,
                        quiet: bool = False, accel_pose_prior: str = "free") -> dict | None:
    """Full IMU intrinsic pass; returns the report dict (also written to disk)."""
    try:
        imu = load_imu(session)
    except (FileNotFoundError, ValueError) as exc:
        if not quiet:
            print(f"  [imu] skipped: {exc}", file=sys.stderr)
        return None

    tg, ag = imu["gyro_t"], imu["acc_t"]
    # the two streams share a clock on this box; align accel onto gyro samples
    acc_on_gyro = np.column_stack([np.interp(tg, ag, imu["acc"][:, k]) for k in range(3)])
    runs = static_windows(tg, imu["gyro"], acc_on_gyro)
    _mask, still_info = stillness(tg, imu["gyro"], acc_on_gyro)
    still_s = float(sum(tg[b - 1] - tg[a] for a, b in runs)) if runs else 0.0
    has_static = still_s >= 1.0

    # per-segment statistics: pooling the segments would average gravity (and a
    # gyro bias is the one quantity that is orientation-independent, so pooling
    # is only safe there -- and even then the median beats the mean when one
    # segment is not quite still)
    seg_g = np.array([imu["gyro"][a:b].mean(axis=0) for a, b in runs]) if runs else np.zeros((0, 3))
    seg_a = np.array([acc_on_gyro[a:b].mean(axis=0) for a, b in runs]) if runs else np.zeros((0, 3))
    seg_gstd = np.median([imu["gyro"][a:b].std(axis=0) for a, b in runs], axis=0) \
        if runs else np.zeros(3)
    g_bias = np.median(seg_g, axis=0) if len(seg_g) else np.zeros(3)
    n_runs = len(runs)

    # accelerometer: balance repeated fragments of the same physical pose and
    # remove within-pose outliers before fitting bias and scale/skew.
    if accel_pose_prior == "six_face":
        accel_fit_rows, accel_cleanup = six_face_accel_pose_observations(seg_a)
    elif accel_pose_prior == "free":
        accel_fit_rows, accel_cleanup = robust_accel_pose_observations(seg_a)
    else:
        raise ValueError(f"unknown accelerometer pose prior: {accel_pose_prior}")
    sc = fit_accel_scale(accel_fit_rows) if len(accel_fit_rows) else None
    removed_accel = set()
    if sc and sc.get("status") == "ok":
        removed_accel = set(accel_cleanup["removed_window_indices"])
        retained_accel = np.asarray(
            [row for index, row in enumerate(seg_a) if index not in removed_accel],
            np.float64,
        )
        corrected = ((retained_accel - np.asarray(sc["bias"])) @
                     np.asarray(sc["M"]).T)
        retained_residual = np.linalg.norm(corrected, axis=1) - GRAVITY
        sc["representative_fit_gravity_rms_m_s2"] = sc["gravity_rms_m_s2"]
        sc["representative_fit_gravity_max_m_s2"] = sc["gravity_max_m_s2"]
        sc["gravity_rms_m_s2"] = float(np.sqrt(np.mean(retained_residual ** 2)))
        sc["gravity_max_m_s2"] = float(np.max(np.abs(retained_residual)))
        sc["quality_evaluation_windows"] = len(retained_accel)
    a_bias = np.asarray(sc["bias"]) if sc and sc.get("status") == "ok" else np.zeros(3)
    g_dyn = imu["gyro"] - g_bias
    a_dyn = acc_on_gyro - a_bias
    if sc and sc.get("status") == "ok":
        a_dyn = a_dyn @ np.asarray(sc["M"]).T

    report = {
        "files": imu["files"],
        "rate_hz": {"gyro": float(1 / np.median(np.diff(tg))),
                    "accel": float(1 / np.median(np.diff(ag)))},
        "duration_s": float(tg[-1] - tg[0]),
        "static": {"windows": n_runs, "seconds": still_s, **still_info,
                   "has_static": has_static,
                   "gyro_rms_rad_s": seg_gstd.tolist()},
        "gyro_bias": g_bias.tolist() if has_static else None,
        "static_segments": [{"t0_s": float(tg[a]), "t1_s": float(tg[b-1]),
                             "duration_s": float(tg[b-1]-tg[a]),
                             "accel_mean_m_s2": seg_a[i].tolist(),
                             "gyro_mean_rad_s": seg_g[i].tolist()}
                            for i, (a, b) in enumerate(runs)],
        "accel_static_cleanup": accel_cleanup,
        "gyro_bias_spread_rad_s": (float(np.max(np.abs(seg_g - g_bias)))
                                   if len(seg_g) else None),
        "accel_bias": a_bias.tolist() if (has_static and sc
                                          and sc.get("status") == "ok") else None,
        "schema_version": 2,
        "gravity_reference_m_s2": GRAVITY,
        "gravity_mean_m_s2": (float(np.mean(np.linalg.norm(
            (seg_a - a_bias) @ np.asarray(sc["M"]).T, axis=1)))
            if sc and sc.get("status") == "ok" else None),
    }
    if "mag" in imu:
        report["mag"] = fit_mag(imu["mag"])
    report["accel_scale_misalignment"] = sc if sc is not None else {
        "status": "no_static_window"}

    # Allan over all accepted static runs. Evaluate runs independently and pool
    # their squared differences, so rejected windows and pose-change boundaries
    # contribute nothing while every qualified sample is used.
    curves = {}
    if runs:
        accepted_runs = [run for index, run in enumerate(runs)
                         if index not in removed_accel]
        time_runs = [tg[a:b] - tg[a] for a, b in accepted_runs]
        gyro_runs = [g_dyn[a:b] for a, b in accepted_runs]
        accel_runs = [a_dyn[a:b] for a, b in accepted_runs]
        for i, ax in enumerate("xyz"):
            c = allan_coefficients_runs(
                time_runs, [values[:, i] for values in gyro_runs], f"g{ax}")
            if c:
                curves[f"g{ax}"] = c
        for i, ax in enumerate("xyz"):
            c = allan_coefficients_runs(
                time_runs, [values[:, i] for values in accel_runs], f"a{ax}")
            if c:
                curves[f"a{ax}"] = c
    else:
        # no still data: only the shortest-tau point survives, and it is still
        # meaningful -- sensor noise is white, motion is smooth at 1 ms, so
        # adev(dt)*sqrt(dt) is the noise density even mid-motion
        for i, ax in enumerate("xyz"):
            c = allan_coefficients(tg, g_dyn[:, i], f"g{ax}")
            if c and "noise_density" in c:
                curves[f"g{ax}"] = {"tau": c["tau"][:6], "adev": c["adev"][:6],
                                    "noise_density": c["noise_density"],
                                    "noise_only": True}
        for i, ax in enumerate("xyz"):
            c = allan_coefficients(ag, a_dyn[:, i], f"a{ax}")
            if c and "noise_density" in c:
                curves[f"a{ax}"] = {"tau": c["tau"][:6], "adev": c["adev"][:6],
                                    "noise_density": c["noise_density"],
                                    "noise_only": True}
    def _med(prefix, key):
        vals = [curves[f"{prefix}{ax}"].get(key) for ax in "xyz"
                if curves.get(f"{prefix}{ax}", {}).get(key) is not None]
        return float(np.median(vals)) if vals else None

    if curves:
        gyro_stats = {k: _med("g", k)
                      for k in ("noise_density", "random_walk", "bias_instability")}
        acc_stats = {k: _med("a", k)
                     for k in ("noise_density", "random_walk", "bias_instability")}
        report["allan"] = {"gyro": gyro_stats, "accel": acc_stats,
                           "measured_on": "static" if has_static else "motion",
                           # on a moving take adev(dt) at the shortest tau is
                           # sensor noise PLUS the motion's own high-frequency
                           # content, so it is an upper bound, not a measurement
                           "confidence": "measured" if has_static else "upper_bound",
                           "per_axis": {k: {kk: vv for kk, vv in v.items()
                                            if kk not in ("tau", "adev")}
                                        for k, v in curves.items()}}
        for sensor, prefix in [('gyro', 'g'), ('accel', 'a')]:
            report['allan'][sensor]['random_walk_status'] = ('upper_bound_short_static'
                if any(curves.get(prefix+ax, {}).get('random_walk_status') == 'upper_bound_short_static'
                       for ax in 'xyz') else 'measured_long_static')
        report['allan']['longest_static_s'] = float(max(
            (tg[b-1] - tg[a] for a, b in accepted_runs), default=0.0)) if runs else 0.
        report['allan']['qualified_static_runs'] = len(accepted_runs) if runs else 0
        report['allan']['qualified_static_seconds'] = float(sum(
            tg[b-1] - tg[a] for a, b in accepted_runs)) if runs else 0.0

    # warnings a human can act on
    warns = []
    if not has_static:
        warns.append(
            f"no still window in this take (quietest 0.1 s: "
            f"{still_info['quietest_gyro_rad_s']:.3f} rad/s) -- gyro/accel bias, "
            f"gravity and scale are NOT measured; hold the rig still for >= 5 s "
            f"at the start, and record a separate 10-30 min static take for Allan")
    elif still_s < 5.0:
        warns.append(f"only {still_s:.1f} s of still data -- 5 s or more gives a "
                     f"bias you can trust")
    if curves and not has_static:
        warns.append(
            "Allan noise density was measured on a MOVING take, so it is an upper "
            "bound (motion at 1 ms looks like white noise): expect 10-100x the "
            "true sensor noise. Record 10-30 min of the rig standing still, "
            "untouched, on a solid surface for a real Allan result")
    sc = report.get("accel_scale_misalignment") or {}
    if sc.get("status") == "insufficient_orientations":
        warns.append(f"accelerometer scale/misalignment not solved: {sc['orientations']} "
                     f"distinct still orientations (need >= 6, e.g. all six faces down)")
    elif sc.get("status") == "ok" and sc["gravity_rms_m_s2"] > 0.05:
        warns.append(f"gravity residual {sc['gravity_rms_m_s2'] * 1000:.0f} mg -- the "
                     f"still windows were probably not still")
    if report.get("mag", {}).get("status") == "not_enough_rotation":
        warns.append("magnetometer not calibrated: rotate the rig through all axes")
    report["warnings"] = warns

    # gyro scale/misalignment is not observable without an external reference
    report["gyro_scale_misalignment"] = {
        "status": "deferred_to_cam_imu",
        "note": ("gyro scale + axis skew is solved against the camera in "
                 "calibrate_windows stage 3 (the only trustworthy angular "
                 "reference); this tool alone cannot separate it from bias"),
    }

    if out is not None:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "imu_report.json").write_text(
            json.dumps(_clean(report), indent=2,
                       default=lambda o: np.asarray(o).tolist()),
            encoding="utf-8")
        if curves:
            allan_plot(out / "allan.png", curves)
        (out / "imu0.yaml").write_text(imu0_yaml(report), encoding="utf-8")

    if not quiet:
        # every number below can legitimately be None on a take without a long
        # still segment; formatting it directly raises TypeError and would turn a
        # partial result into a crash
        def _g(v):
            return "n/a" if v is None else f"{v:.2e}"

        print(f"  [imu] {report['rate_hz']['gyro']:.0f} Hz, "
              f"{report['duration_s']:.1f} s, {n_runs} still window(s) "
              f"({still_s:.1f} s{'  -- too short for a bias' if not has_static else ''})")
        if has_static:
            print(f"  [imu] gyro bias  {np.round(g_bias, 4)} rad/s   "
                  f"accel bias {np.round(a_bias, 3)} m/s^2")
        else:
            print("  [imu] gyro/accel bias: NOT measured (no still window >= 1 s); "
                  "the zeros below are placeholders, not measurements")
        print(f"  [imu] noise: gyro N={_g(gyro_stats['noise_density'])} rad/s/sqrt(Hz) "
              f"K={_g(gyro_stats['random_walk'])};  accel "
              f"N={_g(acc_stats['noise_density'])} m/s^2/sqrt(Hz) "
              f"K={_g(acc_stats['random_walk'])}")
        if sc.get("status") == "ok":
            print(f"  [imu] accel scale {np.round(sc['scale'], 4)} "
                  f"misalignment {np.round(sc['misalignment_deg'], 2)} deg "
                  f"({sc['orientations']} orientations, "
                  f"{sc['gravity_rms_m_s2'] * 1000:.1f} mg rms)")
        for w in warns:
            print(f"  [imu][warn] {w}", file=sys.stderr)
    return report


def _clean(o):
    """JSON has no NaN/Infinity; the web page parses this file."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, float):
        return None if (math.isnan(o) or math.isinf(o)) else o
    return o


def imu0_yaml(report: dict, T_cam_imu: np.ndarray | None = None,
              timeshift: float = 0.0) -> str:
    """Kalibr `imu0:` block built from the report."""
    al = report.get("allan", {})
    g, a = al.get("gyro", {}), al.get("accel", {})
    T = np.eye(4) if T_cam_imu is None else T_cam_imu
    lines = ["imu0:", "  model: calibrated"]
    if T_cam_imu is None:
        # This file is written by the IMU-intrinsics stage, before stage 3 knows
        # where the camera is. An identity matrix here is a placeholder, and a
        # reader has no way to tell it from a measured zero transform -- on this
        # rig the real T_cam_imu is a ~170 deg rotation plus a lever arm, so the
        # placeholder is not even close. Say so in the file.
        lines += [
            "  # T_cam_imu = I is a PLACEHOLDER, not a measurement: this block is",
            "  # built before the cam-IMU stage. The real transform, when one was",
            "  # solved and passed its gate, is in imu0_intrinsics.yaml and in",
            "  # calibration_win.yaml. If neither has it, treat the IMU as",
            "  # uncalibrated with respect to the camera.",
        ]
    lines.append("  T_cam_imu:")
    for row in T:
        # a nested sequence needs an item marker per row; bare "  [...]" lines
        # under a key are a YAML parse error, not a matrix
        lines.append("  - [" + ", ".join(f"{x:.10g}" for x in row) + "]")
    # A bound for a value the data cannot support. "nan" was the old answer, and
    # it has two problems: a zero would tell the filter the sensor has no noise,
    # and nan poisons every covariance it touches. An inflated number is the safe
    # direction -- the filter distrusts the IMU -- as long as the file says so.
    BOUND = {"accelerometer_noise_density": 1e-2,
             "accelerometer_random_walk": 1e-3,
             "gyroscope_noise_density": 1e-3,
             "gyroscope_random_walk": 1e-4}

    def num(v, label=""):
        if v is not None:
            return f"{v:.6e}"
        lines.append(f"  # {label}: NOT MEASURED on this take -- the value below is "
                     f"a conservative")
        lines.append(f"  # bound, chosen so a filter distrusts this sensor. Measure "
                     f"it (see the")
        lines.append(f"  # warning above) before using this file as a weight.")
        return f"{BOUND.get(label, 1e-3):.6e}"

    lines += [
        f"  timeshift_cam_imu: {timeshift:.6f}",
        f"  update_rate: {report.get('rate_hz', {}).get('gyro', 0.0) or 0.0:.1f}",
    ]
    if al.get("confidence", "measured") != "measured":
        # Kalibr reads these as weights: an inflated noise density makes the
        # filter distrust the IMU, which is the safe direction -- but the reader
        # of this file has to know, so the caveat goes into the file itself
        lines += [
            "  # WARNING: no static segment in this take. The noise terms below were",
            "  # measured on MOVING data and are upper bounds (10-100x too big).",
            "  # Record 10-30 min of the rig standing still, untouched, and re-run",
            "  # tools/calibrate_imu.py for values a filter can use as weights.",
        ]
    # appended one at a time, so each caveat sits directly above its field
    lines.append("  accelerometer_noise_density: "
                 + num(a.get("noise_density"), "accelerometer_noise_density"))
    lines.append("  accelerometer_random_walk: "
                 + num(a.get("random_walk"), "accelerometer_random_walk"))
    lines.append("  gyroscope_noise_density: "
                 + num(g.get("noise_density"), "gyroscope_noise_density"))
    lines.append("  gyroscope_random_walk: "
                 + num(g.get("random_walk"), "gyroscope_random_walk"))
    lines.append("  rostopic: /imu0")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="IMU intrinsic calibration")
    ap.add_argument("--session", required=True)
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    session = Path(a.session).expanduser()
    out = Path(a.out).expanduser() if a.out else session / "imu_calib"
    rep = run_imu_calibration(session, out)
    if rep is None:
        return 2
    print(f"[done] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
