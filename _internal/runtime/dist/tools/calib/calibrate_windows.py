"""Native camera and static IMU calibration, with recorded AprilGrid geometry.

The dual-model driver fits omni-radtan and equidistant independently. Synchronized
stereo bundle adjustment estimates intrinsics, distortion and metric baseline.
calibrate_imu.py measures static IMU bias, accelerometer scale and Allan noise.
Camera-IMU pose/time calibration is performed only by the cloud Kalibr stage.

Outputs: calibration_win.yaml, calibration_report.json, imu0_intrinsics.yaml,
corner diagnostics and undistorted previews. See docs/CALIBRATION_WORKFLOW.md.
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
import re
import sys
from pathlib import Path

import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import board_config
import capture_protocol

# The tools live in sub-packages now (calib/ check/ kalibr/ live/ selftest/ setup/),
# but they still import each other by bare module name. _paths.install() puts every
# one of those folders on sys.path, so `import frame_times` keeps working from here.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _paths import install as _install_tool_dirs  # noqa: E402
_install_tool_dirs()
from reprojection_metrics import summarize as summarize_reprojection
from make_euroc import IMAGE_EXTS, VIDEO_EXTS, _find, _load_triplet, _ns_column, _scale_from_header  # noqa: E402
from prepare_kalibr import DEFAULT_ORDER, SKIP_HINTS, find_factory, factory_prior, parse_factory  # noqa: E402
import undistort_preview as up  # noqa: E402  (unicode-safe image I/O + rectification)
import frame_times  # noqa: E402  (the single row->frame timestamp rule)

# ---------------------------------------------------------------------------
# SE(3) helpers


def quat_mul(a, b):
    """Hamilton product, quaternions as [w,x,y,z]."""
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def rot_to_quat(R):
    """Rotation matrix -> unit quaternion [w,x,y,z] (Shepperd)."""
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [0.25 * s,
             (R[2, 1] - R[1, 2]) / s,
             (R[0, 2] - R[2, 0]) / s,
             (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] >= R[1, 1] and R[0, 0] >= R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s,
             (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] >= R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s,
             0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s,
             (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    return q / np.linalg.norm(q)


def quat_to_rot(q):
    q = np.asarray(q, dtype=float)
    q = q / np.linalg.norm(q)
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def so3_log(R):
    return cv2.Rodrigues(R)[0].ravel()


def so3_exp(v):
    R, _ = cv2.Rodrigues(np.asarray(v, dtype=float).reshape(3, 1))
    return R


def mean_rotation(Rs):
    """Projection mean of rotation matrices (valid for a small spread)."""
    M = sum(Rs)
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        R = U @ np.diag([1.0, 1.0, -1.0]) @ Vt
    return R


def solve_ax_xb(qAs, qBs):
    """Rotation X from quaternion pairs satisfying A X = X B (Chen 1991).

    Every pair contributes (L(qA) - R(qB)) x = 0; the eigenvector of the
    smallest eigenvalue of the stacked normal matrix is the answer.
    """

    def L(q):
        w, x, y, z = q
        return np.array([[w, -x, -y, -z],
                         [x, w, -z, y],
                         [y, z, w, -x],
                         [z, -y, x, w]])

    def Rm(q):
        w, x, y, z = q
        return np.array([[w, -x, -y, -z],
                         [x, w, z, -y],
                         [y, -z, w, x],
                         [z, y, -x, w]])

    M = np.zeros((4, 4))
    for qa, qb in zip(qAs, qBs):
        A = L(qa) - Rm(qb)
        M += A.T @ A
    _, vecs = np.linalg.eigh(M)
    q = vecs[:, 0]
    if q[0] < 0:
        q = -q
    return quat_to_rot(q)


def rot_angle_deg(R):
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2))))


# ---------------------------------------------------------------------------
# AprilGrid target (Kalibr layout: ids row-major starting at the top-left tag)


class AprilGrid:
    def __init__(self, rows: int, cols: int, tag_size: float, spacing: float,
                 flip_x: bool = False):
        self.rows, self.cols = rows, cols
        self.tag_size = tag_size
        self.cell = tag_size * (1.0 + spacing)
        self.flip_x = flip_x
        # corner order matches cv2.aruco detection output: TL, TR, BR, BL of
        # the marker's canonical frame; y points down, like image coordinates
        offs = np.array([
            [-tag_size / 2, -tag_size / 2, 0],
            [tag_size / 2, -tag_size / 2, 0],
            [tag_size / 2, tag_size / 2, 0],
            [-tag_size / 2, tag_size / 2, 0],
        ])
        self.points = {}
        for rid in range(rows * cols):
            r, c = divmod(rid, cols)
            if flip_x:
                c = cols - 1 - c
            self.points[rid] = offs + np.array([c * self.cell, r * self.cell, 0.0])


def rebuild_objs(board: AprilGrid, ids_per_view):
    """Object points for every view from its tag ids (ids were recorded at
    detection time, so the board geometry can be changed afterwards without
    re-decoding the videos)."""
    out = []
    for ids in ids_per_view:
        out.append(np.concatenate([board.points[i] for i in ids])
                   .reshape(-1, 1, 3).astype(np.float64))
    return out


def measure_spacing(cams, rows: int, cols: int) -> float | None:
    """Estimate the tagSpacing ratio (gap / tag_size) straight from the images.

    Uses centre distance / mean tag edge length for adjacent tags. Perspective,
    directional foreshortening and fisheye distortion can change this ratio;
    this is a diagnostic estimate, never a replacement for physical dimensions.
    """
    ratios = []
    for c in cams.values():
        w, h = c["size"]
        cx, cy, rad = w / 2.0, h / 2.0, 0.5 * math.hypot(w, h)
        for ids, p in zip(c["ids"], c["imgs"]):
            pos = {int(i): p[k * 4: (k + 1) * 4].reshape(4, 2)
                   for k, i in enumerate(ids)}
            for i in pos:
                r, cc = divmod(i, cols)
                for j, same in ((i + 1, cc < cols - 1), (i + cols, r < rows - 1)):
                    if j not in pos or not same:
                        continue
                    edge = np.mean([np.linalg.norm(pos[i][k] - pos[i][(k + 1) % 4])
                                    for k in range(4)])
                    if edge < 6:      # too small to be reliable
                        continue
                    mid = (pos[i].mean(0) + pos[j].mean(0)) / 2.0
                    # fisheye rim compression biases the ratio; keep central pairs
                    if math.hypot(mid[0] - cx, mid[1] - cy) > 0.6 * rad:
                        continue
                    d = np.linalg.norm(pos[i].mean(0) - pos[j].mean(0))
                    ratios.append(d / edge)
    if len(ratios) < 10:
        return None
    return float(np.median(ratios)) - 1.0


def make_detector(tag_border_bits: int = 2, tag_family: str = 't36h11'):
    name = getattr(cv2.aruco, board_config.FAMILIES[tag_family])
    dictionary = cv2.aruco.getPredefinedDictionary(name)
    params = cv2.aruco.DetectorParameters()
    # The recorded Kalibr AprilGrid uses a two-cell black border. OpenCV's
    # one-cell default can decode an inset quad after upscaling: a small pixel
    # residual then hides the wrong metric tag size and biases every baseline.
    params.markerBorderBits = tag_border_bits
    params.cornerRefinementMethod = getattr(cv2.aruco, "CORNER_REFINE_SUBPIX", 1)
    params.adaptiveThreshWinSizeMin = 5
    params.adaptiveThreshWinSizeMax = 53
    if not hasattr(cv2.aruco, "ArucoDetector"):
        raise RuntimeError("当前 OpenCV 不支持 cv2.aruco.ArucoDetector")
    return cv2.aruco.ArucoDetector(dictionary, params)


def _detect_once(gray, board: AprilGrid, detector):
    if not isinstance(detector, cv2.aruco.ArucoDetector):
        raise TypeError("detector 必须由 calibrate_windows.make_detector() 创建")
    corners, ids = detector.detectMarkers(gray)[:2]
    if ids is None or len(ids) == 0:
        return np.zeros((0, 1, 3)), np.zeros((0, 1, 2)), []
    obj_list, img_list, id_list = [], [], []
    for i, rid in enumerate(ids.ravel()):
        rid = int(rid)
        if rid not in board.points:
            continue
        obj_list.append(board.points[rid])
        img_list.append(corners[i][0])
        id_list.append(rid)
    if not obj_list:
        return np.zeros((0, 1, 3)), np.zeros((0, 1, 2)), []
    return (np.concatenate(obj_list).reshape(-1, 1, 3).astype(np.float64),
            np.concatenate(img_list).reshape(-1, 1, 2).astype(np.float64),
            id_list)


# AprilTag decoding needs roughly 8+ pixels per cell. A 640x480 fisheye that only
# catches the board at its rim gets ~25 px tags -- unreadable at native scale but
# readable after an upscale, so low-resolution channels get a second chance.
# High-resolution channels never need it (a 2.5x upscale of a 2716^2 frame is
# ~46 Mpixel per detection), so the retries are gated on image size.
def _rescales_for(width: int, height: int):
    if max(width, height) <= 1600:
        return (1.0, 2.0, 3.0)
    if max(width, height) <= 2400:
        return (1.0, 1.4)
    return (1.0,)


def detect_grid(img, board: AprilGrid, detector, need_pts: int = 0):
    """Native detection, then second-pass refinement and whole-tag quality gates.

    Keep four corners per tag for stereo matching and object-point rebuilding.
    need_pts remains a caller-side frame threshold; never upscale to reach it.
    """
    from corner_refinement import inspect
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    obj, points, ids = _detect_once(gray, board, detector)
    if not len(points):
        return obj, points, ids
    refined, keep, _ = inspect(gray, points, sparse_eigen=True)
    tag_keep = keep.reshape(-1, 4).all(axis=1)
    point_keep = np.repeat(tag_keep, 4)
    return (obj[point_keep], refined[point_keep].reshape(-1, 1, 2),
            [tag for tag, accepted in zip(ids, tag_keep) if accepted])


# ---------------------------------------------------------------------------
# stream reading: session layout = <channel>.mp4 (or PNG set) + <channel>.csv


_TIME_MULT = {"ns": 1e-9, "us": 1e-6, "\u00b5s": 1e-6, "ms": 1e-3, "sec": 1.0, "s": 1.0}


def _os_env_flag(name: str, default: bool = False) -> bool:
    """Truthiness of an environment switch, with one spelling for all of them."""
    v = os.environ.get(name)
    if v is None:
        return default
    return v.strip().lower() in ("1", "true", "yes", "on")


def _load_frame_times(csv: Path, n_frames: int, fps: float) -> list[float]:
    """Per-frame timestamps in seconds, or NaN where a frame has no stamp.

    Delegates the csv parsing and the row->frame placement to frame_times so that
    calibration, the timing report and anything else that asks "when was frame k"
    all get the same answer. The two rules that matter live there:

      * one row per frame -> row order wins over `frame_index`, because
        rgb_middle logs a global counter (45..442 for a 398-frame file);
      * a channel that logged only a slice -> those rows are placed by index and
        the frames it never logged stay NaN. Calibration skips them rather than
        inventing times, which is what keeps a 3-second-old frame from being
        paired with a frame 2 seconds in the future.
    """
    fallback = [i / fps for i in range(n_frames)]
    try:
        parsed = frame_times.parse_csv(csv)
    except OSError:
        return fallback
    if not parsed.get("ok"):
        print(f"  [warn] {csv.name}: {parsed.get('error') or 'no usable timestamp column'}"
              f" -- falling back to {fps:.0f} fps spacing, so this channel is NOT on "
              f"the device clock and cannot be time-aligned with the IMU", file=sys.stderr)
        return fallback
    times, _src = frame_times.place(parsed["rows"], n_frames, parsed["index_col"])
    known = int(np.isfinite(times).sum())
    if not known:
        return fallback
    if known < n_frames:
        print(f"  [time] {csv.name}: {known}/{n_frames} frames carry a timestamp; "
              f"the rest are skipped (no guessing)", file=sys.stderr)
    return [float(t) if np.isfinite(t) else float("nan") for t in times / 1e9]


class CamStream:
    def __init__(self, session: Path, channel: str):
        self.capture_protocol = capture_protocol.read(session)
        self.channel = channel
        self.videos = _find(session, channel, VIDEO_EXTS)
        self.images = _find(session, channel, IMAGE_EXTS)
        self.csv = _find(session, channel, {".csv"})
        if self.videos:
            self.cap = cv2.VideoCapture(str(self.videos[0]))
            if not self.cap.isOpened():
                # "moov atom not found" in the OpenCV log means the MP4 index was
                # never written: the recording or the transfer was interrupted.
                raise RuntimeError(
                    f"cannot open {self.videos[0]} -- the file is truncated/corrupt "
                    f"({self.videos[0].stat().st_size/1e6:.1f} MB); re-export or "
                    f"re-transfer this session and exclude it from the batch")
            self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.n_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
            self.src_fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
            self.kind = "video"
        elif self.images:
            self.cap = None
            img0 = up.imread_any(self.images[0], cv2.IMREAD_GRAYSCALE)
            self.height, self.width = img0.shape[:2]
            self.n_frames = len(self.images)
            self.src_fps = 30.0
            self.kind = "images"
        else:
            raise FileNotFoundError(f"no video/images for channel {channel}")
        self.times: list[float] = []
        self.has_device_timestamps = False
        if self.csv:
            self.times = _load_frame_times(self.csv[0],
                                           max(self.n_frames, 1), self.src_fps)
            self.has_device_timestamps = bool(frame_times.parse_csv(self.csv[0]).get('ok'))

    def frames(self, fps: float, max_frames: int, t0: float = 0.0, t1: float = 1e18):
        """Yield (t_sec, image) sequentially, about fps samples per second."""
        if self.kind == "video":
            src_fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
            step = max(1, int(round(src_fps / fps)))
            # A frame budget has to be spread over the WHOLE take, not spent on
            # its first max_frames/fps seconds. The old stride stopped as soon as
            # it had max_frames views: with the app defaults (10 fps, 200 frames)
            # that read 20 s of a 133 s recording and never looked at the rest --
            # which is normally where the operator finally tilts the board, i.e.
            # the only poses that make fx and the principal point observable
            # (this take: coverage 65 % of the frame radius, fx off by 21 %).
            # Widening the stride costs nothing: the frames in between are only
            # grabbed, never decoded.
            if max_frames and self.n_frames > 0:
                step = max(step, int(round(self.n_frames / float(max_frames))))
            n_take, idx = 0, 0
            while True:
                if not self.cap.grab():
                    break
                take = idx % step == 0
                if take:
                    t = self.times[idx] if idx < len(self.times) else idx / src_fps
                    # NaN = this frame has no timestamp in the CSV (some streams
                    # log only part of the take); using it would put the frame on
                    # a different clock and break cross-camera matching
                    if math.isnan(t):
                        idx += 1
                        continue
                    if t0 <= t <= t1:
                        ok, img = self.cap.retrieve()
                        if ok:
                            yield t, img
                            n_take += 1
                            if max_frames and n_take >= max_frames:
                                break
                idx += 1
        else:
            src_fps = 30.0
            if len(self.times) > 2:
                dts = np.diff(np.asarray(self.times, np.float64))
                pos = dts[np.isfinite(dts) & (dts > 0)]
                if len(pos):
                    src_fps = 1.0 / float(np.median(pos))
            step = max(1, int(round(src_fps / fps)))
            if max_frames and self.images:      # same reasoning as the video path
                step = max(step, int(round(len(self.images) / float(max_frames))))
            n_take = 0
            for idx, path in enumerate(self.images):
                if idx % step:
                    continue
                t = self.times[idx] if idx < len(self.times) else idx / src_fps
                if not (t0 <= t <= t1):
                    continue
                img = up.imread_any(path, cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    yield t, img
                    n_take += 1
                    if max_frames and n_take >= max_frames:
                        break

    def release(self):
        if self.cap is not None:
            self.cap.release()


# ---------------------------------------------------------------------------
# intrinsics


def _cv_flag(name):
    """Find a calib3d flag across OpenCV versions (4.x keeps fisheye flags in
    cv2.fisheye, 5.x hoists them into the cv2 namespace)."""
    return getattr(cv2.fisheye, name, None) or getattr(cv2, name, None)


def _calib_flags(with_cond=True):
    flags = 0
    names = ["CALIB_RECOMPUTE_EXTRINSIC", "CALIB_FIX_SKEW"]
    if with_cond:
        names.append("CALIB_CHECK_COND")
    for name in names:
        v = _cv_flag(name)
        if v is not None:
            flags |= v
    return flags


def _bad_view_index(exc, n):
    """cv2.fisheye reports 'Ill-conditioned matrix for input array 6' -- the number
    is the index of the offending view. Parse it exactly: scanning every integer in
    the message would pick up the OpenCV version or a line number instead."""
    m = re.search(r"input array\s+(\d+)", str(exc))
    if m:
        i = int(m.group(1))
        if 0 <= i < n:
            return i
    return None


def calibrate_equi(objs, imgs, size, ids_per_view=None):
    """Kannala-Brandt.

    cv2.fisheye.calibrate does arithmetic ACROSS views, so every view must
    contain the same number of points -- a hard OpenCV constraint that real
    (partially visible) boards break. Two strategies, tried in order:
      1. trim every view to the tags visible in ALL views (equal counts);
      2. group views by point count and use the largest group.
    """
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 200, 1e-6)

    if not ids_per_view:
        raise RuntimeError("fisheye needs tag ids per view to build equal-size groups")

    # cv2.fisheye.calibrate does arithmetic ACROSS views, so every view must
    # contain the SAME tags. Take the k most frequently seen tags and keep the
    # views that contain all of them; walk k downwards (any step, not just
    # multiples of 4) and accept the first k that still leaves >= 8 views.
    from collections import Counter
    freq = Counter(i for ids in ids_per_view for i in ids)
    order = [i for i, _ in freq.most_common()]
    groups = []
    for k in range(len(order), 7, -1):
        T = set(order[:k])
        g_obj, g_img = [], []
        for o, p, ids in zip(objs, imgs, ids_per_view):
            s = set(ids)
            if not T <= s:
                continue
            sel = sorted(s & T)
            idx = {rid: j for j, rid in enumerate(ids)}
            g_obj.append(np.concatenate([o[idx[r]] for r in sel]).reshape(-1, 1, 3))
            g_img.append(np.concatenate([p[idx[r]] for r in sel]).reshape(-1, 1, 2))
        if len(g_obj) >= 8:
            groups.append((g_obj, g_img))
            break
    if not groups:
        raise RuntimeError(
            f"no tag subset is visible in >= 8 views (max views share "
            f"{max(Counter(len(ids) for ids in ids_per_view).values())} points); "
            f"record longer and keep the board fully in view more often")

    last_exc = None
    min_views = 8
    for g_obj, g_img in groups:
        # Pass 1 keeps CALIB_CHECK_COND (rejects degenerate geometry, but then
        # aborts on it); pass 2 drops that flag so the same views still produce a
        # solution. Each pass removes the view the error names, not the last one.
        for with_cond in (True, False):
            sub_obj, sub_img = list(g_obj), list(g_img)
            for _ in range(12):
                if len(sub_obj) < min_views:
                    break
                try:
                    rms, K, D, rvecs, tvecs = cv2.fisheye.calibrate(
                        sub_obj, sub_img, size, np.zeros((3, 3)), np.zeros((4, 1)),
                        flags=_calib_flags(with_cond), criteria=criteria)
                except cv2.error as exc:
                    last_exc = exc
                    worst = _bad_view_index(exc, len(sub_obj))
                    if worst is None:
                        # unparseable (e.g. the equal-points arithm error): drop
                        # the last view and retry instead of abandoning the group
                        worst = len(sub_obj) - 1
                    sub_obj.pop(worst)
                    sub_img.pop(worst)
                    continue
                per_view = []
                for o, i, rv, tv in zip(sub_obj, sub_img, rvecs, tvecs):
                    pr, _ = cv2.fisheye.projectPoints(o, rv, tv, K, D)
                    err = np.linalg.norm(pr.reshape(-1, 2) - i.reshape(-1, 2), axis=1)
                    per_view.append(float(np.sqrt((err ** 2).mean())))
                return rms, K, np.asarray(D).ravel(), per_view
    raise RuntimeError(f"fisheye calibration did not converge ({last_exc})")


def _kb_project(pts, rvec, tvec, K, D):
    """Kannala-Brandt projection in plain NumPy.

    cv2.fisheye.projectPoints segfaults (silently, no exception) when the
    optimiser probes wild distortion values, which kills the whole process
    mid-BA. This is the same model, computed with NumPy only.
        theta_d = theta * (1 + k1 t^2 + k2 t^4 + k3 t^6 + k4 t^8),  t = theta
        u = fx * x * theta_d / r + cx
    """
    R = so3_exp(np.asarray(rvec, np.float64).ravel())
    X = np.asarray(pts, np.float64).reshape(-1, 3) @ R.T + np.asarray(tvec, np.float64).ravel()
    x, y, z = X[:, 0], X[:, 1], X[:, 2]
    z = np.where(np.abs(z) < 1e-9, 1e-9, z)
    r = np.hypot(x, y)
    theta = np.arctan2(r, z)
    t2 = theta * theta
    k1, k2, k3, k4 = (list(D) + [0.0, 0.0, 0.0, 0.0])[:4]
    theta_d = theta * (1 + k1 * t2 + k2 * t2 ** 2 + k3 * t2 ** 3 + k4 * t2 ** 4)
    r_safe = np.where(r < 1e-12, 1e-12, r)
    ratio = np.where(r < 1e-12, 1.0, theta_d / r_safe)
    u = K[0, 0] * x * ratio + K[0, 2]
    v = K[1, 1] * y * ratio + K[1, 2]
    return np.stack([u, v], axis=1)


def _lm_solve(fun, x0, max_iter=25, lam0=1e-3, tol=1e-10):
    """Levenberg-Marquardt with a finite-difference Jacobian, NumPy only.

    scipy.optimize.least_squares is unusable on this machine: its LAPACK raises
    a native 0xc06d007f (DLL conflict) inside _compute_lwork and kills the
    process. NumPy's own LAPACK is fine, so the solve loop lives here.
    """
    x = np.asarray(x0, np.float64).copy()
    r = fun(x)
    cost = float(r @ r)
    n = x.size
    lam = lam0
    for _ in range(max_iter):
        J = np.empty((r.size, n))
        for j in range(n):
            h = 1e-7 * max(1.0, abs(x[j]))
            xp = x.copy()
            xp[j] += h
            J[:, j] = (fun(xp) - r) / h
        JtJ = J.T @ J
        g = J.T @ r
        damp = lam * (np.diag(JtJ) + 1e-9)
        try:
            dx = -np.linalg.solve(JtJ + np.diag(damp), g)
        except np.linalg.LinAlgError:
            lam *= 10.0
            if lam > 1e9:
                break
            continue
        xn = x + dx
        rn = fun(xn)
        cn = float(rn @ rn)
        if np.isfinite(cn) and cn < cost:
            x, r, cost = xn, rn, cn
            lam = max(lam * 0.3, 1e-10)
            if np.linalg.norm(dx) < tol:
                break
        else:
            lam *= 10.0
            if lam > 1e9:
                break
    return x, r


def equi_monotonic(D):
    theta=np.linspace(0,1.8,401)
    return bool(np.isfinite(D).all() and np.min(1+sum((2*j+3)*D[j]*theta**(2*j+2) for j in range(4)))>.02)


def refine_fisheye_ba(objs, imgs, K0, D0, free_D=True, max_views=120,
                      model="pinhole-equi"):
    """Refine intrinsic parameters over ALL views with a bundle adjustment.

    cv2.fisheye.calibrate needs equal-size views, which forces the fit onto a
    subset (biasing K towards whatever that subset sees). The subset result -- or
    a neutral guess -- is the initializer for a BA over every view: parameters are
    K (4) + distortion + one (rotvec, translation) per view, residuals are the
    reprojection errors.

    ``free_D=False`` pins the distortion to D0 and only solves K + poses. That is
    the right thing to do whenever a trustworthy D exists (the factory yaml):
    four free KB coefficients fitted on a board that covers the middle of the
    frame are under-determined -- they reproduce the observations just as well as
    the true lens while bending the wrong way outside them, which makes the
    undistorted image clip to black and look "not corrected at all".
    """
    objs = [np.asarray(o, np.float64).reshape(-1, 3) for o in objs]
    imgs = [np.asarray(p, np.float64).reshape(-1, 2) for p in imgs]
    n_v = len(objs)
    # BA cost scales with views x parameters; past ~120 views the intrinsics
    # barely change but the numeric jacobian explodes, so subsample evenly
    if n_v > max_views:
        keep = np.linspace(0, n_v - 1, max_views).astype(int)
        objs = [objs[i] for i in keep]
        imgs = [imgs[i] for i in keep]
        n_v = max_views
    n_full = DIST_LEN.get(model, 4)
    D0 = np.asarray(D0, np.float64).ravel()
    if len(D0) < n_full:
        D0 = np.concatenate([D0, np.zeros(n_full - len(D0))])
    D0 = D0[:n_full]
    if model=='pinhole-equi' and not equi_monotonic(D0):
        D0=np.zeros(4)

    def project(o, rv, tv, K, D):
        return _project_world(model, o, rv, tv, K, D)

    n_d = len(D0) if free_D else 0

    def unpack(x):
        K = np.array([[x[0], 0, x[2]], [0, x[1], x[3]], [0, 0, 1]])
        D = x[4:4 + n_d] if free_D else D0
        off = 4 + n_d
        poses = [(so3_exp(x[off + 6 * i: off + 3 + 6 * i]),
                  x[off + 3 + 6 * i: off + 6 + 6 * i]) for i in range(n_v)]
        return K, D, poses

    def residuals(x):
        K, D, poses = unpack(x)
        if model=='pinhole-equi' and not equi_monotonic(D):
            return np.full(sum(len(p)*2 for p in imgs),1e6)
        out = []
        for i, (o, (R, tv)) in enumerate(zip(objs, poses)):
            uv = project(o, so3_log(R), tv, K, D)
            e = (uv - imgs[i]).ravel()
            if not np.all(np.isfinite(e)):
                return np.full(sum(len(p) * 2 for p in imgs), 1e6)
            out.append(e)
        return np.concatenate(out)

    x0 = [K0[0, 0], K0[1, 1], K0[0, 2], K0[1, 2]]
    if free_D:
        x0 += list(D0)
    seeds, good_o, good_i = [], [], []
    for o, p in zip(objs, imgs):
        ok, rv, tv = _pnp_any(model, o, p, K0, D0,
                              n_iter=10 if model == "omni-radtan" else 0)
        if not ok:
            # one view whose PnP fails must not throw away the whole fit: drop it
            # and keep going (this is what lets a partial-board take calibrate)
            continue
        seeds.append(list(np.ravel(rv)) + list(np.ravel(tv)))
        good_o.append(o)
        good_i.append(p)
    if len(good_o) < 6:
        return None
    objs, imgs, n_v = good_o, good_i, len(good_o)
    for s in seeds:
        x0 += s
    xs, r = _lm_solve(residuals, np.array(x0))
    K, D, poses = unpack(xs)
    per_view = [float(np.sqrt((e ** 2).mean())) for e in
                np.split(r, np.cumsum([len(p) * 2 for p in imgs])[:-1])]
    return K, D, float(np.sqrt((r ** 2).mean())), per_view, poses


def _radtan_project(pts, rvec, tvec, K, D):
    """Pinhole + Brown-Conrady projection in plain NumPy (see _kb_project)."""
    R = so3_exp(np.asarray(rvec, np.float64).ravel())
    X = np.asarray(pts, np.float64).reshape(-1, 3) @ R.T + np.asarray(tvec, np.float64).ravel()
    return _radtan_cam(X, K, D)


def _radtan_cam(X, K, D):
    """Brown-Conrady on points already in the camera frame."""
    X = np.asarray(X, np.float64).reshape(-1, 3)
    z = np.where(np.abs(X[:, 2]) < 1e-12, 1e-12, X[:, 2])
    x, y = X[:, 0] / z, X[:, 1] / z
    k1, k2, p1, p2 = (list(D) + [0.0] * 4)[:4]
    k3 = D[4] if len(D) > 4 else 0.0
    r2 = x * x + y * y
    rad = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
    xd = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return np.stack([K[0, 0] * xd + K[0, 2], K[1, 1] * yd + K[1, 2]], axis=1)


def _omni_cam(X, K, D):
    """Unified camera model (Mei / Scaramuzza) + Brown-Conrady on camera-frame points.

    Projection goes through a unit sphere first, which is what makes it usable
    past 180 deg where ``tan(theta)`` (radtan) blows up and the Kannala-Brandt
    polynomial has to extrapolate:

        d     = sqrt(X^2 + Y^2 + Z^2)
        m     = (X, Y) / (Z + xi * d)          <- perspective from a sphere
        m_d   = m * (1 + k1 r^2 + k2 r^4) + tangential terms
        u     = fx * m_d.x + cx

    Parameter layout follows the factory yaml exactly: **xi lives in D[0]**, the
    Brown terms are D[1:5] = (k1, k2, p1, p2). xi = 0 degenerates to a plain
    pinhole; the 2716x2716 fisheyes on this rig come with xi ~ 1.25-1.29.
    """
    X = np.asarray(X, np.float64).reshape(-1, 3)
    D = list(np.asarray(D, np.float64).ravel()) + [0.0] * 5
    xi = D[0]
    k1, k2, p1, p2 = D[1], D[2], D[3], D[4]
    d = np.sqrt((X ** 2).sum(axis=1))
    denom = X[:, 2] + xi * d
    # A point on the mirror's singular circle (denom -> 0) projects to infinity;
    # clamping keeps the Jacobian finite instead of producing inf*0 = nan, which
    # would poison the whole bundle adjustment.
    denom = np.where(np.abs(denom) < 1e-9, 1e-9, denom)
    mx, my = X[:, 0] / denom, X[:, 1] / denom
    r2 = mx * mx + my * my
    rad = 1 + k1 * r2 + k2 * r2 ** 2
    mxd = mx * rad + 2 * p1 * mx * my + p2 * (r2 + 2 * mx * mx)
    myd = my * rad + p1 * (r2 + 2 * my * my) + 2 * p2 * mx * my
    return np.stack([K[0, 0] * mxd + K[0, 2], K[1, 1] * myd + K[1, 2]], axis=1)


DIST_LEN = {"pinhole-equi": 4, "pinhole-radtan": 5, "omni-radtan": 5}


def _project_cam(model, X, K, D):
    """Dispatch a camera-frame projection on the model name."""
    if model == "pinhole-equi":
        X = np.asarray(X, np.float64).reshape(-1, 3)
        x, y, z = X[:, 0], X[:, 1], X[:, 2]
        z = np.where(np.abs(z) < 1e-9, 1e-9, z)
        r = np.hypot(x, y)
        theta = np.arctan2(r, z)
        t2 = theta * theta
        k1, k2, k3, k4 = (list(D) + [0.0, 0.0, 0.0, 0.0])[:4]
        theta_d = theta * (1 + k1 * t2 + k2 * t2 ** 2 + k3 * t2 ** 3 + k4 * t2 ** 4)
        r_safe = np.where(r < 1e-12, 1e-12, r)
        ratio = np.where(r < 1e-12, 1.0, theta_d / r_safe)
        return np.stack([K[0, 0] * x * ratio + K[0, 2],
                         K[1, 1] * y * ratio + K[1, 2]], axis=1)
    if model == "omni-radtan":
        return _omni_cam(X, K, D)
    return _radtan_cam(X, K, D)


def _project_world(model, pts, rvec, tvec, K, D):
    R = so3_exp(np.asarray(rvec, np.float64).ravel())
    X = np.asarray(pts, np.float64).reshape(-1, 3) @ R.T \
        + np.asarray(tvec, np.float64).ravel()
    return _project_cam(model, X, K, D)


def _uv_jac(model, X, K, D, eps=1e-7):
    """Numeric d(u,v)/d(X,Y,Z) for one camera-frame point (3x2)."""
    X = np.asarray(X, np.float64).ravel()
    zero = _project_cam(model, X.reshape(1, 3), K, D)[0]
    J = np.zeros((2, 3))
    for k in range(3):
        d = X.copy()
        d[k] += eps * max(1.0, abs(X[k]))
        J[:, k] = (_project_cam(model, d.reshape(1, 3), K, D)[0] - zero) \
            / (eps * max(1.0, abs(X[k])))
    return J


def _pnp_any(model, o, p, K, D, n_iter=20):
    """PnP for any of the three models, seeded from OpenCV then refined by LM.

    Unified projection is inverted into normalized bearing rays before the
    OpenCV initializer. LM then minimizes pixel error in the actual model.
    """
    o = np.asarray(o, np.float64).reshape(-1, 3)
    p = np.asarray(p, np.float64).reshape(-1, 2)
    K = np.asarray(K, np.float64)
    Dv = np.asarray(D, np.float64).ravel()
    ok, rv, tv = False, None, None
    if model == "pinhole-equi":
        try:
            ok, rv, tv = cv2.fisheye.solvePnP(o.reshape(-1, 1, 3),
                                              p.reshape(-1, 1, 2), K,
                                              Dv[:4].reshape(4, 1))
        except cv2.error:
            ok = False
    elif model == "omni-radtan":
        # D[0] is xi, not a Brown radial coefficient. Invert the unified model
        # to bearings before PnP; feeding xi to cv2.solvePnP as k1 can converge
        # to the wrong board-pose minimum even with low stereo training error.
        normalized = cv2.undistortPoints(p.reshape(-1, 1, 2), K, Dv[1:5]).reshape(-1, 2)
        r2 = np.sum(normalized**2, axis=1)
        xi = Dv[0]
        discriminant = 1 + (1-xi*xi)*r2
        lam = (xi + np.sqrt(np.maximum(0, discriminant))) / (1+r2)
        z = lam-xi
        valid = (discriminant >= 0) & (z > 1e-6)
        if np.count_nonzero(valid) >= 6:
            rays = normalized[valid] * (lam[valid]/z[valid])[:, None]
            try:
                ok, rv, tv = cv2.solvePnP(o[valid], rays, np.eye(3), None,
                                          flags=cv2.SOLVEPNP_ITERATIVE)
            except cv2.error:
                ok = False
    else:
        try:
            ok, rv, tv = cv2.solvePnP(o, p, K, Dv,
                                      flags=cv2.SOLVEPNP_ITERATIVE)
        except cv2.error:
            ok = False
    if not ok:
        return False, None, None
    if model == "omni-radtan" and n_iter > 0:
        x0 = np.concatenate([np.asarray(rv, np.float64).ravel(),
                             np.asarray(tv, np.float64).ravel()])

        def res(x):
            uv = _project_world(model, o, x[:3], x[3:6], K, Dv)
            e = (uv - p).ravel()
            return e if np.all(np.isfinite(e)) else np.full(e.size, 1e6)

        xs, _ = _lm_solve(res, x0, max_iter=n_iter)
        rv, tv = xs[:3], xs[3:6].reshape(3, 1)
    return True, np.asarray(rv, np.float64).ravel(), \
        np.asarray(tv, np.float64).ravel()


def calibrate_radtan(objs, imgs, size, K0=None, D0=None, max_views=80,
                     max_iter=8):
    """Pinhole + Brown-Conrady fit, OpenCV's dense Levenberg-Marquardt.

    cv2.calibrateCamera solves this with a DENSE LM over
    (4 intrinsics + 5 distortion + 6 per view) unknowns, so one iteration costs
    O(observations x n_params^2). On the 1280x960 middle camera of this rig
    (200 views, fx 604) that is 1209 unknowns and ~30 s *per iteration*: the old
    200-iteration cap could not finish, it just burned a core for hours long
    before anything was reported. Two guards, each measured on that take:

      * views are subsampled evenly past *max_views*, exactly as
        refine_fisheye_ba already did. Cost grows with the square of the view
        count while the intrinsics stop moving: 200 views cost ~30 s/iteration,
        60 views ~1 s/iteration, and both land on rms ~1.9 px;
      * the iteration cap is what matters, not the 1e-6 eps: seeded from the
        factory yaml the rms is flat (1.98 -> 1.97 px) after the second
        iteration, so 8 is generous.
    """
    n_v = len(objs)
    if n_v > max_views:
        keep = np.linspace(0, n_v - 1, max_views).astype(int)
        objs = [objs[i] for i in keep]
        imgs = [imgs[i] for i in keep]
    # calibrateCamera insists on Point3f/Point2f (float32)
    o32 = [np.asarray(o, np.float32).reshape(-1, 3) for o in objs]
    i32 = [np.asarray(p, np.float32).reshape(-1, 2) for p in imgs]
    flags = 0
    K_seed = None
    D_seed = np.zeros((5, 1), np.float64)
    if K0 is not None:
        K_seed = np.asarray(K0, np.float64).reshape(3, 3).copy()
        flags |= cv2.CALIB_USE_INTRINSIC_GUESS
        if D0 is not None:
            d = np.asarray(D0, np.float64).ravel()
            if len(d) >= 5:          # a Brown-Conrady prior; 4 means equidistant
                D_seed = d[:5].reshape(-1, 1)
    else:
        # No factory prior: OpenCV would start at f = max(w, h), which is ~2x
        # the truth for a 1280x960 lens, and diverge (fx 2.4e4 was measured on
        # this take). Cap the work so a seedless channel fails fast instead of
        # grinding for an hour; the caller then rejects it via _k_sane.
        print(f"  [warn] radtan: no factory seed, f starts at max(w,h) -- "
              f"capping iterations at 3", file=sys.stderr)
        max_iter = min(int(max_iter), 3)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
                int(max_iter), 1e-6)
    rms, K, D, rvecs, tvecs = cv2.calibrateCamera(o32, i32, size, K_seed, D_seed,
                                                  flags=flags, criteria=criteria)
    per_view = []
    for o, i, rv, tv in zip(o32, i32, rvecs, tvecs):
        pr, _ = cv2.projectPoints(o, rv, tv, K, D)
        err = np.linalg.norm(pr.reshape(-1, 2) - i.reshape(-1, 2), axis=1)
        per_view.append(float(np.sqrt((err ** 2).mean())))
    return rms, K, np.asarray(D).ravel(), per_view


# ---------------------------------------------------------------------------
# stage 1+2: detect, intrinsics, board poses, extrinsics


def _board_area(img_pts, w: int, h: int) -> float:
    """Board footprint as a fraction of the frame: convex hull of its corners.

    Only ever used as a quality weight, so a float32 hull at full resolution is
    more than enough precision for the cost.
    """
    pts = np.asarray(img_pts, np.float64).reshape(-1, 2)
    if pts.shape[0] < 6:
        return 0.0
    hull = cv2.convexHull(pts.astype(np.float32))
    return float(abs(cv2.contourArea(hull)) / max(1.0, float(w) * float(h)))


def collect_detections(streams, board, detector, args):
    cams = {}
    t0 = args.window[0] if args.window else 0.0
    t1 = args.window[1] if args.window else 1e18
    for name, st in streams.items():
        from assisted_grid import AssistedGrid
        helper = AssistedGrid(args.assisted_priors.get(name), (st.width, st.height), sys.modules[__name__])
        objs, imgs, times, idss = [], [], [], []
        sharp, area, segments = [], [], []
        thirds = [0, 0, 0]
        en_t, en_v = [], []
        prev = None
        prev_time = None
        stability = []
        for t, img in st.frames(args.fps, args.max_frames, t0, t1):
            stage = (capture_protocol.label(st.capture_protocol, t)
                     if st.capture_protocol and st.has_device_timestamps else
                     {'segment_id': 'unassigned', 'boundary_uncertain': True})
            gray_native = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            small = cv2.resize(gray_native,(340,340),interpolation=cv2.INTER_AREA)
            focus = float(cv2.Laplacian(small,cv2.CV_64F).var())
            flow = None
            if prev is not None and prev_time is not None and t > prev_time:
                pp = cv2.goodFeaturesToTrack(prev,100,.01,7)
                if pp is not None and len(pp)>=20:
                    qq,status,_ = cv2.calcOpticalFlowPyrLK(prev,small,pp,None)
                    good = status.ravel().astype(bool) if status is not None else np.zeros(len(pp),bool)
                    if qq is not None and good.sum()>=20:
                        flow = float(np.median(np.linalg.norm(qq[good]-pp[good],axis=2)) / (30*(t-prev_time)))
            if st.capture_protocol and st.has_device_timestamps:
                seg = capture_protocol.segment_at(st.capture_protocol,stage.get('elapsed_s',float('nan')))
                interior = bool(seg and seg['motion']!='transition' and not stage.get('boundary_uncertain')
                                and seg['start_s']+.5<=stage['elapsed_s']<seg['end_s']-.5)
            else:
                interior = True  # legacy has no invented phase labels; qualification remains failed
            candidate = interior and flow is not None and flow<=1.5 and focus>=10
            o,p,ids = helper.detect(gray_native,board,detector) if candidate else ([],[],[])
            # scene-change energy per sampled frame: mean |frame - previous| on a
            # quarter-size grey copy. Costs almost nothing here (the frame is
            # already decoded) and gives the clock estimator a signal with sharp
            # peaks, independent of the board, the lens model and the mounting.
            g = small
            if len(o) >= args.min_points and stage.get('motion') != 'transition':
                objs.append(o)
                imgs.append(p)
                times.append(t)
                segments.append(stage)
                stability.append({'laplacian':focus,'flow_per_30hz_frame':flow})
                idss.append(ids)
                # Two numbers that decide whether a view is worth fitting on, both
                # free at this point: focus (variance of the Laplacian -- a frame
                # grabbed mid-swing is smeared and drags the whole fit) and how
                # much of the frame the board fills.
                sharp.append(float(cv2.Laplacian(g, cv2.CV_64F).var()))
                area.append(_board_area(p, st.width, st.height))
                # Keep coverage evidence from the beginning, middle and end;
                # a dense run in only one part of the take must not consume the
                # whole candidate budget.
                finite_times = [v for v in st.times if math.isfinite(v)]
                frac = float((t-finite_times[0])/max(finite_times[-1]-finite_times[0],1e-9)) if finite_times else 0.
                thirds[min(2, int(frac * 3.0))] += 1
                if args.target_views and len(objs) >= args.target_views and not st.capture_protocol:
                    # Stop as soon as the requested number of qualified views
                    # is reached. The frame stride is spread across the whole
                    # take, so this still samples beginning/middle/end.
                    break
            if prev is not None:
                en_t.append(t)
                en_v.append(float(np.mean(cv2.absdiff(g, prev))))
            prev = g
            prev_time = t
        # The per-segment focus floor supplements all existing corner/pose gates.
        keep=[]
        for i,s in enumerate(segments):
            same=[v['laplacian'] for v,ss in zip(stability,segments) if ss.get('segment_id')==s.get('segment_id')]
            keep.append(stability[i]['laplacian']>=max(10.,float(np.percentile(same,20))))
        indices=[i for i,good in enumerate(keep) if good]
        objs,imgs,times,idss,sharp,area,segments,stability=([v[i] for i in indices] for v in (objs,imgs,times,idss,sharp,area,segments,stability))
        cams[name] = {"objs": objs, "imgs": imgs, "times": times, "ids": idss,
                      "sharp": sharp, "area": area,
                      "capture_segments": segments,
                      "required_segments": [s['id'] for s in (st.capture_protocol or {}).get('segments',[]) if s.get('motion') != 'transition'],
                      "corner_source_counts": helper.counts,
                      "stability": stability,
                      "size": (st.width, st.height),
                      "energy": (np.asarray(en_t, float), np.asarray(en_v, float))}
        print(f"  [detect] {name}: {len(objs)} frames with >= {args.min_points} points "
              f"(start/middle/end={thirds})")
        if not objs:
            print(f"  [hint] {name}: the board never decoded on this channel -- keep it "
                  f"centred in this camera (not at the fisheye rim), fill ~1/4 of the "
                  f"frame, and move slowly; {st.width}x{st.height} needs a closer board",
                  file=sys.stderr)
    return cams


def select_views(c, prior, model, max_views):
    """Keep the views worth fitting on, instead of every frame that saw the board.

    A take like the current one hands 158 usable frames to the intrinsics fit and
    all 158 are used. That is the wrong trade. An extra view only helps if it is
    sharp *and* looks at the board from a different angle; a blurred frame grabbed
    mid-swing injects a wrong observation, and two frames 33 ms apart are the same
    observation counted twice. Meanwhile the LM cost grows with the square of the
    view count (see calibrate_radtan), so the useless views are paid for twice.

    Each view is therefore scored on two independent axes:

      * quality - focus (variance of the Laplacian, recorded at detection time,
        costs nothing there) and how much of the frame the board fills, each
        normalised against this take's median so a dim or distant recording is
        not rejected wholesale;
      * diversity - the board pose from a PnP seed (board normal, viewing
        direction, log distance), picked greedily by farthest point: the next
        view kept is the one most unlike everything already kept. That preserves
        the tails of the distribution - the tilts and the off-centre views -
        which are exactly what makes fx, fy and the principal point observable,
        and the reason this take drifted 21 % on fx with every frame included.

    Returns (new_cam, note). The input dict is not modified; unusable keys are
    left alone so callers that only read "size"/"energy" keep working.
    """
    n = len(c["objs"])
    if not max_views or max_views <= 0 or n <= max_views:
        return c, f"{n} views, all used"

    sharp = np.asarray(c.get("sharp") or [], np.float64)
    area = np.asarray(c.get("area") or [], np.float64)
    if sharp.size != n:
        sharp = np.ones(n, np.float64)
    if area.size != n:
        area = np.ones(n, np.float64)
    ntags = np.array([len(i) for i in c["ids"]], np.float64)

    def _rel(v):
        """Scale against this take's median, clipped so one outlier cannot own
        the whole ranking."""
        pos = v[v > 0]
        m = float(np.median(pos)) if pos.size else 0.0
        return np.clip(v / m, 0.0, 2.0) if m > 1e-9 else np.ones_like(v)

    q = (_rel(sharp) * _rel(area) * _rel(ntags)) ** (1.0 / 3.0)

    w, h = c["size"]
    f = float(max(w, h))
    if prior and prior.get("K") is not None:
        K0 = np.asarray(prior["K"], np.float64)
    else:
        K0 = np.array([[f, 0.0, w / 2.0], [0.0, f, h / 2.0], [0.0, 0.0, 1.0]])
    # A plain pinhole seed: this PnP only ranks views, it never enters a fit, and
    # feeding it the omni xi (stored in D[0]) as if it were k1 would produce
    # garbage poses on the fisheye channels.
    D0 = np.zeros(5, np.float64)

    feats = np.zeros((n, 7), np.float64)
    no_pose = []
    for i, (o, p) in enumerate(zip(c["objs"], c["imgs"])):
        ok, rv, tv = _pnp_any(model, o, p, K0, D0, n_iter=0)
        t3 = np.asarray(tv, np.float64).ravel() if ok else np.zeros(0)
        if t3.size == 3 and np.all(np.isfinite(t3)) and np.linalg.norm(t3) > 1e-9:
            R = so3_exp(np.asarray(rv, np.float64).ravel())
            axis = R[:, 2]
            d = float(np.linalg.norm(t3))
            feats[i, :3] = axis / max(1e-9, np.linalg.norm(axis))
            feats[i, 3:6] = t3 / d
            feats[i, 6] = math.log(d)
        else:
            # No pose (PnP failed for this view): place it by where the board sits
            # in the image and halve its weight, so it can still be picked when
            # the take is short but never crowds out a view with a real pose.
            pp = np.asarray(p, np.float64).reshape(-1, 2).mean(0)
            feats[i, 0] = 2.0 * (pp[0] / w - 0.5)
            feats[i, 1] = 2.0 * (pp[1] / h - 0.5)
            q[i] *= 0.5
            no_pose.append(i)

    # Greedy farthest-point, weighted by quality: start from the best single
    # view, then repeatedly take the view whose nearest neighbour among the kept
    # ones is furthest away.
    sel = [int(np.argmax(q))]
    dmin = np.linalg.norm(feats - feats[sel[0]], axis=1)
    dmin[sel[0]] = 0.0
    while len(sel) < max_views:
        score = dmin * q
        score[sel] = -1.0
        j = int(np.argmax(score))
        if score[j] <= 0.0:
            break
        sel.append(j)
        dmin = np.minimum(dmin, np.linalg.norm(feats - feats[j], axis=1))
    sel = sorted(sel)

    out = dict(c)
    for key in ("objs", "imgs", "ids", "times", "sharp", "area", "capture_segments", "stability"):
        seq = c.get(key)
        if isinstance(seq, list) and len(seq) == n:
            out[key] = [seq[i] for i in sel]
    kept_sharp = sharp[sel]
    blur = int(np.sum(sharp < 0.5 * np.median(sharp[sharp > 0]))) if np.any(sharp > 0) else 0
    note = (f"{n} views -> {len(sel)} kept (board {area[sel].min():.1%}-{area[sel].max():.1%} "
            f"of the frame, focus {kept_sharp.min():.0f}-{kept_sharp.max():.0f}; "
            f"{blur} blurred and {n - len(sel)} redundant ones dropped"
            + (f", {len(no_pose)} without a pose" if no_pose else "") + ")")
    return out, note


class _TryNext(Exception):
    """Raised by a candidate fit to signal 'wrong board hypothesis, try the next'."""


def _k_sane(K, size):
    """Reject obviously impossible intrinsics.

    cv2.fisheye.calibrate can report a tiny rms together with fx=-66698 (the
    negative focal plus negative distortion reproduces the points), so rms alone
    is not a usable quality gate.
    """
    w, h = size
    K = np.asarray(K, np.float64)
    f, fy = K[0, 0], K[1, 1]
    return bool(np.isfinite(K).all()
                and 0.05 * max(w, h) < f < 3.0 * max(w, h)
                and 0.5 < fy / f < 2.0
                and abs(K[0, 2] - w / 2.0) < 0.35 * w
                and abs(K[1, 2] - h / 2.0) < 0.35 * h)


def _pnp_probe(c, board, model, prior=None, n_views=8):
    """Cheap sanity check for a board hypothesis: PnP a few views and return the
    median reprojection error. A wrong tag-numbering direction or spacing shows
    up immediately (~100 px) at negligible cost, while the full subset fit + BA
    takes minutes to reach the same verdict.

    The seed intrinsics matter: a neutral f = max(w,h)/2 is ~35 % off for a
    640x480 lens (f ~ 240) and the probe then rejects a perfectly good
    hypothesis. The factory yaml, when present, is a far better seed.
    """
    objs = rebuild_objs(board, c["ids"])
    w, h = c["size"]
    if prior:
        K0 = np.asarray(prior["K"], np.float64)
        D0 = np.asarray(prior["D"], np.float64).ravel()
        model = prior.get("model") or model
    else:
        f = 0.5 * max(w, h)
        K0 = np.array([[f, 0, w / 2.0], [0, f, h / 2.0], [0, 0, 1.0]])
        D0 = np.zeros(4)
    if len(D0) < 4:
        D0 = np.concatenate([D0, np.zeros(4 - len(D0))])
    return _pnp_err(objs, c["imgs"], model, K0, D0, n_views=n_views)


def _pnp_err(objs, imgs, model, K0, D0, n_views=8):
    """Median per-view reprojection error for one fixed K/D on sampled views.

    Deliberately independent of any fit's own rms: the OpenCV subset solution is
    scored only on the largest equal-point-count group, the bundle adjustment on
    every view, so their rms values are not comparable. Comparing them is how a
    9 px fit once displaced a 0.36 px one.
    """
    K0 = np.asarray(K0, np.float64)
    D0 = np.asarray(D0, np.float64).ravel()
    n_full = DIST_LEN.get(model, 4)
    if len(D0) < n_full:
        D0 = np.concatenate([D0, np.zeros(n_full - len(D0))])
    idx = np.linspace(0, len(objs) - 1, min(n_views, len(objs))).astype(int)
    errs = []
    for i in idx:
        o, p = objs[i], imgs[i]
        ok, rv, tv = _pnp_any(model, o, p, K0, D0,
                              n_iter=10 if model == "omni-radtan" else 0)
        if not ok:
            continue
        pr = _project_world(model, o, rv, tv, K0, D0)
        errs.append(np.linalg.norm(pr.reshape(-1, 2) - p.reshape(-1, 2),
                                   axis=1).mean())
    return float(np.median(errs)) if errs else float("inf")


def _fit_omni_candidate(objs, c, name, prior, K_seed, D_seed, neutral,
                        free_dist=False):
    """One fit of the unified (omni + Brown) model, for a 180 deg+ fisheye.

    Two reasons this model exists next to Kannala-Brandt:

      * the factory calibration of the 2716x2716 sensors is published as
        ``omni-radtan`` (xi ~ 1.25) while the equidistant block next to it in the
        same yaml is a copy of the 1920 entry -- i.e. the vendor's own numbers
        say the equidistant polynomial is a convenience fit, not the model;
      * past ~150 deg the KB polynomial has to extrapolate while UCM stays a
        geometric projection, which is what the rim looks like after undistortion.

    Seeds: the factory K/xi when present, otherwise an equidistant subset fit
    (its fx/cx/cy transfer, xi starts at 1.0 = unit sphere). The fit is attempted
    twice -- distortion pinned to the prior, then all 5 coefficients free -- and
    the free one only wins when it is clearly better, for the same reason the KB
    path pins its D: 5 coefficients fitted on a board that covers the middle of a
    190 deg lens are under-determined outside the observed radius.
    """
    n_full = DIST_LEN["omni-radtan"]
    Dp = np.asarray(D_seed, np.float64).ravel() if D_seed is not None else None
    if Dp is None or len(Dp) != n_full:
        Dp = np.array([1.0, 0.0, 0.0, 0.0, 0.0])      # unit sphere, no Brown terms
    if K_seed is None:
        # f = max(w,h)/2 is a *bad* seed for a fisheye (the 2716 sensor sits at
        # 760 px, not 1358), so borrow the focal length from a quick equidistant
        # subset fit before falling back to the neutral guess
        try:
            rms0, Kq, _Dq, _pv0 = calibrate_equi(objs, c["imgs"], c["size"], c["ids"])
            if np.isfinite(rms0) and rms0 < 20.0 and _k_sane(Kq, c["size"]):
                K_seed = np.asarray(Kq, np.float64)
        except RuntimeError:
            pass
    Kp = np.asarray(K_seed, np.float64) if K_seed is not None \
        else np.asarray(neutral, np.float64)

    def sane_kd(K, D):
        if not _k_sane(K, c["size"]):
            return False
        xi, k1, k2 = float(D[0]), float(D[1]), float(D[2])
        return bool(np.isfinite([xi, k1, k2]).all()
                    and 0.05 <= xi <= 4.0 and abs(k1) < 2.0 and abs(k2) < 2.0)

    cand = None
    pinned_D = None
    if not free_dist and prior is not None and prior.get("model") == "omni-radtan" \
            and len(np.asarray(prior.get("D") or []).ravel()) == n_full:
        pinned_D = np.asarray(prior["D"], np.float64).ravel()
        pin = refine_fisheye_ba(objs, c["imgs"], Kp, pinned_D,
                                free_D=False, model="omni-radtan")
        if pin is not None:
            Kg, _, rmsg, pvg, _ = pin
            if np.isfinite(rmsg) and rmsg <= 20.0 and sane_kd(Kg, pinned_D):
                cand = {"K": Kg, "D": pinned_D.copy(), "rms": float(rmsg),
                        "per_view": pvg, "model": "omni-radtan",
                        "dist": "omni-radtan",
                        "intr_source": "factory xi/distortion, K refined"}
                print(f"  [intr] {name}: omni pinned to factory xi={pinned_D[0]:.3f} "
                      f"-> rms={rmsg:.2f}px", file=sys.stderr)
    if cand is None or free_dist or cand["rms"] > 2.0:
        free = refine_fisheye_ba(objs, c["imgs"], Kp, Dp,
                                 free_D=True, model="omni-radtan")
        if free is not None:
            Kf, Df, rmsf, pvf, _ = free
            if np.isfinite(rmsf) and rmsf <= 20.0 and sane_kd(Kf, Df):
                if cand is None or rmsf <= max(2.0, 0.85 * cand["rms"]):
                    cand = {"K": Kf, "D": np.asarray(Df, np.float64).ravel(),
                            "rms": float(rmsf), "per_view": pvf,
                            "model": "omni-radtan", "dist": "omni-radtan",
                            "intr_source": "free xi + 4 Brown coefficients"}
                    print(f"  [intr] {name}: omni free fit xi={Df[0]:.3f} "
                          f"-> rms={rmsf:.2f}px", file=sys.stderr)
                elif cand is not None:
                    print(f"  [intr] {name}: omni free fit {rmsf:.2f}px vs "
                          f"{cand['rms']:.2f}px pinned -- keeping the pinned fit",
                          file=sys.stderr)
    return cand


def _fit_cam_candidate(c, name, model, board, prior=None, free_dist=False):
    """One full intrinsics fit under a single board hypothesis (flip_x).

    Two fits are attempted when the factory calibration is available:

      1. free: all four KB / Brown-Conrady coefficients optimised together with K;
      2. pinned: distortion fixed to the factory values, only K + poses solved.

    The board in a hand-held take covers the middle of a 190 deg fisheye, so (1)
    is under-determined: it matches the observations to the same rms as (2) while
    bending the wrong way outside them. That is harmless for reprojection numbers
    and fatal for undistortion (the image clips to black and looks untouched), so
    (2) wins whenever it is close.
    """
    objs = rebuild_objs(board, c["ids"])
    use_equi = (model == "pinhole-equi") or \
               (model is None and c["size"][0] == c["size"][1])
    w, h = c["size"]
    # for a Kannala-Brandt lens r = f*theta, so f = max(w,h)/2 is within ~10 % of
    # the truth even for a 110 deg sensor -- good enough to seed the BA
    neutral = np.array([[0.5 * max(w, h), 0, w / 2.0],
                        [0, 0.5 * max(w, h), h / 2.0], [0, 0, 1.0]])
    prior = prior or None
    K_seed, D_seed = None, None
    if prior:
        K_seed = np.asarray(prior["K"], np.float64).copy()
        D_seed = np.asarray(prior["D"], np.float64).ravel()

    # a radtan fit can only be seeded from a radtan prior: the omni yaml stores
    # xi in D[0], and handing that over would be read as k1
    rt_K, rt_D = None, None
    if prior and prior.get("model") == "pinhole-radtan":
        rt_K, rt_D = K_seed, D_seed

    cand = None
    sub = None                     # OpenCV subset solution, kept for the probe
    if use_equi:
        try:
            rms0, K, D, pv = calibrate_equi(objs, c["imgs"], c["size"], c["ids"])
        except RuntimeError as exc:
            # cv2.fisheye.calibrate demands an identical point count in every
            # view, so views are grouped by count and the largest group must hold
            # >= 8 frames. A 640x480 sensor that only ever catches part of the
            # grid produces many distinct counts and no usable group at all.
            # That is a solver limitation, not a bad take: our own BA has no such
            # constraint, so go straight to it from the best seed we have.
            print(f"  [warn] {name}: {exc} -- skipping the OpenCV subset fit and "
                  f"running the bundle adjustment directly", file=sys.stderr)
            rms0 = None
        if rms0 is not None and np.isfinite(rms0) and rms0 < 20.0 and _k_sane(K, c["size"]):
            if K_seed is None:
                K_seed, D_seed = np.asarray(K, np.float64), np.asarray(D, np.float64).ravel()
            # The subset fit is a solution in its own right, not just a seed. On
            # mono_left_camera1 it lands on rms 0.36 px / fx 384 (truth 380) and
            # the free BA then walks away to fx 314 / rms 9.06 -- a bundle
            # adjustment that returns something four times worse than the seed it
            # was handed has failed, and reporting its answer as "the fit" is how
            # a 17 % focal-length error reaches the camchain.
            sub = {"K": np.asarray(K, np.float64),
                   "D": np.asarray(D, np.float64).ravel()[:4],
                   "rms": float(rms0), "per_view": pv,
                   "model": "pinhole-equi", "dist": "equi",
                   "intr_source": "opencv subset fit"}
            # Its rms only covers the largest equal-point-count group, so it can
            # only be adopted outright when that group is most of the take; the
            # probe comparison further down decides the rest.
            if len(pv) >= 0.8 * len(objs):
                cand = dict(sub)
        elif rms0 is not None:
            print(f"  [warn] {name}: fisheye subset fit rms={rms0:.0f}px "
                  f"fx={K[0, 0]:.0f}; not using it as a seed", file=sys.stderr)
        if K_seed is None:
            K_seed, D_seed = neutral.copy(), np.zeros(4)
        if len(D_seed) < 4:
            D_seed = np.concatenate([np.asarray(D_seed, np.float64),
                                     np.zeros(4 - len(D_seed))])

        # try the pinned fit first: when the factory distortion explains the take
        # to ~2 px there is nothing for a fourth-order polynomial to add, and the
        # free fit costs a full bundle adjustment over every view
        if not free_dist and prior and len(D_seed) >= 4:
            pin = refine_fisheye_ba(objs, c["imgs"], K_seed, D_seed[:4],
                                    free_D=False, model="pinhole-equi")
            if pin is not None:
                Kg, _, rmsg, pvg, _ = pin
                if np.isfinite(rmsg) and rmsg <= 20.0 and _k_sane(Kg, c["size"]):
                    cand = {"K": Kg, "D": np.asarray(prior["D"], np.float64).ravel()[:4],
                            "rms": float(rmsg), "per_view": pvg,
                            "model": "pinhole-equi", "dist": "equi",
                            "intr_source": "factory distortion, K refined"}
        if cand is None or free_dist or cand["rms"] > 2.0:
            free = refine_fisheye_ba(objs, c["imgs"], K_seed, D_seed,
                                     free_D=True, model="pinhole-equi")
            if free is not None:
                Kf, Df, rmsf, pvf, _ = free
                if np.isfinite(rmsf) and rmsf <= 20.0 and _k_sane(Kf, c["size"]):
                    if cand is None or rmsf <= max(2.0, 0.8 * cand["rms"]):
                        cand = {"K": Kf, "D": Df, "rms": float(rmsf), "per_view": pvf,
                                "model": "pinhole-equi", "dist": "equi",
                                "intr_source": "free 4-parameter fit"}
                    else:
                        print(f"  [intr] {name}: free fit gives {rmsf:.2f}px vs "
                              f"{cand['rms']:.2f}px from the {cand['intr_source']} "
                              f"-- keeping the latter", file=sys.stderr)
    else:
        if model == "omni-radtan":
            cand = _fit_omni_candidate(objs, c, name, prior, K_seed, D_seed, neutral,
                                       free_dist=free_dist)
            if cand is None:
                # the unified model did not converge: fall back to Kannala-Brandt
                # and say so loudly -- silently shipping a different lens model
                # than the one asked for is how "omni-radtan" ends up in a report
                # that was actually fitted with equidistant
                print(f"  [warn] {name}: omni-radtan did not converge; falling back "
                      f"to equidistant", file=sys.stderr)
                eq = refine_fisheye_ba(objs, c["imgs"], 
                                       K_seed if K_seed is not None else neutral,
                                       np.zeros(4), free_D=True, model="pinhole-equi")
                if eq is not None:
                    Ke, De, rmse, pve, _ = eq
                    if np.isfinite(rmse) and _k_sane(Ke, c["size"]):
                        cand = {"K": Ke, "D": De, "rms": float(rmse), "per_view": pve,
                                "model": "pinhole-equi", "dist": "equi",
                                "intr_source": "equidistant fallback (omni-radtan "
                                               "failed to converge)"}
            if cand is None:
                rms, K, D, pv = calibrate_radtan(objs, c["imgs"], c["size"],
                                                 K0=rt_K, D0=rt_D)
                if np.isfinite(rms) and rms <= 20.0 and _k_sane(K, c["size"]):
                    cand = {"K": K, "D": np.asarray(D, np.float64).ravel(),
                            "rms": float(rms), "per_view": pv,
                            "model": "pinhole-radtan", "dist": "radtan",
                            "intr_source": "radtan fallback (omni-radtan failed)"}
        else:
            rms, K, D, pv = calibrate_radtan(objs, c["imgs"], c["size"],
                                             K0=rt_K, D0=rt_D)
            if np.isfinite(rms) and rms <= 20.0 and _k_sane(K, c["size"]):
                cand = {"K": K, "D": np.asarray(D, np.float64).ravel(), "rms": float(rms),
                        "per_view": pv, "model": "pinhole-radtan", "dist": "radtan",
                        "intr_source": "free 5-parameter fit"}
            if rt_K is not None:
                # K from the free fit is only a starting point. With the
                # distortion pinned to the factory values the BA can still trade
                # focal length against the principal point on a take that never
                # tilts the board hard: 604 -> 495 px (+0.1 px rms, i.e. the data
                # cannot tell the two apart). Say so instead of shipping it as a
                # measured number.
                pin = refine_fisheye_ba(objs, c["imgs"], K, rt_D,
                                        free_D=False, model="pinhole-radtan")
                if pin is not None:
                    Kg, _, rmsg, pvg, _ = pin
                    if np.isfinite(rmsg) and rmsg <= 20.0 and _k_sane(Kg, c["size"]):
                        fx0 = float(np.asarray(prior["K"], np.float64)[0, 0])
                        if fx0 > 0 and abs(Kg[0, 0] - fx0) / fx0 * 100 > 10.0:
                            print(f"  [warn] {name}: pinned fit wants fx={Kg[0, 0]:.0f} "
                                  f"but the factory says {fx0:.0f} "
                                  f"({(Kg[0, 0] / fx0 - 1) * 100:+.0f}%) -- this take "
                                  f"does not constrain the focal length; either "
                                  f"record it again with the board tilted hard, or "
                                  f"keep the factory K", file=sys.stderr)
                        if cand is None or rmsg <= max(2.0, 1.25 * cand["rms"]):
                            cand = {"K": Kg, "D": np.asarray(D_seed, np.float64).ravel(),
                                    "rms": float(rmsg), "per_view": pvg,
                                    "model": "pinhole-radtan", "dist": "radtan",
                                    "intr_source": "factory distortion, K refined"}
    # The bundle adjustment can finish worse than the seed it was handed (seen on
    # mono_left_camera1: 0.36 px subset fit -> 9.06 px, fx 17 % low). The two
    # rms values live on different view sets, so arbitrate on a common probe over
    # the same sampled views instead of trusting either number.
    if sub is not None and cand is not None and \
            cand.get("intr_source") != "opencv subset fit":
        e_cand = _pnp_err(objs, c["imgs"], cand["model"], cand["K"], cand["D"])
        e_sub = _pnp_err(objs, c["imgs"], "pinhole-equi", sub["K"], sub["D"])
        if np.isfinite(e_sub) and e_sub < 0.8 * e_cand:
            print(f"  [intr] {name}: {cand['intr_source']} leaves {e_cand:.2f}px on "
                  f"the common probe vs {e_sub:.2f}px from the opencv subset fit "
                  f"-- keeping the subset fit", file=sys.stderr)
            cand = dict(sub)
    if cand is None:
        raise _TryNext("no lens model converged")
    if cand['model']=='pinhole-equi' and not equi_monotonic(cand['D']):
        repaired=refine_fisheye_ba(objs,c['imgs'],cand['K'],np.asarray(prior['D'] if prior else [0.]*4),free_D=True)
        if repaired is None or not equi_monotonic(repaired[1]):raise _TryNext('no physical monotonic KB4 solution')
        Kc,Dc,rc,pc,_=repaired
        cand.update(K=Kc,D=Dc,rms=rc,per_view=pc,intr_source='monotonic constrained KB4 fit')
    K, D, rms, pv = cand["K"], cand["D"], cand["rms"], cand["per_view"]
    model, dist = cand["model"], cand["dist"]
    print(f"  [intr] {name}: {cand['intr_source']}, rms={rms:.2f}px, "
          f"fx={K[0, 0]:.1f}", file=sys.stderr)
    poses = []
    pose_times = []
    pose_errors = []
    Dv = np.asarray(D).ravel()
    for o, p, t in zip(objs, c["imgs"], c["times"]):
        if model == "pinhole-equi":
            # fisheye has its own PnP: the pinhole solver mis-models the
            # distortion and every derived extrinsic / gyro fit goes wrong
            ok, rv, tv = cv2.fisheye.solvePnP(
                o, p, K, np.asarray(D, np.float64).reshape(4, 1))
        elif model == "omni-radtan":
            ok, rv, tv = _pnp_any(model, o, p, K, Dv, n_iter=15)
        else:
            ok, rv, tv = cv2.solvePnP(o, p, K, Dv, flags=cv2.SOLVEPNP_ITERATIVE)
        if ok:
            poses.append((so3_exp(np.ravel(rv)), np.ravel(tv)))
            pose_times.append(t)
            pose_errors.append((_project_world(model, o, rv, tv, K, Dv)
                                - np.asarray(p).reshape(-1, 2)).ravel())
    # A subset fit's training RMS cannot score the complete observation set.
    # Evaluate the final intrinsics on every accepted pose for all lens models.
    if pose_errors:
        rms = float(np.sqrt(np.mean(np.concatenate(pose_errors) ** 2)))
        pv = [float(np.sqrt(np.mean(e ** 2))) for e in pose_errors]
    return {"K": K, "D": Dv, "rms": float(rms), "model": model, "dist": dist,
            "intr_source": cand["intr_source"], "uses_factory": bool(prior),
            "reprojection_stats": summarize_reprojection(pose_errors),
            "per_view": pv, "poses": poses, "pose_times": pose_times,
            "flip_x": board.flip_x}


def _pnp_pose(model, K, Dv, o, p):
    """One board pose on the camera's own projection model."""
    obj, img = np.asarray(o).reshape(-1, 3), np.asarray(p).reshape(-1, 2)

    def residual(x):
        return (_project_cam(model, obj @ so3_exp(x[:3]).T + x[3:6], K, Dv) - img).ravel()

    candidates = []
    try:
        if model == "pinhole-equi":
            # fisheye has its own PnP: the pinhole solver mis-models the
            # distortion and every derived extrinsic / gyro fit goes wrong.
            ok, rv, tv = cv2.fisheye.solvePnP(
                o, p, K, np.asarray(Dv, np.float64).reshape(4, 1)
            )
        elif model == "omni-radtan":
            ok, rv, tv = _pnp_any(model, o, p, K, Dv, n_iter=15)
        else:
            ok, rv, tv = cv2.solvePnP(o, p, K, Dv, flags=cv2.SOLVEPNP_ITERATIVE)
        if ok:
            candidates.append(np.r_[np.ravel(rv), np.ravel(tv)])
    except cv2.error:
        pass

    def refine_and_score(initial, max_iter=30):
        error = residual(initial)
        if np.sqrt(np.mean(error * error) * 2) > 1.0:
            initial, error = _lm_solve(residual, initial, max_iter=max_iter)
        points = obj @ so3_exp(initial[:3]).T + initial[3:6]
        if not np.all(np.isfinite(error)) or np.min(points[:, 2]) <= 1e-6:
            return None
        return float(np.sqrt(np.mean(error * error) * 2)), initial

    scored = [item for initial in candidates if (item := refine_and_score(initial)) is not None]
    best = min(scored, default=None, key=lambda item: item[0])

    # A planar grid has two pose branches. OpenCV's iterative fisheye PnP can
    # occasionally converge to a distant positive-depth solution with hundreds
    # of pixels of residual. Only pay for IPPE when the normal solution is bad.
    planar = len(obj) >= 4 and float(np.ptp(obj[:, 2])) <= 1e-9
    if model == "pinhole-equi" and planar and (best is None or best[0] > 2.0):
        try:
            normalized = cv2.fisheye.undistortPoints(
                img.reshape(-1, 1, 2), K,
                np.asarray(Dv, np.float64).reshape(4, 1),
            )
            result = cv2.solvePnPGeneric(
                obj.reshape(-1, 1, 3), normalized, np.eye(3), None,
                flags=cv2.SOLVEPNP_IPPE,
            )
            if result[0]:
                for rv, tv in zip(result[1], result[2]):
                    initial = np.r_[np.ravel(rv), np.ravel(tv)]
                    item = refine_and_score(initial, max_iter=60)
                    if item is not None:
                        scored.append(item)
        except cv2.error:
            pass
        best = min(scored, default=None, key=lambda item: item[0])

    if best is None:
        return None
    solution = best[1]
    return so3_exp(solution[:3]), solution[3:6]


def _radius_at_theta(D, model: str, theta: float) -> float:
    """Normalised image radius (r/f) the model predicts for an incidence angle."""
    if model == "pinhole-equi":
        k = (list(D) + [0.0, 0.0, 0.0, 0.0])[:4]
        t2 = theta * theta
        return theta * (1 + k[0] * t2 + k[1] * t2 ** 2 + k[2] * t2 ** 3
                        + k[3] * t2 ** 4)
    if model == "omni-radtan":
        D = list(np.asarray(D, np.float64).ravel()) + [0.0] * 5
        xi, k1, k2 = D[0], D[1], D[2]
        denom = math.cos(theta) + xi
        if abs(denom) < 1e-9:
            return float("inf")
        m = math.sin(theta) / denom
        return m * (1 + k1 * m * m + k2 * m ** 4)
    t = math.tan(theta)
    t2 = t * t
    k3 = D[4] if len(D) > 4 else 0.0
    return t * (1 + D[0] * t2 + D[1] * t2 ** 2 + k3 * t2 ** 3)


def _theta_for_radius(K, D, model: str, radius: float, hi=1.5533) -> float:
    """Inverse of _radius_at_theta in degrees, by bisection (monotonic branch)."""
    f = 0.5 * (K[0][0] + K[1][1])
    lo = 0.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if f * _radius_at_theta(D, model, mid) < radius:
            lo = mid
        else:
            hi = mid
    return math.degrees(0.5 * (lo + hi))


def _coverage(c, K, D, model, size):
    """How much of the frame the target actually reached.

    Returns ``(degrees, fraction_of_frame_radius)``. A fisheye's distortion is
    only pinned where the board has been: everything beyond the last observed
    radius is extrapolation of the polynomial, and that is exactly where a
    "still looks bent" complaint comes from. The fraction is model-agnostic
    (radius over the frame's half-size), the angle is what the polynomial says.
    """
    if not c["imgs"]:
        return None, None
    rmax = 0.0
    for p in c["imgs"]:
        p = np.asarray(p, np.float64).reshape(-1, 2)
        if len(p) == 0:
            continue
        r = np.hypot(p[:, 0] - K[0][2], p[:, 1] - K[1][2]).max()
        rmax = max(rmax, float(r))
    if rmax <= 0:
        return None, None
    w, h = size
    frac = rmax / (0.5 * min(w, h))
    return _theta_for_radius(K, D, model, rmax), frac


# ---------------------------------------------------------------------------
# rolling shutter: how long the sensor takes to read one frame out


def _rate_per_view(poses, times, max_dt=0.5):
    """Camera-frame angular rate for every frame that has a next frame.

    Forward difference of the board poses, expressed in the *current* frame:
    R_cb(i) R_cb(i+1)^T is the rotation the camera itself performed between the
    two exposures, so log()/dt is its body rate.
    """
    rates = {}
    for i in range(len(poses) - 1):
        dt = times[i + 1] - times[i]
        if dt <= 0 or dt > max_dt:
            continue
        rates[i] = so3_log(poses[i][0] @ poses[i + 1][0].T) / dt
    return rates


def estimate_readout(fits, cams, name, grid=(0.0, 40.0), step=1.0):
    """Rolling-shutter readout time, from the corner skew the pose cannot absorb.

    A rolling shutter exposes row 0 first and the last row ``readout`` seconds
    later, so a corner at readout fraction s = y/(H-1) is seen with the camera
    rotated by an extra exp(-w s readout) relative to the first row:

        X_corner(s) = R(-w s R) (R_cb X_board + t_cb)

    Fitting one rigid pose to all corners (what PnP does) cannot represent that
    skew, so it shows up as reprojection error. Sweeping the readout and picking
    the value that minimises the median error therefore *measures* it, instead of
    trusting the factory's `rgbrolling_time_*` (which is 0.0 for these sensors:
    a claim, not a measurement).

    Translation during the readout is ignored. For the hand-held moves that make
    the skew visible in the first place (rotation-dominated, |v| < 0.5 m/s,
    readout < 40 ms) that is a sub-centimetre approximation, and it only biases
    the estimate towards *smaller* readout, never invents a large one.
    """
    f = fits.get(name) or {}
    c = cams.get(name) or {}
    objs, imgs = c.get("objs") or [], c.get("imgs") or []
    poses = f.get("poses") or []
    raw_t = f.get("pose_times")
    if raw_t is None:
        raw_t = f.get("times")
    times = np.asarray(raw_t if raw_t is not None else [], float)
    if len(poses) < 8 or not imgs or times.size != len(poses):
        return {"status": "not_enough_views", "views": len(poses)}
    rates = _rate_per_view(poses, times)
    if len(rates) < 8:
        return {"status": "not_enough_views", "views": len(rates)}
    wmax = max(float(np.linalg.norm(w)) for w in rates.values())
    model, K, D = f["model"], f["K"], np.asarray(f["D"], float).ravel()
    H = max(2, int(c["size"][1]))
    items = [(i, np.asarray(o, float).reshape(-1, 3), np.asarray(p, float).reshape(-1, 2))
             for i, (o, p) in enumerate(zip(objs, imgs)) if i in rates]
    if len(items) < 8:
        return {"status": "not_enough_views", "views": len(items)}

    def median_err(readout_s):
        errs = []
        for i, o, p in items:
            w = rates[i]
            R_cb, t_cb = poses[i]
            X0 = o @ R_cb.T + t_cb                     # board -> camera, row 0
            s = np.clip(p[:, 1] / (H - 1.0), 0.0, 1.0)
            # per-corner extra rotation: same axis, angle growing with the row
            tau = (s * readout_s)[:, None]
            W = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
            th = np.linalg.norm(w) * tau.ravel()
            if np.max(np.abs(th)) < 1e-12:
                X = X0
            else:
                ax = w / max(1e-12, np.linalg.norm(w))
                Kx = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]],
                               [-ax[1], ax[0], 0]])
                # R(-w tau) = I - sin(th) [ax] + (1-cos th) [ax]^2
                Rr = (np.eye(3)[None, :, :]
                      - np.sin(th)[:, None, None] * Kx[None, :, :]
                      + (1.0 - np.cos(th))[:, None, None] * (Kx @ Kx)[None, :, :])
                X = np.einsum("nij,nj->ni", Rr, X0)
            uv = _project_cam(model, X, K, D)
            ok = np.isfinite(uv).all(axis=1)
            if ok.any():
                errs.append(np.linalg.norm(uv[ok] - p[ok], axis=1))
        if not errs:
            return float("inf")
        return float(np.median(np.concatenate(errs)))

    base = median_err(0.0)
    best_r, best_e = 0.0, base
    for ms in np.arange(grid[0], grid[1] + 1e-9, step):
        e = median_err(ms * 1e-3)
        if e < best_e - 1e-9:
            best_r, best_e = ms, e
    # refine: the cost is smooth in the readout, 0.25 ms is far below the noise
    for ms in np.arange(max(0.0, best_r - step), best_r + step + 1e-9, 0.25):
        e = median_err(ms * 1e-3)
        if e < best_e - 1e-9:
            best_r, best_e = ms, e
    gain = (base - best_e) / base * 100 if base > 0 else 0.0
    out = {"readout_s": best_r * 1e-3, "readout_ms": best_r,
           "err_at_0_ms": base, "err_best": best_e, "gain_pct": gain,
           "views": len(items), "max_rate_rad_s": wmax}
    # a skew that saves less than 2 % of the error is not distinguishable from
    # "no readout at all"; saying "ok" there would put a made-up number in the
    # camchain, so it is reported as not observable instead
    if best_r <= 0.5 or gain < 2.0:
        out["status"] = "not_observable"
        out["note"] = ("the board shows no measurable row skew on this take "
                       f"(best {best_r:.1f} ms only cuts the median error "
                       f"{gain:.1f} %); record with faster turns or a faster "
                       "shutter to measure it")
    elif gain < 6.0:
        out["status"] = "weak"
        out["note"] = f"readout {best_r:.1f} ms, only {gain:.1f} % error gain"
    else:
        out["status"] = "ok"
        out["note"] = f"readout {best_r:.1f} ms, median error {base:.2f} -> {best_e:.2f} px"
    return out


def fit_intrinsics(cams, order, models, board_args, force_flip=None, priors=None,
                   max_views=None, free_dist=False):
    """Fit every camera that has enough views.

    The tag numbering direction (flip_x) is a property of the physical board /
    mirrored video and is easy to get wrong, so both hypotheses are tried per
    camera and the one with the lower rms wins. A channel that never saw the
    board (or fails under every hypothesis) is skipped with a reason instead of
    killing the whole run.

    *priors* maps a channel name to the factory K/D/model of that frame size.
    They seed the PnP probe and the BA, and pin the distortion of the winning
    fit -- see _fit_cam_candidate for why that matters on a 190 deg lens.

    *max_views* caps how many views are fitted per camera. Everything detected is
    still kept (the clock estimator and the readout probe read cams too), but the
    intrinsics only see the subset chosen by select_views: sharp frames with the
    board well spread over the frame and over the viewing directions. Callers get
    the trimmed cam dict written back into *cams*, so the later stages that pair
    poses with observations stay aligned.
    """
    priors = priors or {}
    flips = (force_flip,) if force_flip is not None else (False, True)
    fits, skipped = {}, {}
    total = len(order)
    for idx, name in enumerate(order, 1):
        c = cams[name]
        if len(c["objs"]) < 8:
            skipped[name] = (f"only {len(c['objs'])} frames contain the board "
                             f"(need >= 8)")
            print(f"  [skip] {name}: {skipped[name]}", file=sys.stderr)
            continue
        model = models.get(name)
        prior = priors.get(name)
        best, best_flip, errs = None, None, []
        probe_cache = {}

        def _probe(flip):
            if flip not in probe_cache:
                probe_cache[flip] = _pnp_probe(
                    c, AprilGrid(*board_args, flip_x=flip), model, prior)
            return probe_cache[flip]

        # The numbering direction has to be settled before the view selection:
        # ranking poses on a mirrored board would rank noise. One cheap probe
        # pass, then select, then fit -- never fit first and trim afterwards.
        for flip in flips:
            if _probe(flip) <= 30.0:
                c, note = select_views(c, prior, model, max_views)
                if note:
                    print(f"  [select] {name}: {note}")
                    cams[name] = c          # keep later stages aligned with it
                break
        for flip in flips:
            # cheap pre-screen: a wrong numbering direction is obvious from a
            # handful of PnP probes, before any multi-minute fit
            probe = _probe(flip)
            if probe > 30.0:
                print(f"  [try] {name}: flip_x={flip} rejected by PnP probe "
                      f"(median {probe:.0f}px)", file=sys.stderr)
                errs.append(f"PnP probe {probe:.0f}px (flip_x={flip})")
                continue
            # this is the long step (tens of seconds to minutes): name it before
            # starting, otherwise the log looks frozen between the probe and the
            # result
            print(f"  [fit] {name} ({idx}/{total}): fitting intrinsics on "
                  f"{len(c['objs'])} views, flip_x={flip}, model={model} -- "
                  f"the slow step, no output until it converges")
            try:
                cand = _fit_cam_candidate(c, name, model,
                                          AprilGrid(*board_args, flip_x=flip), prior,
                                          free_dist=free_dist)
            except _TryNext as exc:
                errs.append(f"flip_x={flip}: {exc}")
                print(f"  [try] {name}: flip_x={flip} rejected ({exc})", file=sys.stderr)
                continue
            except Exception as exc:  # noqa: BLE001
                errs.append(f"flip_x={flip}: {str(exc).splitlines()[0][:200]}")
                print(f"  [try] {name}: flip_x={flip} failed "
                      f"({str(exc).splitlines()[0][:120]})", file=sys.stderr)
                continue
            print(f"  [try] {name}: flip_x={flip} rms={cand['rms']:.2f}px", file=sys.stderr)
            if best is None or cand["rms"] < best["rms"]:
                best, best_flip = cand, flip
            if best["rms"] < 5.0:
                break
        if best is None:
            # the last hypothesis is the one that got furthest; quoting the first
            # probe error (the deliberately-wrong flip_x) reads as "the board was
            # never seen", which is misleading in the report
            skipped[name] = errs[-1] if errs else "all board hypotheses failed"
            print(f"  [skip] {name}: {skipped[name]}", file=sys.stderr)
            continue
        cand = best
        fitted_board = AprilGrid(*board_args, flip_x=cand["flip_x"])
        c["objs"] = [np.concatenate([fitted_board.points[j] for j in ids]).reshape(-1, 1, 3)
                     for ids in c["ids"]]
        K, Dv, rms, model = cand["K"], cand["D"], cand["rms"], cand["model"]
        pv = cand["per_view"]
        cover, cover_frac = _coverage(c, K, Dv, model, c["size"])
        w, h = c["size"]
        rim = _theta_for_radius(K, Dv, model, 0.5 * min(w, h))
        fits[name] = {"K": K, "D": Dv, "rms": rms, "model": model,
                      "dist": cand["dist"], "per_view": pv,
                      "reprojection_stats": cand.get("reprojection_stats"),
                      "poses": cand["poses"], "flip_x": cand["flip_x"],
                      "pose_times": cand.get("pose_times", c["times"]),
                      "times": c["times"], "size": c["size"],
                      "intr_source": cand.get("intr_source"),
                      "coverage_deg": cover, "coverage_frac": cover_frac,
                      "rim_deg": rim,
                      "factory": prior}
        print(f"  [intr] {name}: rms={rms:.3f}px  fx={K[0, 0]:.1f}  fy={K[1, 1]:.1f}"
              f"  cx={K[0, 2]:.1f}  cy={K[1, 2]:.1f}  ({model}, flip_x={cand['flip_x']})")
        if cover_frac is not None and cover_frac < 0.75:
            print(f"  [warn] {name}: board only reached {cover_frac:.0%} of the "
                  f"frame radius ({cover:.0f} deg) -- the rim is extrapolated "
                  f"(record with the board near the frame edge if it matters)",
                  file=sys.stderr)
    if not fits:
        detail = "; ".join(f"{k}: {v}" for k, v in skipped.items())
        raise RuntimeError(f"no camera could be calibrated -- {detail}")
    return fits, skipped


def _relative_pose(fa, fb, ta, tb, tol):
    """T_b_a from board poses both cameras saw, matched on their own timestamps.

    `fits` stores (R,t) as board -> camera, so a pair observed at the same instant
    gives R_b_a = R_b R_a^T. Frames are matched by time, never by list position:
    a frame that failed PnP drops out of the pose list and would shift every
    following index.
    """
    if not fa.get("poses") or not fb.get("poses"):
        return None
    Rs, ts = [], []
    for t_i, (R_b, t_b) in zip(tb, fb["poses"]):
        j = int(np.argmin(np.abs(ta - t_i)))
        if abs(ta[j] - t_i) > tol:
            continue
        R_a, t_a = fa["poses"][j]                 # board -> a
        R_ba = R_b @ R_a.T                        # a -> b
        Rs.append(R_ba)
        ts.append(t_b - R_ba @ t_a)
    if not Rs:
        return None
    return mean_rotation(Rs), np.median(np.array(ts), axis=0), len(Rs)


def fit_extrinsics(cams, fits, order, ref, time_shift=None, min_pairs=5):
    """T_camN_ref (ref cam coords -> cam N coords) for every channel.

    Two things this does that a star topology does not:

    1. **Every pair is measured, not just ref<->X.** A camera can co-observe the
       board with a *neighbour* while never sharing a frame with the reference
       (the front UVC and the left fisheye look 120 deg apart, so on a short take
       they routinely see nothing together).
    2. **Missing edges are bridged.** If ref<->right and right<->middle are
       measured, middle still gets a transform, composed through right; the
       report says so and the camera is not silently dropped. Only a camera with
       no path at all comes back unobservable -- and then nothing is written for
       it, because an identity matrix in a camchain reads as "co-located" to
       every downstream consumer.

    The tolerance follows the sampling interval of this run (frames are taken
    every 1/fps seconds, so 20 ms would never match anything).
    """
    shift = time_shift or {}
    times = {n: np.asarray(fits[n]["pose_times"], np.float64) - shift.get(n, 0.0)
             for n in order if fits.get(n, {}).get("pose_times")}
    dts = [float(np.median(np.diff(t))) for t in times.values() if t.size > 1]
    tol = min(0.15, max(0.01, 0.55 * float(np.median(dts)))) if dts else 0.05

    # 1. measure every pair that co-observes the board
    direct: dict[tuple[str, str], tuple] = {}
    for i, a in enumerate(order):
        for b in order[i + 1:]:
            if a not in times or b not in times:
                continue
            r = _relative_pose(fits[a], fits[b], times[a], times[b], tol)
            if r and r[2] >= min_pairs:
                direct[(a, b)] = r

    def edge(a, b):
        """T_b_a as (R, t, n_pairs), from either direction of the pair table."""
        hit = direct.get((a, b))
        if hit:
            return hit
        hit = direct.get((b, a))
        if not hit:
            return None
        R, t, n = hit
        Ri = R.T
        return Ri, -Ri @ t, n

    # 2. breadth-first over the co-visibility graph, ref -> everything reachable
    T_ref = {ref: np.eye(4)}
    pairs = {ref: None}
    path_to = {ref: [ref]}
    queue = [ref]
    while queue:
        a = queue.pop(0)
        for b in order:
            if b in T_ref or b == a:
                continue
            e = edge(a, b)
            if e is None:
                continue
            R, t, n = e
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = R, t
            T_ref[b] = T @ T_ref[a]                  # T_b_ref = T_b_a @ T_a_ref
            pairs[b] = n if pairs[a] is None else min(pairs[a], n)
            path_to[b] = path_to[a] + [b]
            queue.append(b)

    ext = {}
    for name in order:
        if name == ref:
            continue
        if name not in T_ref:
            ext[name] = {"R": None, "t": None, "n_pairs": 0, "observable": False,
                         "source": "unobservable", "path": [ref, name]}
            print(f"  [extr] {name}: NOT observable -- the board was never seen by "
                  f"this camera together with {ref} (nor with any camera that sees "
                  f"{ref}); its extrinsic is left out of the camchain",
                  file=sys.stderr)
            continue
        T = T_ref[name]
        path = path_to[name]
        src = "direct" if len(path) == 2 else "via " + " -> ".join(path[1:-1])
        ext[name] = {"R": T[:3, :3], "t": T[:3, 3], "n_pairs": int(pairs[name] or 0),
                     "observable": True, "source": src, "path": path}
        print(f"  [extr] {name} <- {ref}: rot {rot_angle_deg(T[:3, :3]):6.2f} deg, "
              f"|t| = {np.linalg.norm(T[:3, 3]) * 1000:6.0f} mm, {pairs[name]} pairs"
              + ("" if len(path) == 2 else f"  [bridged {src}]"))
    return ext


# ---------------------------------------------------------------------------
# stage 2.5: time calibration between cameras


def cam_rate_series(fits, name, max_gap=0.5):
    """Angular rate of one camera from its own board poses -> (t_mid, omega).

    Independent per camera on purpose: this is what lets two cameras whose
    clocks disagree be compared at all. Only consecutive pose pairs are used --
    longer spans would need the interpolation that is being tested.
    """
    times = np.asarray(fits[name].get("pose_times") or fits[name]["times"], float)
    poses = fits[name]["poses"]
    t_mid, w = [], []
    for i in range(len(poses) - 1):
        dt = times[i + 1] - times[i]
        if dt <= 0 or dt > max_gap:
            continue
        R_i, _ = poses[i]
        R_j, _ = poses[i + 1]
        t_mid.append(0.5 * (times[i] + times[i + 1]))
        w.append(so3_log(R_i @ R_j.T) / dt)
    return np.asarray(t_mid), np.asarray(w)


def estimate_cam_offset(t_a, w_a, t_b, w_b, coarse=0.5, half=0.0,
                        e_a=None, e_b=None):
    """Shift applied to camera *a*'s clock so its motion matches camera *b*.

    Returns (offset_s, corr, pairs, extra). Convention: t_a_corrected = t_a - offset.
    `extra` carries the evidence behind the number: the half-width of the score
    plateau, in seconds, and the optimum of each signal on its own. A point
    estimate with neither is not a measurement -- two probes of this take came
    out at -29.7 ms and +79.3 ms, and only the plateau width says whether that
    110 ms spread is estimator noise or a genuinely unresolved offset.

    Two signals are scored, and their average is the objective:
      * angular rate -- median cosine between the two rate vectors, which is
        invariant to the relative mounting rotation;
      * scene-change energy -- Pearson correlation of the per-frame |frame -
        previous| signal. It has sharp peaks (one per hand movement) and does not
        depend on the board, the lens model or the mounting, so it is what
        actually pins a shift of seconds.
    Rate alone has a flat, ambiguous surface on a slow take; an earlier version
    of this function used the board *distance* instead of energy, which is smooth
    enough to produce a confident -7.9 s on a take whose true offset is 0 --
    per-frame energy settles it 0.930 against 0.032.
    """
    if len(t_a) < 20 or len(t_b) < 20:
        return 0.0, None, 0, {"uncertainty_s": None, "signals": {}}
    # the sweep has to reach any offset that brings the two windows together,
    # including the case where they do not overlap at all (a channel that logged
    # a different part of the take): use the union span, not the intersection
    span = half or (max(t_a.max(), t_b.max()) - min(t_a.min(), t_b.min()))
    lo, hi = -abs(span) - 1.0, abs(span) + 1.0
    use_energy = (e_a is not None and e_b is not None
                  and len(e_a[0]) >= 30 and len(e_b[0]) >= 30
                  and float(np.std(e_a[1])) > 0.05 and float(np.std(e_b[1])) > 0.05)

    # An offset that keeps only a sliver of overlap can always be made to
    # correlate (a few samples fit anything), and on this take the widest sweep
    # produced a confident +18.5 s out of two tails. Evidence has to be at least
    # half of the shorter series to count as an offset at all.
    need_rate = max(20, int(0.5 * min(len(t_a), len(t_b))))
    need_energy = (max(30, int(0.5 * min(len(e_a[0]), len(e_b[0]))))
                   if use_energy else 0)

    def rate_score(off):
        tb = t_b + off                       # b's clock shifted onto a's
        m = (t_a >= tb.min()) & (t_a <= tb.max())
        if m.sum() < need_rate:
            return None
        ref = np.column_stack([np.interp(t_a[m], tb, w_b[:, k]) for k in range(3)])
        cur = w_a[m]
        num = (ref * cur).sum(axis=1)
        den = np.linalg.norm(ref, axis=1) * np.linalg.norm(cur, axis=1) + 1e-12
        return float(np.median(num / den))

    def energy_score(off):
        if not use_energy:
            return None
        tb = e_b[0] + off
        m = (e_a[0] >= tb.min()) & (e_a[0] <= tb.max())
        if m.sum() < need_energy:
            return None
        u = e_a[1][m]
        v = np.interp(e_a[0][m], tb, e_b[1])
        u = u - u.mean()
        v = v - v.mean()
        den = np.sqrt((u ** 2).sum() * (v ** 2).sum())
        if den <= 0:
            return None
        return float((u * v).sum() / den)

    def score(off):
        r = rate_score(off)
        d = energy_score(off)
        if r is None and d is None:
            return -1.0
        if d is None:
            return r
        if r is None:
            return d
        return 0.5 * (r + d)

    grid = np.arange(lo, hi + 1e-9, coarse)
    scored = [(score(o), float(o)) for o in grid]
    scored = [(s, o) for s, o in scored if np.isfinite(s) and s > -0.999]
    if not scored:
        # nothing to compare: the two series never overlap inside the sweep, so
        # there is no evidence for any offset -- say so instead of returning the
        # edge of the sweep as if it had been measured
        return 0.0, None, int(len(t_a)), {"uncertainty_s": None, "signals": {}}
    best = max(scored)
    # refine, then polish at 1 ms
    for step in (coarse / 20.0, 0.001):
        centre = best[1]
        cands = np.arange(centre - 10 * step, centre + 10 * step + 1e-12, step)
        cand_best = max(((score(o), float(o)) for o in cands),
                        key=lambda x: x[0])
        if np.isfinite(cand_best[0]):
            best = cand_best
    corr, off = best

    # How far can the offset move before the objective notices? Walk out from the
    # best offset while the score stays within 0.05 of it; half that span is the
    # resolution the data supports. Two traps here: the coarse grid is 0.5 s, so a
    # sharp peak is one point wide and a plateau measured on it is always 0 --
    # useless; and no frame-based signal can beat the frame interval, which on
    # this rig is 100 ms (10 fps). So measure on a fine local grid and never claim
    # better than half a frame. That is what reconciles the -29.7 ms and +79.3 ms
    # estimates of the same channel: one frame apart, i.e. the same answer.
    dt_a = float(np.median(np.diff(t_a))) if len(t_a) > 2 else coarse
    dt_b = float(np.median(np.diff(t_b))) if len(t_b) > 2 else coarse
    frame_s = max(dt_a, dt_b)          # not the coarse step -- that is 0.5 s and
                                       # would floor every take at half a second
    step = max(0.002, frame_s / 20.0)
    local = np.arange(off - 6 * frame_s, off + 6 * frame_s + 1e-12, step)
    lscored = [(score(float(o)), float(o)) for o in local]
    lscored = [(s, o) for s, o in lscored if np.isfinite(s) and s > -0.999]
    if lscored:
        lbest = max(lscored, key=lambda x: x[0])
        i = lscored.index(lbest)
        lo_i = hi_i = i
        while lo_i > 0 and lscored[lo_i - 1][0] >= lbest[0] - 0.05:
            lo_i -= 1
        while hi_i < len(lscored) - 1 and lscored[hi_i + 1][0] >= lbest[0] - 0.05:
            hi_i += 1
        width = 0.5 * float(lscored[hi_i][1] - lscored[lo_i][1])
        uncertainty = max(width, 0.5 * frame_s)
        resolvable = width <= 3.0 * frame_s
    else:
        uncertainty, resolvable = 0.5 * frame_s, False

    # Each signal on its own, as diagnosis only -- deliberately NOT a veto. The
    # rotation-rate signal is weak when the rig barely turns, and on this take its
    # own optimum wanders to +12.3 s while the frame-energy signal holds 0.34 s;
    # the blend already prices that in (it is a joint objective), so rejecting on
    # a raw disagreement threw away rgb_right's -27.0 ms, which is reproducible to
    # 0.1 ms across runs and agrees to 0.82. Report the spread, keep the estimate.
    signals = {}
    for key, fn in (("rate", rate_score), ("energy", energy_score)):
        cand = [(fn(float(o)), float(o)) for o in grid]
        cand = [(s, o) for s, o in cand if s is not None and np.isfinite(s)]
        if cand:
            signals[key] = round(max(cand)[1], 4)

    if os.environ.get("CSDEBUG_TIME"):
        peaks = sorted(scored, reverse=True)[:5]
        print("  [dbg] top offsets (blend, off, rate, energy):", file=sys.stderr)
        for sc, o in peaks:
            r = rate_score(o)
            e = energy_score(o)
            print("        %6.3f  %+7.3f  rate %+.3f  energy %+.3f  use_energy %s"
                  % (sc, o, r if r is not None else float("nan"),
                     e if e is not None else float("nan"), use_energy),
                  file=sys.stderr)
        print("  [dbg] frame %.0f ms, plateau +-%.1f ms (resolvable %s); signals %s"
              % (frame_s * 1000, uncertainty * 1000, resolvable, signals),
              file=sys.stderr)
    return (float(off), float(corr), int(len(t_a)),
            {"uncertainty_s": uncertainty, "signals": signals,
             "frame_s": frame_s, "resolvable": resolvable,
             "use_energy": bool(use_energy)})


def calibrate_time_offsets(fits, order, ref, energy=None):
    """Per-camera clock offset against the reference camera.

    Two different things can produce a large timestamp difference: a camera whose
    clock is off, and a camera that simply started recording later. Both are
    settled by the same estimator (rate + per-frame scene energy), because energy
    peaks sit on *events* -- a hand movement at 12.3 s is at 12.3 s in every
    camera, whatever the clock.

    The `same_clock` guard only exists for streams whose window is strictly
    inside the reference's: a half-second-plus "offset" there would mean the
    estimator latched onto the sub-window instead of the events, so the honest
    answer is zero plus a note. On this take rgb_middle logs 6495.3-6509.2 s
    (earlier than the others by 8.4 s at the start, later at the end) and the
    energy correlation puts it at 0.00 s, i.e. the same clock, partial coverage.
    """
    t_r, w_r = cam_rate_series(fits, ref)
    e_r = (energy or {}).get(ref)
    ref_t = np.asarray(fits[ref].get("pose_times") or fits[ref]["times"], float)
    lo, hi = float(ref_t.min()) - 0.2, float(ref_t.max()) + 0.2
    out = {}
    for name in order:
        if name == ref:
            continue
        own = np.asarray(fits[name].get("pose_times") or fits[name]["times"], float)
        if len(own) == 0:
            continue
        t_c, w_c = cam_rate_series(fits, name)
        off, corr, n, extra = estimate_cam_offset(t_c, w_c, t_r, w_r,
                                                  e_a=(energy or {}).get(name),
                                                  e_b=e_r)
        sig = extra.get("signals") or {}
        disagree = (abs(sig["rate"] - sig["energy"]) if len(sig) == 2 else None)
        inside = own.min() >= lo and own.max() <= hi
        if inside and abs(off) > 0.5:
            # a sub-window cannot really be half a second off: the estimator
            # latched onto the only part of the take this channel logged
            out[name] = {"offset_s": 0.0, "corr": None, "pairs": n,
                         "same_clock": True,
                         "coverage_s": float(own.max() - own.min()),
                         "rejected_estimate_s": float(off),
                         "uncertainty_s": extra.get("uncertainty_s"),
                         "frame_s": extra.get("frame_s"),
                         "note": ("same device clock -- this stream only logged "
                                  f"{own.max() - own.min():.1f} s of the take; no "
                                  "shift needed, but fewer co-observed frames")}
            continue
        rec = {"offset_s": off, "corr": corr, "pairs": n,
               "same_clock": False,
               "undetermined": corr is None,
               "uncertainty_s": extra.get("uncertainty_s"),
               "frame_s": extra.get("frame_s"),
               "resolvable": extra.get("resolvable"),
               "signals_s": sig or None}
        if disagree is not None and disagree > 0.25:
            # diagnosis, not a rejection. The blend is already a joint objective,
            # so a one-sided signal disagreeing is priced in; what it does mean is
            # that the offset rests on a single kind of evidence, which is worth
            # saying next to the number rather than hiding.
            rec["signal_note"] = (
                "the rotation-rate signal is uninformative here (its own optimum "
                f"sits at {sig['rate'] * 1000:+.0f} ms, on a take that barely "
                f"turns); the offset rests on the frame-energy peaks at "
                f"{sig['energy'] * 1000:+.0f} ms")
        out[name] = rec
    return out


# ---------------------------------------------------------------------------
# outputs


def chain_transforms(fits, ext, order, ref):
    """Kalibr camchain: T_cn_cnm1 (cam n-1 -> cam n) along --order."""
    T_ref = {ref: np.eye(4)}
    for name in order:
        if name == ref:
            continue
        T = np.eye(4)
        T[:3, :3] = ext[name]["R"]
        T[:3, 3] = ext[name]["t"]
        T_ref[name] = T  # cam coords: ref -> name
    chain = {ref: np.eye(4)}
    prev = ref
    for name in order[1:]:
        # T_name_prev = T_name_ref @ inv(T_prev_ref)
        chain[name] = T_ref[name] @ np.linalg.inv(T_ref[prev])
        prev = name
    return chain, T_ref


def vec_row(v):
    return "[" + ", ".join(f"{x:.10g}" for x in v) + "]"


def mat_block(T):
    # Kalibr's camchain spells a 4x4 as a sequence of row sequences. Each row
    # needs its own "- " item marker: "T_cn_cnm1:" followed by bare "[...]" lines
    # is not nested YAML at all, it is a parse error (no parser reads it).
    return "\n".join("  - " + vec_row(row) for row in T)


def write_camchain(path, fits, order, chain):
    lines = ["# Windows-native calibration (calibrate_windows.py); Kalibr-compatible schema"]
    for cid, name in enumerate(order):
        f = fits[name]
        # Kalibr spells the pair as camera_model=pinhole + distortion_model=
        # equidistant|radtan; "pinhole-equi" is the ROS/OpenCV name and its
        # camchain reader rejects it, so translate on the way out.
        # The unified model is the exception: Kalibr wants camera_model=omni with
        # xi first in intrinsics, which is also how the factory yaml packs it.
        omni = f["model"] == "omni-radtan"
        if omni:
            cam_model = "omni"
            intr = [float(np.asarray(f["D"]).ravel()[0]),
                    f["K"][0, 0], f["K"][1, 1], f["K"][0, 2], f["K"][1, 2]]
            dist_name = "radtan"
            dcoef = list(np.asarray(f["D"]).ravel()[1:5])
        else:
            cam_model = "pinhole" if f["model"].startswith("pinhole") else f["model"]
            dist_name = "equidistant" if f["dist"] == "equi" else "radtan"
            intr = [f["K"][0, 0], f["K"][1, 1], f["K"][0, 2], f["K"][1, 2]]
            dcoef = list(np.asarray(f["D"]).ravel())
        lines.append(f"cam{cid}:")
        lines.append(f"  camera_model: {cam_model}")
        lines.append(f"  intrinsics: {vec_row(intr)}")
        lines.append(f"  distortion_model: {dist_name}")
        lines.append(f"  distortion_coeffs: {vec_row(dcoef)}")
        lines.append(f"  resolution: [{f['size'][0]}, {f['size'][1]}]")
        lines.append(f"  rostopic: /cam{cid}/image_raw")
        ro = f.get("readout") or {}
        if ro.get("status") in ("ok", "weak", "fixed"):
            # Kalibr reads these two fields for rolling-shutter runs; writing them
            # costs nothing and saves the next consumer from guessing 0.0 (which is
            # what the factory yaml claims for these sensors)
            lines.append("  rolling_shutter_type: line")
            lines.append(f"  rolling_shutter_readout: {ro['readout_s']:.6f}")
        if cid == 0:
            lines.append("  T_cn_cnm1:")
            lines.append(mat_block(np.eye(4)))
        else:
            lines.append("  T_cn_cnm1:")
            lines.append(mat_block(chain[name]))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_imu_intrinsics(path, intr, session):
    """One canonical IMU input, with raw-bias conventions and observability."""
    import yaml
    acc = intr.get("accel_scale_misalignment") or {}
    data = {"schema_version": 2, "session": session,
            "gravity_reference_m_s2": intr.get("gravity_reference_m_s2"),
            "rate_hz": intr.get("rate_hz"), "static": intr.get("static"),
            "gyroscope": {"bias_rad_s": intr.get("gyro_bias"),
                          "bias_spread_rad_s": intr.get("gyro_bias_spread_rad_s"),
                          "convention": "omega_true = raw - bias_rad_s",
                          "scale_status": "not_observable_from_static"},
            "accelerometer": {"bias_m_s2": intr.get("accel_bias"), "scale": acc.get("scale"),
                              "correction_matrix": acc.get("M"), "status": acc.get("status"),
                              "convention": "a_true = correction_matrix @ (raw - bias_m_s2)",
                              "gravity_rms_m_s2": acc.get("gravity_rms_m_s2"),
                              "skew_observable": acc.get("skew_observable", False),
                              "design_rank": acc.get("design_rank")},
            "allan": intr.get("allan"), "camera_imu": {"status": "deferred_to_server"}}
    plain = json.loads(json.dumps(data, default=lambda x: np.asarray(x).tolist()))
    path.write_text(yaml.safe_dump(plain, sort_keys=False, allow_unicode=True), encoding="utf-8")


def _check_yaml(path):
    """Parse the camchain back and check the matrices have the right shape.

    The writer used to emit 'T_cn_cnm1:' followed by bare '[0, 1, 0, 0]' rows,
    which no YAML parser accepts -- the file looked right in a terminal and every
    downstream reader rejected it. Verifying the artefact that actually matters
    (the file on disk) is cheaper than trusting the template.
    """
    try:
        import yaml
    except ImportError:
        return ""
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001 - any parser error is fatal here
        return f"not valid YAML: {exc}"
    if not isinstance(data, dict):
        return "top level is not a mapping"
    bad = []
    for key, blk in data.items():
        if not isinstance(blk, dict):
            continue
        for field in ("T_cn_cnm1", "T_cam_imu"):
            T = blk.get(field)
            if T is None:
                continue
            try:
                ok = len(T) == 4 and all(len(r) == 4 for r in T)
            except TypeError:
                ok = False
            if not ok:
                bad.append(f"{key}.{field} is not 4x4")
    for key in ("cam0",):
        if key not in data:
            bad.append("cam0 missing")
    return "; ".join(bad)


def to_jsonable(o):
    if isinstance(o, dict):
        return {k: to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return np.round(o, 8).tolist()
    if isinstance(o, (np.floating, np.integer)):
        return float(o)
    return o


# ----------------------------------------------------------------------- main


def _fmt(v, unit="", digits=3, scale=1.0):
    if v is None:
        return "<span class='bad'>n/a</span>"
    try:
        f = float(v) * scale
    except (TypeError, ValueError):
        return str(v)
    if not np.isfinite(f):
        return "<span class='bad'>n/a</span>"
    return f"{f:.{digits}f}{unit}"


def _imu_summary_card(rep: dict) -> str:
    """The IMU and clock half of the calibration, as one card above the images.

    The camera cards answer "is the lens straight"; this one answers "can the
    gyro and the clock be trusted", which is where a VIO run usually dies. Every
    number here is either measured or explicitly marked n/a -- a page that says
    n/a is more useful than one that prints plausible zeros.
    """
    if not rep:
        return ""
    intr = rep.get("imu_intrinsics") or {}
    times = rep.get("time_offsets_cam") or {}
    ref = rep.get("ref_camera") or "-"
    if not intr and not times:
        return ""

    def row(k, v, note=""):
        return (f"<tr><th>{k}</th><td>{v}</td>"
                + (f"<td class='note'>{note}</td>" if note else "<td></td>")
                + "</tr>")

    # --- IMU intrinsics -----------------------------------------------------
    intr_rows = []
    if intr:
        rate = intr.get("rate_hz") or {}
        st = intr.get("static") or {}
        intr_rows.append(row("stream",
                             f"{rate.get('gyro', float('nan')):.0f} Hz gyro, "
                             f"{rate.get('accel', float('nan')):.0f} Hz accel"
                             if rate else "n/a",
                             f"{_fmt(intr.get('duration_s'), ' s', 1)} of data"))
        intr_rows.append(row("still windows",
                             f"{st.get('windows', 0)} &times; "
                             f"{_fmt(st.get('seconds'), ' s', 1)}",
                             "bias needs >= 5 s, noise needs >= 60 s"))
        gb = intr.get("gyro_bias")
        intr_rows.append(row("gyro bias",
                             " / ".join(_fmt(v, " &deg;/s", 3, 57.2958) for v in gb)
                             if gb else "<span class='bad'>n/a</span>",
                             "no still segment &mdash; not measured" if gb is None else
                             f"spread {_fmt(intr.get('gyro_bias_spread_rad_s'), ' &deg;/s', 3, 57.2958)}"))
        ab = intr.get("accel_bias")
        sc = intr.get("accel_scale_misalignment") or {}
        intr_rows.append(row("accel bias",
                             " / ".join(_fmt(v, " m/s&sup2;", 3) for v in ab)
                             if ab else "<span class='bad'>n/a</span>",
                             "multi-position ellipsoid fit"))
        if sc.get("status") == "ok":
            diag = np.asarray(sc["M"]).diagonal()
            skew = sc.get("misalignment_deg") or []
            intr_rows.append(row("accel scale",
                                 " / ".join(_fmt(v, "", 4) for v in diag),
                                 ("axis skew " + " / ".join(_fmt(v, "&deg;", 2)
                                                            for v in skew))
                                 if len(skew) else "from |M a + b| = g"))
            intr_rows.append(row("gravity", _fmt(intr.get("gravity_mean_m_s2"),
                                                 " m/s&sup2;", 4),
                                 "9.8066 is nominal"))
        else:
            why = ("only %d distinct still orientation(s), 6 faces needed"
                   % sc.get("orientations", 0)
                   if sc.get("status") == "insufficient_orientations"
                   else sc.get("status", "not solved"))
            intr_rows.append(row("accel scale",
                                 "<span class='bad'>n/a</span>", why))
        al = intr.get("allan") or {}
        conf = al.get("confidence", "measured")
        for key, label, unit in (("gyro", "gyro noise N", " &deg;/s/&radic;Hz"),
                                 ("accel", "accel noise N", " m/s&sup2;/&radic;Hz")):
            a = (al.get(key) or {})
            scale = 57.2958 if key == "gyro" else 1.0
            vals = [a.get("noise_density"), a.get("random_walk")]
            note = ("Allan deviation, straight-line fits" if conf == "measured"
                    else "<span class='bad'>upper bound</span> &mdash; no static "
                         "segment, so this is motion, not sensor noise")
            intr_rows.append(row(label,
                                 "<br>".join(["N " + _fmt(vals[0], unit, 3, scale),
                                               "K " + _fmt(vals[1],
                                                           " (unit/&radic;s)" if key == "accel"
                                                           else " &deg;/s&sup2;/&radic;s",
                                                           3, scale)]),
                                 note))
        mag = intr.get("mag") or {}
        if mag.get("status") == "ok":
            intr_rows.append(row("magnetometer",
                                 " / ".join(_fmt(v, " &mu;T", 1)
                                            for v in mag.get("hard_iron_uT", [])),
                                 f"soft iron scale "
                                 f"{_fmt(mag.get('soft_iron_ratio'), '', 3)}"))
    intr_block = (f"""<div><h3>IMU intrinsics</h3><table class="kv">
      {''.join(intr_rows)}</table></div>""" if intr_rows else "")

    ci_block = "<div><h3>camera &harr; IMU</h3><p>Pose and time offset are solved by the cloud stage.</p></div>"

    # --- clocks ------------------------------------------------------------
    t_rows = []
    for n, o in times.items():
        off = o.get("offset_s")
        if o.get("undetermined"):
            t_rows.append(row(n, "<span class='bad'>unknown</span>",
                              o.get("note") or
                              "no overlap with the reference inside the search "
                              "range &middot; frames matched by raw timestamps"))
            continue
        if o.get("same_clock"):
            t_rows.append(row(n, "<span class='ok'>same clock</span>",
                              "this stream logged only "
                              f"{_fmt(o.get('coverage_s'), ' s', 1)} of the take "
                              "&middot; fewer co-observed frames"))
            continue
        err = o.get("uncertainty_s")
        frame = o.get("frame_s")
        tol = o.get("tolerance_s")
        # three distinct verdicts, and they must not be blurred: the shift was
        # applied (a real clock difference), the offset sits inside the estimator's
        # own resolution (so "same clock" is the honest reading), or the take
        # cannot pin the offset at all
        if o.get("resolvable") is False:
            verdict = ("<span class='bad'>not resolvable</span> &mdash; the score "
                       "plateau is wider than a few frames; frames matched by raw "
                       "timestamps")
        elif o.get("applied"):
            verdict = ("<span class='badbadge'>applied</span> &middot; this csv's "
                       "timestamps are wrong by that much")
        else:
            verdict = ("same clock &middot; |offset| &lt; 2&sigma; "
                       f"({(tol or 0) * 1000:.0f} ms)"
                       + (f" &middot; {frame * 1000:.0f} ms frames"
                          if frame else ""))
        t_rows.append(row(n,
                          _fmt(off, " ms", 1, 1000)
                          + ("" if err is None
                             else f" <span class='note'>&plusmn;{err * 1000:.0f}</span>"),
                          verdict + ("" if not o.get("signal_note")
                                     else f" &middot; {o['signal_note']}")))
    if t_rows:
        t_rows.insert(0, row(f"reference", ref, "every camera but this one is "
                                                 "measured against it"))
    t_block = (f"""<div><h3>camera clocks</h3><table class="kv">
      {''.join(t_rows)}</table></div>""" if t_rows else "")

    if not (intr_block or ci_block or t_block):
        return ""
    # --- the four dimensions, one line each -------------------------------
    dim_rows = []
    q = rep.get("qualification") or {}
    if q:
        npass = sum(1 for v in q.values() if v["verdict"] == "PASS")
        worst = max(q.items(), key=lambda kv: kv[1]["rms_deg"])
        dim_rows.append(row("1 distortion", f"{npass}/{len(q)} PASS",
                            f"worst: {worst[0]} {worst[1]['rms_deg']:.3f}&deg; "
                            f"({worst[1]['verdict']}) &middot; "
                            f"rim {worst[1]['limits']['rim_deg']:.0f}&deg; required"))
    att = rep.get("imu_attitude") or {}
    if att and not att.get("error"):
        tinfo = att.get("tilt_deg") or {}
        bias = att.get("gyro_bias_rad_s") or [0]
        dim_rows.append(row("2 IMU attitude",
                            ("PASS" if att.get("ok") else
                             "<span class='bad'>FAIL</span>")
                            + f" &middot; {tinfo.get('up_axis', '?')} is up",
                            f"|a| {att.get('gravity_norm_m_s2') or 0:.3f} m/s&sup2; "
                            f"&middot; bias {max(abs(v) for v in bias) * 1000:.3f} mrad/s "
                            f"&middot; vs pose "
                            f"{_fmt((att.get('consistency_vs_pose') or {}).get('p95_deg'), '&deg;', 1)}"))
    tbl = rep.get("extrinsics_table") or {}
    if tbl:
        rows = tbl.get("rows") or []
        got = sum(1 for r in rows if r["status"] in ("measured", "origin"))
        imu_txt = "camera-IMU deferred to cloud"
        dim_rows.append(row("3 extrinsics", f"{got}/{len(rows)} to {tbl.get('origin')}",
                            (f"complete, {imu_txt}" if tbl.get("complete")
                             else "missing: " + ", ".join(tbl.get("missing") or [])
                                  + f" &middot; {imu_txt}")))
    ft = rep.get("frame_times") or {}
    if ft.get("streams"):
        v = ft.get("verdict") or {}
        dim_rows.append(row("4 per-frame time",
                            ("PASS" if v.get("ok") else "<span class='bad'>FAIL</span>"),
                            f"{len(ft['streams'])} streams &middot; worst "
                            f"frame-to-IMU gap "
                            f"{v.get('worst_imu_gap_ms') or 0:.2f} ms &middot; clock "
                            f"{'UTC' if (ft.get('clock') or {}).get('absolute_available') else 'device-relative'}"))
    dim_block = (f"""<div><h3>the four dimensions</h3><table class="kv">
      {''.join(dim_rows)}</table></div>""" if dim_rows else "")
    return f"""
    <section class="imu">
      <h2>IMU &amp; time <span class="meta">the half of the calibration the
      pictures cannot show</span></h2>
      <div class="cols">{dim_block}{t_block}</div>
      <div class="cols">{intr_block}{ci_block}</div>
    </section>"""


def _write_preview_page(prev: Path, names, fits, scales=None, metrics=None,
                        boards=None, summary=None) -> Path | None:
    """One self-contained HTML page holding every raw/undistorted pair.

    The pictures are inlined as base64 on purpose: a relative <img src> works
    when the folder is opened from Explorer but breaks the moment the page is
    served through the single-file /api/mvis/file endpoint, and a calibration
    result nobody can look at is a calibration result nobody trusts.

    Order matters. The hero of each card is the line test (the same grid drawn
    straight on the rectified half and projected back through the lens on the
    raw half), because a plain raw/undistorted pair is easy to read as "nothing
    happened": at the camera's own focal the rectified frame is a cropped,
    magnified view of the same scene. The wide render below it shows the rim the
    crop hides, and the bow figure turns the argument into pixels.
    """
    def embed(path: Path, max_w: int = 620) -> str:
        img = up.imread_any(path)
        if img is None:
            return ""
        h, w = img.shape[:2]
        if w > max_w:
            img = cv2.resize(img, (max_w, int(round(h * max_w / w))),
                             interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        return base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""

    scales = scales or {}
    metrics = metrics or {}
    boards = boards or {}
    cards = []
    for n in names:
        raw_b64 = embed(prev / f"{n}_raw.jpg")
        und_b64 = embed(prev / f"{n}_undistorted.jpg")
        wide_b64 = embed(prev / f"{n}_wide.jpg")
        cmp_b64 = embed(prev / f"{n}_compare.jpg", max_w=1400)
        board_b64 = embed(prev / f"{n}_board.jpg", max_w=940)
        if not und_b64:
            continue
        f = fits[n]
        src = f.get("intr_source") or ""
        meta = (f"{f['model']} &middot; rms {f['rms']:.2f} px &middot; "
                f"fx {f['K'][0][0]:.1f}"
                + (f" &middot; {src}" if src else "")
                + (f" &middot; board reached {f['coverage_frac']:.0%} of the "
                   f"frame ({f['coverage_deg']:.0f}&deg;)"
                   if f.get("coverage_frac") is not None else "")
                + (f" &middot; fov_scale {scales[n]:.2f}" if n in scales else ""))
        m = metrics.get(n)
        bow = ""
        if m:
            bow = (f"<p class='bow'><b>board bow</b> "
                   f"<span class='bad'>{100 * m['raw']['bow_frac']:.2f}%</span> &rarr; "
                   f"<span class='good'>{100 * m['undistorted']['bow_frac']:.2f}%</span>"
                   f"<span class='meta'> of the board's own size "
                   f"({m['raw']['mean_px']:.1f} px of "
                   f"{m['raw']['span_px']:.0f} px &rarr; "
                   f"{m['undistorted']['mean_px']:.1f} px of "
                   f"{m['undistorted']['span_px']:.0f} px); planar-target "
                   f"homography residual, {m['undistorted']['tags']} tags, "
                   f"pose-free. Raw and rectified pixels are different sizes, which "
                   f"is why the percentage is the number to read.</span></p>")
        if wide_b64:
            pair = (f"""<div class="pair">
        <figure><img src="data:image/jpeg;base64,{raw_b64}" alt="{n} raw">
          <figcaption>raw: the lens compresses the rim</figcaption></figure>
        <figure><img src="data:image/jpeg;base64,{wide_b64}" alt="{n} rectified wide">
          <figcaption>same field, rectified: the rim the narrow crop throws away</figcaption></figure>
      </div>""")
            narrow_fig = (f"""<figure class="narrow"><img src="data:image/jpeg;base64,{und_b64}" alt="{n} rectified">
        <figcaption>rectified at the camera's own focal &mdash; the frame a detector
        or estimator actually gets. Cropping the rim is a pinhole limit, not a lost
        calibration.</figcaption></figure>""")
        else:
            # this lens' field already fits the canvas: one rectified frame says it
            pair = (f"""<div class="pair">
        <figure><img src="data:image/jpeg;base64,{raw_b64}" alt="{n} raw">
          <figcaption>raw</figcaption></figure>
        <figure><img src="data:image/jpeg;base64,{und_b64}" alt="{n} rectified">
          <figcaption>rectified at the camera's focal &mdash; for this lens the whole
          field already fits, so this is also the wide view</figcaption></figure>
      </div>""")
            narrow_fig = ""
        b = boards.get(n)
        plane = ""
        if b and board_b64:
            plane = (f"""<div class="plane">
        <figure><img src="data:image/jpeg;base64,{board_b64}" alt="{n} board square-on">
          <figcaption>the board plane, rebuilt square-on from the raw frame (ideal
          grid in yellow). Its top and bottom borders are <b>parallel</b> and every
          cell is equal &mdash; and any error left in the model would bow the
          printed edges here, so this is also the strictest test in the set.</figcaption></figure>
        <div>
          <p><b>why the rectified frame is a trapezoid, and must be.</b> The board
          sits <b>{b['tilt_deg']:.1f}&deg;</b> off square to the sensor, so one edge
          is {b['depth_ratio']:.2f}&times; further away than the other. A pinhole
          keeps that pose, so the array's borders converge by
          <b>{b['top_bottom_measured']:.2f}&times;</b> in the rectified frame; the
          same pose, computed from the tags alone, predicts
          <b>{b['top_bottom_predicted']:.2f}&times;</b> &mdash; the two agree to
          {b['corner_px']:.0f} px across the whole board. Forcing those borders
          parallel inside a pinhole frame would bend the seat, the table and the
          wall instead. That is why the parallel-borders question is answered on
          the plane, above, not in the frame.</p>
          <ul>
            <li>all {b['tags']} tags on one homography &mdash; mean
                {b['homography_px']['mean']:.1f} px, max
                {b['homography_px']['max']:.1f} px (leftover distortion would blow
                this up);</li>
            <li>pose solved in this camera's own model to
                {b['pose_rms_px']:.1f} px rms, board reaching
                {b['incidence_deg']:.0f}&deg; off axis;</li>
            <li>K<sup>-1</sup>H of a <i>square</i> target orthogonal to
                {b['orthogonality']:.4f} and equal length to
                {b['axis_ratio']:.4f} &mdash; a pose-free check that only the true
                fx, fy, cx, cy pass.</li>
          </ul>
        </div>
      </div>""")
        hero = (f"""<figure><img src="data:image/jpeg;base64,{cmp_b64}" alt="{n} line test">
        <figcaption><b>line test</b> &mdash; right: grid drawn straight on the
        rectified frame. left: the identical grid projected back through the lens.
        Every line that bows on the left is straight on the right.</figcaption>
      </figure>""" if cmp_b64 else "")
        cards.append(f"""
    <section>
      <h2>{n} <span class="meta">{meta}</span></h2>
      {plane}
      {bow}
      {hero}
      {pair}
      {narrow_fig}
    </section>""")
    if not cards:
        return None
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>undistort check</title>
<style>
  body {{ font: 14px/1.5 "Segoe UI", system-ui, sans-serif; margin: 24px;
         background: #f6f7f9; color: #16202c; }}
  h1 {{ font-size: 20px; margin: 0 0 4px; }}
  .hint {{ color: #5b6878; margin: 0 0 20px; max-width: 980px; }}
  section {{ background: #fff; border: 1px solid #e2e6ec; border-radius: 10px;
            padding: 14px 16px 6px; margin-bottom: 18px; }}
  h2 {{ font-size: 15px; margin: 0 0 6px; }}
  .meta {{ font-weight: 400; color: #5b6878; font-size: 12px; margin-left: 8px; }}
  .bow {{ margin: 0 0 10px; }}
  .good {{ background: #e7f6ec; color: #14663a; border-radius: 4px;
           padding: 1px 6px; font-weight: 600; }}
  .bad {{ color: #a3222a; }}
  figure {{ margin: 0 0 8px; }}
  figure img {{ width: 100%; height: auto; border-radius: 6px; background: #000;
                display: block; }}
  .pair {{ display: flex; gap: 14px; flex-wrap: wrap; }}
  .pair figure {{ flex: 1 1 380px; margin-bottom: 4px; }}
  .narrow {{ max-width: 620px; }}
  .plane {{ display: flex; gap: 18px; align-items: flex-start; flex-wrap: wrap;
           margin: 4px 0 14px; }}
  .plane figure {{ flex: 1 1 440px; max-width: 620px; margin: 0; }}
  .plane div {{ flex: 1 1 320px; font-size: 13px; }}
  .plane ul {{ margin: 6px 0 0 18px; padding: 0; }}
  .plane p {{ margin: 0; }}
  figcaption {{ color: #5b6878; font-size: 12px; padding: 6px 0 8px; }}
  .cols {{ display: flex; gap: 22px; flex-wrap: wrap; }}
  .cols > div {{ flex: 1 1 320px; min-width: 300px; }}
  .cols h3 {{ font-size: 12px; text-transform: uppercase; letter-spacing: .06em;
             color: #5b6878; margin: 2px 0 6px; }}
  table.kv {{ border-collapse: collapse; width: 100%; font-size: 12.5px; }}
  table.kv th {{ text-align: left; font-weight: 500; color: #3c4a5a;
                padding: 3px 10px 3px 0; white-space: nowrap; vertical-align: top; }}
  table.kv td {{ padding: 3px 10px 3px 0; font-variant-numeric: tabular-nums;
                vertical-align: top; }}
  table.kv td.note {{ color: #5b6878; font-size: 11.5px; }}
  .ok {{ background: #e7f6ec; color: #14663a; border-radius: 4px;
        padding: 1px 6px; font-weight: 600; }}
  .badbadge {{ background: #fdecec; color: #a3222a; border-radius: 4px;
              padding: 1px 6px; font-weight: 600; }}
</style></head>
<body>
  <h1>Undistortion check</h1>
  <p class="hint">Each card answers one question: did the lens actually get
  straightened? Three views, in the order they settle the argument.
  <b>First, the board plane rebuilt square-on</b> &mdash; here its borders <i>are</i>
  parallel and every cell is equal, because the pose is undone as well; leftover
  distortion would still bow the printed edges, so this is the strictest test.
  <b>Then the line test</b> &mdash; the same grid straight on the right half and
  bowed exactly as the lens bends it on the left. <b>Then the raw / wide pair</b>,
  which shows the rim the narrow crop throws away. The bow figure is the same
  statement in pixels: the planar target's corners must fall on one projective
  grid once the distortion is gone.</p>
{_imu_summary_card(summary or {})}
{''.join(cards)}
</body></html>
"""
    p = prev / "index.html"
    p.write_text(page, encoding="utf-8")
    return p


# ---------------------------------------------------------------------------
# qualification: is each distortion model actually good enough, not just fitted


# Resolution-dependent because "0.5 px" means different things on a 640x480
# sensor and on a 1360x1360 one: the limit is 0.12 % of the image diagonal, with
# a 0.8 px floor for the small sensors.
# The deciding number is angular, not pixel: 3.5 px on a 2016x1512 sensor
# (fx 951) is 0.21 deg, while 1.4 px on 640x480 (fx 239) is 0.34 deg -- the
# smaller sensor is the worse calibration even though its rms looks better.
RMS_LIMIT_DEG, P95_LIMIT_DEG = 0.30, 0.60
RMS_FRACTION_OF_DIAGONAL = 0.0012   # reported as a pixel sanity check only
P95_OVER_RMS = 2.0
RIM_NEED_DEG = {"pinhole-equi": 25.0, "pinhole-radtan": 10.0}
COVERAGE_NEED_FRAC = 0.30
FACTORY_WARN_PCT, FACTORY_FAIL_PCT = 3.0, 10.0

# "left fisheye" is the phrase the rig is specified with, but two cameras can
# claim it: rgb_left_camera is the RGB left fisheye (1360x1360, equidistant) and
# mono_left_camera1 is the greyscale side-left fisheye (640x480, equidistant).
# rgb_left wins by default because it is the vision camera; the aliases make the
# other choice a flag away instead of a code change.
ORIGIN_ALIASES = {
    "left-fisheye": ("rgb_left_camera", "mono_left_camera1"),
    "fisheye-left": ("rgb_left_camera", "mono_left_camera1"),
    "左鱼眼": ("rgb_left_camera", "mono_left_camera1"),
    "rgb-left": ("rgb_left_camera",),
    "mono-left1": ("mono_left_camera1",),
    "mono-left-fisheye": ("mono_left_camera1",),
    "side-left": ("mono_left_camera1",),
    "front-left": ("mono_left_camera2",),
}


def resolve_origin(name: str | None, order: list[str]) -> tuple[str, str | None]:
    """Pick the origin camera, and say out loud when the request could not be met."""
    if not name:
        for cand in ("rgb_left_camera", "mono_left_camera1"):
            if cand in order:
                return cand, None
        return order[0], None
    key = str(name).strip().lower()
    for cand in ORIGIN_ALIASES.get(key, (str(name).strip(),)):
        if cand in order:
            return cand, (None if cand == str(name).strip() else
                          f"origin '{name}' resolved to {cand}")
    return order[0], (f"origin '{name}' is not in this take ({', '.join(order)}) -- "
                      f"using {order[0]}; every extrinsic below is relative to that")


def qualify_camera(fit: dict) -> dict:
    """Turn the fit numbers into a verdict on the *distortion model*, per lens.

    Three things can each be fine on its own and useless together: a low rms over
    a board that only ever sat in the centre (rim extrapolated), a model that
    fits the centre but disagrees with the factory intrinsics by 20 % (wrong
    focal, right residuals), and a p95 twice the median (a few frames dragging
    the fit). All three are checked, and the words in `reasons` say which failed.
    """
    w, h = fit["size"]
    diag = float(np.hypot(w, h))
    rms = float(fit["rms"])
    p95 = float(np.percentile(fit["per_view"], 95)) if fit.get("per_view") else rms
    fx = float(fit["K"][0][0]) or 1.0
    rms_deg = float(np.degrees(rms / fx))
    p95_deg = float(np.degrees(p95 / fx))
    rms_limit = max(0.8, RMS_FRACTION_OF_DIAGONAL * diag)     # pixel sanity only
    rim = fit.get("rim_deg")
    frac = fit.get("coverage_frac")
    fx_delta = None
    if fit.get("factory"):
        fx0 = fit["factory"]["K"][0][0]
        fx_delta = (fit["K"][0][0] - fx0) / fx0 * 100 if fx0 else None
    need_rim = RIM_NEED_DEG.get(fit["model"], 15.0)

    fails, warns = [], []
    if rms_deg > RMS_LIMIT_DEG:
        fails.append(f"rms {rms_deg:.3f} deg > {RMS_LIMIT_DEG:.2f} deg "
                     f"({rms:.2f} px at fx {fx:.0f})")
    if p95_deg > P95_LIMIT_DEG:
        fails.append(f"p95 {p95_deg:.3f} deg > {P95_LIMIT_DEG:.2f} deg")
    if fx_delta is not None and abs(fx_delta) > FACTORY_FAIL_PCT:
        fails.append(f"fx {fx_delta:+.1f}% vs factory (limit {FACTORY_FAIL_PCT:.0f}%)")
    elif fx_delta is not None and abs(fx_delta) > FACTORY_WARN_PCT:
        warns.append(f"fx {fx_delta:+.1f}% vs factory")
    if rim is not None and rim < need_rim:
        warns.append(f"board seen out to {rim:.0f} deg of incidence (want {need_rim:.0f}); "
                     f"the frame rim is extrapolated")
    if frac is not None and frac < COVERAGE_NEED_FRAC:
        warns.append(f"board covered {frac:.0%} of the frame radius; include frames "
                     f"with the board near the edge")
    verdict = "FAIL" if fails else ("WARN" if warns else "PASS")
    return {
        "verdict": verdict,
        "model": fit["model"],
        "rms_px": rms, "p95_px": p95,
        "rms_deg": rms_deg, "p95_deg": p95_deg,
        "fx": fx,
        "limits": {"rms_deg": RMS_LIMIT_DEG, "p95_deg": P95_LIMIT_DEG,
                   "rms_px_sanity": rms_limit,
                   "rim_deg": need_rim, "coverage_frac": COVERAGE_NEED_FRAC,
                   "factory_pct": FACTORY_FAIL_PCT},
        "rim_deg": rim, "coverage_deg": fit.get("coverage_deg"),
        "coverage_frac": frac,
        "fx_delta_vs_factory_pct": fx_delta,
        "reasons": fails + warns,
    }


def extrinsic_table(order, ref, fits, ext, skipped) -> dict:
    """Where every sensor sits relative to the origin camera, in mm and degrees.

    `ext[n]` maps origin-camera points into camera n (p_n = R p_ref + t), so the
    row for camera n is its *pose in the origin frame*: position -R^T t, rotation
    R^T. Camera-IMU geometry is deferred to the cloud stage.
    """
    rows = []
    for n in order:
        base = {"channel": n, "model": fits[n]["model"] if n in fits else None,
                "resolution": list(fits[n]["size"]) if n in fits else None}
        if n == ref:
            rows.append({**base, "role": "origin", "status": "origin",
                         "position_mm": [0.0, 0.0, 0.0], "distance_mm": 0.0,
                         "rotation_deg": 0.0, "n_pairs": None,
                         "T_origin_cam": np.eye(4).tolist()})
            continue
        if n not in ext or ext[n].get("R") is None:
            rows.append({**base, "role": "camera", "status": "not_in_graph",
                         "note": skipped.get(n) or "no co-observation with the origin",
                         "position_mm": None, "distance_mm": None,
                         "rotation_deg": None, "n_pairs": 0})
            continue
        M = np.eye(4)
        M[:3, :3] = np.asarray(ext[n]["R"])
        M[:3, 3] = np.asarray(ext[n]["t"])
        T = np.linalg.inv(M)                      # pose of camera n in origin frame
        rows.append({**base, "role": "camera", "status": "measured",
                     "position_mm": (T[:3, 3] * 1000).tolist(),
                     "distance_mm": float(np.linalg.norm(T[:3, 3]) * 1000),
                     "rotation_deg": rot_angle_deg(T[:3, :3]),
                     "n_pairs": ext[n]["n_pairs"],
                     "source": ext[n].get("source"),
                     "path": ext[n].get("path"),
                     "T_origin_cam": T.tolist()})
    missing = [r["channel"] for r in rows if r["status"] == "not_in_graph"]
    return {"origin": ref, "units": {"translation": "mm", "rotation": "deg"},
            "rows": rows, "camera_imu_status": "deferred_to_server", "missing": missing,
            "complete": not missing}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--session", required=True, help="capture session directory")
    ap.add_argument("--out", default="Calibration_results/calib_win", help="output directory")
    ap.add_argument("--fps", type=float, default=15.0,
                    help="sample rate; each third (start/middle/end) is scanned (default 15)")
    # 30 is what the validated runs used. More views improve rim coverage, but
    # two things bite on this rig: cv2.fisheye.calibrate diverges on 184 views of
    # a 2716x2716 sensor (rms 8e4 px, rejected by the PnP probe), and the radtan
    # BA over 140 views takes ~20 minutes per camera. Raise it deliberately.
    ap.add_argument("--max-frames", type=int, default=0,
                    help="maximum sampled frames; 0 scans the whole take and keeps adding candidates")
    ap.add_argument("--select-views", type=int, default=100, metavar="N",
                    help="fit the intrinsics on the N best views per camera "
                         "instead of every frame that saw the board: sharpest, "
                         "largest, and most spread over board orientation and "
                         "distance (default 60; 0 = use all)")
    ap.add_argument("--target-views", type=int, default=100,
                    help="stop detection after this many qualified views (0 = scan all)")
    ap.add_argument("--min-points", type=int, default=64,
                    help="minimum detected board points (more than 15 tags x 4 corners)")
    ap.add_argument("--tag-size", type=float, default=0.088,
                    help="AprilTag edge length in metres (measure with calipers!)")
    ap.add_argument("--tag-cols", type=int, default=6)
    ap.add_argument("--tag-rows", type=int, default=6)
    ap.add_argument("--tag-spacing", type=float, default=0.3,
                    help="gap / tag edge ratio; image estimate is diagnostic "
                         "and never overrides the supplied dimensions")
    ap.add_argument("--tag-border-bits", type=int, choices=(1, 2), default=2,
                    help="black border width in code cells (this Kalibr AprilGrid: 2)")
    ap.add_argument("--tag-family", default='t36h11')
    ap.add_argument("--flip-x", action="store_true",
                    help="force mirrored tag numbering (auto-detected otherwise)")
    ap.add_argument("--window", type=float, nargs=2, metavar=("FROM", "TO"),
                    help="use only this time slice, seconds")
    ap.add_argument("--models", nargs="*",
                    help="override model list, same order as channels "
                         "(pinhole-equi | pinhole-radtan)")
    ap.add_argument("--order", nargs="*", help="override the channel order")
    ap.add_argument("--only", nargs="*", metavar="CHANNEL",
                    help="calibrate ONLY these channels (the session's own stream "
                         "names, e.g. rgb_left_camera rgb_right_camera). Cameras "
                         "the take happens to contain but that are not listed are "
                         "ignored, so a rig that never recorded the mono channels "
                         "can still be calibrated. The reference camera defaults to "
                         "the first selected channel when the usual default is "
                         "absent")
    ap.add_argument("--free-distortion", action="store_true",
                    help="fit the fisheye distortion terms instead of pinning them "
                         "to the factory values. The default pins them on purpose: a "
                         "board that covers the middle of a 190 deg lens constrains "
                         "k1/k2 poorly, and a free fit wanders outside the observed "
                         "cone. Pass this when the *distortion* is what you want to "
                         "re-measure and compare against the factory -- a pinned fit "
                         "cannot answer that question, because the coefficients are "
                         "the prior")
    ap.add_argument("--ref", "--origin", dest="ref", default=None,
                    help="origin camera, i.e. the frame every extrinsic is "
                         "expressed in (default: rgb_left_camera, the left fisheye; "
                         "aliases: left-fisheye, mono-left1, side-left, front-left)")
    ap.add_argument("--readout-ms", type=float, default=None,
                    help="rolling-shutter readout time in ms. Omitted: measured "
                         "per camera from the board skew (falls back to 'not "
                         "observable' when the take barely rotates). Given: used "
                         "as-is for every camera and written to the camchain")
    ap.add_argument("--reuse-imu-report", default=None,
                    help="reuse unchanged schema-2 IMU measurements from a local report")
    ap.add_argument('--sampling-scope', choices=('bundle','group'), default='bundle')
    ap.add_argument('--historical-recompute', action='store_true',
                    help='compute legacy data but retain failed qualification; never claim these recordings passed')
    ap.add_argument('--reuse-observations',action='store_true',help='reuse this output directory own frozen detections for a solver-only retry')
    ap.add_argument("--imu-session", default=None,
                    help="session that supplies the IMU intrinsics (six-face "
                         "still take). Omitted: --session is used, which is only "
                         "correct when the same recording has both a board sweep "
                         "and enough rotation")
    ap.add_argument("--rel-session", default=None,
                    help="session that supplies the camera-IMU relative-pose data "
                         "(the rotating take). Omitted: --session is used")
    args = ap.parse_args(argv)
    if args.sampling_scope == 'group':
        print('[sampling] legacy per-group count option replaced by Step1 total-count policy',flush=True)
        args.sampling_scope = 'bundle'

    session = Path(args.session).expanduser()
    if not session.is_dir():
        raise SystemExit(f"session not found: {session}")
    # The three takes measure three different things, and the rig records them
    # separately: camera/ sweeps the board, imu/ holds six still faces,
    # Relative_pose/ rotates the rig. Feeding one take to all three stages is how
    # T_cam_imu ended up solved from a board sweep that barely turns (580 deg over
    # 88 s at 3 deg/s), which fails the |omega| correlation gate every time.
    # These two overrides keep each stage on the take it was recorded for.
    imu_session = Path(args.imu_session).expanduser() if args.imu_session else session
    rel_session = Path(args.rel_session).expanduser() if args.rel_session else session
    for label, s in (("imu", imu_session), ("relative", rel_session)):
        if not s.is_dir():
            raise SystemExit(f"{label} session not found: {s}")
    if imu_session != session:
        print(f"  [split] IMU intrinsics from {imu_session.name}, "
              f"cameras from {session.name}", file=sys.stderr)
    if rel_session != session:
        print(f"  [split] rotating take {rel_session.name} is used only by the cloud stage", file=sys.stderr)
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    dbg = out / "debug"
    dbg.mkdir(exist_ok=True)

    # channel order: the project default, intersected with what exists
    names = []
    for p in sorted(session.iterdir()):
        if p.is_file() and p.suffix.lower() in (VIDEO_EXTS | IMAGE_EXTS) \
                and not any(h in p.stem.lower() for h in SKIP_HINTS):
            if p.stem not in names:
                names.append(p.stem)
    for d in sorted(p for p in session.iterdir() if p.is_dir()):
        if any(h in d.name.lower() for h in SKIP_HINTS):
            continue
        if any(q.suffix.lower() in (VIDEO_EXTS | IMAGE_EXTS) for q in d.iterdir()):
            if d.name not in names:
                names.append(d.name)
    order = [n for n in (args.order or DEFAULT_ORDER) if n in names]
    order += [n for n in names if n not in order]
    if not order:
        raise SystemExit(f"no camera streams found in {session}")
    if args.only:
        # Narrowing happens here, not at detection time: --only must be able to
        # *remove* work (no decoding of four cameras nobody will look at) but never
        # to add a channel the take does not have. Order is kept as the project
        # default rather than as the CLI wrote it, because the camchain is a chain:
        # its adjacency is what decides whether an extrinsic is bridged or lost.
        want = [str(c).strip() for c in args.only if str(c).strip()]
        keep = [n for n in order if n in want]
        missing = [n for n in want if n not in names]
        if missing:
            print(f"  [only] not present in this take, ignored: {', '.join(missing)} "
                  f"(available: {', '.join(names)})", file=sys.stderr)
        if not keep:
            raise SystemExit(f"[only] none of the requested channels "
                             f"({', '.join(want) or '-'}) exist in {session}; "
                             f"available: {', '.join(names)}")
        order = keep
        print(f"  [only] calibrating {len(order)} of {len(names)} channels: "
              f"{', '.join(order)}", file=sys.stderr)
    ref, ref_note = resolve_origin(args.ref, order)
    if ref_note:
        print(f"  [origin] {ref_note}", file=sys.stderr)

    models = {}
    priors = {}
    factory_path = find_factory(session)
    factory = parse_factory(factory_path) if factory_path else None
    if factory:
        for n in order:
            st = CamStream(session, n)
            key = (st.width, st.height)
            st.release()
            requested = (args.models[order.index(n)] if args.models and order.index(n) < len(args.models) else None)
            owner = {"rgb_left_camera": "rgb0", "rgb_right_camera": "rgb1"}.get(n)
            prior = factory_prior(factory, key, owner=owner, model=requested)
            if prior:
                priors[n] = prior
                models[n] = prior["model"]
    if args.models:
        # an explicit override wins, but the prior still seeds the fit; drop it
        # if the model disagrees, because K/D of one model cannot seed the other
        for n, m in zip(order, args.models):
            models[n] = m
            if n in priors and priors[n]["model"] != m:
                priors.pop(n)

    saved_board = board_config.resolve(session, dict(rows=args.tag_rows, cols=args.tag_cols,
        tag_size=args.tag_size, tag_spacing=args.tag_spacing,
        tag_border_bits=args.tag_border_bits, tag_family=args.tag_family))
    args.tag_rows, args.tag_cols = saved_board['rows'], saved_board['cols']
    args.tag_size, args.tag_spacing = saved_board['tag_size'], saved_board['tag_spacing']
    args.tag_border_bits, args.tag_family = saved_board['tag_border_bits'], saved_board['tag_family']
    print('  [board] saved target: ' + json.dumps(saved_board), flush=True)
    board = AprilGrid(args.tag_rows, args.tag_cols, args.tag_size, args.tag_spacing)
    detector = make_detector(args.tag_border_bits, args.tag_family)
    # Create a reusable original-frame index before detection. All cameras share
    # one origin. Videos without timestamps cannot acquire guessed stage labels.
    segment_index = capture_protocol.index_session(session, out / 'capture_segments')
    streams = {n: CamStream(session, n) for n in order}
    args.assisted_priors = priors

    print("== stage 1: detection ==")
    if args.reuse_observations:
        import gzip
        with gzip.open(out/'step1_observations.json.gz','rt',encoding='utf-8') as f:cams=json.load(f)
        if set(cams)!=set(order):raise ValueError('cached camera channels mismatch')
        for n,c in cams.items():
            if tuple(c['size'])!=(streams[n].width,streams[n].height):raise ValueError('cached resolution mismatch')
            for key in ('objs','imgs'):c[key]=[np.asarray(v,float) for v in c[key]]
            c['energy']=tuple(np.asarray(v,float) for v in c['energy'])
        print('[detect] reusing own output frozen observations for solver retry',flush=True)
    else:
        cams = collect_detections(streams, board, detector, args)
    if segment_index.get('protocol_id'):
        groups = {}
        for name, cam in cams.items():
            grouped = {s['id']: [] for s in streams[name].capture_protocol['segments']}
            for i, entry in enumerate(cam['capture_segments']):
                grouped.setdefault(entry['segment_id'], []).append(i)
            groups[name] = grouped
        (out / 'capture_segments' / 'observation_groups.json').write_text(
            json.dumps({'labels_are': 'planned_instructions',
                        'indices_into': 'step1_observations.json.gz', 'cameras': groups}, indent=2),
            encoding='utf-8')
    for n, st in streams.items():
        st.release()

    # Keep physical measurements authoritative; a pixel ratio is only diagnostic.
    spacing = args.tag_spacing
    est = measure_spacing(cams, args.tag_rows, args.tag_cols)
    mm = 1000.0 * args.tag_size
    n_views = sum(len(c["ids"]) for c in cams.values())
    if est is not None and abs(est - args.tag_spacing) > 0.05:
        print(f"  [board] the images disagree with the spacing you typed: gap = "
              f"{est:.2f} x tag edge, i.e. {est * mm:.1f} mm, against the "
              f"{args.tag_spacing:.2f} x / {args.tag_spacing * mm:.1f} mm you gave "
              f"(median over {n_views} views) -- diagnostic estimate {est:.2f}", file=sys.stderr)
        print(f"  [board] only the RATIO is checkable from the images; the absolute "
              f"scale comes from the tag edge alone ({mm:.1f} mm), so if your "
              f"numbers came off the sheet, measure the printed BLACK square with "
              f"calipers -- a white margin counted into 'tag size' silently scales "
              f"every translation", file=sys.stderr)
        print("  [board] keeping the supplied geometry for local/cloud consistency; "
              "the image estimate is diagnostic only", file=sys.stderr)
    elif est is not None:
        print(f"  [board] tag-spacing {spacing:.2f} ({spacing * mm:.1f} mm) confirmed "
              f"by the images", file=sys.stderr)
    board_args = (args.tag_rows, args.tag_cols, args.tag_size, spacing)

    import gzip
    with gzip.open(out / "step1_observations.json.gz", "wt", encoding="utf-8") as evidence:
        json.dump(to_jsonable(cams), evidence)
    full_cams = {name: dict(cam) for name, cam in cams.items()}
    from sampling_qualification import assess as assess_sampling
    sampling = assess_sampling(cams, args.sampling_scope)
    (out/'sampling_qualification.json').write_text(json.dumps(sampling,indent=2),encoding='utf-8')
    if not sampling['qualified'] and not args.historical_recompute:
        print('[error] sampling unqualified; see sampling_qualification.json',flush=True)
        return 4
    print("== stage 2: intrinsics + extrinsics ==")
    try:
        fits, skipped = fit_intrinsics(cams, order, models, board_args,
                                       force_flip=True if args.flip_x else None,
                                       priors=priors,
                                       max_views=args.select_views,
                                       free_dist=args.free_distortion)
    except RuntimeError as exc:
        # no channel saw the board: say it once, without a traceback, so the web
        # job log shows the actionable sentence instead of a stack
        print(f"[error] {exc}", file=sys.stderr)
        print("[hint] this take contains no usable AprilGrid observation -- record "
              "again with the board ~1/4 of each camera's frame, kept in view while "
              "rotating/translating slowly", file=sys.stderr)
        return 3
    ok_order = [n for n in order if n in fits]
    selected_sampling = assess_sampling(cams, args.sampling_scope)
    sampling['selected_for_intrinsics'] = selected_sampling
    sampling['actual_pose_frames'] = {n:len(fits[n]['poses']) for n in ok_order}
    sampling['qualified'] = sampling['qualified'] and selected_sampling['count_passed'] and len(ok_order)==len(order) and min(sampling['actual_pose_frames'].values(),default=0)>=50
    (out/'sampling_qualification.json').write_text(json.dumps(sampling,indent=2),encoding='utf-8')
    if not sampling['qualified'] and not args.historical_recompute:
        print('[error] selected fitting frames are below sampling requirements',flush=True)
        return 4
    if ref not in fits:
        # the configured reference camera was skipped: fall back to a channel that
        # did calibrate, otherwise every extrinsic would reference a missing frame
        print(f"  [warn] reference camera {ref} was skipped; using {ok_order[0]}",
              file=sys.stderr)
        ref = ok_order[0]
    if len(ok_order) < len(order):
        print(f"  [warn] calibrated {len(ok_order)}/{len(order)} channels; "
              f"skipped: {', '.join(sorted(skipped))}", file=sys.stderr)
    print("== stage 2.5: time calibration (camera <-> camera) ==")
    offsets = calibrate_time_offsets(fits, ok_order, ref,
                                     energy={n: cams.get(n, {}).get("energy")
                                             for n in ok_order})
    shifts = {}
    for n, o in offsets.items():
        off = o["offset_s"]
        # Correct only what the estimator can actually resolve: the threshold is
        # 2 sigma of its own plateau (never below 50 ms). Applying a shift that is
        # smaller than the error bar would make the report claim a clock error
        # that the data cannot distinguish from zero -- on this 10 fps rig the
        # error bar is half a frame, so a 79 ms estimate is not a different clock.
        tol = max(0.05, 2.0 * (o.get("uncertainty_s") or 0.0))
        o["tolerance_s"] = tol
        if abs(off) > tol and not o.get("undetermined"):
            shifts[n] = off
        if o.get("undetermined"):
            print(f"  [time] {n} <- {ref}: offset unknown"
                  + (f" -- {o['note']}" if o.get("note") else
                     " (no overlap, frames matched by raw timestamps)"))
            continue
        if o.get("same_clock"):
            print(f"  [time] {n} <- {ref}: same clock, covers only "
                  f"{o['coverage_s']:.1f} s of the take (no shift)")
        else:
            err = o.get("uncertainty_s")
            err_s = f" +/- {err * 1000:.0f} ms" if err is not None else ""
            verdict = (", applied" if n in shifts else
                       f" < {o['tolerance_s'] * 1000:.0f} ms noise, no shift")
            print(f"  [time] {n} <- {ref}: {off * 1000:+8.1f} ms{err_s} "
                  f"(agree {o['corr']:.3f}{verdict})")
    ext = fit_extrinsics(cams, fits, ok_order, ref, time_shift=shifts)
    import stereo_bundle
    stereo_fit = stereo_bundle.refine(full_cams, fits, ext, ok_order, ref, board_args,
                                      sys.modules[__name__], pose_cams=cams)
    print('  [stereo] ' + json.dumps({k: v for k, v in stereo_fit.items() if k != 'history'}), flush=True)
    if stereo_fit.get('status') != 'accepted':
        (out/'stereo_failure.json').write_text(json.dumps(stereo_fit,indent=2),encoding='utf-8')
        print('[error] joint stereo optimization did not pass validation; no final parameters published',flush=True)
        return 5
    # a camera whose pose could not be tied to the reference frame (directly or
    # through a bridge) has no place in a camchain: writing identity for it would
    # claim it sits exactly on the reference camera
    orphan = [n for n in ok_order if not ext.get(n, {}).get("observable", True)]
    if orphan:
        for n in orphan:
            skipped[n] = ("no co-visible board with the reference camera, directly "
                          "or through a bridge camera")
        ok_order = [n for n in ok_order if n not in orphan]
        print(f"  [warn] dropped from the camchain: {', '.join(orphan)}",
              file=sys.stderr)

    print("== stage 2.6: rolling shutter readout ==")
    for n in ok_order:
        if args.readout_ms is not None:
            # an explicit value wins: some sensors are known from the datasheet
            # and the take may simply not rotate enough to measure it
            fits[n]["readout"] = {"status": "fixed", "readout_s": args.readout_ms * 1e-3,
                                  "readout_ms": float(args.readout_ms),
                                  "note": "set on the command line (--readout-ms)"}
        else:
            fits[n]["readout"] = estimate_readout(fits, cams, n)
        ro = fits[n]["readout"]
        if ro.get("status") in ("ok", "weak", "fixed"):
            print(f"  [readout] {n}: {ro['readout_ms']:.1f} ms"
                  + (f" ({ro.get('note')})" if ro.get("note") else ""))
        else:
            print(f"  [readout] {n}: not measured -- {ro.get('note', ro.get('status'))}")

    print("== stage 3: IMU intrinsics + camera-IMU ==")
    imu_intr = None
    try:
        import calibrate_imu as cim
        # IMU intrinsics come from the six-face still take; the rotating take has
        # no still segments, so reading them from it would find nothing.
        if args.reuse_imu_report:
            imu_intr = json.loads(Path(args.reuse_imu_report).read_text(encoding='utf-8'))['imu_intrinsics']
            if imu_intr.get('schema_version') != 2:
                raise ValueError('cached IMU schema is not 2')
            print('  [imu] reused unchanged step2 measurements', flush=True)
        else:
            imu_intr = cim.run_imu_calibration(imu_session, out / "imu", quiet=False)
    except Exception as exc:  # noqa: BLE001 - a missing IMU must not stop cameras
        print(f"  [imu] intrinsics skipped: {exc}", file=sys.stderr)

    # Local stage owns camera intrinsics/stereo and IMU intrinsics only.
    # Kalibr on the server owns camera-IMU pose and temporal offset.
    chain, T_ref = chain_transforms(fits, ext, ok_order, ref)
    write_camchain(out / "calibration_win.yaml", fits, ok_order, chain)
    if imu_intr:
        write_imu_intrinsics(out / "imu0_intrinsics.yaml", imu_intr, str(imu_session.resolve()))
    print("  [imu] local intrinsics exported; camera-IMU pose deferred to server", flush=True)
    yaml_err = _check_yaml(out / "calibration_win.yaml")
    if yaml_err:
        print(f"  [error] calibration_win.yaml: {yaml_err}", file=sys.stderr)

    # ---- dimension 4: the per-frame time axis, as a product ---------------
    # Every downstream join (camera<->camera, camera<->IMU, camera<->depth) has to
    # be made on time, not on frame index. frame_times builds that table once from
    # the csv sidecars and the capture's own clock anchor; writing it next to the
    # calibration means a consumer never has to re-derive it (and never gets to
    # re-derive it differently).
    time_summary = None
    try:
        import frame_times
        time_summary = frame_times.analyse(session, frame_times.load_anchor(None))
        written = frame_times.write(out / "frame_times", time_summary)
        v = time_summary["verdict"]
        print(f"  [time] per-frame axis: {len(written) - 1} table(s) + summary.json "
              f"-> {out / 'frame_times'}  ({'PASS' if v['ok'] else 'FAIL'}: {v['reason']})")
    except Exception as exc:  # noqa: BLE001 - cameras must still be usable
        print(f"  [time] per-frame axis skipped: {exc}", file=sys.stderr)

    # debug overlays: re-detect on a few frames and draw
    streams = {n: CamStream(session, n) for n in order}
    for n in order:
        for k, (t, img) in enumerate(streams[n].frames(args.fps, 2, *(args.window or [0, 1e18]))):
            o, p, _ = detect_grid(img, board, detector)
            vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img
            for pt in p.reshape(-1, 2):
                cv2.circle(vis, (int(pt[0]), int(pt[1])), 3, (0, 0, 255), -1)
            cv2.putText(vis, f"{n} t={t:.2f} pts={len(o)}", (12, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            up.imwrite_any(dbg / f"{n}_{k}.jpg", vis)
    for st in streams.values():
        st.release()

    from assisted_grid import ALGORITHM as ASSISTED_ALGORITHM
    from corner_refinement import ALGORITHM, LIMITS
    assisted_limits = dict(LIMITS)
    assisted_limits.update(subpixel_shift_max_px=None, gradient_shift_max_px=None)
    report = {
        "capture_protocol": {"index": segment_index, "observation_groups":
            "capture_segments/observation_groups.json"} if segment_index.get('protocol_id') else None,
        "corner_processing": {"algorithm": ASSISTED_ALGORITHM, "thresholds": assisted_limits,
                              "native_refinement_algorithm": ALGORITHM,
                              "rejection_unit": "whole-tag", "native_upscale_detection": False,
                              "assisted_tile_scales": [1,2], "factory_maps_frozen": True,
                              "gradient_edge_refinement": True},
        "sampling_qualification": sampling,
        "session": str(session.resolve()),
        "ref_camera": ref,
        "stereo_optimization": stereo_fit,
        "order": order,
        "calibrated": ok_order,
        "skipped": skipped,
        "target": {"rows": args.tag_rows, "cols": args.tag_cols,
                   "board_type": saved_board['board_type'], "tag_family": args.tag_family,
                   "source_file": saved_board.get('source_file'),
                   "tag_size": args.tag_size,
                   "tag_border_bits": args.tag_border_bits,
                   "tag_spacing": spacing,
                   "tag_spacing_cli": args.tag_spacing},
        "quality_gates": {
            "required_views": int(args.select_views or 0),
            "require_complete_tag_grid": False,
            "min_points_per_view": int(args.min_points),
            "min_unique_tags_per_view": 16,
            "mean_reprojection_max_px": 0.82,
            "median_reprojection_max_px": 0.65,
            "p95_reprojection_max_px": 1.50,
            "coverage_fraction_min": 0.75
        },
        "cameras": {n: {
            "model": fits[n]["model"], "dist": fits[n]["dist"],
            "rms_px": fits[n]["rms"],
            "reprojection_stats": fits[n].get("reprojection_stats"),
            "K": fits[n]["K"], "D": fits[n]["D"],
            "resolution": fits[n]["size"],
            "n_frames": len(fits[n]["poses"]),
            "rms_p95_px": float(np.percentile(fits[n]["per_view"], 95)),
            "flip_x": fits[n]["flip_x"],
            "coverage_deg": fits[n].get("coverage_deg"),
            "coverage_frac": fits[n].get("coverage_frac"),
            "rim_deg": fits[n].get("rim_deg"),
            "intrinsics_source": fits[n].get("intr_source"),
            "readout": fits[n].get("readout"),
            "factory": ({"owners": fits[n]["factory"]["owners"],
                         "fx": fits[n]["factory"]["K"][0][0],
                         "fx_spread_pct": fits[n]["factory"].get("fx_spread_pct"),
                         "delta_fx_pct": (fits[n]["K"][0][0]
                                          - fits[n]["factory"]["K"][0][0])
                                         / fits[n]["factory"]["K"][0][0] * 100}
                        if fits[n].get("factory") else None),
        } for n in ok_order},
        # Stereo extrinsics ARE solved here, and they matter: this file is what
        # the server's imu-cam step reads for fx/fy/cx/cy, distortion AND the
        # camera-to-camera baseline (see bundle_jobs._pack - the local
        # camera_param_<sn>.yaml outranks the device's factory file on purpose).
        # Dropping the baseline would leave the joint solve chaining the two
        # cameras through a factory number this rig never measured.
        #
        # Only the cam-IMU transform is left to the server: that one needs the
        # rotating take and Kalibr's spline fit; this report marks it deferred.
        # below rather than a local estimate.
        "extrinsics_cam_from_ref": {n: {
            "R": ext[n]["R"], "t_m": ext[n]["t"], "n_pairs": ext[n]["n_pairs"],
            "source": ext[n].get("source"), "path": ext[n].get("path"),
            "T_camN_cam0": T_ref[n],
        } for n in ok_order if n != ref},
        "camera_imu_status": "deferred_to_server",
        "imu_intrinsics": imu_intr,
        "frame_times": ({k: v for k, v in time_summary.items()
                         if k not in ("_times", "streams")}
                        | {"streams": {n: {kk: vv for kk, vv in s.items()
                                           if not str(kk).startswith("_")}
                                       for n, s in time_summary["streams"].items()}})
                       if time_summary else None,
        "time_offsets_cam": {n: {"offset_s": o["offset_s"], "corr": o["corr"],
                                 "applied": n in shifts,
                                 "same_clock": bool(o.get("same_clock")),
                                 "undetermined": bool(o.get("undetermined")),
                                 "uncertainty_s": o.get("uncertainty_s"),
                                 "frame_s": o.get("frame_s"),
                                 "resolvable": o.get("resolvable"),
                                 "tolerance_s": o.get("tolerance_s"),
                                 "signals_s": o.get("signals_s"),
                                 "signal_note": o.get("signal_note"),
                                 "coverage_s": o.get("coverage_s"),
                                 "note": o.get("note")}
                             for n, o in offsets.items()},
        "warnings": [],
    }

    # ---- dimension 1: distortion certificate, one verdict per lens ----------
    report["qualification"] = {n: qualify_camera(fits[n]) for n in ok_order}
    report["distortion_ok"] = all(q["verdict"] == "PASS"
                                  for q in report["qualification"].values())
    for n, q in report["qualification"].items():
        if q["verdict"] == "FAIL":
            report["warnings"].append(f"{n}: distortion model rejected -- "
                                      + "; ".join(q["reasons"]))
        elif q["verdict"] == "WARN":
            report["warnings"].append(f"{n}: distortion fit usable with caveats -- "
                                      + "; ".join(q["reasons"]))
        # A bare FAIL next to a sub-limit rms reads like a contradiction: the
        # usual reason is the factory-focal check (fx +21 % with rms 3.6 px), so
        # print whichever check actually failed instead of the numbers alone.
        why = ""
        if q["verdict"] != "PASS" and q.get("reasons"):
            why = " -- " + "; ".join(q["reasons"])
        print(f"  [dist] {n:22s} {q['model']:14s} rms {q['rms_px']:.2f} px = "
              f"{q['rms_deg']:.3f} deg (limit {q['limits']['rms_deg']:.2f})  "
              f"p95 {q['p95_deg']:.3f} deg  {q['verdict']}{why}")

    # ---- dimension 3: all seven + IMU in the origin camera's frame ----------
    report["origin"] = {
        "camera": ref,
        "role": "left fisheye" if ref in ("rgb_left_camera", "mono_left_camera1")
                else "requested camera",
        "note": ref_note,
    }
    # pass every channel, not just the calibrated ones: a table that lists 5/5
    # when the rig has 7 lenses reads as complete and hides the two that never
    # saw the board
    report["extrinsics_table"] = extrinsic_table(order, ref, fits, ext, skipped)
    tbl = report["extrinsics_table"]
    for row in tbl["rows"]:
        if row["status"] == "measured":
            x, y, z = row["position_mm"]
            print(f"  [pose] {row['channel']:22s} x {x:+7.1f} y {y:+7.1f} z {z:+7.1f} mm  "
                  f"rot {row['rotation_deg']:6.2f} deg  ({row['n_pairs']} pairs)")
        elif row["status"] == "not_in_graph":
            print(f"  [pose] {row['channel']:22s} NOT in the graph -- {row['note']}")
    if tbl["missing"]:
        report["warnings"].append(
            "extrinsics incomplete relative to the origin: "
            + ", ".join(tbl["missing"])
            + " -- those cameras never saw the board at the same time as the origin; "
              "re-record with the board in every camera's view")
    # ---- dimension 2: IMU attitude ------------------------------------------
    try:
        import calibrate_imu_attitude as cia
        report["imu_attitude"] = cia.run(session, out / "imu_attitude", quiet=False)
        if not report["imu_attitude"].get("ok"):
            report["warnings"].append("IMU attitude: "
                                      + "; ".join(report["imu_attitude"].get("problems") or []))
    except Exception as exc:  # noqa: BLE001 - never lose the camera result over this
        report["imu_attitude"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        print(f"  [imu-att] skipped: {exc}", file=sys.stderr)

    # ---- is the IMU result usable at all (tools/imu_audit.py) ---------------
    # Every stage above writes its best guess and none of them compare the guesses:
    # bias came out 3e-4 from the still windows and 2.8e-2 from the rate fit, and
    # both were written to disk. This is the comparison, run on every take, so the
    # answer does not depend on someone remembering to look.
    try:
        import imu_audit
        _au, _sum = imu_audit.run(out, session, rep=report)
        report["imu_audit"] = {"summary": _sum, "checks": _au.rows}
        _blocked = _au.blocked_by()
        print(f"  [imu-audit] {_sum['pass']} pass, {_sum['fail']} fail, "
              f"{_sum['skipped']} skipped")
        for _r in _blocked:
            print(f"  [imu-audit] FAIL {_r['id']} {_r['name']}: "
                  f"{_r['value']} ({_r['limit']})", file=sys.stderr)
        if _blocked:
            report["warnings"].append(
                f"IMU audit: {_sum['fail']} check(s) failed -- "
                + "; ".join(f"{r['id']} {r['name']}" for r in _blocked)
                + " (python tools/imu_audit.py for the full list)")
    except Exception as exc:  # noqa: BLE001 - an audit must never lose the run
        report["imu_audit"] = {"error": f"{type(exc).__name__}: {exc}"}
        print(f"  [imu-audit] skipped: {exc}", file=sys.stderr)

    # ---- dimension 4: every frame's own timestamp ---------------------------
    try:
        ft = frame_times.analyse(session, frame_times.load_anchor())
        frame_times.write(out / "frame_times", ft)
        frame_times.print_table(ft)
        ft.pop("_times", None)                    # frame tables are on disk already
        report["frame_times"] = ft
        if not ft["verdict"]["ok"]:
            report["warnings"].append("timing: " + ft["verdict"]["reason"])
    except Exception as exc:  # noqa: BLE001
        report["frame_times"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        print(f"  [frame-times] skipped: {exc}", file=sys.stderr)
    for n, why in skipped.items():
        report["warnings"].append(f"{n}: not calibrated -- {why}")
    for n, o in offsets.items():
        err = o.get("uncertainty_s")
        frame = o.get("frame_s")
        if o.get("undetermined") or err is None:
            continue
        if o.get("resolvable") is False:
            report["warnings"].append(
                f"{n}: clock offset not resolvable -- the score plateau is "
                f"+/-{err * 1000:.0f} ms on a {frame * 1000:.0f} ms frame "
                "interval; frames were matched by raw timestamps, re-record with "
                "faster/sharper motion before trusting any shift")
        elif frame and err > 1.5 * frame:
            # the plateau is wider than one frame: say so, otherwise a 79 ms
            # offset that could be anywhere in +/- 200 ms reads like a measurement
            report["warnings"].append(
                f"{n}: clock offset {o['offset_s'] * 1000:+.0f} ms is only "
                f"resolved to +/-{err * 1000:.0f} ms (frame interval "
                f"{frame * 1000:.0f} ms) -- fine for frame matching, not for "
                "sub-frame synchronisation")
        if o.get("signal_note"):
            report["warnings"].append(f"{n}: {o['signal_note']}")
    if yaml_err:
        report["warnings"].append(
            f"calibration_win.yaml does not parse ({yaml_err}) -- fix the writer "
            f"before handing this to Kalibr or any ROS tool")
    for n, o in offsets.items():
        if o.get("undetermined"):
            report["warnings"].append(
                f"{n}: no time overlap with {ref} inside the search range -- the "
                f"clock offset is unknown and frames were matched by their raw "
                f"timestamps; re-record with both streams covering the same window")
            continue
        if n in shifts:
            report["warnings"].append(
                f"{n}: clock is {o['offset_s'] * 1000:+.0f} ms off {ref} and the "
                f"shift was applied (agreement {o['corr']:.2f}) -- the raw "
                f"timestamps in this channel's csv are wrong by that amount")
            if o["corr"] < 0.5:
                report["warnings"].append(
                    f"{n}: that {o['offset_s'] * 1000:+.0f} ms shift is only "
                    f"{o['corr']:.2f} agreed -- verify it against a take where the "
                    f"board is visible to both cameras at the same instant")
    ref_cov = (float(fits[ref]["pose_times"][-1] - fits[ref]["pose_times"][0])
               if fits[ref].get("pose_times") else None)
    for n, o in offsets.items():
        cov = o.get("coverage_s")
        if cov is not None and ref_cov and cov < 0.6 * ref_cov:
            report["warnings"].append(
                f"{n}: this channel's csv carries timestamps for only {cov:.1f} s "
                f"of the {ref_cov:.1f} s take -- the frames outside that window are "
                f"dropped (no guessing), so extrinsics for it rest on fewer pairs")
    if imu_intr:
        report["warnings"].extend(imu_intr.get("warnings") or [])
    for n in ok_order:
        if n != ref and ext[n]["n_pairs"] < 5:
            report["warnings"].append(
                f"{n}: few co-observed frames with {ref}; re-record with the "
                f"board visible to both cameras")
    for n in ok_order:
        cov, frac = fits[n].get("coverage_deg"), fits[n].get("coverage_frac")
        if frac is not None and frac < 0.75:
            report["warnings"].append(
                f"{n}: board covered only {frac:.0%} of the frame radius "
                f"({cov:.0f} deg) -- the rim is extrapolated; include frames with "
                f"the board near the frame edge if that region matters")
    (out / "calibration_report.json").write_text(
        json.dumps(to_jsonable(report), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")

    print(f"\n== done: {out / 'calibration_win.yaml'} ==")
    print(f"   report: {out / 'calibration_report.json'}")

    # a picture is the only convincing proof for a fisheye fit: drop one raw /
    # undistorted pair per calibrated camera next to the yaml
    try:
        prev = out / "undistort"
        prev.mkdir(exist_ok=True)
        scales = {}
        metrics = {}
        boards = {}
        for n in ok_order:
            src = up.find_channel_file(session, n)
            if src is None:
                continue
            frames = up.read_frames(src, 1)
            if not frames:
                continue
            cam = {"model": fits[n]["model"], "K": fits[n]["K"],
                   "D": fits[n]["D"], "res": fits[n]["size"]}
            # scale = the camera's own focal whenever the model can fill the
            # frame; a fixed 0.7 (or anything wider than the fit supports) clips
            # to black and makes a good calibration look broken
            scale = up.resolve_scale(cam, 0.0)
            got = up.write_set(prev, n, frames[0], cam, scale,
                               target=report["target"], flip_x=fits[n]["flip_x"])
            scales[n] = scale
            if "straightness" in got:
                metrics[n] = got["straightness"]
                mr, mu = metrics[n]["raw"], metrics[n]["undistorted"]
                print(f"  [line test] {n}: board bow "
                      f"{100 * mr['bow_frac']:.2f}% -> "
                      f"{100 * mu['bow_frac']:.2f}% of board size "
                      f"({mr['mean_px']:.1f} px of {mr['span_px']:.0f} px -> "
                      f"{mu['mean_px']:.1f} px of {mu['span_px']:.0f} px)")
            if "board_meta" in got:
                boards[n] = got["board_meta"]
                print(f"  [board] {n}: plane tilted {boards[n]['tilt_deg']:.1f} deg, "
                      f"{boards[n]['tags']} tags, pose rms "
                      f"{boards[n]['pose_rms_px']:.1f} px; a pinhole at that pose "
                      f"shows a {boards[n]['top_bottom_predicted']:.2f}x "
                      f"trapezoid, the frame measures "
                      f"{boards[n]['top_bottom_measured']:.2f}x")
        if boards:
            (prev / "board.json").write_text(
                json.dumps(boards, indent=2), encoding="utf-8")
        page = _write_preview_page(prev, ok_order, fits, scales, metrics, boards,
                                   summary=report)
        print(f"   previews: {prev}" + (f" (open {page.name})" if page else ""))
    except Exception as exc:  # noqa: BLE001 - never fail a good calibration on a picture
        print(f"   [warn] undistorted previews skipped: {exc}", file=sys.stderr)

    print(f"   worst rms: "
          f"{max(fits[n]['rms'] for n in ok_order):.2f}px; "
          f"{len(report['warnings'])} warning(s)")
    if skipped:
        print(f"   NOT calibrated ({len(skipped)}): {', '.join(sorted(skipped))} "
              f"-- see calibration_report.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
