"""Turn one capture session into before/after pictures using a finished
calibration, so the fisheye result can actually be looked at.

For every requested channel it writes, in ``--out``:

  <channel>_raw.jpg          the frame as recorded
  <channel>_undistorted.jpg  rectified at the camera focal (what a detector sees)
  <channel>_wide.jpg         rectified at a shorter focal, so the rim of the lens
                             is still in the frame -- the part the narrow view
                             crops away and the part that shows the correction
  <channel>_compare.jpg      the line test: grid straight on the right half,
                             projected back through the lens on the left half
  <channel>_board.jpg        the board *plane*, rebuilt square-on from the raw
                             frame: its borders are parallel here, and every
                             cell is equal -- the pose-free view
  straightness.json          board bow before/after, in pixels
  index.html                 all of the above, self-contained

Why the wide view exists: a 176 deg fisheye does not fit on a pinhole sensor at
its own focal length. Rectifying at ``fov_scale = 1`` keeps only ~137 deg of it,
magnified 1.3-1.6x -- which reads as "nothing changed" unless the rim is shown.

Why the plane view exists: a pinhole rectification keeps the *pose*. A board held
21 deg off square must therefore come out as a trapezoid with converging top and
bottom borders -- that is perspective, not leftover distortion, and no correct
model can make those two borders parallel. To see them parallel one has to undo
the pose as well, i.e. rebuild the picture on the board's own plane. That is the
one view where "parallel borders, equal cells" is the expected answer, so it is
the view a fisheye result should be judged on.

Usage:
    python tools/undistort_preview.py --session input/2A-F-斜 \
        --calib  Calibration_results/<job>/2A-F-斜/calibration_report.json \
        --out    Datacache/undistort --frames 2

--channel accepts several names; the default is every camera in the report.
--fov-scale <s> scales the output focal (1.0 = camera focal, >1 = tighter crop).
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
from make_euroc import IMAGE_EXTS, VIDEO_EXTS  # noqa: E402


def imread_any(path, flags=cv2.IMREAD_COLOR):
    """Read an image through Python's file API instead of cv2.imread.

    cv2.imread hands the path to fopen, which on Windows uses the ANSI code page:
    a session folder named "2A-F-斜" then decodes to None (and cv2.imwrite
    silently writes nothing). The calibration still "succeeds", but every debug
    and preview image is missing. Reading the bytes ourselves avoids that.
    """
    try:
        data = Path(path).read_bytes()
    except OSError:
        return None
    if not data:
        return None
    return cv2.imdecode(np.frombuffer(data, np.uint8), flags)


def imwrite_any(path, img, quality: int = 92) -> bool:
    """Unicode-safe cv2.imwrite counterpart (see imread_any)."""
    path = Path(path)
    ok, buf = cv2.imencode(path.suffix or ".jpg", img,
                           [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return False
    path.write_bytes(buf.tobytes())
    return True


def load_calib(path: Path) -> dict:
    """Accept either the JSON report (richest) or a Kalibr camchain yaml."""
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        cams = {}
        for name, c in (data.get("cameras") or {}).items():
            cams[name] = {"model": c["model"], "K": c["K"], "D": c["D"],
                          "res": c.get("resolution"),
                          "flip_x": bool(c.get("flip_x", False))}
        return {"cameras": cams, "report": data,
                "target": data.get("target")}
    raise SystemExit(f"unsupported calibration file: {path} (pass calibration_report.json)")


def find_channel_file(session: Path, channel: str) -> Path | None:
    for ext in sorted(VIDEO_EXTS):
        for p in session.rglob(f"{channel}{ext}"):
            return p
    for p in session.rglob(channel):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            return p
    return None


def read_frames(path: Path, count: int) -> list[np.ndarray]:
    out = []
    if path.suffix.lower() in IMAGE_EXTS:
        img = imread_any(path)
        if img is not None:
            out.append(img)
        for p in sorted(path.parent.glob(f"{path.stem}*"))[:count]:
            im = imread_any(p)
            if im is not None and not np.array_equal(im, img):
                out.append(im)
        return out[:count]
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    for k in range(count):
        if n > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * (k + 1) / (count + 1)))
        ok, img = cap.read()
        if ok:
            out.append(img)
    cap.release()
    return out


def _params(cam: dict):
    K = np.asarray(cam["K"], np.float64)
    D = np.asarray(cam["D"], np.float64).ravel()
    w, h = cam["res"] or (0, 0)
    return K, D, float(w), float(h)


def _r_distorted(cam: dict, theta):
    """Image radius produced by the lens for an incidence angle (radians).

    Works elementwise on arrays. `theta` beyond the field the calibration ever
    saw is extrapolation -- that is exactly why this function exists here: the
    preview uses it to decide how much of the frame the model can still render.

    One branch per projection family, because the surface the polynomial acts on
    is different and getting it wrong is silent. The unified model keeps its
    mirror parameter in D[0], so handing that vector to a Brown-Conrady formula
    reads xi (~1.27) as k1: a barrel fisheye then renders as pincushion, the
    rectified image does not straighten and the frame-coverage estimate collapses
    to a bogus ~34 deg.

        pinhole-equi : theta_d = theta (1 + k1 t^2 + ...), radius = f theta_d
        pinhole      : radius = f tan(theta), Brown-Conrady applied to tan(theta)
        omni         : m = sin(theta)/(cos(theta) + xi), Brown-Conrady on m
    """
    K, D, w, h = _params(cam)
    f = 0.5 * (K[0, 0] + K[1, 1])
    theta = np.asarray(theta, np.float64)
    if cam["model"] == "pinhole-equi":
        k = (list(D) + [0.0, 0.0, 0.0, 0.0])[:4]
        t2 = theta * theta
        return f * theta * (1 + k[0] * t2 + k[1] * t2 ** 2
                            + k[2] * t2 ** 3 + k[3] * t2 ** 4)
    if cam["model"] == "omni-radtan":
        xi = float(D[0]) if np.size(D) else 1.0
        k1, k2 = (list(D[1:]) + [0.0, 0.0])[:2]
        th = np.clip(theta, 0.0, np.pi - 1e-6)
        m = np.sin(th) / (np.cos(th) + xi)
        return f * m * (1 + k1 * m * m + k2 * m ** 4)
    k1, k2, p1, p2 = (list(D) + [0.0] * 4)[:4]
    k3 = D[4] if len(D) > 4 else 0.0
    r = np.tan(theta)
    r2 = r * r
    return f * (r + k1 * r * r2 + k2 * r * r2 ** 2 + k3 * r * r2 ** 3)


def _safe_scale(cam: dict) -> tuple[float, float]:
    """Smallest output-focal multiplier that keeps every output pixel on the sensor.

    A rectified pixel at radius ru asks the lens for the incidence angle
    atan(ru / f_out); the model answers with r_d(theta). Where r_d runs past the
    sensor corner there is no data, and the render comes out black. Growing f_out
    (a narrower field) pulls every pixel back inside, so the minimum is found by
    locating the angle where r_d hits the sensor and converting it to a focal.

    0 means "the camera's own focal already fills the frame" -- the default the
    caller should use; anything larger is a required crop.
    """
    K, D, w, h = _params(cam)
    f = 0.5 * (K[0, 0] + K[1, 1])
    diag = 0.5 * math.hypot(w, h)
    # a fisheye keeps producing a monotonic radius well past 90 deg, so the sweep
    # has to go there; a pinhole tan(theta) is only meaningful below 90
    fisheye = cam["model"] in ("pinhole-equi", "omni-radtan")
    ts = np.radians(np.linspace(0.5, 179.0 if fisheye else 89.0, 720))
    rd = np.asarray(_r_distorted(cam, ts), np.float64)
    # stop at the first fold-back: past it the polynomial is not monotonic and
    # one radius would mean two angles (the classic "smeared disc" render)
    d = np.diff(rd)
    fold = np.where(d <= 0)[0]
    limit = int(fold[0]) if len(fold) else len(ts) - 1
    inside = np.where(rd[:limit + 1] <= diag)[0]
    if not len(inside):
        return 1.0, 0.0
    i = int(inside[-1])
    theta = float(ts[i])
    if i == limit or theta >= math.radians(88.0):
        return 0.0, math.degrees(theta)      # fills the frame at any focal
    return (diag / math.tan(theta)) / f, math.degrees(theta)


def rect_to_raw(u, v, cam: dict, fov_scale: float):
    """Rectified pixel -> raw fisheye pixel (analytic, the inverse of the map).

    Used to draw the same grid twice: straight on the output, bowed on the input,
    which is the only honest way to show that the lines really were straight.
    """
    K, D, w, h = _params(cam)
    f = 0.5 * (K[0, 0] + K[1, 1])
    f_out = f * fov_scale
    du = np.asarray(u, np.float64) - w / 2.0
    dv = np.asarray(v, np.float64) - h / 2.0
    r_u = np.hypot(du, dv)
    theta = np.arctan2(r_u, f_out)
    r_d = np.asarray(_r_distorted(cam, theta), np.float64)
    k = np.where(r_u < 1e-9, 0.0, r_d / np.maximum(r_u, 1e-12))
    return K[0, 2] + du * k, K[1, 2] + dv * k


def _raw_to_rect(cam: dict, pts, scale: float):
    """Raw pixel -> rectified pixel: the exact inverse of what rendered the image.

    Detection belongs on the raw frame (native scale, native contrast, the scale
    the fit itself saw). Carrying the corners across analytically means every
    measurement below can be made in the rectified plane without re-detecting on
    a 3-4x magnified crop -- which is where the old code silently lost half the
    cameras: a tag that is 70 px in the raw frame is 250 px there, the detector
    loses the board and the metric just stops being written.

    "Exact inverse of what rendered the image" matters: the metric is measured on
    the picture, so an inverse that is merely a good projection would report the
    preview's own anisotropy as lens error. The two pinhole models are therefore
    undone by OpenCV with the same P the rectifier used (fx and fy separately --
    on this rig the middle camera differs by 3.7 %, which is 10 px at the board
    edge), while the unified model, which has no OpenCV inverse, is bisected
    against the very function that built its map.

    Also returns the incidence angle per point: the number that says how far
    outside the calibrated cone a measurement actually sits.
    """
    K, D, w, h = _params(cam)
    f = 0.5 * (K[0, 0] + K[1, 1])
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    if cam["model"] == "omni-radtan":
        # rect_to_raw maps (du, dv) isotropically about the image centre, so its
        # inverse has to be isotropic too -- even though the model's own fx/fy
        # differ; matching the renderer is the whole point.
        du = pts[:, 0] - K[0, 2]
        dv = pts[:, 1] - K[1, 2]
        r = np.hypot(du, dv)
        xi = float(D[0]) if np.size(D) else 1.0
        fold = math.acos(max(-1.0, min(1.0, -1.0 / max(xi, 1e-6)))) - 1e-3
        lo = np.zeros_like(r)
        hi = np.full_like(r, min(fold, math.radians(170.0)))
        for _ in range(48):
            mid = 0.5 * (lo + hi)
            rd = np.asarray(_r_distorted(cam, mid), np.float64)
            lo = np.where(rd < r, mid, lo)
            hi = np.where(rd < r, hi, mid)
        th = 0.5 * (lo + hi)
        ru = f * scale * np.tan(np.minimum(th, math.radians(89.5)))
        k = np.where(r < 1e-9, 0.0, ru / np.maximum(r, 1e-12))
        return (np.stack([w / 2.0 + du * k, h / 2.0 + dv * k], axis=1),
                np.degrees(th))
    P_rect = np.array([[K[0, 0] * scale, 0, w / 2.0],
                       [0, K[1, 1] * scale, h / 2.0],
                       [0, 0, 1.0]], np.float64)
    if cam["model"] == "pinhole-equi":
        out = cv2.fisheye.undistortPoints(
            pts.reshape(-1, 1, 2), K, np.asarray(D, np.float64).ravel()[:4],
            P=P_rect).reshape(-1, 2)
    else:
        out = cv2.undistortPoints(pts.reshape(-1, 1, 2), K, D,
                                  P=P_rect).reshape(-1, 2)
    nu = (out[:, 0] - w / 2.0) / (K[0, 0] * scale)
    nv = (out[:, 1] - h / 2.0) / (K[1, 1] * scale)
    return out, np.degrees(np.arctan(np.hypot(nu, nv)))


def resolve_scale(cam: dict, fov_scale: float | None = None, quiet: bool = False) -> float:
    """Turn the CLI/report value into the focal multiplier actually used."""
    need, angle = _safe_scale(cam)
    if fov_scale is None or fov_scale <= 0:
        # the camera's own focal is the familiar "image_proc" look: same size,
        # edges straightened, no black. Only crop when the model cannot fill it.
        return max(1.0, need)
    if fov_scale < need:
        if not quiet:
            print(f"  [note] fov_scale {fov_scale:g} asks for more field of view than "
                  f"the model can fill; using {need:.2f} "
                  f"(covers +-{angle:.0f} deg)", file=sys.stderr)
        return need
    return float(fov_scale)


def undistorter(cam: dict, fov_scale: float | None = None):
    K, D, w, h = _params(cam)
    w, h = int(w), int(h)
    fov_scale = resolve_scale(cam, fov_scale)
    P = np.array([[K[0, 0] * fov_scale, 0, w / 2.0],
                  [0, K[1, 1] * fov_scale, h / 2.0],
                  [0, 0, 1.0]], np.float64)
    if cam["model"] == "pinhole-equi":
        D4 = (list(D) + [0, 0, 0, 0])[:4]
        def make(img):
            m1, m2 = cv2.fisheye.initUndistortRectifyMap(
                K, np.asarray(D4, np.float64), np.eye(3), P, (w, h), cv2.CV_16SC2)
            return cv2.remap(img, m1, m2, interpolation=cv2.INTER_LINEAR)
        return make
    if cam["model"] == "omni-radtan":
        # OpenCV has no rectifier for the unified model, and calling its pinhole
        # one is not a near miss: initUndistortRectifyMap reads a 5-element D as
        # (k1, k2, p1, p2, k3), so xi = 1.27 becomes a huge positive k1 and the
        # barrel fisheye is rendered as pincushion. Build the inverse map from
        # the same analytic model the fit used (rect_to_raw is that inverse).
        def make(img):
            u, v = np.meshgrid(np.arange(w, dtype=np.float64),
                               np.arange(h, dtype=np.float64))
            mx, my = rect_to_raw(u, v, cam, fov_scale)
            bad = ~np.isfinite(mx) | ~np.isfinite(my)
            mx = np.where(bad, -1.0, mx).astype(np.float32)
            my = np.where(bad, -1.0, my).astype(np.float32)
            return cv2.remap(img, mx, my, interpolation=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT,
                             borderValue=(0, 0, 0))
        return make
    def make(img):
        m1, m2 = cv2.initUndistortRectifyMap(K, D, None, P, (w, h), cv2.CV_16SC2)
        return cv2.remap(img, m1, m2, interpolation=cv2.INTER_LINEAR)
    return make


def draw_grid(img, step_frac=0.1, color=(0, 0, 255)):
    """Straight reference grid in output (rectified) coordinates."""
    vis = img.copy()
    h, w = vis.shape[:2]
    for x in range(0, w, max(1, int(w * step_frac))):
        cv2.line(vis, (x, 0), (x, h), color, 2)
    for y in range(0, h, max(1, int(h * step_frac))):
        cv2.line(vis, (0, y), (w, y), color, 2)
    return vis


def draw_grid_on_raw(img, cam: dict, fov_scale: float, step_frac=0.1,
                     color=(0, 0, 255)):
    """The same grid, mapped back onto the fisheye frame.

    Straight in the world -> bowed here, straight on the rectified side. If the
    two halves look equally straight, the distortion model is doing nothing.
    """
    vis = img.copy()
    h, w = vis.shape[:2]
    step = 1
    for x in range(0, w, max(1, int(w * step_frac))):
        v = np.arange(0, h, step, np.float64)
        u = np.full_like(v, float(x))
        ux, vy = rect_to_raw(u, v, cam, fov_scale)
        pts = np.stack([ux, vy], axis=1)
        ok = np.isfinite(pts).all(axis=1) & (pts[:, 0] > -w) & (pts[:, 0] < 2 * w) \
            & (pts[:, 1] > -h) & (pts[:, 1] < 2 * h)
        cv2.polylines(vis, [pts[ok].astype(np.int32).reshape(-1, 1, 2)],
                      False, color, 2)
    for y in range(0, h, max(1, int(h * step_frac))):
        u = np.arange(0, w, step, np.float64)
        v = np.full_like(u, float(y))
        ux, vy = rect_to_raw(u, v, cam, fov_scale)
        pts = np.stack([ux, vy], axis=1)
        ok = np.isfinite(pts).all(axis=1) & (pts[:, 0] > -w) & (pts[:, 0] < 2 * w) \
            & (pts[:, 1] > -h) & (pts[:, 1] < 2 * h)
        cv2.polylines(vis, [pts[ok].astype(np.int32).reshape(-1, 1, 2)],
                      False, color, 2)
    return vis


def wide_scale(cam: dict, fov_deg: float = 150.0) -> float:
    """Focal multiplier for a pinhole view that still shows the rim of the lens.

    A fisheye cannot be put on a pinhole sensor at its own focal length:
    r = f*tan(theta) runs away, so ``fov_scale = 1`` silently throws away the
    outer degrees -- exactly the part where the fisheye look (and the
    calibration error) lives. Shrinking the focal pulls the rim back in; the
    black corners left behind are honest, they are the circular sensor edge.

    Lenses whose own field already fits the canvas (a 114 deg mono camera, say)
    gain nothing from being force-fitted into 150 deg: that only trades
    resolution for black, so they keep their focal (returns 1.0).
    """
    K, D, w, h = _params(cam)
    f = 0.5 * (K[0, 0] + K[1, 1])
    diag = 0.5 * math.hypot(w, h)
    rim = _theta_at_radius(cam, 0.5 * min(w, h))
    if rim and math.degrees(rim) < 70.0:
        return 1.0
    half = math.radians(fov_deg / 2.0)
    if rim:
        half = min(half, rim * 1.10)
    return (diag / math.tan(max(half, math.radians(20.0)))) / f


def _theta_at_radius(cam: dict, radius: float) -> float:
    """Incidence angle (radians) at which the model puts *radius* pixels."""
    lo, hi = 0.0, 1.5533
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if np.asarray(_r_distorted(cam, mid), float) < radius:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _label(img, text, org=(16, 40), scale=1.1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale,
                (0, 0, 0), 6, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale,
                (255, 255, 255), 2, cv2.LINE_AA)
    return img


def _detect_target(cam: dict, img, target: dict, flip_x: bool):
    """Tag corners on one frame -> (board, obj Nx3, img Nx2, ids)."""
    import calibrate_windows as cw               # lazy: cw imports this module
    board = cw.AprilGrid(target["rows"], target["cols"], target["tag_size"],
                         target["tag_spacing"], flip_x=flip_x)
    o, p, ids = cw.detect_grid(img, board, cw.make_detector(target.get("tag_border_bits", 2), target.get("tag_family", "t36h11")))
    if not len(ids):
        return board, None, None, []
    return (board, np.asarray(o, np.float64).reshape(-1, 3),
            np.asarray(p, np.float64).reshape(-1, 2), ids)


def _pose(cam: dict, O, P):
    """Board pose in *this* camera's own model -> (rvec, tvec, rms_px).

    OpenCV's PnP answers in a pinhole, and for the unified model that seed is
    only usable on the optical axis -- a board held out at the rim of a 178 deg
    lens is not, so the seed is refined by LM against the real projection and,
    when that lands badly, re-seeded from a pose-free IPPE fit.
    """
    import calibrate_windows as cw
    K = np.asarray(cam["K"], np.float64)
    D = np.asarray(cam["D"], np.float64).ravel()
    model = cam["model"]

    def rms_of(x):
        uv = cw._project_world(model, O, x[:3], x[3:], K, D)
        return float(np.sqrt(((uv - P) ** 2).sum(axis=1).mean()))

    ok, rv, tv = cw._pnp_any(model, O, P, K, D, n_iter=30)
    best = (np.asarray(rv, np.float64), np.asarray(tv, np.float64),
            rms_of(np.concatenate([rv, tv]))) if ok else (None, None, 1e9)
    if best[2] > 6.0:
        try:
            ok2, rv2, tv2 = cv2.solvePnP(O.reshape(-1, 1, 3), P.reshape(-1, 1, 2),
                                         K, np.zeros(4), flags=cv2.SOLVEPNP_IPPE)
        except cv2.error:
            ok2 = False
        if ok2:
            x0 = np.concatenate([np.asarray(rv2, np.float64).ravel(),
                                 np.asarray(tv2, np.float64).ravel()])
            try:
                xs, _ = cw._lm_solve(
                    lambda x: (cw._project_world(model, O, x[:3], x[3:], K, D)
                               - P).ravel(), x0, max_iter=40)
            except Exception:                     # noqa: BLE001 - seed only
                xs = None
            if xs is not None and np.all(np.isfinite(xs)):
                cand = (xs[:3], xs[3:], rms_of(xs))
                if cand[2] < best[2]:
                    best = cand
    return best


def straightness(cam: dict, raw, scale: float, target: dict | None,
                 flip_x: bool) -> dict | None:
    """Measure how much a plane bows before/after rectification (pixels).

    The AprilGrid is planar, so its corners must sit on an exact homography in a
    rectified image. The residual of that fit is a direct, pose-free number for
    "are straight lines straight": a few pixels on a 1600 px board is straight,
    tens of pixels is the bow the eye sees on the board rim.

    Both numbers come from the *same* corners, detected once on the raw frame
    and mapped analytically into the rectified plane, so the difference between
    them is the model's work and nothing else.

    Each entry also carries the board's own size in that image, because raw and
    rectified pixels are not the same unit: rectifying at the camera focal
    magnifies the rim 3-4x, so a residual that shrank from 7 px to 5 px may still
    be four times straighter. ``bow_frac`` is the honest comparison.
    """
    if not target:
        return None
    try:
        _b, O, P, ids = _detect_target(cam, raw, target, flip_x)
        if P is None or len(ids) < 4:
            return None
        K, D, w, h = _params(cam)
        Q, th = _raw_to_rect(cam, P, scale)
        O2 = O[:, :2]
        out = {}
        for name, pts in (("raw", P), ("undistorted", Q)):
            H, _ = cv2.findHomography(O2, pts, 0)
            if H is None:
                return None
            pr = cv2.perspectiveTransform(O2.reshape(-1, 1, 2), H).reshape(-1, 2)
            r = np.linalg.norm(pr - pts, axis=1)
            span = float(np.linalg.norm(np.ptp(pts, axis=0)))   # board extent here
            out[name] = {"mean_px": float(r.mean()),
                         "p95_px": float(np.percentile(r, 95)),
                         "max_px": float(r.max()), "tags": int(len(ids)),
                         "span_px": span,
                         "bow_frac": float(r.mean() / max(span, 1e-9))}
        out["incidence_deg"] = float(th.max())
        return out
    except Exception as exc:  # noqa: BLE001 - a metric must never break a preview
        print(f"  [note] straightness not measured: {exc}", file=sys.stderr)
        return None


def board_check(cam: dict, raw, scale: float, target: dict | None, flip_x: bool,
                size: int = 1000) -> tuple[np.ndarray | None, dict | None]:
    """Rebuild the board *plane* square-on, and explain the trapezoid.

    A square plane that is not parallel to the sensor must come out as a
    trapezoid -- a pinhole keeps the pose, so its top and bottom borders
    converge and no distortion model can make them parallel. Forcing them
    parallel inside the rectified frame would bend the seat, the table and the
    wall instead: the picture would lie about the scene.

    The honest "are the borders parallel" view is the plane itself. This warps
    the raw frame onto that plane through the fitted pose, so:

      * the tag array's own borders become a rectangle with parallel sides, and
        every cell is the same size -- by construction;
      * but any residual error in the model still shows, because straight edges
        lying on that plane (the printed border, the tag rows, the bench behind
        it) have to come out perfectly straight. A wrong radial term bows them.

    So this is simultaneously the picture the eye expects and the strictest test
    in the set: it takes the pose out of the argument.

    Returns the square-on render plus the numbers that separate pose from error.
    """
    if not target:
        return None, None
    try:
        import calibrate_windows as cw             # lazy: cw imports this module
        board, O, P, ids = _detect_target(cam, raw, target, flip_x)
        if P is None or len(ids) < 3:
            return None, None
        K, D, w, h = _params(cam)
        f = 0.5 * (K[0, 0] + K[1, 1])
        rvec, tvec, rms = _pose(cam, O, P)
        if rvec is None or not np.isfinite(rms) or rms > 40.0:
            return None, None

        # --- geometry of the array itself, in board units -------------------
        tag, cell = float(board.tag_size), float(board.cell)
        rows, cols = int(target["rows"]), int(target["cols"])
        ax0, ax1 = -tag / 2.0, (cols - 1) * cell + tag / 2.0
        ay0, ay1 = -tag / 2.0, (rows - 1) * cell + tag / 2.0

        # --- the square-on render, straight from the raw frame ---------------
        # (from the *raw* frame: the rectified frame at the camera focal is a
        # 3-4x magnified crop, the board does not fit in it at all)
        pad = 0.55 * cell                          # room for the printed margin
        x0, x1, y0, y1 = ax0 - pad, ax1 + pad, ay0 - pad, ay1 + pad
        gx, gy = np.meshgrid(np.linspace(x0, x1, size),
                             np.linspace(y0, y1, size))
        obj = np.stack([gx.ravel(), gy.ravel(),
                        np.zeros(size * size)], axis=1)
        uv = cw._project_world(cam["model"], obj, rvec, tvec, K, D)
        mx = uv[:, 0].reshape(size, size).astype(np.float32)
        my = uv[:, 1].reshape(size, size).astype(np.float32)
        mx[~np.isfinite(mx)] = -1.0
        my[~np.isfinite(my)] = -1.0
        warped = cv2.remap(raw, mx, my, interpolation=cv2.INTER_CUBIC,
                           borderMode=cv2.BORDER_CONSTANT,
                           borderValue=(0, 0, 0))

        def to_px(x, y):
            return (int(round((x - x0) / (x1 - x0) * (size - 1))),
                    int(round((y - y0) / (y1 - y0) * (size - 1))))

        for c in range(cols):                      # through the tag centres
            v = to_px(c * cell, 0)[0]
            cv2.line(warped, (v, 0), (v, size), (0, 210, 255), 1)
        for r in range(rows):
            v = to_px(0, r * cell)[1]
            cv2.line(warped, (0, v), (size, v), (0, 210, 255), 1)
        cv2.rectangle(warped, to_px(ax0, ay0), to_px(ax1, ay1), (255, 200, 0), 3)

        # --- numbers: what the pose predicts vs what the frame shows ---------
        array3 = np.array([[ax0, ay0, 0.0], [ax1, ay0, 0.0],
                           [ax1, ay1, 0.0], [ax0, ay1, 0.0]], np.float64)
        Q, th = _raw_to_rect(cam, P, scale)
        H, _ = cv2.findHomography(O[:, :2], Q, 0)
        if H is None:
            return None, None
        resid = np.linalg.norm(
            cv2.perspectiveTransform(O[:, :2].reshape(-1, 1, 2), H)
            .reshape(-1, 2) - Q, axis=1)
        P_rect = np.array([[K[0, 0] * scale, 0, w / 2.0],
                           [0, K[1, 1] * scale, h / 2.0],
                           [0, 0, 1.0]], np.float64)
        A = np.linalg.inv(P_rect) @ H
        a1, a2 = A[:, 0], A[:, 1]
        cosang = float(abs(a1 @ a2) / (np.linalg.norm(a1) * np.linalg.norm(a2)))
        aniso = float(np.linalg.norm(a1) / np.linalg.norm(a2))

        q = cv2.perspectiveTransform(array3[:, :2].reshape(-1, 1, 2), H)
        q = q.reshape(-1, 2)
        pq, _ = cv2.projectPoints(array3, rvec, tvec, P_rect, np.zeros(4))
        pq = pq.reshape(-1, 2)
        e = [float(np.linalg.norm(q[i] - q[(i + 1) % 4])) for i in range(4)]
        pe = [float(np.linalg.norm(pq[i] - pq[(i + 1) % 4])) for i in range(4)]
        meas = max(e[0], e[2]) / max(1e-9, min(e[0], e[2]))
        pred = max(pe[0], pe[2]) / max(1e-9, min(pe[0], pe[2]))

        R, _ = cv2.Rodrigues(np.asarray(rvec, np.float64))
        n = R @ np.array([0.0, 0.0, 1.0])
        tilt = float(np.degrees(np.arccos(min(1.0, abs(float(n[2]))))))
        rect3 = array3                            # already 4x3, z = 0
        depth = ((R @ rect3.T).T + np.asarray(tvec, np.float64).ravel())[:, 2]
        near_far = float(max(depth.max(), 1e-9) / max(depth.min(), 1e-9))

        for y0b, y1b in ((0, 78), (size - 34, size)):
            warped[y0b:y1b] = (warped[y0b:y1b].astype(np.float32)
                               * 0.45).astype(np.uint8)
        _label(warped, "board plane, seen square-on", (12, 34), 0.72)
        _label(warped, "borders parallel, cells equal - by construction",
               (12, 66), 0.58)
        _label(warped, f"pose: tilted {tilt:.1f} deg, so a pinhole frame shows "
                       f"a {meas:.2f}x trapezoid", (12, size - 18), 0.58)

        meta = {"tags": int(len(ids)),
                "homography_px": {"mean": float(resid.mean()),
                                  "p95": float(np.percentile(resid, 95)),
                                  "max": float(resid.max())},
                "orthogonality": cosang, "axis_ratio": aniso,
                "tilt_deg": tilt, "depth_ratio": near_far,
                "top_bottom_measured": meas, "top_bottom_predicted": pred,
                "corner_px": float(np.max(np.linalg.norm(pq - q, axis=1))),
                "edge_px": e, "pose_rms_px": float(rms),
                "incidence_deg": float(th.max())}
        return warped, meta
    except Exception as exc:  # noqa: BLE001 - a diagnostic must never break a run
        print(f"  [note] board check skipped: {exc}", file=sys.stderr)
        return None, None


def write_set(out: Path, name: str, frame, cam: dict, scale: float | None = None,
              target: dict | None = None, flip_x: bool = False,
              max_w: int = 1800, index: str = "") -> dict:
    """Write the full before/after set for one frame; return paths + metrics.

    Files (all in *out*):
      <name><index>_raw.jpg         the frame as recorded
      <name><index>_undistorted.jpg pinhole at the camera focal (what a detector sees)
      <name><index>_wide.jpg        pinhole wide enough to show the rim of the lens
      <name><index>_compare.jpg     grid straight on the right, projected back on the left
      <name><index>_board.jpg       the board plane rebuilt square-on from the raw
                                    frame: parallel borders, equal cells, and any
                                    residual model error still bows the edges
    """
    scale = resolve_scale(cam, 0.0 if scale is None else scale)
    ws = wide_scale(cam)
    rect = undistorter(cam, scale)(frame)
    wide = undistorter(cam, ws)(frame) if abs(ws - scale) > 0.02 else None
    if wide is None:
        # a previous run may have left a wide render behind; the page decides what
        # to show by looking at the files, so a stale one would be displayed as if
        # it belonged to this calibration
        stale = out / f"{name}{index}_wide.jpg"
        if stale.exists():
            stale.unlink()

    suffix = index
    paths = {}
    for key, img, q in (("raw", frame, 90), ("undistorted", rect, 92),
                        ("wide", wide, 90)):
        if img is None:
            continue
        p = out / f"{name}{suffix}_{key}.jpg"
        imwrite_any(p, img, quality=q)
        paths[key] = p

    if wide is None:
        wide = rect
    cmp_img = np.hstack([draw_grid_on_raw(frame, cam, ws), draw_grid(wide)])
    for key, img in (("compare", cmp_img),):
        k = min(1.0, max_w / img.shape[1])
        if k < 1.0:
            img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        p = out / f"{name}{suffix}_{key}.jpg"
        imwrite_any(p, img, quality=90)
        paths[key] = p

    metrics = straightness(cam, frame, scale, target, flip_x)
    if metrics:
        paths["straightness"] = metrics

    board_img, board_meta = board_check(cam, frame, scale, target, flip_x)
    if board_img is not None:
        p = out / f"{name}{suffix}_board.jpg"
        imwrite_any(p, board_img, quality=92)
        paths["board"] = p
        paths["board_meta"] = board_meta
    return paths


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True)
    ap.add_argument("--calib", required=True, help="calibration_report.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--channel", nargs="*", help="default: every camera in the report")
    ap.add_argument("--frames", type=int, default=2)
    ap.add_argument("--fov-scale", type=float, default=0.0,
                    help="0 (default) = automatic: the widest output the fitted "
                         "model can still invert. 1.0 = same focal as the camera "
                         "(whole fisheye circle, black corners), >1 = tighter crop")
    args = ap.parse_args(argv)

    session = Path(args.session).expanduser()
    calib = load_calib(Path(args.calib).expanduser())
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    names = args.channel or list(calib["cameras"])

    written = []
    metrics_all = {}
    boards_all = {}
    scales_all = {}
    for name in names:
        cam = calib["cameras"].get(name)
        if cam is None:
            print(f"[skip] {name}: not in the calibration report", file=sys.stderr)
            continue
        src = find_channel_file(session, name)
        if src is None:
            print(f"[skip] {name}: no file in {session}", file=sys.stderr)
            continue
        frames = read_frames(src, args.frames)
        if not frames:
            print(f"[skip] {name}: no decodable frame", file=sys.stderr)
            continue
        scale = resolve_scale(cam, args.fov_scale)
        scales_all[name] = scale
        for i, img in enumerate(frames):
            got = write_set(out, name, img, cam, scale, target=calib.get("target"),
                            flip_x=cam.get("flip_x", False),
                            index="" if len(frames) == 1 else f"_{i}")
            written.extend(p for k, p in got.items() if isinstance(p, Path))
            if "straightness" in got:
                metrics_all[name] = got["straightness"]
            if "board_meta" in got:
                boards_all[name] = got["board_meta"]
        print(f"[ok] {name}: model={cam['model']} fov_scale={scale:.2f} "
              f"wide_scale={wide_scale(cam):.2f} -> {len(frames)} frame(s)")
    if not written:
        print("nothing written: check --session / --calib / channel names", file=sys.stderr)
        return 1
    if boards_all:
        (out / "board.json").write_text(
            json.dumps(boards_all, indent=2), encoding="utf-8")
        for n, b in boards_all.items():
            print(f"  {n}: plane tilted {b['tilt_deg']:.1f} deg -> a pinhole at "
                  f"that pose MUST show a {b['top_bottom_predicted']:.2f}x "
                  f"trapezoid, this frame measures "
                  f"{b['top_bottom_measured']:.2f}x "
                  f"(borders {b['corner_px']:.0f} px from the prediction); "
                  f"{b['tags']} tags, pose rms {b['pose_rms_px']:.1f} px, "
                  f"board reaches {b['incidence_deg']:.0f} deg off axis")
    if metrics_all:
        (out / "straightness.json").write_text(
            json.dumps(metrics_all, indent=2), encoding="utf-8")
        for n, m in metrics_all.items():
            print(f"  {n}: board bow {m['raw']['mean_px']:.1f} px of a "
                  f"{m['raw']['span_px']:.0f} px board "
                  f"({100 * m['raw']['bow_frac']:.2f}%) -> "
                  f"{m['undistorted']['mean_px']:.1f} px of "
                  f"{m['undistorted']['span_px']:.0f} px "
                  f"({100 * m['undistorted']['bow_frac']:.2f}%)")

    # the same self-contained page the calibration writes, so a preview can be
    # regenerated (or a different fov tried) without re-running the fit
    try:
        import calibrate_windows as cw
        rep = calib.get("report") or {}
        fits = {}
        for n in scales_all:
            c = (rep.get("cameras") or {}).get(n, {})
            fits[n] = {"model": calib["cameras"][n]["model"],
                       "rms": c.get("rms_px", float("nan")),
                       "K": calib["cameras"][n]["K"],
                       "flip_x": calib["cameras"][n].get("flip_x", False),
                       "intr_source": c.get("intrinsics_source"),
                       "coverage_deg": c.get("coverage_deg"),
                       "coverage_frac": c.get("coverage_frac"),
                       "rim_deg": c.get("rim_deg")}
        page = cw._write_preview_page(out, list(scales_all), fits, scales_all,
                                      metrics_all, boards_all, summary=rep)
        if page:
            print(f"   page: {page}")
    except Exception as exc:  # noqa: BLE001 - pictures exist either way
        print(f"  [note] page not written: {exc}", file=sys.stderr)

    print(f"[done] {len(written)} image(s) in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
