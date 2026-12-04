"""Pre-flight check: does this take contain what a full calibration needs?

Calibration failures are almost never numerical -- they are missing data:
no still segment (bias unknowable), rotation that is too gentle (lever arm
unknowable), a board that never entered one camera, or a camera whose clock is
seconds off. All four are cheap to detect before spending ten minutes decoding
video, and all four come with a concrete "do this instead" instruction.

    1. IMU bias      needs >= 5 s where the rig did not move
    2. Allan floor   needs >= 60 s still (10-30 min for bias instability)
    3. cam-IMU rot   needs turns faster than ~0.5 rad/s about all three axes
    4. clock offsets raw csv timestamps per channel, compared with the IMU
    5. board         per camera, how many frames decode the target (sampled)

USAGE
    envs\\dataprocess\\python.exe tools\\calib_capture_check.py --session input\\2A-F-inclined
    ... --json out.json      machine-readable copy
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
from make_euroc import _find, _load_triplet, _ns_column, _scale_from_header  # noqa: E402

CHANNELS = ("rgb_left_camera", "rgb_middle_camera", "rgb_right_camera",
            "mono_left_camera1", "mono_left_camera2",
            "mono_right_camera1", "mono_right_camera2")

# thresholds: each one is a number a VIO filter genuinely cares about
MIN_STATIC_S = 8.0
GOOD_STATIC_S = 90.0
MIN_RATE = 0.70           # stricter excitation gate for the lever arm
GOOD_RATE = 1.75
MIN_OFFSET_MS = 50.0


def _camera_df_first(path: Path):
    """First timestamp of a *camera* csv (different layout from the IMU csvs)."""
    win = _camera_window(path)
    return None if win is None else win[0]


def _camera_window(path: Path):
    """(first, last) timestamp of a camera csv, plus how many rows carry one."""
    import csv as _csv
    lo = hi = None
    known = 0
    with open(path, "r", encoding="utf-8", errors="replace", newline="") as fh:
        rd = _csv.reader(fh)
        header = next(rd, [])
        ti = next((i for i, h in enumerate(header)
                   if "timestamp" in h.lower() or "time" in h.lower()), 0)
        for row in rd:
            if len(row) <= ti:
                continue
            try:
                v = float(row[ti])
            except ValueError:
                continue
            if v <= 0:
                continue
            lo = v if lo is None else min(lo, v)
            hi = v if hi is None else max(hi, v)
            known += 1
    if lo is None:
        return None
    return lo, hi, known


def _window_abs_s(session: Path, pattern: str):
    """(first, last) timestamp of a channel in absolute seconds, or None."""
    f = _find(session, pattern, {".csv"})
    if not f:
        return None
    if "camera" in pattern:
        win = _camera_window(f[0])
        if not win:
            return None
        lo, hi = win[0], win[1]
    else:
        rows = _load_triplet(f[0])
        if not rows:
            return None
        mult = _scale_from_header(f[0]) or 1.0
        lo = rows[0][0] * mult
        hi = rows[-1][0] * mult
    # seconds, whatever unit the column used
    lo, hi = (lo * 1e-9, hi * 1e-9) if lo > 1e6 else (lo, hi)
    return lo, hi


def _first_abs_s(session: Path, pattern: str):
    """First timestamp of a channel in absolute seconds (same clock base)."""
    win = _window_abs_s(session, pattern)
    return None if win is None else win[0]


def check(session: Path, tag_size: float = 0.088, tag_spacing: float = 0.55,
          boards: bool = True) -> dict:
    out = {"session": str(session), "checks": [], "verdict": "ready"}
    imu = None
    try:
        imu = ci.load_imu(session)
    except Exception as exc:  # noqa: BLE001
        out["checks"].append({"id": "imu_present", "ok": False,
                              "detail": str(exc),
                              "fix": "record with the IMU stream enabled"})

    if imu:
        tg, g = imu["gyro_t"], imu["gyro"]
        ag = imu["acc_t"]
        acc = np.column_stack([np.interp(tg, ag, imu["acc"][:, k]) for k in range(3)])
        runs = ci.static_windows(tg, g, acc)
        still = sum(tg[b - 1] - tg[a] for a, b in runs) if runs else 0.0
        _m, info = ci.stillness(tg, g, acc)
        out["checks"].append({
            "id": "imu_bias",
            "ok": still >= MIN_STATIC_S,
            "detail": f"{still:.1f} s still in {len(runs)} window(s); quietest "
                      f"0.1 s = {info['quietest_gyro_rad_s']:.3f} rad/s",
            "fix": ("hold the rig still for 5+ s at the start of the take"
                    if still < MIN_STATIC_S else "ok"),
        })
        out["checks"].append({
            "id": "imu_allan",
            "ok": still >= GOOD_STATIC_S,
            "detail": f"{still:.1f} s still (want {GOOD_STATIC_S:.0f} s+)",
            "fix": ("record a separate 10-30 min static take for noise density "
                    "and bias instability" if still < GOOD_STATIC_S else "ok"),
        })
        w = np.linalg.norm(g - np.median(g, axis=0), axis=1)
        peak = float(np.percentile(w, 99))
        fast = float((w > MIN_RATE).mean() * 100)
        # axis coverage: how much of the rotation happens about each body axis
        gc = g - np.median(g, axis=0)
        share = [float(np.mean(np.abs(gc[:, k]) > 0.2 * np.abs(gc).max()))
                 for k in range(3)]
        out["checks"].append({
            "id": "cam_imu_rotation",
            "ok": peak >= MIN_RATE and min(share) > 0.02,
            "detail": f"peak {peak:.2f} rad/s, {fast:.1f}% of samples above "
                      f"{MIN_RATE} rad/s, axis balance {np.round(share, 2).tolist()}",
            "fix": ("rotate the rig back and forth at 1-3 Hz about all three axes "
                    "for ~20 s; slow panning leaves the lever arm unobservable"
                    if peak < MIN_RATE or min(share) <= 0.02 else "ok"),
        })
        imu_win = _window_abs_s(session, "gyro") or _window_abs_s(session, "acc")
        rows = []
        outside = []
        short = []
        # The reference for "same clock" cannot be the gyro window: a camera that
        # logs a longer tail than the IMU is not on a different clock, it is simply
        # still recording (rgb_middle ends 4 s after the gyro on this take, at a
        # -30 ms offset). Nor can it be the union of everybody, which contains every
        # channel by construction. So compare each channel against the union of the
        # *others*: a wrapped or re-based clock shows up as two windows that barely
        # touch, while a partial recording still overlaps most of its own span.
        wins = {}
        for ch in CHANNELS:
            w = _window_abs_s(session, ch)
            if w is not None:
                wins[ch] = w
        take = 0.0
        if wins:
            take = (max(w[1] for w in wins.values())
                    - min(w[0] for w in wins.values()))
        for ch in CHANNELS:
            if ch not in wins:
                rows.append({"channel": ch, "present": False})
                continue
            win = wins[ch]
            cov = win[1] - win[0]
            others = [w for c, w in wins.items() if c != ch]
            if others:
                o_lo = min(w[0] for w in others)
                o_hi = max(w[1] for w in others)
                overlap = min(win[1], o_hi) - max(win[0], o_lo)
            else:
                o_lo, o_hi, overlap = win[0], win[1], cov
            o_cov = max(o_hi - o_lo, 1e-9)
            ratio = max(0.0, overlap) / max(min(cov, o_cov), 1e-9)
            same_clock = ratio >= 0.5
            rows.append({"channel": ch, "present": True,
                         "start_gap_s": win[0] - o_lo,
                         "window_s": cov,
                         "overlap_s": max(0.0, overlap),
                         "overlap_ratio": ratio,
                         "coverage": (cov / take) if take > 0 else None,
                         "same_clock": bool(same_clock)})
            if not same_clock:
                outside.append(ch)
            elif cov < 0.5 * o_cov:
                short.append((ch, cov, o_cov))
        out["channels"] = rows
        if not outside and not short:
            detail = (f"all channels share the take clock; windows overlap "
                      f"{take:.0f} s")
            fix = "ok"
        elif outside:
            detail = ("windows barely overlap the rest of the take on: "
                      + ", ".join(outside))
            fix = ("re-export those channels from the recorder; the calibration "
                   "can estimate a sub-frame offset, but a re-based or wrapped "
                   "clock puts the stream in a different timeline")
        else:
            detail = ("only part of the take is timestamped: "
                      + ", ".join(f"{c} {w:.1f} s vs {o:.1f} s for the rest"
                                  for c, w, o in short))
            fix = ("this is data loss, not a clock error -- frames outside the "
                   "timestamped window are dropped. Keep the channel recording "
                   "for the whole take (it usually means the stream was "
                   "restarted or the csv was truncated)")
        out["checks"].append({
            "id": "clock_offsets",
            "ok": not outside and not short,
            "detail": detail,
            "fix": fix,
        })

    out["boards"] = (check_boards(session, tag_size, tag_spacing) if boards else [])
    dead = [b["channel"] for b in out["boards"] if b["ratio"] < 0.05]
    weak = [b for b in out["boards"] if 0.05 <= b["ratio"] < 0.50]
    if dead:
        out["checks"].append({
            "id": "board_visible",
            "ok": False,
            "detail": ("the target never decodes on: " + ", ".join(dead)),
            "fix": ("those cameras simply did not see the board (its centre sits "
                    "near the image edge, not in the field of view). Calibration "
                    "cannot invent the extrinsics of a camera that never observed "
                    "the target -- record a second take that brings the board in "
                    "front of each of them, 0.5-1.5 m away"),
        })
    elif weak:
        out["checks"].append({
            "id": "board_visible",
            "ok": True,
            "detail": ("board only weakly seen on: "
                       + ", ".join(f"{b['channel']} {b['ratio']:.0%} of frames, "
                                   f"{b['median_tags']:.0f} tags" for b in weak)),
            "fix": ("usable, but the intrinsics rest on few tags per frame -- "
                    "hold the board so it fills about half the frame, square to "
                    "the optical axis, and pause on each tilt"),
        })
    else:
        out["checks"].append({
            "id": "board_visible",
            "ok": True,
            "detail": (f"target decodes on all {len(out['boards'])} channels "
                       f"({min(b['ratio'] for b in out['boards']):.0%}-"
                       f"{max(b['ratio'] for b in out['boards']):.0%} of sampled "
                       f"frames)"),
            "fix": "ok",
        })

    for c in out["checks"]:
        if not c["ok"]:
            out["verdict"] = "needs_attention"
    return out


def check_boards(session: Path, tag_size: float = 0.088,
                 spacing: float = 0.55, fps: float = 4.0,
                 max_frames: int = 80) -> list:
    """How much of the target does each camera actually decode?

    A camera can be perfectly healthy and still be useless for calibration
    because the board never entered its field of view. Sampling ~4 fps answers
    that in a minute, where the full run spends ten decoding every frame.
    """
    import calibrate_windows as cw

    import board_config
    saved = board_config.resolve(session, dict(rows=6, cols=6, tag_size=tag_size, tag_spacing=spacing, tag_family="t36h11", tag_border_bits=2))
    board = cw.AprilGrid(saved['rows'], saved['cols'], saved['tag_size'], saved['tag_spacing'])
    detector = cw.make_detector(saved['tag_border_bits'], saved['tag_family'])
    rows = []
    for ch in CHANNELS:
        if not (session / f"{ch}.mp4").exists():
            continue
        stream = cw.CamStream(session, ch)
        counts, cx, n = [], [], 0
        try:
            for _t, img in stream.frames(fps, max_frames):
                n += 1
                _o, p, ids = cw.detect_grid(img, board, detector, 20)
                counts.append(len(ids))
                if len(ids) >= 5:
                    pts = p.reshape(-1, 2)
                    w = stream.width or 1
                    cx.append(float(pts[:, 0].mean() / w))
        finally:
            stream.release()
        if not n:
            continue
        arr = np.asarray(counts, int)
        rows.append({
            "channel": ch,
            "sampled_frames": n,
            "ratio": float((arr >= 5).sum() / n),
            "median_tags": float(np.median(arr)),
            "max_tags": int(arr.max()),
            "centre_x": float(np.median(cx)) if cx else None,
        })
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True)
    ap.add_argument("--json", default="")
    ap.add_argument("--tag-size", type=float, default=0.088)
    ap.add_argument("--tag-spacing", type=float, default=0.55)
    ap.add_argument("--no-board", action="store_true",
                    help="skip the board-visibility pass (it decodes video)")
    a = ap.parse_args(argv)
    session = Path(a.session).expanduser()
    rep = check(session, tag_size=a.tag_size, tag_spacing=a.tag_spacing,
                boards=not a.no_board)

    print(f"session: {session}")
    for c in rep["checks"]:
        tag = "OK  " if c["ok"] else "FAIL"
        print(f"  [{tag}] {c['id']:16s} {c['detail']}")
        if not c["ok"]:
            print(f"         -> {c['fix']}")
    if rep.get("boards"):
        print(f"  {'channel':22s} {'frames':>7s} {'>=5 tags':>9s} {'median':>7s} "
              f"{'max':>4s}  board centre x")
        for b in rep["boards"]:
            print(f"  {b['channel']:22s} {b['sampled_frames']:7d} "
                  f"{b['ratio']:9.0%} {b['median_tags']:7.1f} {b['max_tags']:4d}"
                  + (f"  {b['centre_x']:.2f}" if b["centre_x"] is not None
                     else "  --"))
    for ch in rep.get("channels", []):
        if not ch.get("present"):
            continue
        if not ch.get("same_clock", True):
            print(f"  [note] {ch['channel']}: window barely overlaps the rest of "
                  f"the take ({ch.get('overlap_s', 0):.1f} s, "
                  f"{ch.get('overlap_ratio', 0):.0%}) -- different clock base")
        elif ch.get("overlap_ratio") is not None and ch["overlap_ratio"] < 0.99:
            print(f"  [note] {ch['channel']}: only {ch['overlap_s']:.1f} s of the "
                  f"take is co-observed ({ch['overlap_ratio']:.0%}); "
                  "same clock, fewer shared frames")
    print(f"verdict: {rep['verdict']}")
    if a.json:
        Path(a.json).write_text(json.dumps(rep, indent=2, default=float),
                                encoding="utf-8")
    return 0 if rep["verdict"] == "ready" else 1


if __name__ == "__main__":
    raise SystemExit(main())
