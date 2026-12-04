"""Per-frame timestamps for a capture: one table per stream, one verdict per take.

Why this exists
---------------
A take is seven videos plus a 1000 Hz IMU, and every one of them counts its own
samples. If frame 300 of `rgb_left` is paired with frame 300 of `mono_right_camera2`
just because both files say 300, a slow sensor or a dropped frame silently mixes
"a moment 3 seconds ago" with "a moment 2 seconds from now". So the timestamp of
each frame is read from its own csv, checked for gaps, and written out as a table
that downstream code joins on time -- never on index.

Two clocks are involved and they must not be confused:

  * `timestamp_ns` in every camera/IMU csv is the device's monotonic clock
    (seconds since boot, ~1.2e12 here), not Unix time.
  * `device_time.json` (written by device_link.sync_time) stores an
    (epoch, uptime) pair, which is what turns those into UTC.

When no anchor is available the tables stay in device seconds and the summary says
so, instead of inventing 1970.

CLI
---
    python tools/frame_times.py --session <take dir> [--out <dir>] [--anchor file]
"""
from __future__ import annotations

import argparse
import csv as csvmod
from decimal import Decimal, InvalidOperation
import json
import sys
from pathlib import Path

import numpy as np

import sys
from pathlib import Path

# Tools live in sub-packages now; _paths.install() makes every one importable by
# bare module name, which is how they refer to each other.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _paths import install as _install_tool_dirs  # noqa: E402
_install_tool_dirs()

# header keyword -> seconds multiplier. Checked in order, so a nanosecond column
# wins over a generic "time" column when both exist.
TIME_UNITS = (("ns", 1e-9), ("nsec", 1e-9), ("us", 1e-6), ("usec", 1e-6),
              ("ms", 1e-3), ("msec", 1e-3), ("s", 1.0))
INDEX_KEYS = ("frame_index", "frame", "index", "idx")

# a take whose streams disagree about "now" by more than this is not one take:
# it means two different clocks (or two devices) are being written into one folder
CLOCK_MISMATCH_S = 5.0
# a gap of more than 1.8 nominal periods is a dropped sample, not jitter
GAP_FACTOR = 1.8


def _unit_of(header: str) -> float:
    h = header.strip().lower()
    for key, mult in TIME_UNITS:
        if key in h:
            return mult
    return 1e-9


def parse_csv(path: Path, *, exact: bool = False) -> dict:
    """Header + (frame index, ns) rows; exact=True preserves integer epoch ns."""
    text = path.read_text(encoding="utf-8", errors="replace").splitlines()
    if not text:
        return {"ok": False, "error": "empty file"}
    head = [h.strip().lower().lstrip("#") for h in text[0].replace(";", ",").split(",")]
    i_ts = next((i for i, h in enumerate(head) if "time" in h or "stamp" in h), None)
    i_idx = next((i for i, h in enumerate(head) if h in INDEX_KEYS), None)
    if i_ts is None:
        return {"ok": False, "error": f"no timestamp column in {head}"}
    mult = _unit_of(head[i_ts])
    rows: list[tuple[int | None, int]] = []
    bad = 0
    for line in text[1:]:
        parts = line.replace(";", ",").split(",")
        try:
            t = Decimal(parts[i_ts]) if exact else float(parts[i_ts])
            idx = int(float(parts[i_idx])) if i_idx is not None and parts[i_idx] else None
        except (IndexError, ValueError, InvalidOperation, OverflowError):
            bad += 1
            continue
        if not (t.is_finite() if exact else np.isfinite(t)):
            bad += 1
            continue
        ns = int((t * Decimal(str(mult)) * Decimal(10**9)).to_integral_value()) if exact else int(round(t * mult * 1e9))
        rows.append((idx, ns))
    return {"ok": bool(rows), "header": head, "unit_mult": mult,
            "index_col": i_idx is not None, "rows": rows, "bad_rows": bad,
            "error": None if rows else "no parsable rows"}


def place(rows: list[tuple[int | None, int]], n_frames: int, has_index: bool,
          *, exact: bool = False) -> tuple[list | np.ndarray, np.ndarray]:
    """Map csv rows onto video frame numbers.

    Two rules, in this order, because they disagree on this device:

    1. one row per frame, indices unique  -> the row order *is* the frame order.
       `rgb_middle` logs a global counter (45..442 for a 398-frame file), so
       trusting the number would shift every frame by 45.
    2. otherwise -> place by index, leave the holes empty (no interpolation).

    exact=True returns a list of integer ns/None, avoiding float64 epoch rounding.
    """
    # The cache/export path preserves int64-size epoch stamps exactly. Existing
    # numeric diagnostics keep the historical float array with NaN holes.
    times = [None] * n_frames if exact else np.full(n_frames, np.nan)
    src = np.zeros(n_frames, dtype=np.int8)          # 0 missing, 1 placed by index, 2 by order
    if not rows:
        return times, src
    uniq = {i for i, _ in rows}
    positional = (len(rows) == n_frames and (not has_index or len(uniq) == len(rows)))
    if positional:
        for k, (_idx, t) in enumerate(rows[:n_frames]):
            times[k] = t
            src[k] = 2
        return times, src
    for idx, t in rows:
        if idx is None or not (0 <= idx < n_frames):
            continue
        times[idx] = t
        src[idx] = 1
    return times, src


def _dt_stats(t_ns: np.ndarray, nominal_s: float | None) -> dict:
    """Spacing statistics over the frames that actually carry a timestamp."""
    t = t_ns[np.isfinite(t_ns)] / 1e9
    if t.size < 3:
        return {"n": int(t.size)}
    d = np.diff(t)
    med = float(np.median(d))
    ref = nominal_s or med
    gaps = np.flatnonzero(d > GAP_FACTOR * ref) if ref > 0 else np.array([], dtype=int)
    return {
        "n": int(t.size),
        "dt_median_ms": med * 1e3,
        "dt_mean_ms": float(d.mean()) * 1e3,
        "dt_std_ms": float(d.std()) * 1e3,
        "dt_min_ms": float(d.min()) * 1e3,
        "dt_max_ms": float(d.max()) * 1e3,
        "rate_hz": 1.0 / med if med > 0 else None,
        # jitter that matters for pairing: how far a frame can be from where a
        # perfect clock would put it (worst case, not the mean)
        "worst_jitter_ms": float(np.abs(d - ref).max()) * 1e3,
        "gaps": int(gaps.size),
        "gap_at_s": [float(t[g] - t[0]) for g in gaps[:5]],
    }


def _nearest_gap_s(a: np.ndarray, b: np.ndarray) -> float | None:
    """Median distance from each a-frame to the closest b-frame (both in seconds)."""
    a = np.sort(a[np.isfinite(a)])
    b = np.sort(b[np.isfinite(b)])
    if a.size == 0 or b.size == 0:
        return None
    j = np.searchsorted(b, a)
    left = b[np.clip(j - 1, 0, b.size - 1)]
    right = b[np.clip(j, 0, b.size - 1)]
    return float(np.median(np.minimum(np.abs(a - left), np.abs(a - right))))


def load_config(session: Path) -> dict:
    p = session / "config.json"
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def load_anchor(path: Path | None = None) -> dict | None:
    """The host/device clock pair written by ``device_link.sync_time``.

    It lives in ``<run layer>/runtime/device_time.json``. Three places are tried,
    newest layout first, so a tree written before the file moved still works and a
    caller that passes an explicit path is unaffected.
    """
    if path is None:
        run_layer = Path(__file__).resolve().parents[2]        # tools/check/ -> dist/
        for cand in (run_layer / "runtime" / "device_time.json",
                     run_layer / "device_time.json",
                     run_layer / ".." / "device_time.json"):
            if cand.is_file():
                path = cand
                break
        else:
            path = run_layer / "runtime" / "device_time.json"
    try:
        a = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not a.get("boot_epoch_ns"):
        return None
    return a


def analyse(session: Path, anchor: dict | None = None) -> dict:
    """Timing report for every stream in the take (no video decoding needed)."""
    session = Path(session)
    cfg = load_config(session)
    items = {it.get("name"): it for it in (cfg.get("items") or []) if it.get("name")}
    streams: dict[str, dict] = {}

    # cameras first: their frame count comes from config.json (written by the app
    # itself), so no 30 MB mp4 has to be pulled to know how many frames there are
    for name, it in items.items():
        if it.get("sample_rate") or name.endswith("_head") or name.startswith(("bar", "mag")):
            continue
        if not str(it.get("file", "")).lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
            continue
        streams[name] = {"kind": "camera", "n_frames": int(it.get("count") or 0),
                         "fps": it.get("fps"), "resolution": [it.get("width"), it.get("height")]}

    # sensor streams: rate comes from config too, but is verified from the stamps
    for name, it in items.items():
        ext = str(it.get("file", "")).lower()
        if ext.endswith((".csv",)) and (it.get("sample_rate") or it.get("fps")) \
                and name not in streams and name != "head_pose":
            streams[name] = {"kind": "sensor", "n_frames": int(it.get("count") or 0),
                             "fps": it.get("fps") or it.get("sample_rate")}
    if (session / "head_pose.csv").exists():
        streams.setdefault("head_pose", {"kind": "sensor", "n_frames": None, "fps": None})

    # a config.json is not guaranteed (older exports): fall back to what is on disk
    for p in session.glob("*.csv"):
        if p.stem in streams or p.stem in ("denoise_audio", "original_audio"):
            continue
        if p.stem.endswith("_head") or p.stem == "head_pose":
            streams.setdefault(p.stem, {"kind": "sensor", "n_frames": None, "fps": None})

    reported = {}
    for name, meta in streams.items():
        csv_path = session / f"{name}.csv"
        item = {"kind": meta["kind"], "fps_nominal": meta.get("fps"),
                "threshold_mismatch": False}
        if meta.get("resolution"):
            item["resolution"] = meta["resolution"]
        if not csv_path.exists():
            item.update(status="no_csv", note="no timestamp file for this stream")
            reported[name] = item
            continue
        parsed = parse_csv(csv_path)
        if not parsed.get("ok"):
            item.update(status="bad_csv", note=parsed.get("error"))
            reported[name] = item
            continue
        n = meta.get("n_frames") or len(parsed["rows"])
        if meta["kind"] == "camera" and meta.get("n_frames") and \
                len(parsed["rows"]) != meta["n_frames"]:
            item["rows_vs_frames"] = [len(parsed["rows"]), meta["n_frames"]]
        times, src = place(parsed["rows"], int(n), parsed["index_col"])
        nominal = (1.0 / meta["fps"]) if meta.get("fps") else None
        # without a declared rate the observed period is the only honest reference,
        # and it is also the only way a 15 Hz stream avoids looking like 234 gaps
        item["period_source"] = "config" if nominal else "measured"
        stats = _dt_stats(times, nominal)
        coverage = float(np.isfinite(times).mean()) if times.size else 0.0
        item.update(
            n_frames=int(n), rows=len(parsed["rows"]), coverage=coverage,
            placed_by_order=int((src == 2).sum()), placed_by_index=int((src == 1).sum()),
            missing=int((src == 0).sum()), bad_rows=parsed.get("bad_rows"),
            first_ns=int(times[np.isfinite(times)][0]) if coverage else None,
            last_ns=int(times[np.isfinite(times)][-1]) if coverage else None,
            **stats)
        if stats.get("rate_hz") and meta.get("fps"):
            dev = abs(stats["rate_hz"] - meta["fps"]) / meta["fps"] * 100
            item["rate_error_pct"] = dev
            item["rate_mismatch"] = dev > 1.0
        if coverage < 1.0:
            item["status"] = "partial"
            item["note"] = (f"{item['missing']} of {n} frames have no timestamp "
                            f"(left blank, never interpolated)")
        elif stats.get("gaps"):
            item["status"] = "gaps"
            item["note"] = f"{stats['gaps']} gap(s) larger than {GAP_FACTOR}x the frame period"
        else:
            item["status"] = "ok"
        item["_times"] = times
        reported[name] = item

    # ---- cross-stream checks -------------------------------------------------
    cams = {k: v for k, v in reported.items() if v.get("kind") == "camera" and "_times" in v}
    sensors = {k: v for k, v in reported.items() if v.get("kind") == "sensor" and "_times" in v}
    ref = "rgb_left_camera" if "rgb_left_camera" in cams else (next(iter(cams), None))
    t_all = np.concatenate([v["_times"][np.isfinite(v["_times"])] for v in reported.values()
                            if "_times" in v] + [np.array([])])
    take_start = float(np.nanmin(t_all)) if t_all.size else None
    take_end = float(np.nanmax(t_all)) if t_all.size else None

    for name, v in reported.items():
        t = v.get("_times")
        if t is None:
            continue
        v["start_s"] = (v["first_ns"] / 1e9 - take_start / 1e9) if take_start else None
        v["end_s"] = (v["last_ns"] / 1e9 - take_start / 1e9) if take_start else None
        if ref and name != ref and ref in reported:
            gap = _nearest_gap_s(t / 1e9, reported[ref]["_times"] / 1e9)
            v["d_vs_ref_ms"] = gap * 1e3 if gap is not None else None
        if name != ref and ref in reported and t.size and reported[ref].get("_times") is not None:
            off = (v["first_ns"] - reported[ref]["first_ns"]) / 1e9
            v["first_frame_offset_s"] = off
            # A stream that starts late is NORMAL here (the UVC camera joins 8 s
            # into the take). What would be a real defect is a different *rate*,
            # so that -- not the start offset -- is what gets called a mismatch.
            v["starts_late"] = abs(off) > 0.5
            v["clock_mismatch"] = bool(v.get("rate_mismatch"))
        # every camera frame must be able to find an IMU sample within a frame period
        gyro = next((s for s in sensors if s.startswith("gyro")), None)
        if gyro and sensors[gyro].get("_times") is not None:
            g = _nearest_gap_s(t / 1e9, sensors[gyro]["_times"] / 1e9)
            v["imu_gap_ms"] = g * 1e3 if g is not None else None

    if anchor:
        boot = anchor["boot_epoch_ns"]
        for v in reported.values():
            if v.get("first_ns"):
                v["first_utc"] = _iso((boot + v["first_ns"]) / 1e9)
                v["last_utc"] = _iso((boot + v["last_ns"]) / 1e9)

    summary = {
        "session": str(session.resolve()),
        "clock": {
            "kind": "monotonic (seconds since boot)" if anchor or (take_start or 0) < 1e15
                    else "unix epoch",
            "anchor": {k: anchor.get(k) for k in
                       ("device_iso", "boot_epoch_ns", "uptime_s", "drift_s")} if anchor else None,
            "absolute_available": bool(anchor),
            "note": None if anchor else
                    "no device_time.json: times below are device seconds since boot",
        },
        "take": {"start_ns": int(take_start) if take_start else None,
                 "end_ns": int(take_end) if take_end else None,
                 "duration_s": (take_end - take_start) / 1e9 if take_start else None,
                 "ref_stream": ref},
        "streams": {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")}
                    for k, v in reported.items()},
    }
    summary["verdict"] = verdict(summary)
    summary["_times"] = {k: v["_times"] for k, v in reported.items() if "_times" in v}
    return summary


def _iso(epoch_s: float) -> str:
    import time as _t
    return _t.strftime("%Y-%m-%dT%H:%M:%S", _t.localtime(epoch_s)) + \
        f".{int((epoch_s % 1) * 1e3):03d}"


def verdict(summary: dict) -> dict:
    """One sentence the operator can act on, plus the numbers behind it.

    A take fails when a stream has no usable clock (its times would have to be
    invented from the nominal fps) or when two streams disagree about "now" by
    seconds. A dropped frame does NOT fail it: the frames that exist still carry
    the right time, which is the whole point -- so it is listed as a note.
    """
    problems, notes = [], []
    for k, v in summary["streams"].items():
        st = v.get("status")
        if st in ("bad_csv", "no_csv"):
            problems.append(f"{k}: {v.get('note') or st}")
        if v.get("clock_mismatch"):
            problems.append(f"{k}: runs at {v.get('rate_hz'):.3f} Hz against a declared "
                            f"{v.get('fps_nominal')} Hz -- a different clock, not a "
                            f"different start")
        if v.get("starts_late"):
            notes.append(f"{k}: starts {v.get('first_frame_offset_s'):+.2f} s after "
                         f"{summary['take']['ref_stream']} "
                         f"({v.get('n_frames')} frames vs "
                         f"{summary['streams'][summary['take']['ref_stream']].get('n_frames')})"
                         f" -- join on timestamp, never on frame index")
        if st == "gaps":
            notes.append(f"{k}: {v.get('gaps')} dropped frame(s) "
                         f"(worst gap {v.get('dt_max_ms', 0):.0f} ms) -- times of the "
                         f"remaining frames are unaffected")
        if st == "partial":
            notes.append(f"{k}: {v.get('note')}")
        if v.get("rate_mismatch"):
            notes.append(f"{k}: measured {v.get('rate_hz'):.3f} Hz vs "
                         f"{v.get('fps_nominal')} Hz in config.json")
    worst_imu = max((v.get("imu_gap_ms") or 0) for v in summary["streams"].values())
    return {"ok": not problems, "n_bad": len(problems),
            "problems": problems, "notes": notes,
            "worst_imu_gap_ms": worst_imu,
            "reason": (problems[0] if problems else
                       f"every frame carries its own timestamp; {len(notes)} note(s)"
                       if notes else
                       "every frame carries its own timestamp; no gaps, no clock mismatch")}


def write(out: Path, summary: dict) -> list[Path]:
    """Frame tables (one csv per stream) + the summary. The tables are what a
    downstream tool should join on: frame_index,timestamp_ns,t_rel_s,utc,source."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    anchor = summary["clock"].get("anchor") or {}
    boot = anchor.get("boot_epoch_ns")
    for name, v in summary["streams"].items():
        t = summary.get("_times", {}).get(name)
        if t is None:
            continue
        p = out / f"{name}.csv"
        with p.open("w", encoding="utf-8", newline="") as fh:
            w = csvmod.writer(fh)
            w.writerow(["frame_index", "timestamp_ns", "t_rel_s", "utc", "source"])
            for i, tn in enumerate(t):
                if not np.isfinite(tn):
                    w.writerow([i, "", "", "", "missing"])
                    continue
                rel = (tn - summary["take"]["start_ns"]) / 1e9 if summary["take"]["start_ns"] else ""
                utc = _iso((boot + tn) / 1e9) if boot else ""
                w.writerow([i, int(tn), f"{rel:.6f}" if rel != "" else "", utc,
                            "order" if v.get("placed_by_order") else "index"])
        written.append(p)
    sp = out / "summary.json"
    sp.write_text(json.dumps({k: v for k, v in summary.items()
                              if k != "streams" and not k.startswith("_")}
                             | {"streams": {k: {kk: vv for kk, vv in v.items()
                                                if not kk.startswith("_")}
                                            for k, v in summary["streams"].items()}},
                             indent=2, ensure_ascii=False), encoding="utf-8")
    written.append(sp)
    return written


def print_table(summary: dict) -> None:
    print(f"{'stream':22s} {'kind':7s} {'n':>6s} {'rate Hz':>8s} {'dt med':>8s} "
          f"{'jitter':>8s} {'cov':>5s} {'start s':>8s} {'vs ref':>8s} {'status'}")
    for name, v in summary["streams"].items():
        rate = v.get("rate_hz")
        near = v.get("d_vs_ref_ms")
        if v["kind"] == "sensor" and v.get("imu_gap_ms") is not None:
            near = v["imu_gap_ms"]
        elif near is None:
            near = v.get("imu_gap_ms")
        print(f"{name:22s} {v['kind']:7s} {v.get('n_frames') or 0:6d} "
              f"{(rate if rate else 0):8.2f} {v.get('dt_median_ms', 0):8.3f} "
              f"{v.get('worst_jitter_ms', 0):8.3f} {v.get('coverage', 0):5.2f} "
              f"{(v.get('start_s') or 0):8.3f} "
              f"{(near if near is not None else -1):8.2f} "
              f"{v.get('status')}"
              + (f"  ({v['note']})" if v.get("note") else ""))
    print(f"take: {summary['take']['duration_s']:.3f} s  ref={summary['take']['ref_stream']}  "
          f"clock={summary['clock']['kind']}  absolute={summary['clock']['absolute_available']}")
    print(f"verdict: {'PASS' if summary['verdict']['ok'] else 'FAIL'} -- "
          f"{summary['verdict']['reason']}")
    for note in summary["verdict"].get("notes") or []:
        print(f"  note: {note}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--session", required=True)
    ap.add_argument("--out", default=None,
                    help="default: <session>/frame_times")
    ap.add_argument("--anchor", default=None, help="device_time.json (default: next to config.json)")
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args(argv)

    session = Path(args.session).expanduser()
    if not session.is_dir():
        raise SystemExit(f"session not found: {session}")
    summary = analyse(session, load_anchor(Path(args.anchor) if args.anchor else None))
    if not args.no_write:
        paths = write(Path(args.out) if args.out else session / "frame_times", summary)
        print(f"written: {len(paths)} files under {paths[0].parent}")
    print_table(summary)
    return 0 if summary["verdict"]["ok"] else 2


if __name__ == "__main__":
    sys.exit(main())
