"""Measure the live-preview HTTP path exactly the way the browser drives it.

Runs N channels concurrently, each polling /api/live/h264 every TICK ms, and
reports per-channel bytes/s and request latency. This separates "the device is
slow" from "the browser is slow" - the server is measured here, the canvas
drawing is not.

    python tools/probe_live.py                 # all 7 cameras, 140 ms tick
    python tools/probe_live.py --chs rgb_middle --secs 5
"""
import argparse
import json
import statistics
import threading
import time
import urllib.request

import sys
from pathlib import Path

# Tools live in sub-packages now; _paths.install() makes every one importable by
# bare module name, which is how they refer to each other.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _paths import install as _install_tool_dirs  # noqa: E402
_install_tool_dirs()

CAMS = ["rgb_left", "rgb_middle", "rgb_right",
        "mono_left_camera1", "mono_left_camera2",
        "mono_right_camera1", "mono_right_camera2"]


def get(url, timeout=30):
    t0 = time.perf_counter()
    with urllib.request.urlopen(url, timeout=timeout) as r:
        body = r.read()
    return body, (time.perf_counter() - t0) * 1000.0


def one(base, ch, tick, stop, out):
    off = -1
    lat = []
    total = 0
    reqs = 0
    zero = 0
    while not stop.is_set():
        t0 = time.perf_counter()
        try:
            if off < 0:
                b, _ = get(f"{base}/api/live/sync?ch={ch}")
                s = json.loads(b)
                if s.get("ok"):
                    off = int(s["offset"])
            else:
                b, ms = get(f"{base}/api/live/h264?ch={ch}&offset={off}")
                lat.append(ms)
                reqs += 1
                if not b:
                    zero += 1
                else:
                    off += len(b)
                    total += len(b)
        except Exception:
            pass
        dt = (time.perf_counter() - t0) * 1000.0
        time.sleep(max(0.0, (tick - dt) / 1000.0))
    out[ch] = dict(requests=reqs, bytes=total, empty=zero,
                   avg_ms=statistics.mean(lat) if lat else 0,
                   p95_ms=sorted(lat)[int(len(lat) * .95) - 1] if lat else 0,
                   max_ms=max(lat) if lat else 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8767")
    ap.add_argument("--chs", default=",".join(CAMS))
    ap.add_argument("--secs", type=float, default=10.0)
    ap.add_argument("--tick", type=int, default=140)
    a = ap.parse_args()
    chs = [c for c in a.chs.split(",") if c]

    # prime: one sync + one h264 so the pump is already tailing
    for ch in chs:
        try:
            b, _ = get(f"{a.base}/api/live/sync?ch={ch}")
            off = json.loads(b).get("offset", -1)
            if off >= 0:
                get(f"{a.base}/api/live/h264?ch={ch}&offset={off}")
        except Exception as e:
            print(f"prime {ch}: {e}")
    time.sleep(1.5)

    stop = threading.Event()
    out = {}
    th = [threading.Thread(target=one, args=(a.base, c, a.tick, stop, out))
          for c in chs]
    t0 = time.time()
    for t in th:
        t.start()
    time.sleep(a.secs)
    stop.set()
    for t in th:
        t.join(10)
    dur = time.time() - t0

    print(f"{len(chs)} ch x {a.secs:.0f}s, tick {a.tick} ms, wall {dur:.1f}s")
    print(f"{'channel':18}{'KB/s':>9}{'req':>6}{'empty':>7}"
          f"{'avg ms':>8}{'p95 ms':>8}{'max ms':>8}")
    tot = 0
    worst = 0
    for c in chs:
        d = out.get(c)
        if not d:
            print(f"{c:18}  (failed)")
            continue
        kbs = d["bytes"] / 1024 / dur
        tot += kbs
        worst = max(worst, d["p95_ms"])
        print(f"{c:18}{kbs:9.0f}{d['requests']:6}{d['empty']:7}"
              f"{d['avg_ms']:8.1f}{d['p95_ms']:8.1f}{d['max_ms']:8.1f}")
    print(f"{'TOTAL':18}{tot:9.0f} KB/s   worst p95 {worst:.0f} ms")


if __name__ == "__main__":
    main()
