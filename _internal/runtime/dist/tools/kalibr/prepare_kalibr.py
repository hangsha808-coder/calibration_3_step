"""Turn one capture session into everything Kalibr needs, in one command.

Why this exists: ``make_rosbag.py`` reads a hand-written ``spec.json``, which is a
bad interface -- the camera list, the distortion model per camera and the IMU
noise figures all already exist on disk (video resolutions + the factory
``camera_param_*.yaml``). This script derives them and writes the whole bundle::

    <out>/spec.json          input for make_rosbag.py
    <out>/aprilgrid.yaml     Kalibr target description
    <out>/imu.yaml           Kalibr IMU description
    <out>/run_camera.sh      docker command, models already matched to cameras
    <out>/run_imu.sh         docker command for cam-IMU

Distortion model selection: a camera whose factory calibration says
``equidistant`` (wide-angle / fisheye) gets ``pinhole-equi``; one that says
``radtan`` gets ``pinhole-radtan``. Resolution is the lookup key, so the choice
does not depend on the channel being named "mono" or "rgb".

Usage::

    # generate the bundle
    python tools/prepare_kalibr.py --session input/20260827_202901 \
        --out Calibration_results/calib --tag-size 0.088

    # after Kalibr finishes, compare its result with the factory calibration
    python tools/prepare_kalibr.py --compare Calibration_results/calib/camchain-xxx.yaml \
        --session input/20260827_202901
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

# The tools live in sub-packages now (calib/ check/ kalibr/ live/ selftest/ setup/),
# but they still import each other by bare module name. _paths.install() puts every
# one of those folders on sys.path, so `import frame_times` keeps working from here.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _paths import install as _install_tool_dirs  # noqa: E402
_install_tool_dirs()

from make_euroc import VIDEO_EXTS, IMAGE_EXTS, _find, _load_triplet, _scale_from_header  # noqa: E402

# Kalibr lives in a catkin workspace whose path differs between images
# (/catkin_ws, /root/catkin_ws, plain ROS install). Sourcing a hardcoded path
# breaks the run with a confusing "rosrun: command not found", so probe instead.
_SETUP_PROBE = (
    "  for f in /catkin_ws/devel/setup.bash /root/catkin_ws/devel/setup.bash \\\n"
    "           /opt/ros/kinetic/setup.bash /opt/ros/melodic/setup.bash; do\n"
    "    [ -f \"$f\" ] && . \"$f\"\n"
    "  done\n"
)

# Channel order for the camchain. Consecutive entries should share field of
# view, because Kalibr models the rig as a chain T_cn_cnm1 and needs overlap
# between neighbours. Device-natural order below: centre RGB bridged by the two
# fisheyes, then the mono ring. Reorder with --order if the report says a pair
# has no common observations.
DEFAULT_ORDER = [
    "rgb_left_camera",
    "rgb_middle_camera",
    "rgb_right_camera",
    "mono_left_camera1",
    "mono_left_camera2",
    "mono_right_camera1",
    "mono_right_camera2",
]

SKIP_HINTS = ("audio", "denoise", "bar_", "head_pose")

FALLBACK_IMU = {
    "accelerometer_noise_density": 0.006,
    "accelerometer_random_walk": 0.0002,
    "gyroscope_noise_density": 0.0004,
    "gyroscope_random_walk": 4.0e-06,
}

NUM = r"[-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?"


# ---------------------------------------------------------------- factory yaml
_RES_HEAD = re.compile(r"^\s*-?\s*resolution\s*:\s*\[\s*(\d+)\s*,\s*(\d+)\s*\]\s*$", re.M)
_SUBMODEL = re.compile(r"^\s+(equidistant|omni-radtan|radtan)\s*:\s*$", re.M)


def _model_block(model: str, piece: str) -> dict | None:
    """One ``model: {intrinsics, distortion_coeffs}`` pair from a yaml fragment.

    The unified model packs xi *inside* ``intrinsics`` on this firmware --
    ``[xi, fx, fy, cx, cy]`` -- while its ``distortion_coeffs`` hold the four
    Brown terms. Normalising that here means every downstream consumer sees the
    same layout the calibrator uses: K = fx/fy/cx/cy and D = [xi, k1, k2, p1, p2].
    """
    intr = re.search(r"intrinsics\s*:\s*\[([^\]]*)\]", piece)
    if not intr:
        return None
    nums = [float(v) for v in re.findall(NUM, intr.group(1))]
    dist = re.search(r"distortion_coeffs\s*:\s*\[([^\]]*)\]", piece)
    dcoef = [float(v) for v in re.findall(NUM, dist.group(1))] if dist else []
    if model == "omni-radtan":
        if len(nums) < 5:
            return None
        return {"model": "omni-radtan", "K": nums[1:5], "D": [nums[0]] + dcoef}
    if len(nums) < 4:
        return None
    return {"model": model, "K": nums[:4], "D": dcoef}


def _cam_entries(body: str) -> list[tuple[tuple[int, int], dict]]:
    """Every (resolution, model) calibration inside one camera block.

    Two layouts exist on disk and both are in use by the fleet:

      * flat  -- one ``resolution`` + one ``intrinsics`` per block (the mono ring
        and the UVC camera);
      * table -- a ``resolutions:`` list, one entry per capture size, and each
        entry carries *both* an ``equidistant`` and an ``omni-radtan`` fit (the
        two 2716x2716 fisheyes).
    """
    out: list[tuple[tuple[int, int], dict]] = []
    heads = list(_RES_HEAD.finditer(body))
    for k, m in enumerate(heads):
        end = heads[k + 1].start() if k + 1 < len(heads) else len(body)
        seg = body[m.end():end]
        subs = list(_SUBMODEL.finditer(seg))
        if not subs:
            continue
        key = (int(m.group(1)), int(m.group(2)))
        for j, sm in enumerate(subs):
            s_end = subs[j + 1].start() if j + 1 < len(subs) else len(seg)
            blk = _model_block(sm.group(1), seg[sm.end():s_end])
            if blk:
                out.append((key, blk))
    if out:
        return out
    # flat layout: model name comes from distortion_model, intrinsics are direct
    intr = re.search(r"intrinsics\s*:\s*\[([^\]]*)\]", body)
    if not intr:
        return out
    res = re.search(r"resolution\s*:\s*\[\s*(\d+)\s*,\s*(\d+)\s*\]", body)
    if not res:
        return out
    mm = re.search(r"distortion_model\s*:\s*(\w+)", body)
    blk = _model_block(mm.group(1) if mm else "radtan", body)
    if blk:
        out.append(((int(res.group(1)), int(res.group(2))), blk))
    return out


_NON_CAMERA_KEYS = {"resolutions", "resolution_params", "display", "imu",
                    "imu0", "cam_overlaps", "camera_model", "noise"}


def parse_factory(path: Path) -> dict:
    """Pull the few figures we need out of an OpenCV-style YAML.

    The file starts with ``%YAML:1.0`` and uses unquoted flow sequences, so a
    normal YAML loader refuses it; regex over the raw text is enough for model
    lookup, resolution lookup and IMU noise.
    """
    text = path.read_text(encoding="utf-8", errors="replace")
    info: dict = {"file": path.name, "imu": {}, "cameras": {}}

    for key in FALLBACK_IMU:
        m = re.search(rf"^{key}\s*:\s*({NUM})", text, re.M)
        if m:
            info["imu"][key] = float(m.group(1))

    # top-level blocks: a key at column 0 followed by an indented body. One block
    # = one camera, but the *order inside* differs between devices (some write
    # resolution before intrinsics, others after), so look for every field in the
    # whole body instead of slicing it by the resolution line.
    blocks = re.split(r"^(?=([A-Za-z_][\w]*):\s*$)", text, flags=re.M)
    for i in range(1, len(blocks), 2):
        name, body = blocks[i], blocks[i + 1]
        # the yaml also has top-level keys that *contain* a resolution table
        # (`resolutions:`) or a matrix (`T_cam_imu:`); parsing those as cameras
        # would register the same lens twice under a fake owner name
        if name in _NON_CAMERA_KEYS or name.startswith("T_"):
            continue
        for key, blk in _cam_entries(body):
            entry = info["cameras"].setdefault(
                key, {"model": blk["model"], "fx": [], "owners": [], "blocks": []})
            entry["owners"].append(name)
            entry["fx"].append(blk["K"][0])
            # the full K/D matters: the calibration seeds (and if needed constrains)
            # its fit with it, which is what keeps the polynomial sane outside the
            # angles the board actually covered
            entry["blocks"].append({"owner": name, **blk})
    # one model per resolution for the consumers that only look at "model":
    # prefer the unified fit for the fisheyes (see factory_prior)
    for entry in info["cameras"].values():
        if any(b["model"] == "omni-radtan" for b in entry["blocks"]):
            entry["model"] = "omni-radtan"
    return info


def factory_prior(factory: dict | None, size, owner=None, model=None) -> dict | None:
    """Factory K / D / model for a frame size, averaged over the lenses that share it.

    Several cameras of one device can report the same resolution (the four mono
    sensors are all 640x480), and their calibrations differ by <1 %. Averaging is
    good enough for a seed, and the per-lens spread is kept so the report can say
    how much the choice matters.
    """
    if not factory or not size:
        return None
    cams = factory.get("cameras") or {}
    key = (int(size[0]), int(size[1]))
    hit = cams.get(key)
    if not hit:
        # the encoder sometimes crops or pads a handful of rows (a 2016x1520
        # factory entry shows up as a 2016x1512 video on this device), so accept
        # a near match on the same width before giving up on the prior
        near = [(k, v) for k, v in cams.items()
                if k[0] == key[0] and v.get("blocks")
                and abs(k[1] - key[1]) <= max(16, 0.02 * key[1])]
        if near:
            key, hit = min(near, key=lambda kv: abs(kv[0][1] - key[1]))
    if not hit or not hit.get("blocks"):
        return None
    all_blocks = hit["blocks"]
    if owner:
        all_blocks = [b for b in all_blocks if b.get("owner") == owner]
    if model:
        model = {"pinhole-equi": "equidistant", "pinhole-radtan": "radtan"}.get(model, model)
        all_blocks = [b for b in all_blocks if b.get("model") == model]
    if not all_blocks:
        return None
    # Prefer the unified model when the vendor published one for this size. On the
    # 2716x2716 fisheyes the equidistant entry next to it is byte-identical across
    # 2716/1920/1568/1360 (only what it implies changes), i.e. a convenience fit,
    # whereas the omni entries are distinct per size -- they were calibrated.
    omni = [b for b in all_blocks if b["model"] == "omni-radtan"]
    blocks = omni or all_blocks
    K = [sum(b["K"][j] for b in blocks) / len(blocks) for j in range(4)]
    nD = max((len(b["D"]) for b in blocks), default=0)
    D = [sum((b["D"] + [0.0] * nD)[j] for b in blocks) / len(blocks)
         for j in range(nD)]
    model = blocks[0]["model"]
    name = {"equidistant": "pinhole-equi", "radtan": "pinhole-radtan",
            "omni-radtan": "omni-radtan"}.get(model, "pinhole-radtan")
    return {"model": name,
            "K": [[K[0], 0.0, K[2]], [0.0, K[1], K[3]], [0.0, 0.0, 1.0]],
            "D": D, "owners": hit["owners"], "resolution": list(key),
            "models_available": sorted({b["model"] for b in all_blocks}),
            "fx_spread_pct": (max(b["K"][0] for b in blocks)
                              - min(b["K"][0] for b in blocks)) / K[0] * 100}

def find_factory(session: Path) -> Path | None:
    for p in sorted(session.glob("camera_param*.yaml")):
        return p
    return None


# ------------------------------------------------------------------ probing
def probe_channels(session: Path) -> list[dict]:
    """One entry per camera-looking stream in the session."""
    names: list[str] = []
    for p in sorted(session.iterdir()):
        if not p.is_file() or p.suffix.lower() not in (VIDEO_EXTS | IMAGE_EXTS):
            continue
        if any(h in p.stem.lower() for h in SKIP_HINTS):
            continue
        if p.stem not in names:
            names.append(p.stem)
    for d in sorted(p for p in session.iterdir() if p.is_dir()):
        if any(d.rglob("*.mp4")):
            names.append(d.name)

    out = []
    for name in names:
        files = _find(session, name, VIDEO_EXTS | IMAGE_EXTS)
        if not files:
            continue
        w = h = 0
        dur = None
        if files[0].suffix.lower() in VIDEO_EXTS:
            try:
                import cv2  # noqa: PLC0415

                cap = cv2.VideoCapture(str(files[0]))
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                fps = cap.get(cv2.CAP_PROP_FPS) or 0
                n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                dur = round(n / fps, 1) if fps else None
                cap.release()
            except Exception as exc:  # noqa: BLE001
                print(f"[warn] cannot probe {name}: {exc}", file=sys.stderr)
        out.append({"channel": name, "files": len(files),
                    "kind": "video" if files[0].suffix.lower() in VIDEO_EXTS else "images",
                    "width": w, "height": h, "duration_s": dur})
    return out


def pick_model(cam: dict, factory: dict | None, override: str | None) -> tuple[str, str]:
    if override:
        return override, "command line"
    res = (cam["width"], cam["height"])
    if factory and res in factory["cameras"]:
        m = factory["cameras"][res]["model"]
        names = {"equidistant": "pinhole-equi", "radtan": "pinhole-radtan",
                 "omni-radtan": "omni-radtan"}
        return names.get(m, "pinhole-radtan"), f"factory yaml {res[0]}x{res[1]}"
    # heuristic fallback: square sensor almost always means a fisheye
    if cam["width"] and cam["width"] == cam["height"]:
        return "pinhole-equi", "square sensor heuristic"
    return "pinhole-radtan", "default (verify with the report)"


# ------------------------------------------------------------------- writing
def _mount_path(p: Path) -> str:
    """Render a host path the way the container must see it.

    The docker commands are meant to be pasted into a WSL/Linux shell, where a
    Windows path such as ``C:\\WorkData\\x`` is meaningless. Inside WSL the same
    directory is ``/mnt/c/WorkData/x``.
    """
    s = str(p.resolve())
    m = re.match(r"^([A-Za-z]):[\\/](.*)$", s)
    if m:
        return f"/mnt/{m.group(1).lower()}/{m.group(2).replace(chr(92), '/')}"
    return s


def write_bundle(session: Path, out: Path, args) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    factory_path = find_factory(session)
    factory = parse_factory(factory_path) if factory_path else None
    if not factory:
        print("[warn] no camera_param*.yaml: models and IMU noise fall back to "
              "defaults, verify them by hand", file=sys.stderr)

    chans = probe_channels(session)
    if not chans:
        raise SystemExit(f"no camera streams found in {session}")

    by_name = {c["channel"]: c for c in chans}
    order = [n for n in (args.order or DEFAULT_ORDER) if n in by_name]
    order += [n for n in by_name if n not in order]
    missing = [n for n in (args.order or DEFAULT_ORDER) if n not in by_name]

    cams, models = [], []
    for cid, name in enumerate(order, start=1):
        c = by_name[name]
        override = None
        if args.models:
            if cid - 1 >= len(args.models):
                raise SystemExit(f"--models has {len(args.models)} entries but the "
                                 f"session has {len(order)} cameras")
            override = args.models[cid - 1]
        model, why = pick_model(c, factory, override)
        cams.append({"camera_id": cid, "name": name, "channel": name, "model": model,
                     "width": c["width"], "height": c["height"],
                     "duration_s": c["duration_s"], "model_source": why})
        models.append(model)

    spec = {
        "session_dir": str(session.resolve()),
        "out_bag": str((out / "session.bag").resolve()),
        "fps": args.fps,
        "max_frames": 0,
        "cameras": [{"camera_id": c["camera_id"], "name": c["name"], "channel": c["channel"]}
                    for c in cams],
    }
    if args.window:
        # trim while writing the bag: decoding 7x1360px streams for the whole
        # take and letting Kalibr cut it later wastes tens of gigabytes
        spec["start_s"], spec["duration_s"] = float(args.window[0]), float(args.window[1] - args.window[0])
    (out / "spec.json").write_text(json.dumps(spec, indent=2, ensure_ascii=False) + "\n",
                                   encoding="utf-8")

    (out / "aprilgrid.yaml").write_text(
        "target_type: 'aprilgrid'\n"
        f"tagCols: {args.tag_cols}\n"
        f"tagRows: {args.tag_rows}\n"
        f"tagSize: {args.tag_size}      # measured with calipers, metres\n"
        f"tagSpacing: {args.tag_spacing}\n",
        encoding="utf-8")

    # IMU: rate measured from the logs, noise from the factory calibration
    acc = _find(session, "acc", {".csv", ".txt"})
    gyro = _find(session, "gyro", {".csv", ".txt"})
    rate = 200.0
    rows = None
    if gyro:
        g = []
        for f in gyro:
            g.extend(_load_triplet(f))
        if len(g) > 1:
            from make_euroc import _ns_column  # noqa: PLC0415

            gn = _ns_column(g, _scale_from_header(gyro[0]))
            span = (gn[-1][0] - gn[0][0]) / 1e9
            if span > 0:
                rate = round(len(g) / span, 1)
            rows = len(g)

    noise = dict(FALLBACK_IMU)
    if factory and factory["imu"]:
        noise.update(factory["imu"])
    (out / "imu.yaml").write_text(
        "rostopic: /imu0\n"
        f"update_rate: {rate}\n"
        f"accelerometer_noise_density: {noise['accelerometer_noise_density']}\n"
        f"accelerometer_random_walk: {noise['accelerometer_random_walk']}\n"
        f"gyroscope_noise_density: {noise['gyroscope_noise_density']}\n"
        f"gyroscope_random_walk: {noise['gyroscope_random_walk']}\n",
        encoding="utf-8")

    topics = " ".join(f"/cam{c['camera_id']}/image_raw" for c in cams)
    model_line = " ".join(models)
    window = ""
    mounts = f"{_mount_path(out)}:/data"

    (out / "run_camera.sh").write_text(
        "#!/usr/bin/env bash\n"
        "# Stage 1: camera-only calibration -> camchain-session.yaml\n"
        "# Run this INSIDE WSL/Linux (a Windows path cannot be mounted this way).\n"
        "set -euo pipefail\n"
        "# -w /data matters: kalibr writes its yaml/pdf into the CURRENT directory,\n"
        "# and --rm would throw those away if cwd were the container root.\n"
        f"docker run --rm -w /data -v {mounts} {args.image} bash -lc '\n"
        f"{_SETUP_PROBE}"
        "  rosrun kalibr kalibr_calibrate_cameras \\\n"
        "      --bag /data/session.bag \\\n"
        f"      --topics {topics} \\\n"
        f"      --models {model_line} \\\n"
        "      --target /data/aprilgrid.yaml \\\n"
        f"{window}"
        "      --dont-show-report\n"
        "'\n",
        encoding="utf-8")

    (out / "run_imu.sh").write_text(
        "#!/usr/bin/env bash\n"
        "# Stage 2: camera-IMU joint calibration. Needs camchain-session.yaml from stage 1.\n"
        "# Run this INSIDE WSL/Linux.\n"
        "set -euo pipefail\n"
        f"docker run --rm -w /data -v {mounts} {args.image} bash -lc '\n"
        f"{_SETUP_PROBE}"
        "  rosrun kalibr kalibr_calibrate_imu_camera \\\n"
        "      --bag /data/session.bag \\\n"
        "      --cams /data/camchain-session.yaml \\\n"
        "      --imu /data/imu.yaml \\\n"
        "      --target /data/aprilgrid.yaml \\\n"
        f"{window}"
        "      --dont-show-report\n"
        "'\n",
        encoding="utf-8")
    for s in ("run_camera.sh", "run_imu.sh"):
        (out / s).chmod(0o755)

    summary = {
        "out": str(out.resolve()),
        "session": str(session.resolve()),
        "factory_yaml": factory_path.name if factory_path else None,
        "cameras": cams,
        "missing_channels": missing,
        "imu": {"rows": rows, "rate_hz": rate, "has_gyro": bool(gyro),
                "has_acc": bool(acc), "noise_source": "factory" if factory and factory["imu"] else "default"},
        "files": ["spec.json", "aprilgrid.yaml", "imu.yaml", "run_camera.sh", "run_imu.sh"],
    }
    (out / "prepare_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


# ------------------------------------------------------------------ comparing
def _yaml_blocks(path: Path) -> dict:
    """Minimal reader for Kalibr camchain output (no pyyaml dependency)."""
    text = path.read_text(encoding="utf-8", errors="replace")
    out, cur = {}, None
    for line in text.splitlines():
        m = re.match(r"^(\w+):\s*$", line)
        if m:
            cur = m.group(1)
            out[cur] = {}
            continue
        if cur is None:
            continue
        m = re.match(rf"^\s{{2}}(\w+):\s*(.+)$", line)
        if not m:
            continue
        key, val = m.group(1), m.group(2).strip()
        nums = re.findall(NUM, val)
        out[cur][key] = [float(n) for n in nums] if nums else val
    return out


def compare(camchain: Path, session: Path) -> dict:
    got = _yaml_blocks(camchain)
    fp = find_factory(session)
    ref = parse_factory(fp) if fp else None
    rows = []
    for key, blk in got.items():
        intr = blk.get("intrinsics") or []
        model = blk.get("camera_model", "?")
        dist = blk.get("distortion_model", "?")
        res = blk.get("resolution") or []
        entry = {"camera": key, "model": f"{model}-{dist}", "intrinsics": intr,
                 "resolution": res, "factory": None, "delta_fx_pct": None}
        if ref and len(res) == 2 and res[0]:
            hit = ref["cameras"].get((int(res[0]), int(res[1])))
            if hit and len(intr) >= 1:
                fx_list = hit.get("fx") or []
                entry["factory"] = {"model": hit["model"], "owners": hit["owners"][:4],
                                    "fx": [round(v, 2) for v in fx_list]}
                if fx_list:
                    # several lenses can share a resolution; compare against the
                    # mean and report the spread so a wrong lens is visible
                    mean_fx = sum(fx_list) / len(fx_list)
                    entry["delta_fx_pct"] = round((intr[0] - mean_fx) / mean_fx * 100, 2)
                    entry["factory_fx_spread_pct"] = round(
                        (max(fx_list) - min(fx_list)) / mean_fx * 100, 2)
        rows.append(entry)
    return {"camchain": str(camchain), "cameras": rows,
            "factory_yaml": fp.name if fp else None}


# ----------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", help="capture session directory")
    ap.add_argument("--out", default="Calibration_results/calib", help="output bundle directory")
    ap.add_argument("--compare", help="compare a Kalibr camchain yaml with the factory calibration")
    ap.add_argument("--fps", type=float, default=4.0,
                    help="frame rate written into the bag (Kalibr's docs recommend 4 Hz "
                         "for calibration; 10 Hz triples the bag size for no accuracy gain)")
    ap.add_argument("--tag-size", type=float, default=0.088, help="AprilTag edge length, metres")
    ap.add_argument("--tag-cols", type=int, default=6)
    ap.add_argument("--tag-rows", type=int, default=6)
    ap.add_argument("--tag-spacing", type=float, default=0.3)
    ap.add_argument("--window", type=float, nargs=2, metavar=("FROM", "TO"),
                    help="use only this time slice of the bag, in seconds")
    ap.add_argument("--models", nargs="*", help="override the model list, same order as channels")
    ap.add_argument("--order", nargs="*", help="override the channel order")
    ap.add_argument("--image", default="stereolabs/kalibr:latest")
    args = ap.parse_args(argv)

    if not args.session:
        ap.error("--session is required")
    session = Path(args.session).expanduser()
    if not session.is_dir():
        raise SystemExit(f"session not found: {session}")

    if args.compare:
        print(json.dumps(compare(Path(args.compare).expanduser(), session),
                         indent=2, ensure_ascii=False))
        return 0

    summary = write_bundle(session, Path(args.out).expanduser(), args)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
