"""Local dual camera/IMU inputs -> cloud camera-IMU solve -> per-model exports.

Saved recording metadata defines the target. Factory data initializes only
T_cam_imu; camera and IMU intrinsics come from this recording's local solve.
"""
from __future__ import annotations

import json
import hashlib
import ast
import math
import os
import re
import shutil
import time
import zipfile
from pathlib import Path
from urllib.parse import quote

import bundle_core as core  # job framework, paths, HTTP
import calib_local          # the camera + six-face solve this file consumes
import board_config
from compatibility.imu_csv import write_upload_file

# ---------------------------------------------------------------------------
# contract
# ---------------------------------------------------------------------------

CALIB_DEFAULT = {
    "protocol": "http",
    "host": "8.149.140.93",
    "port": 80,
    "jobs_path": "/v1/calibration/jobs",
    "poll_s": 5,
    "request_timeout_s": 60,
    "imucam_timeout_s": 3600,
}

# Only the RGB fisheye pair is calibrated. It is the 1360x1360 / 121 deg
# equidistant pair (rgb0/rgb1) and it is what this project means by "the fisheye".
# The grey cam1/cam3 pair is a different thing entirely - 640x480 pinhole+radtan,
# 106 deg - and must not be substituted for it: a pinhole-radtan block in a
# fisheye slot compares as garbage and Kalibr rejects it outright. It used to be
# listed here as an alternative pair, which is how SLAM ended up being fed
# pinhole extrinsics while the docs talked about fisheye.
CAMERA_SETS = {
    "fisheye-rgb": (("rgb_left_camera", "rgb0"), ("rgb_right_camera", "rgb1")),
}
CAMERA_SET_DEFAULT = "fisheye-rgb"

CAMERAS = tuple(pair[0] for pair in CAMERA_SETS[CAMERA_SET_DEFAULT])
TAKES = {"imu-cam": "Relative_pose"}

# device channel -> factory yaml block (same mapping the server adapter uses)
ALIAS = {pair[0]: pair[1] for pair in CAMERA_SETS[CAMERA_SET_DEFAULT]}


def use_camera_set(name: str | None) -> str:
    """Select which fisheye pair this run calibrates; returns the key in effect."""
    global CAMERAS, ALIAS
    key = name if name in CAMERA_SETS else CAMERA_SET_DEFAULT
    CAMERAS = tuple(pair[0] for pair in CAMERA_SETS[key])
    ALIAS = {pair[0]: pair[1] for pair in CAMERA_SETS[key]}
    return key

STALE_S = 6 * 3600


def service_cfg(cfg: dict | None = None) -> dict:
    return {**CALIB_DEFAULT, **(cfg or {})}


def _svc_host(svc: dict) -> tuple[str, int]:
    return str(svc.get("host") or ""), int(svc.get("port") or 0)


def probe(svc: dict) -> dict:
    """Cheap reachability probe: /health lives on the same port as the jobs."""
    host, port = _svc_host(svc)
    if not host or not port:
        return {"ok": False, "error": "host/port empty"}
    t0 = time.time()
    try:
        conn = core._conn({"host": host, "port": port,
                         "request_timeout_s": svc.get("request_timeout_s") or 20})
        conn.request("GET", "/health", headers={"Connection": "close"})
        r = conn.getresponse()
        body = r.read().decode("utf-8", "replace")
        conn.close()
        return {"ok": r.status == 200, "status": r.status, "ms": round((time.time() - t0) * 1000),
                "body": body[:200]}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": str(exc)}


# ---------------------------------------------------------------------------
# a very small YAML reader - the packaged app ships no PyYAML
# ---------------------------------------------------------------------------

def _floats(text: str) -> list[float]:
    out = []
    for part in text.strip().strip("[]").replace(",", " ").split():
        try:
            out.append(float(part))
        except ValueError:
            pass
    return out


def _blocks(path: Path) -> dict:
    """Very small YAML reader for the two files Kalibr/we care about.

    Handles what both writers actually emit: ``key: [1, 2]`` flow lists, flow
    lists wrapped over several lines (the factory file does this for 4x4
    matrices), and Kalibr's block style ``T_cn_cnm1:`` followed by ``- [..]``
    rows. Anything else is kept as text and ignored by the callers.
    """
    out: dict[str, dict] = {}
    cur: str | None = None
    pend: str | None = None
    buf: list[str] = []
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if not line.strip() or line.lstrip().startswith("%YAML"):
            continue
        if line[0] not in " \t" and line.rstrip().endswith(":") and "[" not in line:
            cur = line.strip()[:-1]
            out.setdefault(cur, {})
            pend, buf = cur, []
            continue
        if cur is None:
            continue
        body = line.strip()
        if pend is not None and body.startswith("- "):
            # Kalibr's block style: one complete row per line
            row = out[cur].get(pend)
            if not isinstance(row, list):
                row = out[cur][pend] = []
            row.append(_floats(body[2:]))
            continue
        if pend is not None and (buf or body.startswith("[")) and ":" not in body:
            # a flow list wrapped over lines (the factory writes 4x4 like this:
            # only the first line opens the bracket, the rest are bare numbers)
            buf.append(body)
            if "]" in body:
                out[cur][pend] = _floats(" ".join(buf))
                pend, buf = None, []
            continue
        if ":" not in body:
            continue
        key, _, value = body.partition(":")
        key, value = key.strip(), value.strip()
        if not value:
            pend, buf = key, []
            out[cur][key] = []
        elif value.startswith("["):
            if "]" in value:
                out[cur][key] = _floats(value)
                pend, buf = None, []
            else:
                pend, buf = key, [value]
        else:
            out[cur][key] = value
            pend, buf = None, []
    return out


def read_camchain(path: Path) -> dict:
    """``{cam0: {intrinsics, distortion_coeffs, resolution, T_cn_cnm1, T_cam_imu}}``."""
    try:
        import yaml  # noqa: PLC0415
        data = yaml.safe_load(path.read_text(encoding="utf-8", errors="replace"))
        if isinstance(data, dict):
            return data
    except Exception:  # noqa: BLE001 - retain support for loose legacy YAML
        pass
    return _blocks(path)


def read_factory(path: Path) -> dict:
    """The device's own camera_param yaml, blocks by name (cam1, cam3, ...).

    Prefers PyYAML: the rgb0/rgb1 blocks are `resolutions:` lists of dicts with a
    nested equidistant/omni-radtan model per size - far beyond the loose indented
    parser, which flattens those sub-blocks into the parent and mixes the
    omni-radtan xi (1.23) in as a focal length. The file also opens with a
    malformed `%YAML:1.0` directive (colon, not space) that safe_load rejects,
    so the first line is dropped when it starts with '%'.
    """
    try:
        import yaml  # noqa: PLC0415
        raw = path.read_text(encoding="utf-8", errors="replace")
        if raw.lstrip().startswith("%"):
            raw = raw.split("\n", 1)[1]
        data = yaml.safe_load(raw)
        if isinstance(data, dict):
            return data
    except Exception:  # noqa: BLE001 - fall back to the loose parser
        pass
    result = _blocks(path)
    # Lightweight builds have no PyYAML. IMU factory fields are top-level flow
    # lists/scalars; the camera block parser used to drop all of them.
    for line in path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        if not line or line[0].isspace() or line.startswith(("#", "%")) or ":" not in line:
            continue
        key, value = line.split(":", 1)
        value = value.split("#", 1)[0].strip()
        if value:
            try:
                result[key.strip()] = ast.literal_eval(value)
            except (ValueError, SyntaxError):
                result[key.strip()] = value
    return result


def _mat(values, n: int = 4):
    """Flatten whatever shape a 4x4 came in (16 numbers, 4 rows, nested)."""
    if not values:
        return None
    if isinstance(values[0], (list, tuple)):
        flat = [float(x) for row in values for x in row]
    else:
        flat = [float(x) for x in values]
    if len(flat) < n * n:
        return None
    return [flat[i * n:(i + 1) * n] for i in range(n)]


def _rot_angle_deg(a, b) -> float | None:
    """Angle of the relative rotation a^T b, in degrees."""
    if not a or not b:
        return None
    r = [[sum(a[k][i] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    tr = r[0][0] + r[1][1] + r[2][2]
    return round(math.degrees(math.acos(max(-1.0, min(1.0, (tr - 1) / 2)))), 3)


def _trans(t) -> list[float] | None:
    m = _mat(t)
    return [m[0][3], m[1][3], m[2][3]] if m else None


def _rot_parts(R):
    """Split a 3x3 rotation into the three numbers a human can check.

    A bare angle says *how much* two attitudes differ but not *about what*, and
    on this rig almost all of it is one axis, so the scalar hides the useful
    part. Returns (roll, pitch, yaw) in degrees of the XYZ Euler decomposition
    plus the angle and unit axis of the rotation itself.
    """
    if not R or len(R) < 3:
        return None
    r00, r01, r02 = R[0][0], R[0][1], R[0][2]
    r10, r11, r12 = R[1][0], R[1][1], R[1][2]
    r20, r21, r22 = R[2][0], R[2][1], R[2][2]
    sy = math.sqrt(r00 * r00 + r10 * r10)
    if sy > 1e-6:
        roll = math.atan2(r21, r22)
        pitch = math.atan2(-r20, sy)
        yaw = math.atan2(r10, r00)
    else:                                    # gimbal lock: pitch is +-90 deg
        roll = math.atan2(-r12, r11)
        pitch = math.atan2(-r20, sy)
        yaw = 0.0
    return [round(math.degrees(v), 2) for v in (roll, pitch, yaw)]


def _rot_axis_deg(a, b):
    """Angle and unit axis of the relative rotation between two 4x4 poses.

    The axis matters: a 0.16 deg difference about x is a different repair than
    the same 0.16 deg about z. Computed from the skew part of R - R^T, which is
    exact for the small differences this report deals with.
    """
    if not a or not b:
        return None, None
    try:
        rel = [[sum(a[k][i] * b[k][j] for k in range(3)) for j in range(3)]
               for i in range(3)]
        tr = rel[0][0] + rel[1][1] + rel[2][2]
        ang = math.acos(max(-1.0, min(1.0, (tr - 1) / 2)))
        ax = [rel[2][1] - rel[1][2], rel[0][2] - rel[2][0], rel[1][0] - rel[0][1]]
        n = math.sqrt(sum(v * v for v in ax))
        if n < 1e-9:
            return round(math.degrees(ang), 3), None
        return round(math.degrees(ang), 3), [round(v / n, 4) for v in ax]
    except Exception:  # noqa: BLE001
        return None, None


def _norm(v) -> float | None:
    return round(math.sqrt(sum(x * x for x in v)), 6) if v else None


def _rel(pct: float, ref: float) -> float | None:
    return round(100.0 * (pct - ref) / ref, 2) if ref else None


# ---------------------------------------------------------------------------
# packing
# ---------------------------------------------------------------------------

def _take(bundle: Path, take: str) -> Path | None:
    for cand in (bundle / take, bundle / bundle.name / take):
        if cand.is_dir():
            return cand
    for cand in bundle.glob(f"*/{take}"):
        if cand.is_dir():
            return cand
    return None


def board_of(bundle: Path, opts: dict | None = None) -> dict:
    return board_config.resolve(bundle, (opts or {}).get('board') or None)


def _factory_yaml(bundle: Path, take: Path) -> Path | None:
    """The device's *vendor* yaml: the take's copy, else any copy on the shelf.

    The take is authoritative (it travelled with this very capture); the shelf is
    the fallback for a bundle whose take was pruned to save space. This is the
    vendor file the device shipped with - not a calibration we measured - so it
    is legitimate to take from the shelf even when this bundle has nothing: the
    fallback is still *this device's own* file, and the result records
    ``seed_source="factory"`` so nobody mistakes it for our solve.
    """
    hit = next(iter(sorted(take.glob("camera_param_*.y*ml"))), None)
    if hit is None:
        hit = next((p for p in sorted(bundle.rglob("camera_param_*.y*ml"))
                    if not {core.CALIB_DIR, core.SLAM_DIR, core._LEGACY_ANN} & set(p.parts)),
                   None)
    if hit is None:
        # Newest run first: the shelf now holds one folder per calibration, so
        # the vendor copy is inside a timestamped run rather than at the top.
        for entry in calib_local.shelf_runs(core._serial(bundle)):
            cand = Path(entry["dir"]) / "01-factory.yaml"
            if cand.is_file():
                hit = cand
                break
    return hit


def _pack(bundle: Path, take_name: str, out: Path, board: dict,
          camchain: Path, camera_model: str) -> dict:
    """Freeze this model's measured inputs and the Relative_pose recording."""
    take = _take(bundle, take_name)
    if take is None:
        raise RuntimeError(f"take '{take_name}' not found in {bundle.name}")
    board_config.assert_same(board_of(bundle), board)
    model_dir = core.calib_local(bundle) / "models" / camera_model
    report = model_dir / "calibration_report.json"
    board_config.assert_same(board, json.loads(report.read_text(encoding="utf-8"))["target"])
    picked = model_dir / "camera_param.yaml"
    reference = _full_factory_of(bundle) or _factory_yaml(bundle, take)
    intrinsics = core._local_artifact(bundle, "imu0_intrinsics.yaml")
    if reference is None or intrinsics is None:
        raise RuntimeError("factory pose reference and measured IMU intrinsics are required")
    pairs = [(take / f"{ch}{ext}", f"{ch}{ext}") for ch in CAMERAS for ext in (".mp4", ".csv")]
    pairs += [(take / name, name) for name in ("gyro_head.csv", "acc_head.csv")]
    pairs += [(picked, "camera_param.yaml"), (reference, "factory_reference.yaml"),
              (intrinsics, "imu0_intrinsics.yaml"), (camchain, "camchain.yaml"),
              (report, "local_report.json")]
    missing = [str(src) for src, _ in pairs if not src.is_file()]
    if missing:
        raise RuntimeError("calibration input missing: " + ", ".join(missing))
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".part")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED, allowZip64=True) as archive:
        for src, arc in pairs:
            write_upload_file(archive, src, f"{bundle.name}/{arc}")
        archive.writestr(f"{bundle.name}/bundle.json", json.dumps({
            "sn": core._serial(bundle), "board": board,
            "camera_model": camera_model, "pose_initialization": "factory"}, ensure_ascii=False))
    os.replace(tmp, out)
    return {"zip": out, "mb": round(out.stat().st_size / 1e6, 1), "files": len(pairs) + 1,
            "seed_source": "ours", "seed_file": "camera_param.yaml"}


# ---------------------------------------------------------------------------
# one job on the calibration endpoint
# ---------------------------------------------------------------------------

def _submit(svc: dict, archive: Path, meta: dict, progress=None) -> tuple[str, dict]:
    fields = {"profile": "calibration", "metadata": json.dumps(meta, ensure_ascii=False)}
    status, body, text = core._post_multipart(
        svc, str(svc["jobs_path"]), fields, [(archive, archive.name)],
        progress=progress, timeout=float(svc.get("request_timeout_s") or 60) * 6)
    if status >= 300 or not isinstance(body, dict) or not body.get("job_id"):
        raise RuntimeError(f"submit rejected ({status}): {(text or '')[:200]}")
    return str(body["job_id"]), body


# How many consecutive 404s mean "this key will never exist" rather than "the
# server is still unpacking". Two is enough: the record is written before the POST
# returns, so a key that is missing twice in a row is missing for good.
_POLL_MISSES_MAX = 2


def _poll(svc: dict, key: str, deadline: float, on_tick=None) -> dict:
    """Poll one job until it settles. ``key`` is the bundle name, not a job id.

    The service keys every record by the multipart filename (``bundle_key()`` in
    server_common.py): ``GET /v1/calibration/jobs/<bundle>``. It does *not* serve
    ``/jobs/<job_id>`` - that answers 404 - which is why this takes the bundle
    name and the job id is filed only as provenance.

    Three outcomes, and they used to be two:

    0        network fault. The deadline is paused, so an outage mid-run does not
             fail a job the server is still working on (capped at a day).
    404      the server has no record under this key. Retried a couple of times,
             then raised: the alternative is what happened on 2026-11-08, where a
             bundle sat "uploading" for 24 minutes because every poll 404'd and
             nothing treated it as an error, while the result was on the server the
             whole time.
    200      a real answer; a terminal status ends the wait.
    """
    path = f"{str(svc['jobs_path']).rstrip('/')}/{key}"
    last: dict = {}
    outage_started: float | None = None
    misses = 0
    while True:
        status, body, _txt = core._get_json(svc, path, timeout=float(svc.get("request_timeout_s") or 60))
        if status == 0:
            # _get_json reports a network fault as status 0 (server errors come
            # back with a real status code) - pause the deadline, wait, reconnect
            if outage_started is None:
                outage_started = time.time()
                core.log(f"calib: poll unreachable ({body.get('error')}); pausing the timer")
            if time.time() - outage_started > 86400:
                raise TimeoutError(f"job {key}: server unreachable for over a day")
            time.sleep(min(60.0, max(2.0, float(svc.get("poll_s") or 5))))
            continue
        outage_started = None
        if status == 404:
            misses += 1
            detail = str((body or {}).get("error") or "")[:120]
            if misses >= _POLL_MISSES_MAX:
                raise RuntimeError(
                    f"服务端没有 {key} 这个任务（404 {detail}）：上传的文件名和包名不一致，"
                    f"或这次上传根本没落到服务端。任务不会被等到了，请重传。")
            core.log(f"calib: {key} not on the server yet (404 {detail}); "
                   f"retry {misses}/{_POLL_MISSES_MAX}")
            time.sleep(max(2.0, float(svc.get("poll_s") or 5)))
            continue
        misses = 0
        if time.time() >= deadline:
            raise TimeoutError(f"job {key} still running after the deadline")
        if status == 200 and isinstance(body, dict):
            last = body
            st = str(body.get("status") or "").lower()
            if on_tick:
                on_tick(body)
            if st in ("succeeded", "failed", "validated", "cancelled", "canceled"):
                return body
        elif status >= 400:
            raise RuntimeError(f"服务端查询 {key} 返回 {status}："
                               f"{str((body or {}).get('error') or _txt)[:160]}")
        time.sleep(max(2.0, float(svc.get("poll_s") or 5)))


def _fetch(svc: dict, key: str, names: list[str], dest: Path) -> list[str]:
    """Pull named artifacts out of one job's output directory.

    ``key`` is the bundle name, the same key the job was polled under - the
    artifact endpoint resolves inside ``output/<bundle>/``.

    Every file retries through outages (backoff up to a minute, bounded by
    NET_RETRY_MAX_S); a dropped link must not silently drop a result file. A 404
    is different: it means Kalibr never wrote that name, so it is recorded in
    ``dest/_missing.txt`` rather than swallowed - an empty download must be
    distinguishable from a download that lost files.
    """
    base = str(svc["jobs_path"]).rstrip("/")
    dest.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    missing: list[str] = []
    for name in names:
        rel = str(name).strip("/")
        if not rel or ".." in rel.split("/"):
            continue
        attempt = 0
        while True:
            try:
                conn = core._conn(svc)
                conn.request("GET", f"{base}/{key}/files/{quote(rel)}",
                             headers={"Connection": "close"})
                r = conn.getresponse()
                blob = r.read()
                conn.close()
                if 200 <= r.status < 300 and blob:
                    target = dest / rel.split("/")[-1]
                    target.write_bytes(blob)
                    saved.append(target.name)
                    break
                if r.status == 404:
                    # Not fatal - Kalibr does not always write every derived name -
                    # but not silent either. It used to be a bare break, so a whole
                    # failed download looked like "succeeded, 0 files".
                    missing.append(rel)
                    core.log(f"calib: artifact {rel} absent on the server (404)")
                    break
            except OSError as exc:  # noqa: BLE001
                pass
            cap = float(os.getenv("NET_RETRY_MAX_S", "86400"))
            if attempt * 2 >= cap:
                core.log(f"calib: fetch {rel} gave up after {cap}s of retries")
                break
            wait = min(60.0, 2.0 * (2 ** min(attempt, 5)))
            core.log(f"calib: fetch {rel} interrupted; retrying in {wait:.0f}s")
            time.sleep(wait)
            attempt += 1
    if missing:
        try:
            (dest / "_missing.txt").write_text("\n".join(missing) + "\n", encoding="utf-8")
        except OSError:
            pass
    return saved


def _artifact_names(found: list[str], prefix: str) -> tuple[list[str], str]:
    """Every file a Kalibr step produced, including the ones it does not list.

    The adapter reports only ``camchain-*``, ``imu-*`` and ``*.pdf``; the numeric
    report ``results-*.txt`` - the one that carries the reprojection sigma the
    verdict needs - is written by Kalibr itself and never appears there. So the
    bag name is recovered from the camchain and the rest of the names derived.
    """
    main = next((n for n in found if n.startswith(prefix)), "")
    bag = ""
    if main:
        tail = main[len(prefix):]
        if "." in tail:
            bag = tail.rsplit(".", 1)[0]
    names = [n for n in found if n.endswith((".yaml", ".yml", ".pdf", ".txt"))]
    if bag:
        kind = "cam" if prefix == "camchain-" else "imucam"
        names += [f"results-{kind}-{bag}.txt", f"report-{kind}-{bag}.pdf"]
        if kind == "imucam":
            names.append(f"imu-{bag}.yaml")
    names += ["result.json", "adapter_result.json", "manifest.json", "pose_prior.json", "kalibr.log"]
    seen, out = set(), []
    for n in names:
        rel = str(n).strip("/")
        if rel and rel not in seen and ".." not in rel.split("/"):
            seen.add(rel)
            out.append(rel)
    return out, bag


def _inventory(dest: Path, step: str) -> list[dict]:
    out = []
    for p in sorted(dest.rglob("*")):
        if p.is_file() and p.suffix != ".bag":
            out.append({"name": p.name, "step": step,
                        "kb": round(p.stat().st_size / 1024, 1)})
    return out


def _remote_json(svc: dict, key: str) -> dict:
    """The job's own result.json, addressed by the same key as the poll."""
    base = str(svc["jobs_path"]).rstrip("/")
    try:
        conn = core._conn(svc)
        conn.request("GET", f"{base}/{key}/files/result.json", headers={"Connection": "close"})
        r = conn.getresponse()
        blob = r.read()
        conn.close()
        if r.status < 300 and blob:
            return json.loads(blob.decode("utf-8", "replace"))
    except Exception:  # noqa: BLE001
        pass
    return {}


# ---------------------------------------------------------------------------
# comparison
# ---------------------------------------------------------------------------

def _full_factory_of(bundle: Path) -> Path | None:
    """The device's untrimmed factory yaml for this bundle's serial, if present.

    Two files describe the same device and they are not interchangeable:

      Original_result/<sn>_<stamp>.yaml   every resolution, BOTH camera models
                                          (equidistant and omni-radtan), and the
                                          real T_cn_cnm1 for the pair
      <bundle>/.../camera_param_<sn>.yaml one resolution, one model, extrinsics
                                          recomputed for that take

    Comparing a solve against the second answers "does Kalibr match our own
    export", not "does it match the factory". They differ a lot here: the real
    baseline is 64.14 mm while the bundled copy says 48.40 mm, which made a
    correct solve look 16 % wrong and sent us chasing a board-size bug.
    """
    sn = core._serial(bundle)
    if not sn:
        return None
    d = Path(core.CTX.get("original_dir") or (Path(core.CTX.get("root") or ".") / "Original_result"))
    if not d.is_dir():
        return None
    hits = sorted(d.glob(f"{sn}_*.y*ml"))
    return hits[-1] if hits else None


def _intr_by_role(block: dict) -> dict:
    """Name the intrinsics of one camera block, whatever model it uses.

    Two layouts are in play and they do not agree on the order:

        pinhole / equidistant   4 values: fx, fy, cx, cy
        omni / omni-radtan      5 values: xi, fx, fy, cx, cy

    Reading position 0 as fx is correct only for the first. On an omni block it
    reads xi instead - which is how the report ended up comparing a solved focal
    length of 381 px against "factory fx = 1.268": that 1.268 is xi, and the real
    factory fx is 866.7. Every focal-length verdict after that was meaningless.
    """
    intr = [float(v) for v in (block.get("intrinsics") or [])]
    model = str(block.get("distortion_model") or "").lower()
    is_omni = (model in ("omni", "omni-radtan") or block.get("camera_model") == "omni") and len(intr) >= 5
    if is_omni:
        return {"xi": intr[0], "fx": intr[1], "fy": intr[2],
                "cx": intr[3], "cy": intr[4], "model": "omni-radtan", "omni": True}
    if len(intr) >= 4:
        return {"fx": intr[0], "fy": intr[1], "cx": intr[2], "cy": intr[3],
                "model": model, "omni": False}
    return {"model": model, "omni": False}


def _cam_row(kal: dict, fac: dict, label: str) -> dict:
    kf = _intr_by_role(kal)
    ff = _intr_by_role(fac)
    row = {"camera": label, "block": None, "kalibr": {}, "factory": {}, "delta": {}}
    if kf.get("omni") and ff.get("omni"):
        for values in (kf, ff):
            for axis in ("x", "y"):
                values["center_f" + axis] = values["f" + axis] / (1 + values["xi"])
    for name in ("fx", "fy", "cx", "cy", "xi", "center_fx", "center_fy"):
        kv, fv = kf.get(name), ff.get(name)
        if kv is None or fv is None:
            continue
        row["kalibr"][name] = round(float(kv), 3)
        row["factory"][name] = round(float(fv), 3)
        row["delta"][name] = {"abs": round(float(kv) - float(fv), 9 if name == 'xi' else 3),
                              "pct": _rel(float(kv), float(fv))}
    if kf.get("omni") or ff.get("omni"):
        row["kalibr"]["xi"] = kf.get("xi")
        row["factory"]["xi"] = ff.get("xi")
    row["kalibr"]["model"] = kf.get("model")
    row["factory"]["model"] = ff.get("model")
    kd = kal.get("distortion_coeffs") or []
    fd = fac.get("distortion_coeffs") or []
    if kd and fd:
        row["kalibr"]["distortion"] = [float(x) for x in kd[:4]]
        row["factory"]["distortion"] = [float(x) for x in fd[:4]]
        for i, (kv, fv) in enumerate(zip(kd[:4], fd[:4])):
            name = "d" + str(i)
            row["kalibr"][name], row["factory"][name] = float(kv), float(fv)
            row["delta"][name] = {"abs": float(kv)-float(fv), "pct": _rel(float(kv), float(fv))}
    return row


def _baseline(chain: dict) -> list[float] | None:
    second = chain.get("cam1") or {}
    return _trans(second.get("T_cn_cnm1"))


def _flatten_factory(block: dict, size: list | None = None, model: str | None = None) -> dict:
    """Hoist the entry we actually use out of a multi-resolution factory block.

    rgb0/rgb1 do not carry one intrinsics vector; they carry `resolutions:` with a
    nested equidistant/omni-radtan model per size. Everything downstream expects
    the flat cam1/cam3 shape, so pick the matching size (or the first entry) and
    copy its numbers up. Same numbers the device would use at that resolution.
    """
    entries = block.get("resolutions")
    if not isinstance(entries, list) or not entries:
        return block
    want = [int(x) for x in (size or [])[:2]]
    chosen = next((e for e in entries
                   if isinstance(e, dict) and [int(x) for x in (e.get("resolution") or [])[:2]] == want),
                  None)
    if chosen is None:
        chosen = next((e for e in entries if isinstance(e, dict)), None)
    if chosen is None:
        return block
    # Which model this size carries. The factory file spells the same fisheye pair
    # several ways (equidistant, omni-radtan, radtan); assuming "not equidistant
    # means omni-radtan" picked the wrong sub-key on a radtan block and left the
    # intrinsics empty, so the numbers read as missing instead of mismatched.
    model_name = next((k for k in ([model] if model else ("equidistant", "omni-radtan", "radtan", "ds", "eucm"))
                       if isinstance(chosen.get(k), dict)), None)
    if model_name is None:
        return block
    model = chosen.get(model_name) or {}
    out = dict(block)
    out["intrinsics"] = model.get("intrinsics")
    out["distortion_coeffs"] = model.get("distortion_coeffs")
    out["distortion_model"] = model_name
    out["resolution"] = chosen.get("resolution")
    return out


def _rescale_factory(block: dict, size: list | None) -> dict:
    """Match a factory block to the resolution Kalibr actually solved at.

    When the bag was downscaled (--max-width, 1360 -> 640 here) the Kalibr
    numbers live at 640 while the factory entry is at 1360 or 2716. Focal length
    and principal point scale linearly with the image; distortion coefficients
    and the metric T_cam_imu / T_cn_cnm1 do not.
    """
    if not block or not size:
        return block
    br = [int(x) for x in (block.get("resolution") or [])[:2]]
    ks = [int(x) for x in list(size)[:2]]
    if len(br) != 2 or not br[0] or br == ks:
        return block
    r = ks[0] / br[0]
    raw = [float(v) for v in (block.get("intrinsics") or [])]
    if not raw:
        return block
    model = str(block.get("distortion_model") or "").lower()
    if model in ("omni", "omni-radtan") and len(raw) >= 5:
        # xi is a shape parameter (a dimensionless mirror offset), not a length:
        # scaling it with the image would describe a different lens. Only fx,fy,cx,cy
        # scale linearly.
        scaled = [round(raw[0], 6)] + [round(v * r, 4) for v in raw[1:5]]
    else:
        scaled = [round(v * r, 4) for v in raw[:4]]
    out = dict(block)
    out["intrinsics"] = scaled
    out["resolution"] = ks
    out["scaled_from"] = br
    return out


def _time_shifts(imucam: dict, factory: dict, camera_model: str) -> dict:
    """One camera's clock offset is never borrowed from another factory block."""
    def seconds(value):
        if value is None or isinstance(value, bool):
            return None
        try:
            number = float(value)
            return number if math.isfinite(number) else None
        except (ValueError, TypeError):
            return None

    rows = {}
    for idx, camera in enumerate(CAMERAS):
        key, block = f"cam{idx}", ALIAS[camera]
        measured_raw = (imucam.get(key) or {}).get("timeshift_cam_imu")
        factory_raw = (factory.get(block) or {}).get("timeshift_cam_imu")
        measured, reference = seconds(measured_raw), seconds(factory_raw)
        delta = measured - reference if measured is not None and reference is not None else None
        rows[key] = {
            "camera": camera, "block": block, "camera_model": camera_model,
            "parameter": "timeshift_cam_imu", "time_model": "Kalibr constant camera-IMU time offset",
            "convention": "t_imu = t_camera + timeshift_cam_imu", "unit": "s",
            "measured_s": measured, "factory_s": reference, "delta_s": delta,
            "measured_ms": measured * 1000 if measured is not None else None,
            "factory_ms": reference * 1000 if reference is not None else None,
            "delta_ms": delta * 1000 if delta is not None else None,
            "status": "solved" if measured is not None else "invalid" if measured_raw is not None else "pending_cloud",
            "factory_status": "provided" if reference is not None else "invalid" if factory_raw is not None else "not_provided",
            "source": "cloud Kalibr camera-IMU fit" if measured is not None else None,
            "factory_source": f"01-factory.yaml:{block}.timeshift_cam_imu",
        }
    return rows


def _attach_time_shifts(comparison: dict, rows: dict) -> None:
    comparison["time_shifts"] = rows
    comparison["comparison_schema_version"] = 3
    for key, pose in (comparison.get("imu") or {}).items():
        row = rows.get(key) or {}
        pose["timeshift_s"] = row.get("measured_s")
        pose["factory_timeshift_s"] = row.get("factory_s")
        pose["delta_timeshift_s"] = row.get("delta_s")


def compare(imucam: dict, factory: dict) -> dict:
    """Kalibr vs the device's own file, in the units an operator argues about.

    ``imucam`` is the camchain the joint solve produced. It carries both cameras,
    the baseline (cam1's T_cn_cnm1) and T_cam_imu, because
    kalibr_calibrate_imu_camera solves the whole chain even though only the
    camera-IMU part is new. There used to be a second argument - the camchain from
    kalibr_calibrate_cameras - and it was always empty in practice: that step is
    gone (see solve_one), so the baseline comes from the joint solve.
    """
    out: dict = {"cameras": [], "imu": {}, "verdicts": []}
    size = (imucam.get("cam0") or {}).get("resolution")
    source_model = "omni-radtan" if (imucam.get("cam0") or {}).get("camera_model") == "omni" else "equidistant"
    f_cam1 = _rescale_factory(_flatten_factory(factory.get(ALIAS[CAMERAS[0]]) or {}, size, source_model), size)
    f_cam3 = _rescale_factory(_flatten_factory(factory.get(ALIAS[CAMERAS[1]]) or {}, size, source_model), size)
    for idx, (kal_key, fac_block, label) in enumerate(
            (("cam0", f_cam1, CAMERAS[0]), ("cam1", f_cam3, CAMERAS[1]))):
        kal = imucam.get(kal_key) or {}
        row = _cam_row(kal, fac_block, label)
        row["block"] = ALIAS[label]
        out["cameras"].append(row)

    base_k = _norm(_baseline(imucam))
    t_fac = _trans(f_cam3.get("T_cn_cnm1")) or (
        [a - b for a, b in zip(_trans(f_cam3.get("T_cam_imu")) or [0, 0, 0],
                               _trans(f_cam1.get("T_cam_imu")) or [0, 0, 0])]
        if f_cam3.get("T_cam_imu") and f_cam1.get("T_cam_imu") else None)
    base_f = _norm(t_fac)
    out["baseline"] = {"kalibr_mm": round(base_k * 1000, 2) if base_k else None,
                       "factory_mm": round(base_f * 1000, 2) if base_f else None,
                       "delta_mm": round((base_k - base_f) * 1000, 2) if base_k and base_f else None,
                       "pct": _rel(base_k, base_f) if base_k and base_f else None}

    # T_cam_imu: the number the whole exercise is for
    for kal_key, fac_block, label in (("cam0", f_cam1, CAMERAS[0]), ("cam1", f_cam3, CAMERAS[1])):
        k = _mat((imucam.get(kal_key) or {}).get("T_cam_imu"))
        f = _mat(fac_block.get("T_cam_imu"))
        if not k or not f:
            continue
        kt, ft = _trans(k), _trans(f)
        diff = [a - b for a, b in zip(kt, ft)]
        # The two poses themselves, not just the distance between them. A table
        # that shows only |dt| cannot tell a mounting that is 2 mm off from one
        # that is 165 deg wrong, and both produce the same scalar.
        d_ang, d_axis = _rot_axis_deg(k, f)
        out["imu"][kal_key] = {
            "camera": label, "block": ALIAS[label],
            "angles_deg": [_rot_angle_deg(k, f)],
            "kalibr_t_mm": [round(x * 1000, 2) for x in kt],
            "factory_t_mm": [round(x * 1000, 2) for x in ft],
            "delta_mm": round(_norm(diff) * 1000, 2),
            "lever_mm": {"kalibr": round(_norm(kt) * 1000, 2), "factory": round(_norm(ft) * 1000, 2)},
            # -- attitude: the half of the extrinsics the old table dropped ---
            "kalibr_rpy_deg": _rot_parts([row[:3] for row in k[:3]]),
            "factory_rpy_deg": _rot_parts([row[:3] for row in f[:3]]),
            "delta_rpy_deg": ([round(a - b, 2) for a, b in
                               zip(_rot_parts([row[:3] for row in k[:3]]) or [],
                                   _rot_parts([row[:3] for row in f[:3]]) or [])] or None),
            "delta_axis": d_axis,
            "kalibr_R": [[round(v, 6) for v in row[:3]] for row in k[:3]],
            "factory_R": [[round(v, 6) for v in row[:3]] for row in f[:3]],
        }

    _attach_time_shifts(out, _time_shifts(imucam, factory, source_model))

    # verdicts: what makes a number shippable
    res = (imucam or {}).get("_residuals") or {}
    cam_res = [v for k, v in res.items() if str(k).lower().startswith("reprojection")]
    if cam_res:
        worst = max(cam_res)
        out["verdicts"].append({
            "key": "imu_reproj", "ok": worst <= 2.0, "value": round(worst, 3),
            "text": f"camera-IMU reprojection mean {worst:.2f} px (target <= 2.0)"})
    ang = [v["angles_deg"][0] for v in out["imu"].values() if v.get("angles_deg")]
    if ang:
        worst = max(a for a in ang if a is not None) if any(a is not None for a in ang) else None
        if worst is not None:
            out["verdicts"].append({
                "key": "imu_rot", "ok": worst <= 2.0, "value": worst,
                "text": f"T_cam_imu rotation vs factory {worst:.2f} deg (target <= 2)"})
    pct = out["baseline"].get("pct")
    if pct is not None:
        out["verdicts"].append({
            "key": "baseline", "ok": abs(pct) <= 3.0, "value": pct,
            "text": f"baseline {out['baseline']['kalibr_mm']} vs {out['baseline']['factory_mm']} mm "
                    f"({pct:+.2f}%, target |d| <= 3%)"})
    out["ok"] = all(v["ok"] for v in out["verdicts"]) if out["verdicts"] else None
    return out


def _reproj_of(report_txt: Path) -> list[float]:
    """Reprojection sigmas out of Kalibr's results-*.txt.

    The camera calibrator prints "reprojection error", the imu-cam one
    "Reprojection error" - match case-insensitively or the imu verdict
    never sees its residuals.
    """
    vals = []
    pattern = re.compile(r"Reprojection error\s*\([^)]+\)\s*\[px\]:\s*mean\s+([-+\deE.]+)", re.I)
    try:
        for line in report_txt.read_text(encoding="utf-8", errors="replace").splitlines():
            match = pattern.search(line)
            if match:
                vals.append(float(match[1]))
    except OSError:
        pass
    return vals


# ---------------------------------------------------------------------------
# orchestration
# ---------------------------------------------------------------------------

def _stage(job: dict, name: str, pct: float, message: str, *,
           layer: str | None = None, flow_pct: float | None = None,
           phase: str | None = None, frames: tuple[int, int] | None = None,
           iteration: int | None = None, eta_s: float | None = None,
           **extra) -> None:
    """Advance one bundle, and optionally one of the two progress layers.

    ``pct`` stays the single number the table has always shown. ``flow_pct`` is
    the same moment expressed on the layer it belongs to - a stereo upload is
    transport, an optimiser iteration is compute - so the two bars in the panel
    each move for their own reason.
    """
    core._item_patch(job, name, status="processing", pct=round(pct, 1), message=message, **extra)
    if layer:
        core._flow(job, name, layer, state="running",
                 pct=round(flow_pct, 1) if flow_pct is not None else None,
                 phase=phase, frames=frames, iter=iteration, eta_s=eta_s,
                 **({"local": False} if layer == "compute" else {}))


def _detail_of(body: dict) -> dict:
    """The progress detail a server sends, or an empty dict on an older one."""
    detail = body.get("progress_detail") if isinstance(body, dict) else None
    return detail if isinstance(detail, dict) else {}


def _frames_of(detail: dict) -> tuple[int, int] | None:
    frames = detail.get("frames") or {}
    try:
        total = int(frames.get("total") or 0)
        if total <= 0:
            return None
        return (int(frames.get("done") or 0), total)
    except (TypeError, ValueError):
        return None


def _byte_progress(job: dict, name: str, base: float, span: float):
    """A progress callback for one archive's bytes on the wire.

    The calibration flow sends two archives; with a fixed 5-100 mapping the
    second upload would restart the bar. Each archive gets its own slice
    instead, so the transport layer only ever moves forward.
    """
    def callback(sent: int, total: int) -> None:
        frac = (sent / total) if total else 1.0
        frac = max(0.0, min(1.0, frac))
        core._flow(job, name, "transport", state="uploading",
                 pct=round(base + span * frac, 1), sent=int(sent), total=int(total or 0))
    return callback


def _data_check(bundle: Path, job: dict, name: str, opts: dict) -> dict:
    """The datetest gate for the calibration path.

    Two inputs, exactly the two the upload is made of: what the local solves
    measured (``calibration/local/annotations.json``) and the third take. Both
    are already on disk before the click, so this is seconds of work - the point
    is to spend them here instead of twenty-five minutes of Kalibr later.

    A bundle built before the local half became automatic has no annotation
    record yet; it is solved once, here, rather than refused. That is the only
    remaining path that solves on the click, and it says so in the row.
    """
    if core._local_artifact(bundle, "annotations.json") is None and not calib_local.upload_inputs_status(bundle, board_of(bundle, opts))["ok"]:
        core._item_patch(job, name, status="processing", pct=1,
                       message="本地解算缺失，先补跑一次（文件较老时才会出现）")
        try:
            res = calib_local.annotate_one(bundle, {**opts, "profile": "stereo-imu",
                                           "force": False}, job, name)
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "ran": True,
                    "why": f"本地解算失败：{type(exc).__name__}: {exc}",
                    "action": "看标定面板的本地解算日志"}
        if not res.get("ok"):
            return {"ok": False, "ran": True,
                    "why": f"本地解算失败：{res.get('error') or '未知原因'}",
                    "action": "重录内参扫板或六面静置后重试"}
    core._item_patch(job, name, status="checking", pct=1, message="数据检查中")
    core._flow(job, name, "compute", state="checking", pct=0.0,
             phase="data check", local=True)
    return core._run_precheck(bundle, "bundle", strict=True)


# ---------------------------------------------------------------------------
# publishing the answer
# ---------------------------------------------------------------------------

def _local_diagnostics(report: dict) -> dict:
    return {"local": {k: report.get(k) for k in
            ("target", "cameras", "stereo_optimization", "qualification", "distortion_ok", "warnings",
             "imu_intrinsics", "imu_attitude", "imu_audit", "time_offsets_cam", "extrinsics_table",
             "origin", "calibrated", "skipped", "sampling_qualification")}}


def _publish_combined(bundle: Path) -> dict:
    """Keep every model's chain with that model; the active model is equidistant."""
    import copy
    import yaml
    root = core.calib_result(bundle, create=True)
    models, comparisons = {}, {}
    for model in ("equidistant",):
        local = core.calib_local(bundle) / "models" / model
        camera_file = local / "camera_param.yaml"
        if not camera_file.is_file():
            continue
        local_hash = hashlib.sha256(camera_file.read_bytes()).hexdigest()
        cloud = core.calib_kalibr(bundle) / "models" / model
        final = cloud / "parameters.json"
        solved = json.loads(final.read_text(encoding="utf-8")) if final.is_file() else {}
        fitted = solved.get("local_camera_sha256") == local_hash
        if fitted:
            models[model] = solved
            summary = cloud / "calibration_result.json"
            if summary.is_file():
                comparisons[model] = json.loads(summary.read_text(encoding="utf-8")).get("compare") or {}
        else:
            data = read_factory(camera_file)
            report_file = local / "calibration_report.json"
            report = json.loads(report_file.read_text(encoding="utf-8")) if report_file.is_file() else {}
            data["diagnostics"] = _local_diagnostics(report)
            data["camera_imu_status"] = "deferred_to_server"
            models[model] = data
            factory = core.calib_result(bundle) / "01-factory.yaml"
            if factory.is_file() and (local / "camchain.yaml").is_file():
                comparisons[model] = compare(read_camchain(local / "camchain.yaml"), read_factory(factory))
        # Keep the local input snapshots immutable: their hashes identify the
        # camera calibration used by the cloud. Publish fitted offsets in the
        # assembled local/export files, with explicit pending values otherwise.
        reference_file = cloud / "inputs/factory_reference.yaml" if fitted else root / "01-factory.yaml"
        if not reference_file.is_file():
            reference_file = root / "01-factory.yaml"
        reference = read_factory(reference_file) if reference_file.is_file() else {}
        chain = {f"cam{i}": models[model].get(role) or {} for i, role in enumerate(("rgb0", "rgb1"))} if fitted else {}
        rows = _time_shifts(chain, reference, model)
        models[model]["time_shifts"] = rows
        for i, role in enumerate(("rgb0", "rgb1")):
            if role in models[model]:
                models[model][role]["timeshift_cam_imu"] = rows[f"cam{i}"]["measured_s"]
        _attach_time_shifts(comparisons.setdefault(model, {}), copy.deepcopy(rows))
    if not models:
        return {}
    primary = "equidistant"
    combined = copy.deepcopy(models[primary])
    combined["calibration_model"] = "dual" if len(models) == 2 else primary
    combined["primary_model"] = primary
    for role in ("rgb0", "rgb1"):
        camera = combined.get(role)
        if not camera:
            continue
        for model, data in models.items():
            source = data.get(role) or {}
            entries = source.get("resolutions") or []
            if not entries or model not in entries[0]:
                continue
            block = copy.deepcopy(entries[0][model])
            for key in ("T_cn_cnm1", "T_cam_imu", "timeshift_cam_imu", "rms_px"):
                if key in source:
                    block[key] = source[key]
            camera["resolutions"][0][model] = block
    combined["models"] = copy.deepcopy(models)
    combined["model_quality"] = {m: d.get("quality_ok") for m, d in models.items()}
    text = yaml.safe_dump(combined, sort_keys=False, allow_unicode=True)
    _atomic_text(root / "02-ours.yaml", text)
    _atomic_text(core.calib_local(bundle, create=True) / f"camera_param_{core._serial(bundle)}.yaml", text)
    _atomic_text(root / "03-compare.yaml", yaml.safe_dump({
        "comparison_schema_version": 3, "bundle": bundle.name, "board": combined.get("board"), "models": comparisons},
        sort_keys=False, allow_unicode=True))
    _atomic_text(core.calib_dir(bundle) / "reports/05-report.md", "# 双模型标定结果\n\n"
        "本地相机与 IMU 内参，云端 camera–IMU 位姿；工厂值仅初始化位姿。\n\n" +
        "\n".join(f"- {m}: " + ("云端质量通过" if d.get("quality_ok") is True else
            "云端质量未通过" if d.get("quality_ok") is False else "本地完成，云端待完成")
            for m, d in models.items()) + "\n\n两种模型的独立参数和诊断见 result/02-ours.yaml 的 models 字段。\n")
    return combined


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _finish_model(bundle: Path, rec: dict, dest: Path, svc=None) -> dict:
    """Publish a fetched result once; also usable to complete older client runs."""
    model = rec["camera_model"]
    inputs = dest / "inputs"
    rec["files"] = _inventory(dest / "imucam", "imu-cam")
    chain = next(iter(sorted((dest / "imucam").glob("camchain-imucam*.y*ml"))), None)
    if rec.get("ok") and chain is None:
        rec.update(ok=False, error="server completed without camera-IMU result")
    if rec.get("ok"):
        evidence_file = dest / "imucam/adapter_result.json"
        if evidence_file.is_file():
            evidence = json.loads(evidence_file.read_text(encoding="utf-8"))
            board_config.assert_same(rec["board"], evidence["board"])
            if evidence.get("mode") != "imu-cam":
                raise ValueError("unexpected cloud calibration stage")
            rec["engine_evidence"] = {k: evidence.get(k) for k in
                ("board", "bag", "mode", "camera_model", "pose_initialization", "imu_noise_source", "engine_source_sha256")}
        factory = inputs / "factory_reference.yaml"
        measured = read_camchain(chain)
        measured["_residuals"] = rec.get("imu_residuals") or {}
        rec["compare"] = compare(measured, read_factory(factory))
        rec["quality_ok"] = rec["compare"].get("ok") is True
        input_report = json.loads((inputs/'local_report.json').read_text(encoding='utf-8'))
        sampling = input_report.get('sampling_qualification')
        if sampling is not None:
            rec['sampling_qualification'] = sampling
            rec['quality_ok'] = rec['quality_ok'] and sampling.get('qualified') is True
        rec["compare"].update(job_id=rec["steps"]["imu-cam"]["job_id"], camera_model=model,
                              board=rec["board"], comparison_schema_version=3)
        data = read_factory(inputs / "camera_param.yaml")
        chain_data = read_factory(chain)
        for idx, role in enumerate(("rgb0", "rgb1")):
            solved = chain_data[f"cam{idx}"]
            for field in ("T_cam_imu", "timeshift_cam_imu", "T_cn_cnm1"):
                if field in solved:
                    data[role][field] = solved[field]
        data.update(pose_initialization="factory", quality_ok=rec["quality_ok"],
                    parameter_source="local camera/IMU calibration; cloud camera-IMU fit")
        detail = result_detail(bundle, rec, dest, _read_export=False)
        for key in ("imu_parameters", "residual_details", "board_provenance", "time_shifts"):
            rec[key] = detail[key]
            rec["compare"][key] = detail[key]
        data["time_shifts"] = detail["time_shifts"]
        core._atomic_json(inputs / "imu_comparison.json", {"imu_parameters": detail["imu_parameters"]})
        report_dir = core.calib_dir(bundle) / "reports" / model
        report_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(chain, report_dir / "04-kalibr-camchain.yaml")
        _atomic_text(report_dir / "05-report.md", f"# {bundle.name} / {model}\n\n"
                     f"求解完成：{rec['ok']}；质量通过：{rec['quality_ok']}。\n\n"
                     "相机与 IMU 内参来自本地；工厂值仅初始化 camera–IMU 位姿。\n"
                     "完整数值、残差和来源见 03-compare.yaml。\n")
        report = json.loads((inputs / "local_report.json").read_text(encoding="utf-8"))
        data["diagnostics"] = _local_diagnostics(report)
        data["diagnostics"]["cloud"] = {"job_id": rec["steps"]["imu-cam"]["job_id"],
            "quality_ok": rec["quality_ok"], "residuals": detail["residual_details"],
            "imu_parameters": detail["imu_parameters"], "board_provenance": detail["board_provenance"]}
        data["imu_intrinsics"] = read_factory(inputs / "imu0_intrinsics.yaml")
        data["local_camera_sha256"] = hashlib.sha256((inputs / "camera_param.yaml").read_bytes()).hexdigest()
        core._atomic_json(dest / "parameters.json", data)
        rec["result_files"] = [str(core.calib_result(bundle) / nm) for nm in calib_local.SHELF_FILES]
        core._atomic_json(dest / "calibration_result.json", rec)
        combined = _publish_combined(bundle)
        if combined.get("primary_model") == model:
            shutil.copy2(factory, core.calib_result(bundle) / "01-factory.yaml")
        rec["shelf"] = calib_local.archive_by_serial(bundle, at=rec.get("at"))
        if svc and not rec.get("server_released"):
            jid = rec["steps"]["imu-cam"]["job_id"]
            try:
                from artifact_transfer import verify_files
                receipt = json.loads((dest / "download_receipt.json").read_text(encoding="utf-8"))
                receipt = verify_files(dest / "imucam", receipt["artifacts"])
                key = Path(json.loads((inputs / "manifest.json").read_text(encoding="utf-8"))["archive"]).stem
                rec["server_released"] = core._release_remote(svc, key, receipt)
            except Exception as exc:
                rec["release_error"] = str(exc)
    rec["summary_file"] = str(dest / "calibration_result.json")
    core._atomic_json(dest / "calibration_result.json", rec)
    # Build the aggregate from model-owned records, including failed runs.
    models = {}
    for candidate in ("equidistant",):
        path = core.calib_kalibr(bundle) / "models" / candidate / "calibration_result.json"
        if path.is_file():
            models[candidate] = json.loads(path.read_text(encoding="utf-8"))
    primary = models.get("equidistant") or rec
    current = dict(primary, model_results=models)
    current["ok"] = bool(models) and all(v.get("ok") for v in models.values())
    current["quality_ok"] = bool(models) and all(v.get("quality_ok") is True for v in models.values())
    current["files"] = [dict(f, name=f"models/{m}/imucam/{f['name']}")
                        for m, value in models.items() for f in value.get("files", [])]
    core._atomic_json(core.calib_kalibr(bundle) / "calibration_result.json", current)
    return rec


def solve_one(bundle: Path, job: dict, name: str, svc: dict, opts: dict) -> dict:
    requested = opts.get("camera_model")
    if requested:
        return _solve_model(bundle, job, name, svc, opts)
    # The full-calibration button owns the whole route, including old captures
    # whose annotations exist but were produced by the retired single-model solve.
    board = board_config.complete_recording(bundle, opts.get('board') or None)
    readiness = calib_local.upload_inputs_status(bundle, board)
    if not readiness['ok']:
        with calib_local._ANNOTATE_LOCK:
            readiness = calib_local.upload_inputs_status(bundle, board)
            if not readiness['ok']:
                _stage(job, name, 2, 'preparing required local camera and IMU inputs',
                       layer='compute', flow_pct=0.0, phase='waiting for local camera and IMU')
                local = calib_local.annotate_one(bundle, dict(opts, profile='stereo-imu'), job, name)
                readiness = calib_local.upload_inputs_status(bundle, board)
                if not local.get('ok') or not readiness['ok']:
                    raise RuntimeError('local calibration failed: ' + str(local.get('error') or readiness.get('reason')))
    results = {}
    for model in ("equidistant",):
        if job.get("cancel"):
            raise core._Cancelled("cancelled between camera models")
        results[model] = _solve_model(bundle, job, name, svc, dict(opts, camera_model=model))
    return json.loads((core.calib_kalibr(bundle) / "calibration_result.json").read_text(encoding="utf-8"))


def _solve_model(bundle: Path, job: dict, name: str, svc: dict, opts: dict) -> dict:
    board = board_of(bundle, opts)
    model = opts["camera_model"]
    if model not in ("omni-radtan", "equidistant"):
        raise ValueError("unsupported camera_model=" + str(model))
    report_file = core.calib_local(bundle) / "models" / model / "calibration_report.json"
    report = json.loads(report_file.read_text(encoding="utf-8"))
    board_config.assert_same(board, report["target"])
    # The submission metadata: who this archive belongs to and which step it runs.
    # This was referenced without ever being built, so every joint solve died with
    # "name 'meta' is not defined" before a single byte was sent (2026-11-08 19:58).
    meta = dict(core._meta(bundle) or {})
    meta.setdefault("bundle", bundle.name)
    meta.setdefault("sn", core._serial(bundle))
    meta["board"] = board
    meta["cameras"] = list(CAMERAS)
    meta.update(camera_model=model, pose_initialization="factory")
    cam_set = use_camera_set(opts.get("camera_set"))
    staging = core.job_staging(job["id"]) / bundle.name
    # Everything Kalibr returns lands here. Nothing local is ever written into
    # this folder, so an empty kalibr/ means "the joint solve has not run" and a
    # populated one means "these numbers came off the server" - the two facts the
    # old flat layout could not express.
    dest = core.calib_kalibr(bundle, create=True) / "models" / model
    if (dest / "calibration_result.json").is_file():
        history = bundle / "calibration/history" / ("cloud-" + model + "-" + time.strftime("%Y%m%dT%H%M%S"))
        history.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(dest), str(history))
    dest.mkdir(parents=True, exist_ok=True)
    started = time.time()
    rec: dict = {"at": core._now(), "bundle": bundle.name, "board": board,
                 "camera_set": cam_set, "cameras": list(CAMERAS), "seed": "ours",
                 "camera_model": model, "pose_initialization": "factory",
                 "service": {"host": svc.get("host"), "port": svc.get("port")}, "steps": {}}

    # ---- 0) the data check ---------------------------------------------
    # Before anything is packed. A refusal here costs seconds; the same defect
    # discovered after the solve costs half an hour and a log full of Kalibr
    # residuals, which is not something an operator can act on. The report lands
    # in calibration/kalib_quality_detail.yaml, beside the results it explains.
    gate = _data_check(bundle, job, name, opts)
    if not gate.get("ok"):
        why = str(gate.get("why") or "data check failed")
        act = str(gate.get("action") or "")
        rec.update({"ok": False, "precheck_failed": True, "precheck": gate,
                    "error": why + (f" — {act}" if act else ""),
                    "seconds": round(time.time() - started, 1)})
        return _finish_model(bundle, rec, dest)
    rec["precheck"] = {"ok": True, "report": gate.get("path") or gate.get("note") or ""}

    camchain = core.calib_local(bundle) / "models" / model / "camchain.yaml"
    if not camchain.is_file():
        raise RuntimeError(f"missing independent local camchain for {model}")

    # ---- 2) camera-IMU ---------------------------------------------------
    _stage(job, name, 64, "packing the Relative_pose take",
           layer="transport", flow_pct=50.0, phase="packing the Relative_pose take")
    # The archive filename IS the server-side job key: bundle_key() in
    # server_common.py strips ".zip" and uses the rest as the folder name, and
    # both the poll URL and the artifact URL are addressed by it. A fixed name
    # here (it used to be "imucam.zip") meant every bundle landed in one shared
    # "imucam" folder, so a second upload overwrote the first and the client - 
    # which polled by job_id, a key the service never serves - got 404 forever.
    key = f"{bundle.name}-{model}-{time.strftime('%Y%m%dT%H%M%S')}"
    pack2 = _pack(bundle, TAKES["imu-cam"], staging / f"{key}.zip", board,
                  camchain=camchain, camera_model=model)
    # Retain exactly the submitted parameters for reproducible export and UI.
    inputs = dest / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    manifest = {"archive": str(pack2["zip"]), "files": {}}
    with zipfile.ZipFile(pack2["zip"]) as archive:
        for item in archive.infolist():
            if item.is_dir():
                continue
            digest = hashlib.sha256()
            with archive.open(item) as source:
                for chunk in iter(lambda: source.read(1024*1024), b""):
                    digest.update(chunk)
            manifest["files"][item.filename] = {"sha256": digest.hexdigest(), "bytes": item.file_size}
            if Path(item.filename).suffix.lower() in (".yaml", ".yml", ".json"):
                (inputs / Path(item.filename).name).write_bytes(archive.read(item))
    core._atomic_json(inputs / "manifest.json", manifest)
    rec["input_manifest"] = str(inputs / "manifest.json")
    rec["camchain_source"] = "local independent model camchain"
    rec["camchain_file"] = pack2["seed_file"]
    # The Relative_pose take carries the motion excitation the joint solve needs.
    # The stereo frame cap is a speed knob for the board sweep; applying it here
    # starves the imu-cam step of observations (142708: 248 camera terms instead
    # of 377 -> the optimiser fell into a 114-degree-off basin). Default: all
    # frames of the take.
    meta2 = dict(meta, kalibr_mode="imu-cam", step="imu-cam")
    meta2["max_frames"] = int(opts.get("imucam_max_frames") or 0) or None
    requested_width = int(opts.get("imucam_max_width") or 0)
    if requested_width <= 0:
        seed_chain = read_camchain(camchain)
        requested_width = max(
            (int(block["resolution"][0]) for block in seed_chain.values()
             if isinstance(block, dict) and len(block.get("resolution") or []) >= 2),
            default=0,
        )
    # Camera-IMU calibration consumes the uploaded local K/D and stereo pose.
    # Keep the bag at that calibration's native width unless the caller made an
    # explicit choice; resizing images while copying the camchain unchanged
    # creates a deterministic focal-length mismatch.
    meta2["max_width"] = requested_width or None
    # optional --bag-from-to for takes whose board coverage clusters in time
    # (142708: only 26.7-58.7 s is worth solving; the rest is a dead zone)
    win = opts.get("imucam_window")
    if isinstance(win, (list, tuple)) and len(win) == 2:
        meta2["window"] = [float(win[0]), float(win[1])]
    _stage(job, name, 68, f"uploading {pack2['mb']} MB (cam-IMU)",
           layer="transport", flow_pct=55.0, phase="uploading the Relative_pose take",
           upload_mb=pack2["mb"])
    job_id2, _ = _submit(svc, pack2["zip"], meta2,
                         progress=_byte_progress(job, name, 55.0, 45.0))
    # Two keys, two jobs. ``key`` addresses the job on the server (the archive
    # filename without .zip), ``job_id2`` is only "which upload produced this" and
    # goes in the record and to the release call.
    rec["steps"]["imu-cam"] = {"job_id": job_id2, "key": key}

    def tick2(body: dict) -> None:
        detail = _detail_of(body)
        frac = max(0.0, min(1.0, float(body.get("progress") or 0)))
        _stage(job, name, 70 + 25 * frac,
               f"cam-IMU: {body.get('message') or body.get('status')}",
               layer="compute", flow_pct=50.0 + 50.0 * frac,
               phase=str(detail.get("phase") or "cam-IMU"),
               frames=_frames_of(detail), iteration=detail.get("iter"),
               eta_s=detail.get("eta_s"))

    final2 = _poll(svc, key, time.time() + float(svc.get("imucam_timeout_s") or 3600), tick2)
    st2 = str(final2.get("status") or "").lower()
    rec["steps"]["imu-cam"].update({"status": st2, "seconds": final2.get("seconds"),
                                    "error": final2.get("error")})
    if st2 != "succeeded":
        rec["ok"] = False
        rec["error"] = (f"cam-IMU step: {st2} "
                        f"{final2.get('error') or final2.get('message') or ''}").strip()
    else:
        remote2 = _remote_json(svc, key)
        names2, _bag2 = _artifact_names(remote2.get("files") or [], "camchain-imucam")
        from artifact_transfer import download_all
        receipt = download_all(core, svc, key, dest / "imucam")
        core._atomic_json(dest / "download_receipt.json", receipt)
        got2 = [item["path"] for item in receipt["artifacts"]]
        rec["steps"]["imu-cam"]["files"] = got2
        chain2 = next(iter(sorted((dest / "imucam").glob("camchain-imucam*.y*ml"))), None)
        if chain2:
            rec["imu_cam"] = read_camchain(chain2)
            rec["steps"]["imu-cam"]["camchain"] = chain2.name
            imu_yaml = next(iter(sorted((dest / "imucam").glob("imu-*.y*ml"))), None)
            if imu_yaml:
                rec["imu_noise"] = {k: v for k, v in read_factory(imu_yaml).items()
                                    if not isinstance(v, dict)}
            imu_reproj = _reproj_of(next(iter(sorted((dest / "imucam").glob("results-*.txt"))),
                                         Path("/nonexistent")))
            rec["imu_reproj_px"] = imu_reproj
            # compare() keys the imu_reproj verdict off "_residuals" entries whose
            # name starts with "reprojection"; without this the verdict never fires.
            rec["imu_residuals"] = {f"reprojection[{i}]": v for i, v in enumerate(imu_reproj)}
        rec["ok"] = bool(chain2)
        if not chain2:
            rec["error"] = "server completed without camera-IMU result"
        _stage(job, name, 97, "cam-IMU done", layer="compute", flow_pct=100.0, phase="cam-IMU done")
        core._flow(job, name, "transport", state="done", pct=100.0)
    rec["seconds"] = round(time.time() - started, 1)
    rec["files"] = _inventory(dest / "imucam", "imu-cam")
    return _finish_model(bundle, rec, dest, svc)


# ---------------------------------------------------------------------------
# job entry points
# ---------------------------------------------------------------------------

def _done_text(rec: dict) -> str:
    """One line for the row's message field: what the joint solve concluded.

    Deliberately short - the row is a status column, not a report; the numbers
    and the verdicts live in the calibration panel. It names the baseline (the
    one figure that says whether the fit landed near the vendor's) and, when
    verdicts failed, which ones, so a red row is actionable without a click.

    Missing until now: the function was called on every successful joint solve
    but had never been written, so the calibration completed and then the job
    row died with NameError before it could be marked done. The numbers were on
    disk and the panel said "failed" - the worst possible shape of bug.
    """
    cmp_ = rec.get("compare") or {}
    base = cmp_.get("baseline") or {}
    bits = ["cam-IMU done"]
    if base.get("kalibr_mm") is not None:
        bits.append(f"baseline {base['kalibr_mm']} mm")
        if base.get("pct") is not None:
            bits.append(f"{base['pct']:+.2f}%")
    verdicts = cmp_.get("verdicts") or []
    if verdicts:
        failed = [v for v in verdicts if not v.get("ok")]
        bits.append(f"{len(verdicts) - len(failed)}/{len(verdicts)} checks pass")
        if failed:
            bits.append("check: " + "; ".join(str(v.get("key") or "") for v in failed[:3]))
    secs = rec.get("seconds")
    if isinstance(secs, (int, float)):
        bits.append(f"{secs:.0f} s")
    return " · ".join(bits)[:300]


def _step12_display(bundle: Path, dest: Path) -> dict:
    """Use the actual Step 1/2 input snapshot, never cloud residuals."""
    report_file = dest / "inputs/local_report.json"
    if not report_file.is_file():
        report_file = core.calib_local(bundle) / "calibration_report.json"
    try:
        report = json.loads(report_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"source": "Step 1", "available": False, "cameras": []}
    cameras = []
    try:
        supplement = json.loads((core.calib_local(bundle) / "step1_reprojection_metrics.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        supplement = {}
    for sensor, value in (report.get("cameras") or {}).items():
        stats = value.get("reprojection_stats") or {}
        if not stats:
            signature = hashlib.sha256(json.dumps({key: value.get(key) for key in ("model", "K", "D", "rms_px")}, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
            candidate = (supplement.get("cameras") or {}).get(sensor) or {}
            if candidate.get("camera_signature") == signature:
                stats = candidate.get("stats") or {}
        cameras.append({"stage": "Step 1", "sensor": sensor, "model": value.get("model"),
                        "rms_px": value.get("rms_px"), "view_rms_p95_px": value.get("rms_p95_px"),
                        "coverage_frac": value.get("coverage_frac"), "views": value.get("n_frames"),
                        "K": value.get("K"), "D": value.get("D"),
                        "mean": stats.get("mean_px"), "median": stats.get("median_px"),
                        "std": stats.get("std_px"), "corner_p95_px": stats.get("p95_px"),
                        "distance_rms_px": stats.get("distance_rms_px"),
                        "corner_count": stats.get("corner_count"),
                        "statistics_source": stats.get("source") or stats.get("definition")})
    chain = dest / "inputs/camchain.yaml"
    if not chain.is_file():
        chain = core.calib_local(bundle) / "models/equidistant/camchain.yaml"
    factory = dest / "inputs/factory_reference.yaml"
    if not factory.is_file():
        factory = core.calib_result(bundle) / "01-factory.yaml"
    comparison = compare(read_camchain(chain), read_factory(factory)) if chain.is_file() and factory.is_file() else {}
    return {"source": "Step 1", "source_file": str(report_file), "available": bool(cameras),
            "cameras": cameras, "comparison": comparison,
            "stereo": report.get("stereo_optimization") or {}}


def result_detail(bundle: Path, _data=None, _dest=None, _read_export=True) -> dict:
    """Enrich old summaries from original artifacts without rewriting evidence."""
    dest = _dest or core.calib_kalibr(bundle)
    data = dict(_data) if _data is not None else json.loads((dest / "calibration_result.json").read_text(encoding="utf-8"))
    if data.get("model_results"):
        models = data.pop("model_results")
        data["model_results"] = {model: result_detail(bundle, value, dest / "models" / model, _read_export)
                                 for model, value in models.items()}
        return data
    data["step1_quality"] = _step12_display(bundle, dest)
    # The same comparison file is the UI's data source and the user's deliverable.
    exported_file = core.calib_result(bundle) / "03-compare.yaml"
    if _read_export and data.get("camera_model") and exported_file.is_file():
        exported = (read_factory(exported_file).get("models") or {}).get(data["camera_model"]) or {}
        job_id = ((data.get("steps") or {}).get("imu-cam") or {}).get("job_id")
        fields = ("imu_parameters", "residual_details", "board_provenance", "time_shifts")
        if job_id and exported.get("job_id") == job_id and all(key in exported for key in fields):
            data["compare"] = exported
            data.update({key: exported[key] for key in fields})
            return data
    recorded_file = dest / "inputs/bundle.json"
    try:
        recorded = json.loads(recorded_file.read_text(encoding="utf-8")).get("board") or {}
    except (OSError, ValueError):
        recorded = data.get("board") or {}
    data["board_provenance"] = {"source": "submitted recording metadata" if recorded_file.is_file() else "legacy result metadata",
                                "board": recorded, "complete": all(k in recorded for k in
                                ("rows", "cols", "tag_size", "tag_spacing", "tag_family", "tag_border_bits")),
                                "source_file": recorded.get("source_file") or (str(recorded_file) if recorded_file.is_file() else None)}
    chain = data.get("imu_cam") or {}
    chain_file = next(iter(sorted((dest / "imucam").glob("camchain-imucam*.y*ml"))), None)
    if chain_file:
        chain = read_camchain(chain_file)
    factory_file = (dest / "inputs/factory_reference.yaml") if (dest / "inputs/factory_reference.yaml").is_file() else _full_factory_of(bundle)
    # The published factory copy is immutable evidence for this particular run.
    published = bundle / "calibration" / "result" / "01-factory.yaml"
    if published.is_file() and not (dest / "inputs/factory_reference.yaml").is_file():
        factory_file = published
    factory = read_factory(factory_file) if factory_file else {}
    if chain and factory:
        fresh = compare(chain, factory)
        old = data.get("compare") or {}
        old.update({k: fresh[k] for k in ("cameras", "imu", "baseline")})
        data["compare"] = old
    model = data.get("camera_model") or ("omni-radtan" if (chain.get("cam0") or {}).get("camera_model") == "omni" else "equidistant")
    data["time_shifts"] = _time_shifts(chain, factory, model)
    _attach_time_shifts(data.setdefault("compare", {}), data["time_shifts"])
    # Preserve the distinction between physical residuals and normalized ones.
    residuals = []
    pattern = re.compile(r"^\s*(Reprojection error|Gyroscope error|Accelerometer error)\s*\(([^)]+)\)\s*\[([^]]+)\]:\s*mean\s+([-+\deE.]+),\s*median\s+([-+\deE.]+),\s*std:\s*([-+\deE.]+)", re.I)
    for report in sorted(dest.rglob("results-*.txt")):
        for line in report.read_text(encoding="utf-8", errors="replace").splitlines():
            m = pattern.match(line)
            if m:
                residuals.append(dict(stage=report.parent.name, metric=m[1], sensor=m[2],
                                      unit=m[3], mean=float(m[4]), median=float(m[5]), std=float(m[6])))
    data["residual_details"] = residuals
    local = bundle / "calibration" / "local"
    imu_source = dest / "inputs/camera_param.yaml"
    if not imu_source.is_file():
        imu_source = local / "imu_calib.yaml"
    imu_local = read_factory(imu_source) if imu_source.is_file() else {}
    intr_file = dest / "inputs/imu0_intrinsics.yaml"
    if not intr_file.is_file():
        intr_file = local / "imu0_intrinsics.yaml"
    intr = read_factory(intr_file) if intr_file.is_file() else {}
    noise_file = next(iter(sorted((dest / "imucam").glob("imu-*.y*ml"))), None)
    noise = read_factory(noise_file) if noise_file else {}
    noise = noise.get("imu0", noise)
    fac_imu = factory.get("imu0") or factory.get("imu") or {}
    report_file = dest / "inputs/local_report.json"
    if not report_file.is_file():
        report_file = local / "calibration_report.json"
    try:
        native = json.loads(report_file.read_text(encoding="utf-8")).get("imu_intrinsics") or {}
    except (OSError, ValueError):
        native = {}
    canonical = {"Imu.acc_scale": (native.get("accel_scale_misalignment") or {}).get("scale"),
                 "Imu.acc_bias": native.get("accel_bias"), "Imu.gyro_bias": native.get("gyro_bias")}
    aliases = {"accelerometer_noise_density": "acc_noise_density", "accelerometer_random_walk": "acc_random_walk",
               "gyroscope_noise_density": "gyro_noise_density", "gyroscope_random_walk": "gyro_random_walk"}
    params = []
    for key, unit in (("Imu.acc_scale", "1"), ("Imu.acc_bias", "m/s²"),
                      ("Imu.gyro_bias", "rad/s"), ("accelerometer_noise_density", "m/s²/√Hz"),
                      ("accelerometer_random_walk", "m/s³/√Hz"),
                      ("gyroscope_noise_density", "rad/s/√Hz"),
                      ("gyroscope_random_walk", "rad/s²/√Hz"), ("update_rate", "Hz")):
        ours = canonical.get(key) if key.startswith("Imu.") else noise.get(key)
        if ours is None and key.startswith("Imu."):
            ours = imu_local.get(key)
        source = "local multi-position" if key.startswith("Imu.") else "Kalibr IMU configuration (input)"
        status = "measured" if ours is not None else "unavailable"
        if key in ("Imu.acc_bias", "Imu.acc_scale") and native and native.get("schema_version") != 2:
            status = "legacy_schema_requires_rerun"
        if key.startswith(("accelerometer_", "gyroscope_")):
            sensor, field = key.split("_", 1)
            allan_sensor = ((native.get("allan") or intr.get("allan") or {}).get("accel" if sensor == "accelerometer" else "gyro") or {})
            measured = allan_sensor.get(field)
            if field == "random_walk":
                status = allan_sensor.get("random_walk_status", "legacy estimate; duration not qualified")
            if measured is not None:
                ours, source = measured, "local Allan estimate"
        if ours is None and key in ("Imu.acc_scale", "Imu.acc_bias", "Imu.gyro_bias"):
            sensor, field = {"Imu.acc_scale": ("accelerometer", "scale"),
                             "Imu.acc_bias": ("accelerometer", "bias_m_s2"),
                             "Imu.gyro_bias": ("gyroscope", "bias_rad_s")}[key]
            ours = (intr.get(sensor) or {}).get(field)
            source = "local IMU estimate"
        fac = factory.get(key, factory.get(aliases.get(key), fac_imu.get(key)))
        if key == "update_rate" and ours is None:
            ours = (native.get("rate_hz") or {}).get("gyro")
        params.append(dict(parameter=key, unit=unit, measured=ours, factory=fac,
                           source=source, status=status))
    data["imu_parameters"] = params
    return data


def read_result(bundle: Path) -> dict:
    """What the last calibration of this bundle produced.

    Two different questions live in that one file and they used to share the word
    ``ok``:

      * did the solve RUN            -> the writer stores this as ``ok`` (True when
                                        the pipeline reached the end without raising)
      * did the result PASS checking -> ``compare.ok``, the three-way verdict

    Reading ``data["ok"]`` into a field also called ``done``/``ok`` made
    "finished" and "acceptable" the same word. It happened to behave because the
    page tested ``c.ok !== false`` rather than ``=== true``; flipping that one
    operator would have shown an out-of-tolerance calibration as a green
    "calibrated". The fields are therefore named for the question they answer:

      ran     the solve completed (regardless of quality)
      ok      the three-way check passed: True / False / None (no verdict)
      verdict "pass" / "fail" / "unknown", so the page never has to infer

    ``done`` stays as an alias for one release so anything outside this repo that
    reads it keeps working; new code must use ``ran``.
    """
    p = core.calib_kalibr(bundle) / "calibration_result.json"
    if not p.is_file():
        # The ONLY honest way to say "never ran". Callers test the empty dict;
        # they must not test individual keys, because a missing optional field
        # inside a real record is not the same thing as no record at all.
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        # The file exists but cannot be read: that is a run that happened and
        # left a broken record, not a bundle that was never calibrated. Saying
        # "not started" here would invite the operator to burn another 25 minutes
        # on a solver run that will fail the same way.
        return {"ran": False, "at": None, "done": False,
                "error": "calibration_result.json is unreadable",
                "ok": None, "verdict": "unknown", "baseline": {}, "verdicts": [],
                "files": [], "total_kb": 0, "job": {}}
    if not isinstance(data, dict):
        return {"ran": False, "at": None, "done": False,
                "error": "calibration_result.json is not an object",
                "ok": None, "verdict": "unknown", "baseline": {}, "verdicts": [],
                "files": [], "total_kb": 0, "job": {}}
    cmp_ = data.get("compare") or {}
    passed = data.get("quality_ok") if data.get("model_results") else cmp_.get("ok")
    ran = bool(data.get("ok"))
    return {
        "ran": ran,
        "at": data.get("at"),
        "error": data.get("error"),
        "seconds": data.get("seconds"),
        # compatibility alias: same value as "ran", kept for one release
        "done": ran,
        "ok": passed,
        "verdict": ("pass" if passed is True
                    else "fail" if passed is False
                    else "unknown"),
        "baseline": (cmp_.get("baseline") or {}),
        "verdicts": cmp_.get("verdicts") or [],
        "files": data.get("files") or _inventory(core.calib_kalibr(bundle), "all"),
        "total_kb": round(sum(float(f.get("kb") or 0) for f in (data.get("files") or [])), 1),
        "job": (data.get("steps") or {}),
    }


def start_calibrate(names: list[str], opts: dict | None = None,
                    service: dict | None = None) -> dict:
    opts = dict(opts or {})
    names = [str(n) for n in (names or []) if str(n).strip()]
    if not names:
        raise RuntimeError("select at least one bundle")
    for n in names:
        core._bundle_dir(n)
    svc = service_cfg(service)
    if not svc.get("host") or not svc.get("port"):
        raise RuntimeError("fill in the server host and port first")
    # One stage, always: the local camera solve happens before this job starts and
    # the server only runs kalibr_calibrate_imu_camera. The stage list is what the
    # panel titles itself with, so it says the truth instead of listing a step that
    # no longer exists.
    devices = [core._serial(core._bundle_dir(n)) or n for n in names]
    job, reused = core.claim_upload('calibrate', names, devices,
                                  profile='imu-cam', service=svc, stages=['imu-cam'])
    if reused:
        return job

    def work() -> None:
        try:
            for name in names:
                if job.get("cancel"):
                    raise core._Cancelled("cancelled before the calibration started")
                job["current"] = name
                bundle = core._bundle_dir(name)
                _stage(job, name, 1, "starting",
                       layer="compute", flow_pct=0.0, phase="starting")
                try:
                    rec = solve_one(bundle, job, name, svc, opts)
                except core._Cancelled:
                    raise
                except Exception as exc:
                    core.log(f"calibrate {job['id']} / {name} failed: {exc}")
                    core._item_patch(job, name, status='failed', message=str(exc)[:300])
                    core._flow(job, name, 'compute', state='failed', phase='failed')
                    core._flow(job, name, 'transport', state='failed' if job['items'][name].get('transport', {}).get('sent') else 'idle')
                    core._overall(job)
                    continue
                if rec.get("ok"):
                    core._item_patch(job, name, status="done", pct=100,
                                   message=_done_text(rec), result=rec.get("compare") or {})
                    core._flow(job, name, "compute", state="done", pct=100.0, phase="done")
                    core._flow(job, name, "transport", state="done", pct=100.0)
                elif rec.get("precheck_failed"):
                    # Nothing was packed and no solver ran: the row says so, and
                    # the shelf keeps pointing at the report that refused it.
                    core._item_patch(job, name, status="precheck_failed", pct=0,
                                   message=str(rec.get("error") or "数据检查不合格")[:300])
                    core._flow(job, name, "compute", state="failed", pct=0.0,
                             phase="data check failed")
                else:
                    core._item_patch(job, name, status="failed", pct=100,
                                   message=str(rec.get("error") or "calibration failed"))
                    core._flow(job, name, "compute", state="failed", phase="failed")
                    core._flow(job, name, "transport", state="failed")
                core._overall(job)
            failures = [value for value in job['items'].values() if value.get('status') in ('failed', 'precheck_failed')]
            job["status"] = "failed" if failures else "done"
            if failures:
                job['error'] = failures[0].get('message')
        except core._Cancelled as exc:
            job["status"] = "cancelled"
            core.log(f"calibrate {job['id']}: {exc}")
        except Exception as exc:  # noqa: BLE001
            core.log(f"calibrate {job['id']} failed: {exc}")
            job["status"] = "failed"
            cur = job.get("current")
            if cur:
                core._item_patch(job, cur, status="failed", message=str(exc)[:300])
        finally:
            job["finished"] = core._now()

    import threading
    threading.Thread(target=work, name=f"calibrate-{job['id']}", daemon=True).start()
    return job


