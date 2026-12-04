#!/usr/bin/env python3
"""Compare a fresh calibration against the calibration the device shipped with.

    python tools/compare_calib.py --new <calibration_report.json | calibration_win.yaml>
    python tools/compare_calib.py --new ... --factory dist/Original_result/<sn>_<ts>.yaml

Why this is not a diff of two number lists
------------------------------------------
Every camera here is a fisheye, and ``xi`` / ``k1`` / ``k2`` are not
interchangeable between models: the same lens fitted as ``equidistant`` and as
``omni-radtan`` produces different coefficients that describe the *same* rays.
So "k1 moved 8 %, the lens changed" is not a conclusion you can draw from the
numbers. What is comparable, and what this tool reports, is the map itself:

  * **pixels for the same ray.** A ray is a direction in space; both models
    answer with a pixel. Point both at the same directions and subtract -- the
    answer is in px, it is what your detector / stereo matcher actually sees,
    and it is independent of which coefficients happen to be called k1.
  * **focal length**, which is a physical length on the sensor and therefore
    directly comparable across models once it is expressed in px at the same
    resolution (+ the % it moved).
  * **the stereo baseline**, in mm. This is a machined distance: it cannot
    change by 10 mm without the rig having been taken apart, so a large delta
    is a statement about the estimate, not about the device.

Two traps this tool guards against
----------------------------------
1. *Resolution, not channel name.* The factory yaml keys its lenses by name but
   stores one calibration per capture size, and several channels share a size.
   Matching on name alone silently compares a 2716 px lens against a 1360 px
   fit; matching on (size, model) and then on the nearest fx is honest, and the
   match is printed so a wrong lens is visible.
2. *A pinned distortion is not a measurement.* When the fit is seeded from the
   factory and the log says "factory xi/distortion, K refined", the distortion
   coefficients were **not** estimated on this data -- they are the prior,
   possibly averaged over several lenses of the same size. Comparing them to the
   factory then returns ~0 by construction and proves nothing. The tool detects
   that case and says so instead of printing a comforting zero.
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

from prepare_kalibr import parse_factory  # noqa: E402

# A channel name says where a lens sits on the rig; the factory yaml names the
# same lens differently (rgb0, cam3, uvc). Only the RGB pair has an unambiguous
# public mapping; everything else falls back to (resolution, model, nearest fx).
ALIAS = {"rgb_left_camera": "rgb0", "rgb_right_camera": "rgb1",
         "rgb_middle_camera": "uvc"}

# How much a difference is worth acting on. Calibrating the same lens twice moves
# fx by ~0.3 % and the rim by a pixel or two; those numbers come from repeated
# runs of this tool on this rig, not from a datasheet.
LIMITS = {
    "focal_pct": (1.0, 3.0),      # ok, caution, above = different lens / model
    "rim_px": (1.5, 4.0),         # px shift at the calibrated rim
    "baseline_mm": (0.5, 3.0),    # machined distance; >3 mm is an estimate problem
}


# --------------------------------------------------------------- projections
def project(model: str, K, D, rays) -> np.ndarray:
    """Unit rays in the camera frame -> pixels, for the three models in use.

    Brown's tangential terms are applied to the *normalised* coordinate the
    model hands over (tan(theta) for a pinhole, m = sin/(cos+xi) for the unified
    model). Skipping them looks harmless -- they are ~1e-3 -- but on a 178 deg
    lens m reaches 1, so p1/p2 are worth ~1 px at the rim, i.e. the same size as
    the difference this tool is trying to measure.
    """
    fx, fy, cx, cy = (float(v) for v in K[:4])
    D = np.asarray(D, np.float64).ravel()
    r = np.asarray(rays, np.float64).reshape(-1, 3)
    x, y, z = r[:, 0], r[:, 1], r[:, 2]
    rho = np.hypot(x, y)
    eps = 1e-12

    if model == "omni-radtan":
        xi = float(D[0]) if D.size else 1.0
        k1, k2, p1, p2 = (list(D[1:]) + [0.0] * 4)[:4]
        th = np.arctan2(rho, z)
        m = np.sin(th) / np.maximum(np.cos(th) + xi, eps)
        a = np.where(rho > eps, x / np.maximum(rho, eps) * m, 0.0)
        b = np.where(rho > eps, y / np.maximum(rho, eps) * m, 0.0)
    elif model == "pinhole-equi":
        k = (list(D) + [0.0] * 4)[:4]
        th = np.arctan2(rho, z)
        t2 = th * th
        td = th * (1 + k[0] * t2 + k[1] * t2 ** 2 + k[2] * t2 ** 3 + k[3] * t2 ** 4)
        a = np.where(rho > eps, x / np.maximum(rho, eps) * td, 0.0)
        b = np.where(rho > eps, y / np.maximum(rho, eps) * td, 0.0)
        return np.stack([fx * a + cx, fy * b + cy], axis=1)
    else:                                              # pinhole-radtan
        k1, k2, p1, p2 = (list(D) + [0.0] * 4)[:4]
        zz = np.where(np.abs(z) < eps, eps, z)
        a, b = x / zz, y / zz

    r2 = a * a + b * b
    rad = 1.0 + k1 * r2 + k2 * r2 * r2
    a2 = a * rad + 2.0 * p1 * a * b + p2 * (r2 + 2.0 * a * a)
    b2 = b * rad + p1 * (r2 + 2.0 * b * b) + 2.0 * p2 * a * b
    return np.stack([fx * a2 + cx, fy * b2 + cy], axis=1)


def rays_cone(theta_max_deg: float, step_deg: float = 0.5,
              az_step_deg: float = 3.0) -> np.ndarray:
    """A full cone of rays, so the comparison covers every direction, not a line."""
    th = np.radians(np.arange(1.0, theta_max_deg + 1e-9, step_deg))
    az = np.radians(np.arange(0.0, 360.0, az_step_deg))
    T, A = np.meshgrid(th, az, indexing="ij")
    st = np.sin(T)
    return np.stack([st * np.cos(A), st * np.sin(A), np.cos(T)], axis=-1).reshape(-1, 3)


def radial_px(model, K, D, thetas_deg) -> np.ndarray:
    """Image radius (px, from the principal point) at a given incidence angle."""
    th = np.radians(np.asarray(thetas_deg, np.float64))
    rays = np.stack([np.sin(th), np.zeros_like(th), np.cos(th)], axis=1)
    uv = project(model, K, D, rays)
    return np.hypot(uv[:, 0] - float(K[2]), uv[:, 1] - float(K[3]))


# --------------------------------------------------------------------- input
def load_new(path: Path) -> tuple[dict, dict]:
    """New calibration -> ({name: cam}, report-ish meta). Report json preferred.

    The json carries the channel names, the resolution and the note about how the
    intrinsics were obtained ("factory xi/distortion, K refined" vs a free fit),
    and that note is the difference between a real comparison and a circular one.
    """
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        cams = {}
        for name, c in (data.get("cameras") or {}).items():
            cams[name] = {"model": c["model"], "K": list(c["K"] if len(c["K"]) == 4
                                                         else [c["K"][0][0], c["K"][1][1],
                                                               c["K"][0][2], c["K"][1][2]]),
                          "D": list(c["D"]), "res": c.get("resolution"),
                          "source": c.get("intrinsics_source"),
                          "src": "report"}
        return cams, {"kind": "report", "raw": data}

    # Kalibr camchain (this tool's own calibration_win.yaml). Intrinsics for the
    # unified model pack xi first, exactly like the factory yaml.
    text = path.read_text(encoding="utf-8", errors="replace")
    cams = {}
    for blk in re.split(r"^(?=[A-Za-z_]\w*:\s*$)", text, flags=re.M):
        head = re.match(r"^([A-Za-z_]\w*):\s*$", blk, flags=re.M)
        if not head:
            continue
        name = head.group(1)
        model = re.search(r"camera_model\s*:\s*(\S+)", blk)
        intr = re.search(r"intrinsics\s*:\s*\[([^\]]*)\]", blk)
        dist = re.search(r"distortion_coeffs\s*:\s*\[([^\]]*)\]", blk)
        res = re.search(r"resolution\s*:\s*\[\s*(\d+)\s*,\s*(\d+)", blk)
        if not (model and intr and res):
            continue
        nums = [float(v) for v in re.findall(r"[-+]?[\d.]+(?:[eE][-+]?\d+)?", intr.group(1))]
        dco = [float(v) for v in re.findall(r"[-+]?[\d.]+(?:[eE][-+]?\d+)?",
                                            dist.group(1))] if dist else []
        if model.group(1).startswith("omni"):
            cams[name] = {"model": "omni-radtan", "K": nums[1:5], "D": [nums[0]] + dco,
                          "res": [int(res.group(1)), int(res.group(2))],
                          "source": "camchain", "src": "yaml"}
        else:
            cams[name] = {"model": "pinhole-radtan", "K": nums[:4], "D": dco,
                          "res": [int(res.group(1)), int(res.group(2))],
                          "source": "camchain", "src": "yaml"}
    return cams, {"kind": "camchain", "raw": None}


def match_factory(name: str, cam: dict, factory: dict) -> tuple[dict | None, str]:
    """Pick the factory block that describes *this* lens; say how it was picked."""
    res = tuple(int(v) for v in (cam.get("res") or (0, 0)))
    blocks = [(k, b) for k, hit in (factory.get("cameras") or {}).items()
              for b in hit.get("blocks", [])]
    same = [(k, b) for k, b in blocks if k == res and b["model"] == cam["model"]]
    alias = ALIAS.get(name)
    if alias:
        for k, b in same:
            if b.get("owner") == alias:
                return b, f"by name ({alias})"
    if not same:          # same size, but the vendor published another model
        same = [(k, b) for k, b in blocks if k == res]
        if not same:
            return None, "no factory entry at this resolution"
    if len(same) == 1:
        return same[0][1], f"by resolution {res}"
    # several lenses share this size (four 640x480 mono sensors) -- the focal
    # length is the only thing that tells them apart, and getting it wrong is
    # visible as a 10-30 % fx delta that is not really there
    fx = float(cam["K"][0])
    best = min(same, key=lambda kb: abs(float(kb[1]["K"][0]) - fx))
    return best[1], (f"by resolution {res} + nearest fx "
                     f"({len(same)} lenses at this size: "
                     f"{', '.join(sorted({b.get('owner', '?') for _k, b in same}))})")


def factory_transforms(path: Path) -> dict:
    """owner -> 4x4 T_cn_cnm1, for the stereo baseline in the factory yaml."""
    text = path.read_text(encoding="utf-8", errors="replace")
    out = {}
    for blk in re.split(r"^(?=[A-Za-z_]\w*:\s*$)", text, flags=re.M):
        head = re.match(r"^([A-Za-z_]\w*):\s*$", blk, flags=re.M)
        if not head:
            continue
        m = re.search(r"T_cn_cnm1:\s*\[([^\]]*)\]", blk, flags=re.S)
        if not m:
            continue
        nums = [float(v) for v in re.findall(r"[-+]?[\d.]+(?:[eE][-+]?\d+)?", m.group(1))]
        if len(nums) == 16:
            out[head.group(1)] = np.asarray(nums, np.float64).reshape(4, 4)
    return out


# ------------------------------------------------------------------ analysis
def compare_camera(name: str, cam: dict, fblk: dict | None) -> dict:
    """One camera: focal/principal point, pixel shift per ray, radial profile."""
    K, D, model = [float(v) for v in cam["K"][:4]], list(cam["D"]), cam["model"]
    w, h = (int(v) for v in (cam.get("res") or (0, 0)))
    row = {"camera": name, "model": model, "resolution": [w, h],
           "new": {"fx": K[0], "fy": K[1], "cx": K[2], "cy": K[3], "D": D},
           "factory": None, "delta": None, "rays": None, "radial": None,
           "source": cam.get("source")}
    if fblk is None:
        return row

    fK = [float(v) for v in fblk["K"][:4]]
    fD = list(fblk["D"])
    row["factory"] = {"fx": fK[0], "fy": fK[1], "cx": fK[2], "cy": fK[3],
                      "D": fD, "model": fblk["model"],
                      "owner": fblk.get("owner")}
    row["delta"] = {k: {"px": K[i] - fK[i], "pct": (K[i] - fK[i]) / fK[i] * 100.0}
                    for i, k in enumerate(("fx", "fy", "cx", "cy"))}

    # --- the same rays through both models -------------------------------
    # theta_max = the widest angle both models can still put inside the frame,
    # otherwise the comparison would credit one model for extrapolating past the
    # sensor edge and report a shift that no pixel ever sees
    diag = 0.5 * math.hypot(w, h)
    probe = rays_cone(89.0, 1.0, 6.0)
    pn = project(model, K, D, probe)
    pf = project(fblk["model"], fK, fD, probe)
    inside = ((pn[:, 0] >= 0) & (pn[:, 0] < w) & (pn[:, 1] >= 0) & (pn[:, 1] < h)
              & (pf[:, 0] >= 0) & (pf[:, 0] < w) & (pf[:, 1] >= 0) & (pf[:, 1] < h)
              & np.isfinite(pn).all(axis=1) & np.isfinite(pf).all(axis=1))
    if not inside.any():
        return row
    th = np.degrees(np.arccos(np.clip(probe[inside, 2], -1, 1)))
    tn = th.max()

    fine = rays_cone(min(tn, 89.0), 0.5, 3.0)
    pn = project(model, K, D, fine)
    pf = project(fblk["model"], fK, fD, fine)
    d = np.linalg.norm(pn - pf, axis=1)
    ok = np.isfinite(d)
    th = np.degrees(np.arccos(np.clip(fine[:, 2], -1, 1)))

    cone = thunder = None
    cov = None
    if cam.get("coverage_deg"):
        cov = float(cam["coverage_deg"])
    bands = {"cone": th <= (cov if cov else 60.0), "frame": ok}
    for key, m in bands.items():
        m = m & ok
        if not m.any():
            continue
        stat = {"mean_px": float(d[m].mean()), "p95_px": float(np.percentile(d[m], 95)),
                "max_px": float(d[m].max()),
                "frac_of_diag_pct": float(d[m].max() / diag * 100.0),
                "theta_max_deg": float(th[m].max()), "rays": int(m.sum())}
        if key == "cone":
            cone = stat
        else:
            thunder = stat
    row["rays"] = {"cone": cone, "frame": thunder,
                   "coverage_deg": cov, "frame_theta_deg": float(tn)}

    # --- radial profile: the number to quote when someone asks "is the
    # distortion the same?" -- px of radius at fixed incidence angle
    angs = [a for a in (10, 20, 30, 40, 50, 60, 70, 80)
            if a <= (cov or 60.0) * 1.0 + 1e-9 or a <= tn]
    rn = radial_px(model, K, D, angs)
    rf = radial_px(fblk["model"], fK, fD, angs)
    row["radial"] = {"deg": angs, "new_px": [float(v) for v in rn],
                     "factory_px": [float(v) for v in rf],
                     "delta_px": [float(v) for v in (rn - rf)]}
    # identical coefficients => the shift measured above is focal only, and that
    # is a completely different statement from "the lens model changed"
    n = min(len(D), len(fD))
    row["dist_same"] = bool(np.allclose(np.asarray(D[:n], np.float64),
                                        np.asarray(fD[:n], np.float64),
                                        rtol=1e-4, atol=1e-6))
    return row


def pinned_prior(cam: dict, fblk: dict | None, factory: dict) -> str | None:
    """Was this camera's distortion the prior rather than a measurement?

    Two signals: the fit itself says so in ``intrinsics_source``, or the
    coefficients come out *identical* to the average over every lens the vendor
    published at that size -- which is what the pin does when several cameras
    share a resolution.
    """
    src = (cam.get("source") or "").lower()
    if "factory" in src and "k refined" in src:
        return f"pin: {cam.get('source')}"
    if not fblk:
        return None
    res = tuple(int(v) for v in (cam.get("res") or (0, 0)))
    hit = (factory.get("cameras") or {}).get(res)
    if not hit or not hit.get("blocks"):
        return None
    n = max(len(b["D"]) for b in hit["blocks"])
    avg = np.mean([[*(b["D"] + [0.0] * n)][:n] for b in hit["blocks"]], axis=0)
    d = np.asarray(cam["D"][:n], np.float64)
    if np.allclose(d, avg, rtol=1e-4, atol=1e-6) and len(hit["blocks"]) > 1:
        return (f"pin: D equals the average of {len(hit['blocks'])} factory lenses "
                f"at {res[0]}x{res[1]}")
    return None


def stereo(new: dict, factory_path: Path, ref_name: str | None) -> dict | None:
    """Baseline + relative rotation, new vs factory (mm / deg)."""
    tr = factory_transforms(factory_path)
    if "rgb1" not in tr:
        return None
    out = {"factory": {}, "new": {}}
    F = tr["rgb1"]
    # the factory yaml writes its transforms in metres; everything this tool
    # prints is millimetres, because that is the unit a baseline is quoted in
    out["factory"] = {"baseline_mm": float(np.linalg.norm(F[:3, 3])) * 1000.0,
                      "angle_deg": float(np.degrees(
                          math.acos(min(1.0, abs(float(np.trace(F[:3, :3]) - 1) / 2))))),
                      "t_mm": [float(v) * 1000.0 for v in F[:3, 3]],
                      "from": "rgb1 T_cn_cnm1"}
    lname = ref_name if ref_name in new else ("rgb_left_camera" if "rgb_left_camera" in new else None)
    if lname is None:
        return out
    others = [n for n in new if n != lname]
    if not others:
        return out
    rname = "rgb_right_camera" if "rgb_right_camera" in new else others[0]
    c0, c1 = new[lname], new[rname]
    # the two intrinsics carry no pose, so the baseline is read from the report
    # table when it exists (see caller) -- here only the names are recorded
    out["new"] = {"pair": [lname, rname]}
    return out


# ------------------------------------------------------------------- printing
def _fmt(v, w=8, p=2):
    if v is None:
        return " " * (w - 2) + "--"
    if isinstance(v, float):
        return f"{v:>{w}.{p}f}"
    return f"{str(v):>{w}}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--new", required=True,
                    help="fresh calibration: calibration_report.json (richest) "
                         "or calibration_win.yaml")
    ap.add_argument("--factory", help="factory yaml (default: newest in Original_result/)")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    args = ap.parse_args(argv)

    new_path = Path(args.new).expanduser()
    if not new_path.is_file():
        raise SystemExit(f"not found: {new_path}")
    cams, meta = load_new(new_path)

    if args.factory:
        fpath = Path(args.factory).expanduser()
    else:
        root = Path(__file__).resolve().parent.parent
        found = sorted((root / "Original_result").glob("*.y*ml")) or \
            sorted((root / "dist" / "Original_result").glob("*.y*ml"))
        if not found:
            raise SystemExit("no factory yaml found in Original_result/ -- pass --factory")
        fpath = max(found, key=lambda p: p.stat().st_mtime)
    factory = parse_factory(fpath)

    rows, notes = [], {}
    for name, cam in cams.items():
        fblk, how = match_factory(name, cam, factory)
        row = compare_camera(name, cam, fblk)
        row["match"] = how
        pin = pinned_prior(cam, fblk, factory)
        if pin:
            row["pinned"] = pin
        rows.append(row)
        if pin:
            notes[name] = pin

    # baseline: prefer the report's own extrinsics table (it knows the pair)
    st = None
    rep = (meta.get("raw") or {})
    table = rep.get("extrinsics_table") or {}
    pos = {r["channel"]: r for r in (table.get("rows") or [])}
    if "rgb_left_camera" in pos and "rgb_right_camera" in pos:
        r = pos["rgb_right_camera"]
        st = stereo(cams, fpath, "rgb_left_camera") or {}
        st.setdefault("new", {})
        st["new"].update({"pair": ["rgb_left_camera", "rgb_right_camera"],
                          "baseline_mm": float(r.get("distance_mm") or 0.0),
                          "rotation_deg": float(r.get("rotation_deg") or 0.0),
                          "t_mm": r.get("position_mm"), "n_pairs": r.get("n_pairs"),
                          "status": r.get("status")})
        if st.get("factory") and st["new"].get("baseline_mm"):
            st["delta_mm"] = st["new"]["baseline_mm"] - st["factory"]["baseline_mm"]
            st["delta_pct"] = (st["delta_mm"] / st["factory"]["baseline_mm"] * 100.0)
    else:
        st = stereo(cams, fpath, None)

    if args.json:
        print(json.dumps({"new": str(new_path), "factory": str(fpath),
                          "cameras": rows, "stereo": st,
                          "limits": LIMITS, "notes": notes},
                         indent=2, ensure_ascii=False))
        return 0

    # ------------------------------------------------------------- the report
    print(f"factory : {fpath}")
    print(f"new     : {new_path}")
    tgt = rep.get("target") or {}
    if tgt:
        print(f"target  : {tgt.get('rows')}x{tgt.get('cols')} tags, "
              f"{tgt.get('tag_size', 0) * 1000:.1f} mm edge, "
              f"spacing ratio {tgt.get('tag_spacing')}")
    print()

    hdr = f"{'camera':22s}{'model':14s}{'match':22s}" + \
          "".join(f"{k:>9s}" for k in ("fx", "fy", "cx", "cy"))
    print(hdr)
    print("-" * len(hdr))
    for row in rows:
        d = row["delta"]
        print(f"{row['camera']:22s}{row['model']:14s}{row['match'][:21]:22s}"
              + "".join(_fmt(row["new"][k], 9) for k in ("fx", "fy", "cx", "cy")))
        if d:
            print(f"{'  factory':22s}{'':14s}{'':22s}"
                  + "".join(_fmt(row["factory"][k], 9) for k in ("fx", "fy", "cx", "cy")))
            print(f"{'  delta':22s}{'':14s}{'':22s}"
                  + "".join(_fmt(d[k]["px"], 9, 2) for k in ("fx", "fy", "cx", "cy"))
                  + "   px")
            print(f"{'  delta %':22s}{'':14s}{'':22s}"
                  + "".join(_fmt(d[k]["pct"], 9, 2) for k in ("fx", "fy", "cx", "cy"))
                  + "   %")
    print()

    print("same ray -> pixel shift, new model vs factory model")
    print(f"{'camera':22s}{'cone mean':>10s}{'cone p95':>9s}{'cone max':>9s}"
          f"{'frame p95':>10s}{'frame max':>10s}{'max/diag':>9s}")
    print("-" * 79)
    for row in rows:
        rr = row.get("rays") or {}
        c, f = rr.get("cone") or {}, rr.get("frame") or {}
        print(f"{row['camera']:22s}"
              + _fmt(c.get("mean_px"), 10, 2) + _fmt(c.get("p95_px"), 9, 2)
              + _fmt(c.get("max_px"), 9, 2) + _fmt(f.get("p95_px"), 10, 2)
              + _fmt(f.get("max_px"), 10, 2)
              + _fmt((f.get("frac_of_diag_pct") or 0) / 100.0 * 100, 9, 2))
    print("  cone  = inside the field this calibration actually saw (the board only "
          "covered the middle of a 190 deg lens)")
    print("  frame = every ray both models keep inside the image, i.e. out to the rim")
    for row in rows:
        rr = row.get("rays") or {}
        if rr.get("coverage_deg"):
            print(f"    {row['camera']}: cone {rr['coverage_deg']:.0f} deg, frame "
                  f"{rr.get('frame_theta_deg', 0):.0f} deg")
    print()

    print("distortion as pixels: image radius at fixed incidence angle")
    for row in rows:
        rad = row.get("radial")
        if not rad:
            continue
        print(f"  {row['camera']}  ({row['model']})")
        print("    theta deg " + "".join(f"{a:>8d}" for a in rad["deg"]))
        print("    new    px " + "".join(f"{v:>8.1f}" for v in rad["new_px"]))
        print("    factory   " + "".join(f"{v:>8.1f}" for v in rad["factory_px"]))
        print("    delta  px " + "".join(f"{v:>+8.1f}" for v in rad["delta_px"]))
    print()

    if st:
        print("stereo (rgb_left -> rgb_right)")
        fac, nw = st.get("factory") or {}, st.get("new") or {}
        if fac:
            print(f"  factory baseline {fac['baseline_mm']:8.2f} mm   "
                  f"t = [{', '.join(f'{v:+.2f}' for v in fac['t_mm'])}] mm   "
                  f"(owner rgb1, T_cn_cnm1)")
        if nw.get("baseline_mm"):
            print(f"  new     baseline {nw['baseline_mm']:8.2f} mm   "
                  f"t = [{', '.join(f'{v:+.2f}' for v in (nw.get('t_mm') or []))}] mm   "
                  f"rot {nw.get('rotation_deg', 0):.2f} deg over "
                  f"{nw.get('n_pairs')} co-observed frames")
        if st.get("delta_mm") is not None:
            print(f"  delta   {st['delta_mm']:+8.2f} mm ({st['delta_pct']:+.1f} %)")
        print()

    # ------------------------------------------------------------- what it means
    print("reading it")
    fok, fbad = LIMITS["focal_pct"]
    rok, rbad = LIMITS["rim_px"]
    for row in rows:
        d = row["delta"]
        if not d:
            print(f"  {row['camera']}: no factory entry -- nothing to compare against")
            continue
        worst = max(abs(d[k]["pct"]) for k in ("fx", "fy"))
        rr = ((row.get("rays") or {}).get("cone") or {}).get("max_px")
        msg = []
        if worst <= fok:
            msg.append(f"focal within {worst:.2f} % -- same lens, same model")
        elif worst <= fbad:
            msg.append(f"focal moved {worst:.2f} % -- a fractional fx error of that size "
                       f"is the same fractional depth error at any range")
        else:
            msg.append(f"focal differs {worst:.2f} % -- not the same lens/model; do not "
                       f"mix the two calibrations")
        if rr is not None:
            if row.get("pinned"):
                msg.append(f"rim shifts {rr:.1f} px, but this fit reused the factory "
                           f"distortion, so that shift is the focal move (and the "
                           f"averaging over lenses), not a changed lens model")
            elif rr <= rok:
                msg.append(f"rim agrees within {rr:.1f} px")
            elif row.get("dist_same"):
                msg.append(f"rim shifts {rr:.1f} px, but every distortion term is "
                           f"identical to the factory: the whole shift is the focal "
                           f"move, the lens model did not change")
            elif rr <= rbad:
                msg.append(f"rim shifts {rr:.1f} px -- visible on a 1-2 px detector, "
                           f"re-record the rim before trusting the edges")
            else:
                msg.append(f"rim shifts {rr:.1f} px -- the two calibrations draw "
                           f"different lenses, at least out at the rim")
        print(f"  {row['camera']}: " + "; ".join(msg))
    if st and st.get("delta_mm") is not None:
        dm = abs(st["delta_mm"])
        okmm, badmm = LIMITS["baseline_mm"]
        if dm <= okmm:
            print(f"  stereo: baseline within {dm:.2f} mm -- same rig, rig did not move")
        elif dm <= badmm:
            print(f"  stereo: baseline differs {dm:.2f} mm -- check which fit is wrong "
                  f"(a weakly covered rim on one camera does that)")
        else:
            print(f"  stereo: baseline differs {dm:.2f} mm. A machined baseline cannot "
                  f"change by that much: at least one of the two calibrations has the "
                  f"extrinsic wrong, or the two yamls describe different rigs")
    if notes:
        print()
        for name, why in notes.items():
            print(f"  ! {name}: distortion was NOT measured on this data ({why}).")
            print(f"    The coefficients are the prior, so comparing them with the "
                  f"factory is circular. Only K and the extrinsics of this run are "
                  f"independent.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
