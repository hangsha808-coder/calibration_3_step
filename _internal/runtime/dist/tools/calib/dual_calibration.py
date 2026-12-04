"""Fit both camera models independently and export their actual measurements."""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

MODELS = {"equidistant": "pinhole-equi"}
ROLES = {"rgb_left_camera": "rgb0", "rgb_right_camera": "rgb1"}


def load_yaml(path):
    text = Path(path).read_text(encoding="utf-8-sig")
    if text.startswith("%"):
        text = text.split("\n", 1)[1]
    return yaml.safe_load(text)


def factory_format(report, model, factory=None, chain=None):
    """Only the fitted model is emitted; coefficients are never converted."""
    measured_keys = {"acc_noise_density", "acc_random_walk", "gyro_noise_density", "gyro_random_walk",
                     "Imu.acc_bias", "Imu.acc_scale", "Imu.gyro_bias"}
    data = {k: copy.deepcopy(v) for k, v in (factory or {}).items()
            if not isinstance(v, dict) and not k.startswith("%") and k not in measured_keys}
    data["calibration_model"] = model
    data["board"] = copy.deepcopy(report["target"])
    data['sampling_qualification'] = copy.deepcopy(report.get('sampling_qualification'))
    data["parameter_source"] = "local camera/IMU calibration; cloud camera-IMU fit" if chain else "local calibration"
    intr = report.get("imu_intrinsics") or {}
    allan = intr.get("allan") or {}
    for sensor, prefix in (("accel", "acc"), ("gyro", "gyro")):
        for field in ("noise_density", "random_walk"):
            value = (allan.get(sensor) or {}).get(field)
            if value is not None:
                data[f"{prefix}_{field}"] = value
    acc = intr.get("accel_scale_misalignment") or {}
    for key, value in (("Imu.acc_bias", intr.get("accel_bias")),
                       ("Imu.acc_scale", acc.get("scale")),
                       ("Imu.gyro_bias", intr.get("gyro_bias"))):
        if value is not None:
            data[key] = value
    for idx, (name, cam) in enumerate(report["cameras"].items()):
        expected = MODELS[model]
        if cam["model"] != expected:
            raise ValueError(f"{name}: requested {expected}, solver returned {cam['model']}")
        k, d = cam["K"], cam["D"]
        values = [k[0][0], k[1][1], k[0][2], k[1][2]]
        if model == "omni-radtan":
            values, coeffs = [d[0], *values], d[1:5]
        else:
            coeffs = d[:4]
        block = {"resolutions": [{"resolution": cam["resolution"],
                                  model: {"intrinsics": values, "distortion_coeffs": coeffs}}],
                 "rostopic": f"/{ROLES.get(name, name)}/image_raw",
                 "rms_px": cam["rms_px"],
                 "intrinsics_source": cam.get("intrinsics_source", "local fit")}
        ext = (report.get("extrinsics_cam_from_ref") or {}).get(name)
        block["T_cn_cnm1"] = ext["T_camN_cam0"] if ext else [[float(i == j) for j in range(4)] for i in range(4)]
        solved = (chain or {}).get(f"cam{idx}") or {}
        for key in ("T_cam_imu", "timeshift_cam_imu"):
            if key in solved:
                block[key] = solved[key]
        data[ROLES.get(name, name)] = block
    return data


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--out", required=True)
    parser.add_argument("--session", required=True)
    parser.add_argument("--only", nargs="+")
    parser.add_argument('--reuse-camera-dir')
    parser.add_argument('--reuse-imu-report')
    parser.add_argument('--imu-session')
    args, _ = parser.parse_known_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    factory_file = next(iter(Path(args.session).glob("camera_param*.yaml")), None)
    factory = load_yaml(factory_file) if factory_file else {}
    results = {}
    failures = []
    for model, solver_model in MODELS.items():
        target = out / "models" / model
        forwarded = list(argv)
        forwarded[forwarded.index("--out") + 1] = str(target)
        forwarded += ["--fps", "5", "--max-frames", "0", "--target-views", "0", "--select-views", "100", "--min-points", "64"]
        forwarded += ["--models", *([solver_model] * len(args.only or ROLES)), "--free-distortion"]
        if args.reuse_camera_dir:
            import calibrate_imu
            import calibrate_windows
            shutil.copytree(Path(args.reuse_camera_dir) / 'models' / model, target, dirs_exist_ok=True)
            report = json.loads((target / 'calibration_report.json').read_text(encoding='utf-8'))
            if not args.imu_session:
                raise ValueError('step2 recalibration requires its own IMU take')
            intr = calibrate_imu.run_imu_calibration(Path(args.imu_session), target / 'imu', quiet=False)
            if not intr or intr.get('schema_version') != 2:
                raise ValueError('step2 did not produce schema-2 IMU measurements')
            report['imu_intrinsics'] = calibrate_windows.to_jsonable(intr)
            (target / 'calibration_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
            calibrate_windows.write_imu_intrinsics(target / 'imu0_intrinsics.yaml', intr, args.imu_session)
            # This page embeds old IMU values; do not publish it after a step2-only update.
            (target / 'calibration_summary.html').unlink(missing_ok=True)
            print('step2: IMU updated; unchanged step1 camera measurements reused', flush=True)
            code = 0
        else:
            code = subprocess.call([sys.executable, "-u", str(Path(__file__).with_name("calibrate_windows.py")), *forwarded])
        try:
            if code:
                raise RuntimeError(f"solver exit {code}")
            report = json.loads((target / "calibration_report.json").read_text(encoding="utf-8"))
            data = factory_format(report, model, factory)
            (target / "camera_param.yaml").write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
            shutil.copy2(target / "calibration_win.yaml", target / "camchain.yaml")
            results[model] = {"report": f"models/{model}/calibration_report.json",
                              "camchain": f"models/{model}/camchain.yaml",
                              "camera_params": f"models/{model}/camera_param.yaml", "ok": True}
        except Exception as exc:
            failures.append(f"{model}: {exc}")
            results[model] = {"ok": False, "error": str(exc)}
    manifest = {"version": 1, "models": results, "ok": not failures}
    (out / "model_runs.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if failures:
        print("\n".join(failures), flush=True)
        return 1
    primary = out / "models/equidistant"
    for name in ("calibration_report.json", "calibration_win.yaml", "imu0_intrinsics.yaml", "calibration_summary.html"):
        if (primary / name).is_file():
            shutil.copy2(primary / name, out / name)
    combined = load_yaml(primary / "camera_param.yaml")
    combined["calibration_model"] = "equidistant"
    (out / "camera_param.yaml").write_text(yaml.safe_dump(combined, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
