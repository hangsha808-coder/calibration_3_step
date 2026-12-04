"""Run one camera model through the normal upload, solve and export pipeline."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import app
import bundle_core as core
import calib_jobs
import mvis_bridge


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("bundle")
    parser.add_argument("model", choices=("omni-radtan", "equidistant"))
    args = parser.parse_args()
    app.CFG = app.load(ROOT / "config.json")
    mvis_bridge.configure(app.CFG)
    app.configure_bundles()
    job = core._job("calibrate", [args.bundle], profile="imu-cam")
    service = calib_jobs.service_cfg(app.CFG.get("kalibr_service"))
    result = calib_jobs.solve_one(core._bundle_dir(args.bundle), job, args.bundle, service,
                                  {"camera_model": args.model, "seed": "ours"})
    print(json.dumps({"ok": result.get("ok"), "quality_ok": result.get("quality_ok"),
                      "result_files": result.get("result_files"), "error": result.get("error")}, indent=2), flush=True)
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
