from pathlib import Path
import importlib
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for folder in ("_internal", "camera", "imu", "relative_pose", "_internal/reference"):
    sys.path.insert(0, str(PROJECT_ROOT / folder))


def main():
    modules = {"camera": "step1_camera", "imu": "step2_imu", "relative_pose": "step3_imu_camera"}
    if len(sys.argv) < 2 or sys.argv[1] not in modules:
        raise SystemExit("Expected camera, imu or relative_pose")
    stage = sys.argv[1]
    module = importlib.import_module(modules[stage])
    return module.main(sys.argv[2:])


if __name__ == "__main__":
    raise SystemExit(main())
