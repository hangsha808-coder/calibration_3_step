from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
for folder in ("_internal", "camera", "imu", "relative_pose", "_internal/reference"):
    sys.path.insert(0, str(ROOT / folder))


def main():
    suite = unittest.defaultTestLoader.discover(str(ROOT / "_internal/tests"))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        return 1
    for stage in ("camera", "imu", "relative_pose"):
        process = subprocess.run([sys.executable, str(ROOT / "_internal/launch.py"), stage, "--help"], capture_output=True, text=True)
        if process.returncode:
            print(process.stderr)
            return process.returncode
    print("Tests and all three launchers: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
