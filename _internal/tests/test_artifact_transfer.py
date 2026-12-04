from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "runtime"
sys.path.insert(0, str(ROOT / "dist" / "tools" / "kalibr"))

import artifact_transfer  # noqa: E402


class _Response:
    def __init__(self, status, body):
        self.status = status
        self._body = body

    def read(self):
        return self._body


class _Connection:
    def __init__(self, routes):
        self.routes = routes
        self.path = None

    def request(self, method, path, headers=None):
        self.path = path

    def getresponse(self):
        status, body = self.routes.get(self.path, (404, b"missing"))
        return _Response(status, body)

    def close(self):
        pass


class _Core:
    def __init__(self, routes):
        self.routes = routes

    def _conn(self, service):
        return _Connection(self.routes)

    def log(self, message):
        pass


class ArtifactTransferTests(unittest.TestCase):
    def test_downloads_nested_file_and_writes_verified_receipt(self):
        payload = b"calibration-result\n"
        digest = hashlib.sha256(payload).hexdigest()
        artifact = {"path": "logs/result.txt", "bytes": len(payload), "sha256": digest}
        manifest = {"bundle": "job-1", "job_id": "id-1", "artifacts": [artifact]}
        routes = {
            "/v1/calibration/jobs/job-1/download-manifest":
                (200, json.dumps(manifest).encode()),
            "/v1/calibration/jobs/job-1/files/logs/result.txt": (200, payload),
        }
        with tempfile.TemporaryDirectory() as folder:
            destination = Path(folder) / "cloud" / "job-1"
            receipt = artifact_transfer.download_all(
                _Core(routes), {"jobs_path": "/v1/calibration/jobs"}, "job-1", destination
            )
            self.assertEqual((destination / "logs" / "result.txt").read_bytes(), payload)
            self.assertTrue(receipt["published"])
            self.assertTrue((destination.parent / "download_receipt.json").is_file())

    def test_rejects_path_traversal(self):
        with self.assertRaises(ValueError):
            artifact_transfer.verify_files(
                Path.cwd(), [{"path": "../outside", "bytes": 0, "sha256": "0" * 64}]
            )


if __name__ == "__main__":
    unittest.main()
