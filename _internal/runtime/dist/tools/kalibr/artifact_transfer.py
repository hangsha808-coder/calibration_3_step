"""Verified artifact download helpers for the calibration job service.

The server exposes a manifest containing every result file's relative path,
size and SHA-256 digest.  Files are published locally only after all three
values have been checked.  The returned receipt can also be sent to the
server's release endpoint to prove that the complete result was preserved.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path, PurePosixPath
from urllib.parse import quote


def _safe_relative(value: object) -> Path:
    text = str(value or "").replace("\\", "/")
    posix = PurePosixPath(text)
    if not text or posix.is_absolute() or any(part in ("", ".", "..") for part in posix.parts):
        raise ValueError(f"unsafe artifact path: {value!r}")
    return Path(*posix.parts)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _normalized_artifacts(artifacts: object) -> list[dict]:
    if not isinstance(artifacts, list) or not artifacts:
        raise ValueError("artifact manifest is empty or malformed")
    output: list[dict] = []
    seen: set[str] = set()
    for item in artifacts:
        if not isinstance(item, dict):
            raise ValueError("artifact manifest entry must be an object")
        relative = _safe_relative(item.get("path"))
        name = relative.as_posix()
        if name in seen:
            raise ValueError(f"duplicate artifact path: {name}")
        seen.add(name)
        try:
            size = int(item["bytes"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid byte count for {name}") from exc
        digest = str(item.get("sha256") or "").lower()
        if size < 0 or len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
            raise ValueError(f"invalid size or SHA-256 for {name}")
        output.append({"path": name, "bytes": size, "sha256": digest})
    return output


def verify_files(root: Path, artifacts: object) -> dict:
    """Verify all manifest entries below *root* and return a release receipt."""
    root = Path(root).resolve()
    expected = _normalized_artifacts(artifacts)
    for item in expected:
        target = (root / _safe_relative(item["path"])).resolve()
        target.relative_to(root)
        if not target.is_file():
            raise FileNotFoundError(f"downloaded artifact is missing: {item['path']}")
        actual_size = target.stat().st_size
        if actual_size != item["bytes"]:
            raise ValueError(
                f"artifact size mismatch for {item['path']}: {actual_size} != {item['bytes']}"
            )
        actual_digest = _sha256(target)
        if actual_digest != item["sha256"]:
            raise ValueError(f"artifact SHA-256 mismatch for {item['path']}")
    return {
        "published": True,
        "artifacts": expected,
        "verified_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def _get(core, svc: dict, path: str) -> tuple[int, bytes]:
    conn = core._conn(svc)
    try:
        conn.request("GET", path, headers={"Connection": "close"})
        response = conn.getresponse()
        return int(response.status), response.read()
    finally:
        conn.close()


def _get_with_retry(core, svc: dict, path: str, label: str) -> bytes:
    deadline = time.monotonic() + float(os.getenv("NET_RETRY_MAX_S", "86400"))
    attempt = 0
    while True:
        try:
            status, body = _get(core, svc, path)
            if 200 <= status < 300:
                return body
            if status == 404:
                raise FileNotFoundError(f"server artifact not found: {label}")
            if 400 <= status < 500:
                detail = body.decode("utf-8", "replace")[:300]
                raise RuntimeError(f"server returned HTTP {status} for {label}: {detail}")
        except (OSError, TimeoutError) as exc:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"download timed out for {label}") from exc
        if time.monotonic() >= deadline:
            raise TimeoutError(f"download timed out for {label}")
        wait = min(60.0, 2.0 * (2 ** min(attempt, 5)))
        if hasattr(core, "log"):
            core.log(f"artifact download interrupted for {label}; retrying in {wait:.0f}s")
        time.sleep(wait)
        attempt += 1


def download_all(core, svc: dict, key: str, destination: Path) -> dict:
    """Download and verify every artifact produced by one successful job."""
    key = str(key).strip()
    if not key or "/" in key or "\\" in key or key in (".", ".."):
        raise ValueError(f"invalid job key: {key!r}")
    base = str(svc["jobs_path"]).rstrip("/")
    encoded_key = quote(key, safe="")
    manifest_blob = _get_with_retry(
        core, svc, f"{base}/{encoded_key}/download-manifest", "download manifest"
    )
    try:
        manifest = json.loads(manifest_blob.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("server returned a malformed download manifest") from exc
    if not isinstance(manifest, dict) or str(manifest.get("bundle") or "") != key:
        raise ValueError("download manifest belongs to a different job")
    artifacts = _normalized_artifacts(manifest.get("artifacts"))

    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    for item in artifacts:
        relative = _safe_relative(item["path"])
        target = (destination / relative).resolve()
        target.relative_to(destination)
        target.parent.mkdir(parents=True, exist_ok=True)
        blob = _get_with_retry(
            core,
            svc,
            f"{base}/{encoded_key}/files/{quote(item['path'], safe='/')}",
            item["path"],
        )
        if len(blob) != item["bytes"] or hashlib.sha256(blob).hexdigest() != item["sha256"]:
            raise ValueError(f"download verification failed for {item['path']}")
        temporary = target.with_name(target.name + ".part")
        temporary.write_bytes(blob)
        os.replace(temporary, target)

    receipt = verify_files(destination, artifacts)
    receipt.update({"bundle": key, "job_id": manifest.get("job_id")})
    receipt_path = destination.parent / "download_receipt.json"
    temporary_receipt = receipt_path.with_name(receipt_path.name + ".part")
    temporary_receipt.write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary_receipt, receipt_path)
    return receipt
