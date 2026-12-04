"""Extract frames from recordings for OpenMVIS camera calibration.

Three accepted inputs:
- a single video file
- a text playlist (one video per line, sampled in order)
- an existing image directory (frames are counted, nothing is copied)

Output is always ``000001.jpg, 000002.jpg ...``; the last line is a JSON result the
parent process parses.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}


def _collect(source: Path) -> tuple[list[Path], bool]:
    """Return (video list, whether the input already is an image directory)."""
    if source.is_dir():
        images = sorted(p for p in source.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        if images:
            return images, True
        videos = sorted(p for p in source.iterdir()
                        if p.suffix.lower() in {".mp4", ".mkv", ".avi", ".mov"})
        return videos, False
    if source.suffix.lower() == ".txt":
        lines = [line.strip().strip('"') for line in
                 source.read_text(encoding="utf-8", errors="replace").splitlines()]
        return [Path(x) for x in lines if x and Path(x).exists()], False
    return [source], False


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=float, default=2.0, help="target sampling rate")
    ap.add_argument("--max-frames", type=int, default=400)
    ap.add_argument("--quality", type=int, default=95)
    args = ap.parse_args(argv)

    source = Path(args.source)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    items, is_images = _collect(source)

    if is_images:
        print(json.dumps({"frames": len(items), "clips": 0, "reused": True,
                          "dir": str(source)}, ensure_ascii=False))
        return 0
    if not items:
        print(json.dumps({"frames": 0, "clips": 0, "error": f"no usable video: {source}"},
                         ensure_ascii=False))
        return 2

    try:
        import cv2  # noqa: PLC0415 - OpenCV is only required when frames must be extracted

    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"frames": 0, "error": f"OpenCV missing: {exc}"}, ensure_ascii=False))
        return 3

    per_clip = max(1, args.max_frames // len(items))
    written = 0
    for clip in items:
        cap = cv2.VideoCapture(str(clip))
        if not cap.isOpened():
            cap.release()
            continue
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        step = max(1, int(round(src_fps / max(args.fps, 0.01))))
        idx = 0
        taken = 0
        while taken < per_clip:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % step == 0:
                written += 1
                name = f"{written:06d}.jpg"
                cv2.imwrite(str(out_dir / name), frame,
                            [int(cv2.IMWRITE_JPEG_QUALITY), args.quality])
                taken += 1
            idx += 1
        cap.release()
        if written >= args.max_frames:
            break
        _ = total

    print(json.dumps({"frames": written, "clips": len(items), "dir": str(out_dir),
                      "fps": args.fps, "reused": False}, ensure_ascii=False))
    return 0 if written else 4


if __name__ == "__main__":
    sys.exit(main())
