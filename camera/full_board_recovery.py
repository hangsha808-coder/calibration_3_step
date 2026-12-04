"""Full-board-plane inverse recovery for severe fisheye Step1 calibration."""
from __future__ import annotations

from collections import Counter

import cv2
import numpy as np

from assisted_grid import gradient_corner
from corner_refinement import inspect
import stereo_method as method


CANVAS_SIZE = 900
CANVAS_MARGIN_TAGS = 0.38
GEOMETRY_GATE_PX = 5.0


def board_extents(board: dict) -> tuple[float, float, float, float]:
    size = float(board["tag_size"])
    step = size * (1.0 + float(board["tag_spacing"]))
    width = (int(board["cols"]) - 1) * step + size
    height = (int(board["rows"]) - 1) * step + size
    margin = CANVAS_MARGIN_TAGS * size
    return -margin, width + margin, -margin, height + margin


def canonical_geometry(board: dict):
    xmin, xmax, ymin, ymax = board_extents(board)
    scale = (CANVAS_SIZE - 1) / max(xmax - xmin, ymax - ymin)
    width_px = (xmax - xmin) * scale
    height_px = (ymax - ymin) * scale
    offset_x = (CANVAS_SIZE - 1 - width_px) / 2.0
    offset_y = (CANVAS_SIZE - 1 - height_px) / 2.0
    return xmin, ymin, scale, offset_x, offset_y


def canonical_to_board(points: np.ndarray, geometry) -> np.ndarray:
    xmin, ymin, scale, offset_x, offset_y = geometry
    points = np.asarray(points, float)
    xy = np.empty_like(points)
    xy[:, 0] = xmin + (points[:, 0] - offset_x) / scale
    xy[:, 1] = ymin + (points[:, 1] - offset_y) / scale
    return np.column_stack([xy, np.zeros(len(xy))])


def robust_native_pose(native: dict, board: dict, fit: dict):
    usable = dict(native)
    removed = []
    for _ in range(3):
        if len(usable) < 4:
            return None
        ids = sorted(usable)
        obj = np.concatenate([method.object_for(tag, board) for tag in ids])
        img = np.concatenate([usable[tag] for tag in ids]).astype(float)
        try:
            rotation, translation, residual = method.pose(
                obj, img, fit["K"], fit["D"]
            )
        except (cv2.error, ValueError):
            return None
        tag_rms = {
            tag: float(np.sqrt(np.mean(np.sum(
                residual[index * 4:(index + 1) * 4] ** 2, axis=1
            ))))
            for index, tag in enumerate(ids)
        }
        bad = [tag for tag, error in tag_rms.items()
               if error > GEOMETRY_GATE_PX]
        if not bad:
            return rotation, translation, usable, removed, tag_rms
        if len(usable) - len(bad) < 4:
            return None
        removed.extend(bad)
        usable = {tag: points for tag, points in usable.items() if tag not in bad}
    return None


def visible_tag(points: np.ndarray, width: int, height: int) -> bool:
    if not np.isfinite(points).all():
        return False
    if (points[:, 0].min() <= 8 or points[:, 0].max() >= width - 9
            or points[:, 1].min() <= 8 or points[:, 1].max() >= height - 9):
        return False
    edges = np.linalg.norm(points - np.roll(points, -1, axis=0), axis=1)
    return float(edges.min()) >= 8.0


class FullBoardRecovery:
    """Recover missing Tags from one dense square rectification of the board plane."""

    def __init__(self, board: dict, detector):
        self.board = board
        self.detector = detector
        self.geometry = canonical_geometry(board)
        yy, xx = np.mgrid[:CANVAS_SIZE, :CANVAS_SIZE]
        canvas_points = np.column_stack([xx.ravel(), yy.ravel()])
        self.canvas_plane = canonical_to_board(canvas_points, self.geometry)

    def rectify(self, gray: np.ndarray, rotation: np.ndarray,
                translation: np.ndarray, fit: dict) -> np.ndarray:
        source = method.project(
            self.canvas_plane, rotation, translation, fit["K"], fit["D"]
        ).reshape(CANVAS_SIZE, CANVAS_SIZE, 2)
        return cv2.remap(
            gray,
            source[..., 0].astype(np.float32),
            source[..., 1].astype(np.float32),
            cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=127,
        )

    def recover(self, gray: np.ndarray, native: dict, fit: dict):
        counts = Counter()
        pose = robust_native_pose(native, self.board, fit)
        if pose is None:
            counts["pose_failed"] += 1
            return {}, dict(counts)
        rotation, translation, pose_native, removed, _ = pose
        counts["pose_native_used"] = len(pose_native)
        counts["pose_native_removed"] = len(removed)
        canvas = self.rectify(gray, rotation, translation, fit)
        corners, ids, _ = self.detector.detectMarkers(canvas)
        detected = {}
        if ids is not None:
            for points, tag in zip(corners, ids.ravel()):
                tag = int(tag)
                if not 0 <= tag < int(self.board["rows"]) * int(self.board["cols"]):
                    continue
                plane = canonical_to_board(
                    points.reshape(4, 2).astype(float), self.geometry
                )
                detected[tag] = method.project(
                    plane, rotation, translation, fit["K"], fit["D"]
                )
        counts["canonical_detected"] = len(detected)
        height, width = gray.shape
        candidates = {}
        predicted = {}
        for tag, points in detected.items():
            if tag in native:
                continue
            expected = method.project(
                method.object_for(tag, self.board), rotation, translation,
                fit["K"], fit["D"],
            )
            if visible_tag(expected, width, height):
                candidates[tag] = points
                predicted[tag] = expected
        counts["missing_visible_candidates"] = len(candidates)
        gradients = (
            cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3) / 8,
            cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3) / 8,
        )
        recovered = {}
        for tag, points in candidates.items():
            try:
                subpixel, keep, _ = inspect(
                    gray, points, sparse_eigen=True, subpixel_shift_max_px=5.0
                )
                if not keep.all():
                    counts["rejected_initial_quality"] += 1
                    continue
                edges = np.linalg.norm(
                    subpixel - np.roll(subpixel, -1, axis=0), axis=1
                )
                if float(edges.min()) < 12.0:
                    counts["rejected_short_edge"] += 1
                    continue
                refined, accepted = gradient_corner(
                    gray, subpixel, gradients, max_shift_px=5.0
                )
                if not all(accepted):
                    counts["rejected_gradient"] += 1
                    continue
                _, valid, _ = inspect(
                    gray, refined, sparse_eigen=True, subpixel_shift_max_px=5.0
                )
                if not valid.all():
                    counts["rejected_final_quality"] += 1
                    continue
            except (cv2.error, ValueError, IndexError):
                counts["rejected_refinement_error"] += 1
                continue
            rms = float(np.sqrt(np.mean(np.sum(
                (refined - predicted[tag]) ** 2, axis=1
            ))))
            if rms > GEOMETRY_GATE_PX:
                counts["rejected_geometry"] += 1
                continue
            recovered[tag] = refined
        counts["accepted"] = len(recovered)
        return recovered, dict(counts)
