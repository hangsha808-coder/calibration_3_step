"""Focused tests for the production Step1 group-budget policy."""
from __future__ import annotations

import unittest
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "_internal"))
sys.path.insert(0, str(ROOT / "camera"))
import step1_pipeline as pipeline
import step1_camera as camera
import device_prior_cache as prior_cache
import full_board_recovery as full_board
from common import write_yaml


def rows(count: int, group: int) -> list[dict]:
    return [{"group": group, "index": index} for index in range(count)]


class BalanceGroupsTests(unittest.TestCase):
    def test_radial_evaluation_can_bin_from_image_center(self):
        points = np.asarray([[70.0, 50.0]])
        objects = np.asarray([[0.0, 0.0, 0.0]])
        row = {"obj0": objects, "obj1": objects, "obj": objects,
               "all0": points, "all1": points, "img0": points, "img1": points}
        masks = {key: np.asarray([True]) for key in
                 ("self0", "self1", "shared", "reference_pose0", "reference_pose1")}
        K = np.asarray([[1.0, 0.0, 50.0], [0.0, 1.0, 50.0], [0.0, 0.0, 1.0]])
        fits = [{"K": K, "D": np.zeros((4, 1))} for _ in (0, 1)]
        pose = (np.zeros(3), np.asarray([0.0, 0.0, 1.0]))
        with patch.object(pipeline, "_refine_pose", return_value=pose), \
             patch.object(pipeline.method, "project", return_value=points + [1.0, 0.0]):
            result = pipeline.evaluate([row], {0: masks}, fits, np.zeros(6), (200, 100))

        self.assertEqual(result["radial_image_center_origin_px"], [100.0, 50.0])
        self.assertEqual(len(result["radial_image_center_10px"]), 4)
        self.assertEqual({item["radius_start_px"] for item in result["radial_image_center_10px"]}, {30})
        self.assertEqual({item["mean_error_px"] for item in result["radial_image_center_10px"]}, {1.0})
        self.assertEqual({item["radius_start_px"] for item in result["radial_10px"]}, {20})

    def test_full_board_canvas_maps_back_to_padded_board_extents(self):
        board = {"rows": 15, "cols": 10, "tag_size": .088, "tag_spacing": .3}
        xmin, xmax, ymin, ymax = full_board.board_extents(board)
        geometry = full_board.canonical_geometry(board)
        _, _, scale, offset_x, offset_y = geometry
        canvas_points = np.asarray([
            [offset_x, offset_y],
            [offset_x + (xmax - xmin) * scale,
             offset_y + (ymax - ymin) * scale],
        ])
        mapped = full_board.canonical_to_board(canvas_points, geometry)
        np.testing.assert_allclose(
            mapped, [[xmin, ymin, 0.0], [xmax, ymax, 0.0]], atol=1e-12
        )

    def test_native_and_inverse_caches_have_distinct_algorithm_signatures(self):
        bundle = {"session": Path("session"), "files": []}
        board = {"rows": 15, "cols": 10}
        native = pipeline._cache_signature(bundle, board, 12, "native")
        inverse = pipeline._cache_signature(bundle, board, 12, "severe")
        self.assertEqual(native["algorithm"], pipeline.NATIVE_DETECTION_ALGORITHM)
        self.assertEqual(inverse["algorithm"], pipeline.INVERSE_DETECTION_ALGORITHM)
        self.assertNotEqual(native["algorithm"], inverse["algorithm"])
        self.assertIn("full-board-plane-square-rectification", inverse["algorithm"])

    def test_assisted_detection_records_full_board_audit_and_merges_tags(self):
        class FakeRecovery:
            def __init__(self, _board, _detector):
                pass

            def recover(self, _gray, _native, _fit):
                return {7: np.asarray([[10, 10], [20, 10], [20, 20], [10, 20]], float)}, {
                    "missing_visible_candidates": 2,
                    "canonical_detected": 3,
                    "accepted": 1,
                }

        stamps = [np.asarray([1_000_000_000], np.int64) for _ in (0, 1)]
        bundle = {
            "label": "S01", "session": Path("session"), "files": [],
            "stamps": stamps, "wanted": [{0}, {0}],
            "info": {"cam0": {"videos": []}, "cam1": {"videos": []}},
        }
        native_points = np.asarray([[1, 1], [2, 1], [2, 2], [1, 2]], float)
        native = [
            {0: {"tags": {1: native_points.copy()}}} for _ in (0, 1)
        ]
        priors = [
            {"K": np.eye(3), "D": np.zeros((4, 1))} for _ in (0, 1)
        ]

        def fake_read(_videos, wanted, callback):
            for frame in wanted:
                callback(frame, np.zeros((32, 32, 3), np.uint8))
            return 1

        with tempfile.TemporaryDirectory() as directory, \
             patch.object(pipeline, "_read_selected", side_effect=fake_read), \
             patch.object(full_board, "FullBoardRecovery", FakeRecovery):
            records, audit, reused = pipeline.detect_assisted(
                bundle, {"rows": 15, "cols": 10}, object(), 12,
                Path(directory) / "assisted.json.gz", native, priors,
            )

        self.assertFalse(reused)
        self.assertEqual(set(records[0][0]["tags"]), {1, 7})
        self.assertEqual(records[0][0]["accepted_inverse_tags"], [7])
        self.assertEqual(audit["inverse_method"], "full_board_plane_rectification")
        self.assertEqual(audit["canvas_size_px"], full_board.CANVAS_SIZE)
        self.assertEqual(audit["geometry_gate_px"], full_board.GEOMETRY_GATE_PX)
        self.assertEqual(audit["cam0"]["accepted_inverse_tags"], 1)
        self.assertEqual(audit["cam0"]["rejected_inverse_tags"], 1)
        self.assertEqual(audit["full_board_internal"][0]["canonical_detected"], 3)

    def test_bundle_combines_primary_and_fallback_without_duplicates(self):
        stamps = list(range(0, 30_000_000, 1_000_000))
        info = {
            "cam0": {"stamps": stamps, "size": (640, 480), "videos": []},
            "cam1": {"stamps": stamps, "size": (640, 480), "videos": []},
        }
        bundle = pipeline.make_bundle("S01", Path("."), info, (12, 7), [])
        expected = {0, 7, 12, 14, 21, 24, 28}
        self.assertEqual(bundle["sampling_strides"], [12, 7])
        self.assertEqual(bundle["wanted"][0], expected)
        self.assertEqual({pair[0] for pair in bundle["pairs"]}, expected)

    def test_fallback_detection_only_processes_new_frames(self):
        stamps = list(range(0, 30_000_000, 1_000_000))
        info = {
            "cam0": {"stamps": stamps, "size": (640, 480), "videos": []},
            "cam1": {"stamps": stamps, "size": (640, 480), "videos": []},
        }
        bundle = pipeline.make_bundle("S01", Path("."), info, (12, 7), [])
        primary_frames = (0, 12, 24)
        existing = [
            {frame: {"session": "S01", "frame": frame, "camera": camera_index,
                     "time": frame * .001, "tags": {}}
             for frame in primary_frames}
            for camera_index in (0, 1)
        ]
        requested = []

        def fake_read(_videos, wanted, callback):
            requested.append(set(wanted))
            for frame in sorted(wanted):
                callback(frame, np.zeros((4, 4, 3), np.uint8))
            return len(stamps)

        with tempfile.TemporaryDirectory() as directory, \
             patch.object(pipeline, "_read_selected", side_effect=fake_read), \
             patch.object(pipeline.method, "native_tags", return_value={}):
            records, audit, reused = pipeline.detect_native(
                bundle, {}, object(), (12, 7), Path(directory) / "native.json.gz",
                existing_records=existing,
            )
        expected_new = {7, 14, 21, 28}
        self.assertFalse(reused)
        self.assertEqual(requested, [expected_new, expected_new])
        self.assertEqual(set(records[0]), set(primary_frames) | expected_new)
        self.assertEqual(audit["cam0"]["reused_from_primary"], 3)
        self.assertEqual(audit["cam0"]["newly_detected"], 4)

    def test_fallback_triggers_when_any_balanced_capacity_is_short(self):
        availability = {
            "mono": {
                "cam0": {"balanced_capacity": 120},
                "cam1": {"balanced_capacity": 119},
            },
            "stereo": {"balanced_capacity": 120},
        }
        self.assertEqual(camera._sampling_shortfalls(availability), ["cam1"])

    def test_fallback_stays_off_when_all_targets_are_met(self):
        availability = {
            "mono": {
                "cam0": {"balanced_capacity": 120},
                "cam1": {"balanced_capacity": 140},
            },
            "stereo": {"balanced_capacity": 121},
        }
        self.assertEqual(camera._sampling_shortfalls(availability), [])

    def test_caps_total_and_balances_three_groups(self):
        selected, audit = pipeline.balance_groups(
            [rows(160, 0), rows(140, 1), rows(180, 2)], maximum_total=120
        )
        self.assertEqual(len(selected), 120)
        self.assertEqual(audit["available_by_session"], [160, 140, 180])
        self.assertEqual(audit["maximum_total"], 120)
        self.assertEqual(audit["selected_by_session"], [40, 40, 40])
        self.assertEqual(audit["selected_per_session"], 40)

    def test_distributes_remainder_deterministically(self):
        selected, audit = pipeline.balance_groups(
            [rows(20, group) for group in range(4)], maximum_total=10
        )
        self.assertEqual(audit["selected_by_session"], [3, 3, 2, 2])
        self.assertEqual([sum(row["group"] == group for row in selected) for group in range(4)],
                         [3, 3, 2, 2])
        self.assertIsNone(audit["selected_per_session"])

    def test_shortest_group_preserves_balanced_capacity(self):
        selected, audit = pipeline.balance_groups(
            [rows(2, 0), rows(10, 1), rows(10, 2)], maximum_total=90
        )
        self.assertEqual(len(selected), 6)
        self.assertEqual(audit["selected_by_session"], [2, 2, 2])

    def test_rejects_insufficient_solver_input(self):
        with self.assertRaisesRegex(ValueError, "at least 20"):
            pipeline.balance_groups(
                [rows(3, 0), rows(3, 1), rows(3, 2)],
                maximum_total=90,
                minimum_total=20,
            )

    def test_rejects_budget_that_cannot_represent_every_group(self):
        with self.assertRaisesRegex(ValueError, "at least one observation per session"):
            pipeline.balance_groups(
                [rows(5, group) for group in range(3)], maximum_total=2
            )

    def test_without_budget_retains_previous_equal_count_behavior(self):
        selected, audit = pipeline.balance_groups([rows(4, 0), rows(7, 1)])
        self.assertEqual(len(selected), 8)
        self.assertEqual(audit["maximum_total"], None)
        self.assertEqual(audit["selected_by_session"], [4, 4])

    def test_device_prior_requires_exact_serial_board_and_resolution(self):
        board = {
            "board_type": "apriltag", "rows": 6, "cols": 6,
            "tag_size": .088, "tag_spacing": .3, "tag_family": "t36h11",
            "tag_border_bits": 2, "flip_x": False,
        }
        transform = np.eye(4).tolist()
        camera_block = {
            "camera_model": "pinhole", "distortion_model": "equidistant",
            "intrinsics": [500.0, 500.0, 320.0, 240.0],
            "distortion_coeffs": [0.0, 0.0, 0.0, 0.0],
            "resolution": [640, 480], "rostopic": "/cam0/image_raw",
        }
        payload = {
            "schema_version": 1, "device_serial": "SERIAL-1", "board": board,
            "camera": {
                "cam0": dict(camera_block, T_cn_cnm1=transform),
                "cam1": dict(camera_block, rostopic="/cam1/image_raw", T_cn_cnm1=transform),
            },
            "stereo": {"T_cam1_cam0": transform, "T_cam0_cam1": transform, "baseline_m": 0.0},
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.yaml"
            write_yaml(source, payload)
            registered = prior_cache.register_prior(root / "registry", source)
            self.assertIsNotNone(registered)
            self.assertEqual(
                prior_cache.find_prior(root / "registry", "SERIAL-1", (640, 480), board),
                registered,
            )
            self.assertIsNone(
                prior_cache.find_prior(root / "registry", "SERIAL-2", (640, 480), board)
            )
            self.assertIsNone(
                prior_cache.find_prior(root / "registry", "SERIAL-1", (800, 600), board)
            )


if __name__ == "__main__":
    unittest.main()
