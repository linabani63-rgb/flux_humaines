"""Unit tests for gait dataset storage and quality control (STEP 1)."""

import csv
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataset.gait_storage import (  # noqa: E402
    SUMMARY_FIELDS,
    add_sequence_to_manifest,
    build_sequence_arrays,
    build_sequence_id,
    build_sequence_metadata,
    compute_sequence_qc,
    ensure_session_manifest,
    load_metadata,
    load_sequence_arrays,
    next_walk_id,
    parse_sequence_id,
    rebuild_recording_summary,
    relative_to_project,
    save_sequence_atomic,
    validate_direction,
    validate_participant_id,
    validate_session_id,
    validate_view,
)
from dataset.landmark_extractor import (  # noqa: E402
    DETECTOR_CONFIG,
    KEY_JOINT_GROUPS,
    KEY_JOINT_INDICES,
    FrameLandmarks,
)


def make_frame(
    pose_detected=True,
    visible_groups=("shoulders", "hips", "knees", "ankles"),
):
    landmarks = np.full((33, 4), np.nan, dtype=np.float32)
    mask = np.zeros(33, dtype=np.uint8)

    if pose_detected:
        for index in range(33):
            landmarks[index] = [
                index * 0.01,
                index * 0.02,
                0.0,
                0.9,
            ]
        mask[:] = 1

        for group_name, indices in KEY_JOINT_GROUPS.items():
            if group_name not in visible_groups:
                mask[list(indices)] = 0
                for index in indices:
                    landmarks[index, 3] = 0.2

    group_visibility = {}
    group_visible_ratio = {}
    for group_name, indices in KEY_JOINT_GROUPS.items():
        values = [
            float(landmarks[index, 3])
            for index in indices
            if math.isfinite(float(landmarks[index, 3]))
        ]
        group_visibility[group_name] = (
            float(np.mean(values)) if values else float("nan")
        )
        group_visible_ratio[group_name] = float(
            np.sum(mask[list(indices)] == 1) / len(indices)
        )

    key_values = [
        float(landmarks[index, 3])
        for index in KEY_JOINT_INDICES
        if math.isfinite(float(landmarks[index, 3]))
    ]
    mean_key_visibility = (
        float(np.mean(key_values)) if key_values else float("nan")
    )
    n_key_joints_visible = int(
        sum(int(mask[index]) for index in KEY_JOINT_INDICES)
    )
    frame_valid = bool(
        pose_detected and mask[23] == 1 and mask[24] == 1
    )

    return FrameLandmarks(
        landmarks=landmarks,
        mask=mask,
        pose_detected=pose_detected,
        frame_valid=frame_valid,
        n_key_joints_visible=n_key_joints_visible,
        mean_key_visibility=mean_key_visibility,
        group_visibility=group_visibility,
        group_visible_ratio=group_visible_ratio,
    )


def make_arrays(frames=None):
    if frames is None:
        frames = [make_frame() for _ in range(20)]
    frame_indices = list(range(1, len(frames) + 1))
    timestamps = [index / 30.0 for index in range(len(frames))]
    return build_sequence_arrays(frames, frame_indices, timestamps)


def make_metadata(sequence_id, arrays, qc, video_path=None, interrupted=False):
    parts = sequence_id.split("_")
    return build_sequence_metadata(
        sequence_id=sequence_id,
        participant_id=parts[0],
        session_id=parts[1],
        view=parts[2],
        walk_id=parts[3],
        direction=parts[4],
        recorded_at="2026-12-04T12:00:00",
        nominal_fps=30.0,
        frame_width=640,
        frame_height=480,
        arrays=arrays,
        qc=qc,
        visibility_threshold=0.5,
        video_path=video_path,
        landmarks_path=f"data/raw/landmarks/{sequence_id}.npz",
        detector=DETECTOR_CONFIG,
        interrupted=interrupted,
    )


class IdentifierTest(unittest.TestCase):

    def test_validate_identifiers(self):
        self.assertEqual(validate_participant_id("p01"), "P01")
        self.assertEqual(validate_participant_id("P123"), "P123")
        self.assertEqual(validate_session_id("s01"), "S01")
        self.assertEqual(validate_view("lat"), "LAT")
        self.assertEqual(validate_direction("lr"), "LR")

        for value in ("P1", "P0001", "participant", ""):
            with self.subTest(participant=value):
                with self.assertRaises(ValueError):
                    validate_participant_id(value)

        for value in ("S1", "session", ""):
            with self.subTest(session=value):
                with self.assertRaises(ValueError):
                    validate_session_id(value)

        with self.assertRaises(ValueError):
            validate_view("SIDE")
        with self.assertRaises(ValueError):
            validate_direction("LEFT")

    def test_sequence_id_roundtrip(self):
        sequence_id = build_sequence_id("P01", "S02", "LAT", "W03", "RL")
        self.assertEqual(sequence_id, "P01_S02_LAT_W03_RL")

        parsed = parse_sequence_id(sequence_id)
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed.participant_id, "P01")
        self.assertEqual(parsed.session_id, "S02")
        self.assertEqual(parsed.view, "LAT")
        self.assertEqual(parsed.walk_id, "W03")
        self.assertEqual(parsed.direction, "RL")

        parsed_from_file = parse_sequence_id(
            "P01_S02_LAT_W03_RL.mp4"
        )
        self.assertEqual(parsed_from_file.value, sequence_id)
        self.assertIsNone(parse_sequence_id("not_a_sequence"))
        self.assertIsNone(parse_sequence_id("P01_S02_W03_RL"))

    def test_next_walk_id(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            landmark_root = root / "landmarks"
            video_root = root / "videos"
            landmark_session = landmark_root / "P01" / "S01"
            landmark_session.mkdir(parents=True)
            video_session = video_root / "P01" / "S01"
            video_session.mkdir(parents=True)

            (landmark_session / "P01_S01_LAT_W01_LR.npz").touch()
            (landmark_session / "P01_S01_LAT_W02_RL.npz").touch()
            (landmark_session / "P02_S01_LAT_W09_LR.npz").touch()
            (video_session / "P01_S01_LAT_W03_LR.mp4").touch()

            self.assertEqual(
                next_walk_id(
                    landmark_root,
                    video_root,
                    "P01",
                    "S01",
                    "LAT",
                ),
                "W04",
            )
            self.assertEqual(
                next_walk_id(
                    landmark_root,
                    None,
                    "P03",
                    "S01",
                    "LAT",
                ),
                "W01",
            )


class SequenceArrayTest(unittest.TestCase):

    def test_missing_pose_preserves_frame_rows(self):
        frames = [
            make_frame(),
            make_frame(pose_detected=False),
        ]
        arrays = build_sequence_arrays(
            frames,
            frame_indices=[7, 8],
            timestamps=[0.0, 0.033],
        )

        self.assertEqual(arrays["landmarks"].shape, (2, 33, 4))
        self.assertEqual(arrays["mask"].shape, (2, 33))
        self.assertEqual(arrays["frame_valid"].tolist(), [1, 0])
        self.assertEqual(arrays["frame_indices"].tolist(), [7, 8])
        np.testing.assert_allclose(
            arrays["timestamps"], [0.0, 0.033]
        )
        self.assertTrue(np.isnan(arrays["landmarks"][1]).all())
        self.assertEqual(int(arrays["mask"][1].sum()), 0)

    def test_empty_sequence_arrays(self):
        arrays = build_sequence_arrays([], [], [])

        self.assertEqual(arrays["landmarks"].shape, (0, 33, 4))
        self.assertEqual(arrays["mask"].shape, (0, 33))
        self.assertEqual(arrays["frame_valid"].shape, (0,))
        self.assertEqual(arrays["frame_indices"].shape, (0,))
        self.assertEqual(arrays["timestamps"].shape, (0,))

    def test_mismatched_lengths_are_rejected(self):
        with self.assertRaises(ValueError):
            build_sequence_arrays([make_frame()], [1, 2], [0.0, 0.1])

        with self.assertRaises(ValueError):
            build_sequence_arrays([make_frame()], [1], [float("nan")])

    def test_invalid_frame_shape_is_rejected(self):
        frame = make_frame()
        broken = FrameLandmarks(
            landmarks=np.zeros((32, 4), dtype=np.float32),
            mask=frame.mask,
            pose_detected=True,
            frame_valid=True,
            n_key_joints_visible=0,
            mean_key_visibility=0.0,
            group_visibility={},
            group_visible_ratio={},
        )

        with self.assertRaises(ValueError):
            build_sequence_arrays([broken], [1], [0.0])


class QualityControlTest(unittest.TestCase):

    def test_ok_sequence(self):
        arrays = make_arrays()
        qc = compute_sequence_qc(
            arrays["landmarks"],
            arrays["mask"],
            arrays["frame_valid"],
        )

        self.assertEqual(qc.n_frames, 20)
        self.assertEqual(qc.n_valid_frames, 20)
        self.assertEqual(qc.qc_status, "ok")
        self.assertEqual(qc.warnings, ())
        self.assertAlmostEqual(qc.valid_frame_ratio, 1.0)
        self.assertAlmostEqual(qc.hip_visibility_ratio, 1.0)
        self.assertAlmostEqual(qc.knee_visibility_ratio, 1.0)
        self.assertAlmostEqual(qc.ankle_visibility_ratio, 1.0)

    def test_visible_hips_but_poor_legs_warns(self):
        frames = [
            make_frame(visible_groups=("shoulders", "hips"))
            for _ in range(20)
        ]
        arrays = make_arrays(frames)
        qc = compute_sequence_qc(
            arrays["landmarks"],
            arrays["mask"],
            arrays["frame_valid"],
        )

        self.assertAlmostEqual(qc.valid_frame_ratio, 1.0)
        self.assertAlmostEqual(qc.hip_visibility_ratio, 1.0)
        self.assertAlmostEqual(qc.knee_visibility_ratio, 0.0)
        self.assertAlmostEqual(qc.ankle_visibility_ratio, 0.0)
        self.assertIn("poor_leg_visibility", qc.warnings)
        self.assertEqual(qc.qc_status, "review")

    def test_low_valid_frame_ratio_is_rejected(self):
        frames = [make_frame() for _ in range(10)]
        frames += [make_frame(pose_detected=False) for _ in range(10)]
        arrays = make_arrays(frames)
        qc = compute_sequence_qc(
            arrays["landmarks"],
            arrays["mask"],
            arrays["frame_valid"],
        )

        self.assertAlmostEqual(qc.valid_frame_ratio, 0.5)
        self.assertIn("low_valid_frame_ratio", qc.warnings)
        self.assertEqual(qc.qc_status, "reject")

    def test_short_sequence_is_rejected(self):
        arrays = make_arrays([make_frame() for _ in range(5)])
        qc = compute_sequence_qc(
            arrays["landmarks"],
            arrays["mask"],
            arrays["frame_valid"],
        )

        self.assertIn("short_sequence", qc.warnings)
        self.assertEqual(qc.qc_status, "reject")

    def test_interrupted_sequence_is_reviewed(self):
        arrays = make_arrays()
        qc = compute_sequence_qc(
            arrays["landmarks"],
            arrays["mask"],
            arrays["frame_valid"],
            interrupted=True,
        )

        self.assertIn("interrupted_recording", qc.warnings)
        self.assertEqual(qc.qc_status, "review")


class StorageTest(unittest.TestCase):

    def test_save_and_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            arrays = make_arrays()
            qc = compute_sequence_qc(
                arrays["landmarks"],
                arrays["mask"],
                arrays["frame_valid"],
            )
            metadata = make_metadata(
                "P01_S01_LAT_W01_LR", arrays, qc
            )
            landmarks_path = (
                root / "data" / "raw" / "landmarks" / "P01" / "S01"
                / "P01_S01_LAT_W01_LR.npz"
            )
            metadata_path = landmarks_path.with_suffix(".json")

            save_sequence_atomic(
                landmarks_path,
                metadata_path,
                arrays,
                metadata,
            )

            self.assertTrue(landmarks_path.exists())
            self.assertTrue(metadata_path.exists())

            loaded_arrays = load_sequence_arrays(landmarks_path)
            self.assertEqual(loaded_arrays["landmarks"].shape, (20, 33, 4))
            self.assertEqual(loaded_arrays["mask"].dtype, np.uint8)
            self.assertEqual(
                loaded_arrays["frame_indices"].tolist(),
                list(range(1, 21)),
            )

            loaded_metadata = load_metadata(metadata_path)
            self.assertEqual(
                loaded_metadata["sequence_id"],
                "P01_S01_LAT_W01_LR",
            )
            self.assertEqual(loaded_metadata["n_frames"], 20)
            self.assertEqual(loaded_metadata["qc_status"], "ok")
            self.assertEqual(loaded_metadata["warnings"], [])
            self.assertAlmostEqual(
                loaded_metadata["measured_fps"], 30.0, places=1
            )

            temporary_files = [
                path
                for path in landmarks_path.parent.glob(".*")
                if path.is_file()
            ]
            self.assertEqual(temporary_files, [])

    def test_overwrite_protection(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            arrays = make_arrays()
            qc = compute_sequence_qc(
                arrays["landmarks"],
                arrays["mask"],
                arrays["frame_valid"],
            )
            metadata = make_metadata(
                "P01_S01_LAT_W01_LR", arrays, qc
            )
            landmarks_path = root / "P01_S01_LAT_W01_LR.npz"
            metadata_path = root / "P01_S01_LAT_W01_LR.json"

            save_sequence_atomic(
                landmarks_path,
                metadata_path,
                arrays,
                metadata,
            )

            with self.assertRaises(FileExistsError):
                save_sequence_atomic(
                    landmarks_path,
                    metadata_path,
                    arrays,
                    metadata,
                )

            save_sequence_atomic(
                landmarks_path,
                metadata_path,
                arrays,
                metadata,
                overwrite=True,
            )
            self.assertTrue(landmarks_path.exists())

    def test_windows_paths_with_spaces(self):
        with tempfile.TemporaryDirectory(
            prefix="gait storage test "
        ) as temporary_directory:
            root = Path(temporary_directory)
            folder = root / "participant data" / "P01" / "S01"
            folder.mkdir(parents=True)
            arrays = make_arrays()
            qc = compute_sequence_qc(
                arrays["landmarks"],
                arrays["mask"],
                arrays["frame_valid"],
            )
            metadata = make_metadata(
                "P01_S01_LAT_W01_LR", arrays, qc
            )
            landmarks_path = folder / "P01_S01_LAT_W01_LR.npz"
            metadata_path = landmarks_path.with_suffix(".json")

            save_sequence_atomic(
                landmarks_path,
                metadata_path,
                arrays,
                metadata,
            )

            self.assertTrue(landmarks_path.exists())
            self.assertEqual(
                load_sequence_arrays(landmarks_path)["landmarks"].shape,
                (20, 33, 4),
            )
            relative = relative_to_project(landmarks_path, root)
            self.assertEqual(
                relative,
                "participant data/P01/S01/P01_S01_LAT_W01_LR.npz",
            )

    def test_metadata_contains_quality_and_paths(self):
        arrays = make_arrays(
            [make_frame(visible_groups=("shoulders", "hips"))
             for _ in range(20)]
        )
        qc = compute_sequence_qc(
            arrays["landmarks"],
            arrays["mask"],
            arrays["frame_valid"],
        )
        metadata = make_metadata(
            "P01_S01_LAT_W01_LR",
            arrays,
            qc,
            video_path="data/raw/videos/P01/S01/P01_S01_LAT_W01_LR.mp4",
        )

        self.assertEqual(metadata["schema_version"], "1.0")
        self.assertEqual(metadata["view"], "LAT")
        self.assertEqual(metadata["direction"], "LR")
        self.assertEqual(metadata["n_frames"], 20)
        self.assertAlmostEqual(metadata["valid_frame_ratio"], 1.0)
        self.assertAlmostEqual(metadata["hip_visibility_ratio"], 1.0)
        self.assertAlmostEqual(metadata["knee_visibility_ratio"], 0.0)
        self.assertAlmostEqual(metadata["ankle_visibility_ratio"], 0.0)
        self.assertIn("poor_leg_visibility", metadata["warnings"])
        self.assertEqual(metadata["qc_status"], "review")
        self.assertEqual(
            metadata["video_path"],
            "data/raw/videos/P01/S01/P01_S01_LAT_W01_LR.mp4",
        )


class ManifestAndSummaryTest(unittest.TestCase):

    def test_session_manifest(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            manifest_path = Path(temporary_directory) / "session.json"
            camera = {"index": 0, "width": 640, "height": 480, "fps": 30}
            manifest = ensure_session_manifest(
                manifest_path,
                participant_id="P01",
                session_id="S01",
                view="LAT",
                camera=camera,
                detector=DETECTOR_CONFIG,
                consent_reference="CONSENT-P01",
            )

            self.assertEqual(manifest["participant_id"], "P01")
            self.assertEqual(manifest["sequences"], [])

            add_sequence_to_manifest(
                manifest_path, "P01_S01_LAT_W01_LR"
            )
            reloaded = load_metadata(manifest_path)
            self.assertEqual(
                reloaded["sequences"], ["P01_S01_LAT_W01_LR"]
            )
            self.assertEqual(
                reloaded["consent_reference"], "CONSENT-P01"
            )

            with self.assertRaises(ValueError):
                ensure_session_manifest(
                    manifest_path,
                    participant_id="P02",
                    session_id="S01",
                    view="LAT",
                    camera=camera,
                    detector=DETECTOR_CONFIG,
                )

    def test_summary_csv(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            landmark_root = root / "landmarks"
            summary_path = root / "reports" / "summary.csv"

            for sequence_id, visible_groups in (
                (
                    "P01_S01_LAT_W01_LR",
                    ("shoulders", "hips", "knees", "ankles"),
                ),
                (
                    "P02_S01_LAT_W01_LR",
                    ("shoulders", "hips"),
                ),
            ):
                arrays = make_arrays(
                    [
                        make_frame(visible_groups=visible_groups)
                        for _ in range(20)
                    ]
                )
                qc = compute_sequence_qc(
                    arrays["landmarks"],
                    arrays["mask"],
                    arrays["frame_valid"],
                )
                metadata = make_metadata(sequence_id, arrays, qc)
                participant = sequence_id.split("_")[0]
                folder = landmark_root / participant / "S01"
                landmarks_path = folder / f"{sequence_id}.npz"
                metadata_path = landmarks_path.with_suffix(".json")
                save_sequence_atomic(
                    landmarks_path,
                    metadata_path,
                    arrays,
                    metadata,
                )

            row_count = rebuild_recording_summary(
                landmark_root, summary_path
            )
            self.assertEqual(row_count, 2)

            with open(
                summary_path, newline="", encoding="utf-8"
            ) as handle:
                reader = csv.DictReader(handle)
                rows = list(reader)

            self.assertEqual(tuple(reader.fieldnames), SUMMARY_FIELDS)
            self.assertEqual(len(rows), 2)
            by_id = {row["sequence_id"]: row for row in rows}
            self.assertEqual(
                by_id["P01_S01_LAT_W01_LR"]["qc_status"], "ok"
            )
            self.assertEqual(
                by_id["P02_S01_LAT_W01_LR"]["qc_status"], "review"
            )
            self.assertIn(
                "poor_leg_visibility",
                by_id["P02_S01_LAT_W01_LR"]["warnings"],
            )


if __name__ == "__main__":
    unittest.main()
