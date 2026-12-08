"""Synthetic unit tests for the dataset audit core.

Run with:
    python src/audit/test_audit_core.py -v
or:
    cd src && python -m unittest audit.test_audit_core -v
"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from audit.audit_core import (  # noqa: E402
    AuditRecord,
    QualityAccumulator,
    VideoMetadata,
    assess_video,
    classify_video,
    compute_durations,
    decode_fourcc,
    normalise_dimension,
    normalise_fps,
    normalise_frame_count,
    record_from_dict,
)
from dataset.landmark_extractor import (  # noqa: E402
    KEY_JOINT_GROUPS,
    KEY_JOINT_INDICES,
    FrameLandmarks,
)


def make_frame(
    pose=True,
    shoulders=True,
    hips=True,
    knees=True,
    ankles=True,
    mean_visibility=0.9,
):
    """Build a synthetic FrameLandmarks with configurable visible groups."""

    landmarks = np.full((33, 4), np.nan, dtype=np.float32)
    mask = np.zeros(33, dtype=np.uint8)

    enabled = {
        "shoulders": shoulders,
        "hips": hips,
        "knees": knees,
        "ankles": ankles,
    }

    if pose:
        for index in range(33):
            landmarks[index] = [0.5, 0.5, 0.0, mean_visibility]
            mask[index] = 1
        for group, indices in KEY_JOINT_GROUPS.items():
            if not enabled[group]:
                for index in indices:
                    mask[index] = 0

    group_visibility = {}
    group_visible_ratio = {}
    for group, indices in KEY_JOINT_GROUPS.items():
        visible = sum(int(mask[index]) for index in indices)
        group_visible_ratio[group] = visible / len(indices)
        group_visibility[group] = (
            mean_visibility if visible else float("nan")
        )

    n_key = sum(int(mask[index]) for index in KEY_JOINT_INDICES)
    return FrameLandmarks(
        landmarks=landmarks,
        mask=mask,
        pose_detected=bool(pose),
        frame_valid=bool(pose and mask[23] and mask[24]),
        n_key_joints_visible=int(n_key),
        mean_key_visibility=(
            mean_visibility if pose else float("nan")
        ),
        group_visibility=group_visibility,
        group_visible_ratio=group_visible_ratio,
    )


def add_frames(accumulator, count, **kwargs):
    for _ in range(count):
        accumulator.add_frame(make_frame(**kwargs))


def make_metadata(
    classe="MARCHE",
    dans_perimetre=True,
    lisible=True,
    duration=10.0,
):
    return VideoMetadata(
        chemin_relatif=f"{classe.lower()}/video.mp4",
        nom_fichier="video.mp4",
        classe_attendue=classe,
        dans_perimetre=dans_perimetre,
        format="MP4",
        codec="avc1",
        taille_octets=1000,
        fps=25.0,
        nb_frames_annonce=250,
        nb_frames_lus=250,
        duree_annoncee_s=duration,
        duree_lue_s=duration,
        largeur=640,
        hauteur=480,
        ouvrable=True,
        lisible=lisible,
        vide=False,
        corrompu=False,
        partiel=False,
        statut_traitement="ok" if lisible else "illisible",
    )


class ClassificationTest(unittest.TestCase):

    def test_expected_folders(self):
        self.assertEqual(
            classify_video(Path("marche/a.avi")),
            ("MARCHE", True),
        )
        self.assertEqual(
            classify_video(Path("course/a.mp4")),
            ("COURSE", True),
        )
        self.assertEqual(
            classify_video(Path("chute/a.mp4")),
            ("CHUTE", True),
        )
        self.assertEqual(
            classify_video(Path("handwaving/a.avi")),
            ("HANDWAVING", True),
        )

    def test_legacy_kth_handwaving_is_never_immobile(self):
        classe, in_scope = classify_video(
            Path(
                "immobile/"
                "kth_person01_handwaving_d1_uncomp.avi"
            )
        )
        self.assertEqual(classe, "HANDWAVING")
        self.assertTrue(in_scope)

    def test_genuine_immobility_is_outside_perimeter(self):
        classe, in_scope = classify_video(
            Path("immobile/moi_IMG_9787_train_00.mp4")
        )
        self.assertEqual(classe, "IMMOBILE")
        self.assertFalse(in_scope)

    def test_unknown_folder_is_other(self):
        classe, in_scope = classify_video(
            Path("inconnu/a.mp4")
        )
        self.assertEqual(classe, "AUTRE")
        self.assertFalse(in_scope)


class MetadataTest(unittest.TestCase):

    def test_normalisation(self):
        self.assertEqual(normalise_fps(25.0), 25.0)
        self.assertIsNone(normalise_fps(0.0))
        self.assertIsNone(normalise_fps(float("nan")))
        self.assertIsNone(normalise_fps(300.0))
        self.assertEqual(normalise_frame_count(250.0), 250)
        self.assertIsNone(normalise_frame_count(0.0))
        self.assertEqual(normalise_dimension(640.0), 640)
        self.assertIsNone(normalise_dimension(-1.0))

    def test_fourcc_decoding(self):
        value = int.from_bytes(b"MJPG", "little")
        self.assertEqual(decode_fourcc(value), "MJPG")
        self.assertIsNone(decode_fourcc(0))

    def test_empty_file(self):
        status = assess_video(
            file_size=0,
            openable=False,
            frames_read=0,
            reported_frames=None,
            decode_error=False,
        )
        self.assertTrue(status.vide)
        self.assertFalse(status.corrompu)
        self.assertFalse(status.lisible)
        self.assertEqual(status.statut_traitement, "vide")

    def test_unopenable_file_is_corrupted(self):
        status = assess_video(
            file_size=1000,
            openable=False,
            frames_read=0,
            reported_frames=None,
            decode_error=False,
        )
        self.assertFalse(status.vide)
        self.assertTrue(status.corrompu)
        self.assertFalse(status.lisible)
        self.assertEqual(status.statut_traitement, "illisible")

    def test_readable_file(self):
        status = assess_video(
            file_size=1000,
            openable=True,
            frames_read=100,
            reported_frames=100,
            decode_error=False,
        )
        self.assertTrue(status.lisible)
        self.assertFalse(status.vide)
        self.assertFalse(status.corrompu)
        self.assertFalse(status.partiel)
        self.assertEqual(status.statut_traitement, "ok")

    def test_truncated_file_is_partial(self):
        status = assess_video(
            file_size=1000,
            openable=True,
            frames_read=50,
            reported_frames=100,
            decode_error=False,
        )
        self.assertTrue(status.lisible)
        self.assertTrue(status.partiel)
        self.assertEqual(status.statut_traitement, "partiel")

    def test_openable_but_no_frames_is_corrupted(self):
        status = assess_video(
            file_size=1000,
            openable=True,
            frames_read=0,
            reported_frames=100,
            decode_error=False,
        )
        self.assertFalse(status.lisible)
        self.assertTrue(status.corrompu)

    def test_openable_nonempty_with_unknown_count_and_no_frames_is_corrupted(
        self,
    ):
        status = assess_video(
            file_size=1000,
            openable=True,
            frames_read=0,
            reported_frames=None,
            decode_error=False,
        )
        self.assertFalse(status.vide)
        self.assertTrue(status.corrompu)
        self.assertFalse(status.lisible)
        self.assertEqual(status.statut_traitement, "illisible")

    def test_durations(self):
        announced, decoded = compute_durations(
            fps=25.0,
            reported_frames=250,
            frames_read=250,
            last_position_s=10.0,
        )
        self.assertAlmostEqual(announced, 10.0)
        self.assertAlmostEqual(decoded, 10.0)

        announced, decoded = compute_durations(
            fps=None,
            reported_frames=250,
            frames_read=100,
            last_position_s=7.5,
        )
        self.assertIsNone(announced)
        self.assertAlmostEqual(decoded, 7.5)


class QualityTest(unittest.TestCase):

    def test_all_joints_visible(self):
        accumulator = QualityAccumulator()
        add_frames(accumulator, 20)
        quality = accumulator.finalize()

        self.assertEqual(quality.n_frames_analyses, 20)
        self.assertEqual(quality.n_frames_avec_pose, 20)
        self.assertAlmostEqual(quality.pct_frames_avec_pose, 100.0)
        self.assertEqual(quality.n_frames_hanches_valides, 20)
        self.assertAlmostEqual(
            quality.pct_frames_hanches_valides, 100.0
        )
        self.assertAlmostEqual(
            quality.pct_frames_articulations_cles_completes, 100.0
        )
        self.assertAlmostEqual(
            quality.ratio_visibilite_epaules, 1.0
        )
        self.assertAlmostEqual(
            quality.ratio_visibilite_hanches, 1.0
        )
        self.assertAlmostEqual(
            quality.ratio_visibilite_genoux, 1.0
        )
        self.assertAlmostEqual(
            quality.ratio_visibilite_chevilles, 1.0
        )
        self.assertEqual(quality.statut_qualite, "ok")
        self.assertFalse(quality.exclure)
        self.assertFalse(quality.a_verifier)

    def test_missing_pose_lowers_coverage_and_rejects(self):
        accumulator = QualityAccumulator()
        add_frames(accumulator, 10, pose=True)
        add_frames(accumulator, 10, pose=False)
        quality = accumulator.finalize()

        self.assertEqual(quality.n_frames_analyses, 20)
        self.assertEqual(quality.n_frames_avec_pose, 10)
        self.assertAlmostEqual(quality.pct_frames_avec_pose, 50.0)
        self.assertAlmostEqual(
            quality.pct_frames_hanches_valides, 50.0
        )
        self.assertEqual(quality.statut_qualite, "rejete")
        self.assertTrue(quality.exclure)
        self.assertIn(
            "couverture des hanches valides inférieure à 70 %",
            quality.avertissements,
        )

    def test_hip_coverage_between_review_and_ok_is_flagged(self):
        accumulator = QualityAccumulator()
        add_frames(accumulator, 17, pose=True)
        add_frames(accumulator, 3, pose=False)
        quality = accumulator.finalize()

        self.assertAlmostEqual(
            quality.pct_frames_hanches_valides, 85.0
        )
        self.assertEqual(quality.statut_qualite, "a_verifier")
        self.assertTrue(quality.a_verifier)
        self.assertFalse(quality.exclure)
        self.assertIn(
            "couverture des hanches valides inférieure à 90 %",
            quality.avertissements,
        )

    def test_partial_legs_requires_review(self):
        accumulator = QualityAccumulator()
        add_frames(
            accumulator,
            20,
            shoulders=True,
            hips=True,
            knees=False,
            ankles=False,
        )
        quality = accumulator.finalize()

        self.assertAlmostEqual(
            quality.pct_frames_hanches_valides, 100.0
        )
        self.assertAlmostEqual(
            quality.ratio_visibilite_genoux, 0.0
        )
        self.assertAlmostEqual(
            quality.ratio_visibilite_chevilles, 0.0
        )
        self.assertEqual(quality.statut_qualite, "a_verifier")
        self.assertTrue(quality.a_verifier)
        self.assertIn(
            "visibilité des jambes insuffisante",
            quality.avertissements,
        )

    def test_six_key_joints_are_sufficient_but_not_complete(self):
        accumulator = QualityAccumulator()
        add_frames(
            accumulator,
            20,
            shoulders=True,
            hips=True,
            knees=True,
            ankles=False,
        )
        quality = accumulator.finalize()

        self.assertAlmostEqual(
            quality.pct_frames_articulations_cles_suffisantes,
            100.0,
        )
        self.assertAlmostEqual(
            quality.pct_frames_articulations_cles_completes,
            0.0,
        )

    def test_short_sequence_is_rejected(self):
        accumulator = QualityAccumulator()
        add_frames(accumulator, 10)
        quality = accumulator.finalize()

        self.assertEqual(quality.statut_qualite, "rejete")
        self.assertTrue(quality.exclure)
        self.assertIn(
            "moins de 15 frames analysées",
            quality.avertissements,
        )

    def test_empty_accumulator_is_not_analyzed(self):
        quality = QualityAccumulator().finalize()
        self.assertEqual(quality.n_frames_analyses, 0)
        self.assertEqual(quality.statut_qualite, "non_analyse")
        self.assertTrue(quality.exclure)

    def test_record_roundtrip(self):
        accumulator = QualityAccumulator()
        add_frames(accumulator, 20)
        record = AuditRecord(
            metadata=make_metadata(),
            qualite=accumulator.finalize(),
        )
        restored = record_from_dict(record.to_dict())
        self.assertEqual(restored, record)


if __name__ == "__main__":
    unittest.main()
