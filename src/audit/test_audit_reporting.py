"""Unit tests for the French audit summary and CSV/JSON outputs."""

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from audit.audit_core import (  # noqa: E402
    AuditRecord,
    QualityAccumulator,
    VideoMetadata,
)
from audit.audit_reporting import (  # noqa: E402
    CSV_FIELDS,
    build_json_payload,
    build_summary,
    build_summary_text,
    write_csv_atomic,
    write_json_atomic,
    write_text_atomic,
)
from dataset.landmark_extractor import (  # noqa: E402
    KEY_JOINT_GROUPS,
    KEY_JOINT_INDICES,
    FrameLandmarks,
)


def make_frame(pose=True):
    landmarks = np.full((33, 4), np.nan, dtype=np.float32)
    mask = np.zeros(33, dtype=np.uint8)
    if pose:
        for index in range(33):
            landmarks[index] = [0.5, 0.5, 0.0, 0.9]
            mask[index] = 1
    group_visibility = {}
    group_visible_ratio = {}
    for group, indices in KEY_JOINT_GROUPS.items():
        visible = sum(int(mask[index]) for index in indices)
        group_visible_ratio[group] = visible / len(indices)
        group_visibility[group] = (
            0.9 if visible else float("nan")
        )
    n_key = sum(int(mask[index]) for index in KEY_JOINT_INDICES)
    return FrameLandmarks(
        landmarks=landmarks,
        mask=mask,
        pose_detected=bool(pose),
        frame_valid=bool(pose and mask[23] and mask[24]),
        n_key_joints_visible=int(n_key),
        mean_key_visibility=0.9 if pose else float("nan"),
        group_visibility=group_visibility,
        group_visible_ratio=group_visible_ratio,
    )


def make_quality(pose_frames=20, missing_frames=0):
    accumulator = QualityAccumulator()
    for _ in range(pose_frames):
        accumulator.add_frame(make_frame(pose=True))
    for _ in range(missing_frames):
        accumulator.add_frame(make_frame(pose=False))
    return accumulator.finalize()


def make_metadata(classe, in_scope, duration):
    return VideoMetadata(
        chemin_relatif=f"{classe.lower()}/video.mp4",
        nom_fichier="video.mp4",
        classe_attendue=classe,
        dans_perimetre=in_scope,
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
        lisible=True,
        vide=False,
        corrompu=False,
        partiel=False,
        statut_traitement="ok",
    )


def make_records():
    return [
        AuditRecord(
            metadata=make_metadata("MARCHE", True, 10.0),
            qualite=make_quality(),
        ),
        AuditRecord(
            metadata=make_metadata("COURSE", True, 5.0),
            qualite=make_quality(pose_frames=10, missing_frames=10),
        ),
        AuditRecord(
            metadata=make_metadata("HANDWAVING", True, 8.0),
            qualite=make_quality(),
        ),
        AuditRecord(
            metadata=make_metadata("IMMOBILE", False, 4.0),
            qualite=make_quality(),
        ),
    ]


class SummaryTest(unittest.TestCase):

    def setUp(self):
        self.records = make_records()
        self.summary = build_summary(self.records)

    def test_four_expected_classes_are_always_present(self):
        self.assertEqual(
            [item.classe for item in self.summary.classes],
            ["MARCHE", "COURSE", "HANDWAVING", "CHUTE"],
        )
        self.assertEqual(self.summary.total.nb_videos, 4)
        self.assertEqual(self.summary.classes[0].nb_videos, 1)
        self.assertEqual(self.summary.classes[1].nb_videos, 1)
        self.assertEqual(self.summary.classes[2].nb_videos, 1)
        self.assertEqual(self.summary.classes[3].nb_videos, 0)

    def test_immobile_is_outside_perimeter(self):
        self.assertEqual(len(self.summary.hors_perimetre), 1)
        extra = self.summary.hors_perimetre[0]
        self.assertEqual(extra.classe, "IMMOBILE")
        self.assertFalse(extra.dans_perimetre)

    def test_weighted_percentages(self):
        self.assertAlmostEqual(
            self.summary.total.pct_frames_avec_pose, 87.5
        )
        self.assertAlmostEqual(
            self.summary.classes[1].pct_frames_avec_pose, 50.0
        )
        self.assertEqual(
            self.summary.classes[1].nb_rejetes, 1
        )
        self.assertEqual(
            self.summary.classes[1].nb_exclues, 1
        )

    def test_summary_text_is_french_and_separates_handwaving(self):
        text = build_summary_text(
            self.summary,
            self.records,
            Path("data/raw/videos/external_dataset"),
            {
                "seuil_visibilite": 0.5,
                "echantillonnage": "toutes les frames",
            },
        )

        for heading in (
            "MARCHE",
            "COURSE",
            "HANDWAVING",
            "CHUTE",
            "NOTE HANDWAVING",
            "HORS PÉRIMÈTRE",
            "VIDÉOS À EXCLURE",
        ):
            self.assertIn(heading, text)
        self.assertIn(
            "ne sont jamais comptés comme IMMOBILE", text
        )
        self.assertIn("course/video.mp4", text)


class WriterTest(unittest.TestCase):

    def setUp(self):
        self.records = make_records()
        self.summary = build_summary(self.records)

    def test_csv_headers_and_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dataset_audit.csv"
            write_csv_atomic(self.records, path)

            raw = path.read_bytes()
            self.assertTrue(raw.startswith(b"\xef\xbb\xbf"))

            with open(
                path, "r", encoding="utf-8-sig", newline=""
            ) as handle:
                reader = csv.DictReader(handle)
                self.assertEqual(
                    tuple(reader.fieldnames), CSV_FIELDS
                )
                rows = list(reader)

            self.assertEqual(len(rows), 4)
            self.assertEqual(
                rows[0]["classe_attendue"], "MARCHE"
            )
            self.assertEqual(
                rows[1]["statut_qualite"], "rejete"
            )
            self.assertEqual(rows[1]["exclure"], "oui")
            self.assertEqual(rows[3]["dans_perimetre"], "non")

    def test_json_payload(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dataset_audit.json"
            payload = build_json_payload(
                self.records,
                self.summary,
                Path("data/raw/videos/external_dataset"),
                {"seuil_visibilite": 0.5},
            )
            write_json_atomic(payload, path)

            raw = path.read_text(encoding="utf-8")
            self.assertNotIn("\\u", raw)
            data = json.loads(raw)

            self.assertEqual(data["version_schema"], "1.0")
            self.assertEqual(len(data["videos"]), 4)
            self.assertEqual(
                data["resume"]["classes"][0]["classe"], "MARCHE"
            )
            self.assertEqual(
                data["videos"][0]["metadata"]["classe_attendue"],
                "MARCHE",
            )
            self.assertEqual(
                data["videos"][0]["qualite"]["statut_qualite"],
                "ok",
            )
            self.assertIsNotNone(
                data["videos"][0]["qualite"][
                    "pct_frames_articulations_cles_completes"
                ]
            )

    def test_summary_text_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dataset_summary.txt"
            write_text_atomic("Résumé français.", path)
            self.assertTrue(path.read_bytes().startswith(b"\xef\xbb\xbf"))
            self.assertEqual(
                path.read_text(encoding="utf-8-sig"),
                "Résumé français.",
            )


if __name__ == "__main__":
    unittest.main()
