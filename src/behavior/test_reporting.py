"""Unit tests for the French behavior reporting module.

Run with:
    python src/behavior/test_reporting.py -v
or:
    cd src && python -m unittest behavior.test_reporting -v
"""

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from behavior.reporting import (  # noqa: E402
    AnalysisParameters,
    CSV_FIELDS,
    LIMITES_PAR_DEFAUT,
    VideoInfo,
    build_report,
    build_totals,
    format_time,
    write_csv,
    write_json,
)
from events.event_detector import (  # noqa: E402
    COURSE,
    IMMOBILE,
    INCONNU,
    MARCHE,
    BehaviorSegment,
)


def make_segment(
    start,
    end,
    behavior,
    confidence=0.9,
    valid_ratio=0.9,
):
    return BehaviorSegment(
        start_seconds=start,
        end_seconds=end,
        behavior=behavior,
        confidence=confidence,
        valid_ratio=valid_ratio,
        mean_speed_norm=0.5,
        mean_speed_px_s=36.0,
        mean_body_energy=0.6,
        mean_lower_body_energy=0.7,
        mean_torso_angle_deg=3.0,
        mean_key_visibility=0.9,
        n_windows=4,
        notes="Segment de test.",
    )


def make_video(duration=10.0):
    return VideoInfo(
        nom_fichier="test.mp4",
        chemin="C:/videos/test.mp4",
        fps=25.0,
        duree_video_s=duration,
        duree_analysee_s=duration,
        largeur=640,
        hauteur=480,
        nb_frames_total=250,
        nb_frames_traitees=250,
        nb_frames_avec_pose=240,
        nb_frames_valides=230,
        nb_frames_sans_pose=10,
        couverture_valide_pct=92.0,
        visibilite_moyenne_articulations_cles=0.88,
    )


def make_parameters():
    return AnalysisParameters(
        fenetre_s=1.0,
        pas_s=0.25,
        couverture_min_pct=60.0,
        duree_min_segment_s=0.5,
        lissage_fenetres=3,
        hysteresis_fenetres=2,
        delai_rupture_s=0.5,
        seuil_immobile_vitesse_torse_s=0.25,
        seuil_immobile_energie_torse_s=0.45,
        seuil_marche_vitesse_torse_s=0.35,
        seuil_marche_energie_torse_s=0.35,
        seuil_course_vitesse_torse_s=2.5,
        seuil_course_energie_torse_s=1.5,
    )


class FormattingTest(unittest.TestCase):

    def test_format_time(self):
        self.assertEqual(format_time(0.0), "00:00:00.000")
        self.assertEqual(format_time(61.5), "00:01:01.500")
        self.assertEqual(format_time(3661.25), "01:01:01.250")
        self.assertEqual(format_time(None), "N/A")
        self.assertEqual(format_time(float("nan")), "N/A")
        self.assertEqual(format_time(-1.0), "00:00:00.000")

    def test_totals_and_percentages(self):
        segments = [
            make_segment(0.0, 2.0, IMMOBILE),
            make_segment(2.0, 5.0, MARCHE),
            make_segment(5.0, 10.0, INCONNU),
        ]
        totals = {
            item.comportement: item for item in build_totals(segments, 10.0)
        }

        self.assertEqual(set(totals), {IMMOBILE, MARCHE, COURSE, INCONNU})
        self.assertAlmostEqual(totals[IMMOBILE].duree_s, 2.0)
        self.assertAlmostEqual(totals[IMMOBILE].pourcentage, 20.0)
        self.assertAlmostEqual(totals[MARCHE].pourcentage, 30.0)
        self.assertAlmostEqual(totals[COURSE].pourcentage, 0.0)
        self.assertAlmostEqual(totals[INCONNU].pourcentage, 50.0)

    def test_unknown_behavior_is_counted_as_unknown(self):
        segments = [make_segment(0.0, 5.0, "CHUTE")]
        totals = {
            item.comportement: item for item in build_totals(segments, 5.0)
        }
        self.assertAlmostEqual(totals[INCONNU].duree_s, 5.0)


class ReportTest(unittest.TestCase):

    def setUp(self):
        self.segments = [
            make_segment(0.0, 2.0, IMMOBILE),
            make_segment(2.0, 5.0, MARCHE),
            make_segment(5.0, 10.0, INCONNU),
        ]
        self.report = build_report(
            video=make_video(10.0),
            parametres=make_parameters(),
            segments=self.segments,
            avertissements=["Avertissement de test."],
        )

    def test_default_limitations_are_french_and_explicit(self):
        self.assertEqual(len(self.report.limites), len(LIMITES_PAR_DEFAUT))
        joined = " ".join(self.report.limites)
        self.assertIn("heuristiques", joined)
        self.assertIn("COURSE", joined)
        self.assertIn("IMMOBILE", joined)
        self.assertIn("HANDWAVING", joined)
        self.assertIn("CHUTE", joined)
        self.assertIn("marquées OK", joined)

    def test_report_contains_all_behaviors_in_totals(self):
        behaviors = [
            item.comportement for item in self.report.totaux
        ]
        self.assertEqual(
            behaviors, [IMMOBILE, MARCHE, COURSE, INCONNU]
        )

    def test_csv_is_utf8_with_bom_and_french_headers(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "behavior_report.csv"
            write_csv(self.report, path)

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

            self.assertEqual(len(rows), 3)
            self.assertIn("début_s", rows[0])
            self.assertIn("pourcentage_video_pct", rows[0])
            self.assertEqual(rows[0]["comportement"], IMMOBILE)
            self.assertEqual(rows[1]["comportement"], MARCHE)
            self.assertEqual(rows[2]["comportement"], INCONNU)
            self.assertAlmostEqual(
                float(rows[0]["pourcentage_video_pct"]), 20.0
            )
            self.assertAlmostEqual(
                float(rows[0]["confiance_pct"]), 90.0
            )

    def test_json_is_utf8_with_french_content(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "behavior_report.json"
            write_json(self.report, path)

            raw = path.read_text(encoding="utf-8")
            self.assertNotIn("\\u", raw)
            data = json.loads(raw)

            self.assertEqual(data["video"]["nom_fichier"], "test.mp4")
            self.assertEqual(len(data["segments"]), 3)
            self.assertEqual(
                data["segments"][0]["comportement"], IMMOBILE
            )
            self.assertIn(
                "pourcentage_video_pct", data["segments"][0]
            )
            self.assertEqual(
                [item["comportement"] for item in data["totaux"]],
                [IMMOBILE, MARCHE, COURSE, INCONNU],
            )
            self.assertEqual(
                data["avertissements"], ["Avertissement de test."]
            )
            self.assertTrue(data["limites"])
            self.assertEqual(data["parametres"]["fenetre_s"], 1.0)
            self.assertEqual(data["version_schema"], "1.0")

    def test_reports_are_written_atomically(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "report.json"
            write_json(self.report, path)
            self.assertTrue(path.exists())
            self.assertEqual(
                list(path.parent.glob(".report.json.*")), []
            )


if __name__ == "__main__":
    unittest.main()
