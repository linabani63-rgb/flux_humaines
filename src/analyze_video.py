"""Offline behavior analysis for one MP4 video.

The pipeline is:

    OpenCV -> MediaPipe Pose -> landmark extraction -> temporal features
    -> IMMOBILE / MARCHE / COURSE / INCONNU segments -> French reports

Usage:
    python src/analyze_video.py path/to/video.mp4
    python src/analyze_video.py path/to/video.mp4 --overwrite

Reports are written to:
    outputs/reports/behavior/<video_stem>/behavior_report.csv
    outputs/reports/behavior/<video_stem>/behavior_report.json

The thresholds are heuristic starting points and have not been scientifically
validated. Running and immobility detection require annotated clips before
they can be considered validated.
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

import cv2

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from behavior.feature_extractor import (  # noqa: E402
    FeatureConfig,
    FeatureExtractor,
    FeatureSummary,
    WindowFeatures,
)
from behavior.reporting import (  # noqa: E402
    AnalysisParameters,
    BehaviorReport,
    VideoInfo,
    build_report,
    format_time,
    write_csv,
    write_json,
)
from dataset.landmark_extractor import LandmarkExtractor  # noqa: E402
from events.event_detector import (  # noqa: E402
    COURSE,
    IMMOBILE,
    INCONNU,
    BehaviorSegment,
    DetectorConfig,
    detect_behaviors,
)
from pose.pose_detector import (  # noqa: E402
    create_pose_detector,
    detect_pose,
)

PROJECT_ROOT = SRC_DIR.parent
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "reports" / "behavior"
NOMINAL_FPS = 30.0


@dataclass
class VideoAnalysis:
    """Raw analysis output before report construction."""

    path: Path
    fps: Optional[float]
    video_duration: Optional[float]
    analyzed_duration: float
    width: int
    height: int
    total_frames: Optional[int]
    processed_frames: int
    summary: FeatureSummary
    windows: List[WindowFeatures]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Analyse hors-ligne du comportement d'une personne dans une "
            "vidéo MP4 : IMMOBILE, MARCHE, COURSE ou INCONNU."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "video",
        type=Path,
        help="Chemin de la vidéo MP4 à analyser (une seule vidéo).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Dossier racine des rapports.",
    )
    parser.add_argument(
        "--window-seconds",
        type=float,
        default=1.0,
        help="Durée de la fenêtre glissante en secondes.",
    )
    parser.add_argument(
        "--hop-seconds",
        type=float,
        default=0.25,
        help="Pas entre deux fenêtres en secondes.",
    )
    parser.add_argument(
        "--min-valid-ratio",
        type=float,
        default=0.60,
        help="Couverture de pose minimale dans une fenêtre (0 à 1).",
    )
    parser.add_argument(
        "--detection-gap",
        type=float,
        default=0.50,
        help="Délai maximal entre deux poses valides, en secondes.",
    )
    parser.add_argument(
        "--max-pair-gap",
        type=float,
        default=0.30,
        help="Écart maximal entre deux frames pour l'énergie, en secondes.",
    )
    parser.add_argument(
        "--immobile-speed",
        type=float,
        default=0.25,
        help="Seuil de vitesse normalisée pour IMMOBILE (torse/s).",
    )
    parser.add_argument(
        "--immobile-energy",
        type=float,
        default=0.45,
        help="Seuil d'énergie corporelle pour IMMOBILE (torse/s).",
    )
    parser.add_argument(
        "--walk-speed",
        type=float,
        default=0.35,
        help="Seuil de vitesse normalisée pour MARCHE (torse/s).",
    )
    parser.add_argument(
        "--walk-energy",
        type=float,
        default=0.35,
        help="Seuil d'énergie corporelle pour MARCHE (torse/s).",
    )
    parser.add_argument(
        "--run-speed",
        type=float,
        default=2.50,
        help="Seuil de vitesse normalisée pour COURSE (torse/s).",
    )
    parser.add_argument(
        "--run-energy",
        type=float,
        default=1.50,
        help="Seuil d'énergie corporelle pour COURSE (torse/s).",
    )
    parser.add_argument(
        "--smoothing-windows",
        type=int,
        default=3,
        help="Taille du filtre majoritaire (nombre impair de fenêtres).",
    )
    parser.add_argument(
        "--hysteresis-windows",
        type=int,
        default=2,
        help="Nombre de fenêtres consécutives avant un changement.",
    )
    parser.add_argument(
        "--min-segment-seconds",
        type=float,
        default=0.50,
        help="Durée minimale avant fusion d'un segment.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help=(
            "Réutiliser le dossier de sortie existant au lieu de créer "
            "un suffixe numérique."
        ),
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Limiter le nombre de frames (diagnostic uniquement).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Réduire la sortie terminal.",
    )
    return parser


def _valid_fps(value: float) -> Optional[float]:
    if math.isfinite(value) and value > 0:
        return float(value)
    return None


def _read_positive_int(value: float) -> Optional[int]:
    if math.isfinite(value) and value > 0:
        return int(value)
    return None


def analyze_video(
    video_path: Path,
    feature_config: FeatureConfig,
    max_frames: Optional[int] = None,
) -> VideoAnalysis:
    """Run pose extraction and temporal feature computation on one video."""

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(
            f"Impossible d'ouvrir la vidéo : {video_path}"
        )

    fps = _valid_fps(capture.get(cv2.CAP_PROP_FPS))
    total_frames = _read_positive_int(
        capture.get(cv2.CAP_PROP_FRAME_COUNT)
    )
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    pose = create_pose_detector()
    landmark_extractor = LandmarkExtractor()
    feature_extractor = FeatureExtractor(feature_config)

    frame_index = 0
    last_timestamp = 0.0

    try:
        while True:
            if max_frames is not None and frame_index >= max_frames:
                break

            ok, frame = capture.read()
            if not ok or frame is None:
                break

            if width <= 0 or height <= 0:
                height, width = frame.shape[:2]

            if fps is not None:
                timestamp = frame_index / fps
            else:
                position_ms = capture.get(cv2.CAP_PROP_POS_MSEC)
                position_s = (
                    position_ms / 1000.0
                    if math.isfinite(position_ms) and position_ms >= 0
                    else None
                )
                if position_s is not None and (
                    frame_index == 0 or position_s > last_timestamp
                ):
                    timestamp = position_s
                elif frame_index == 0:
                    timestamp = 0.0
                else:
                    timestamp = last_timestamp + (1.0 / NOMINAL_FPS)

            results = detect_pose(frame, pose)
            extracted = landmark_extractor.extract(results)
            feature_extractor.add_frame(
                extracted,
                frame_index,
                timestamp,
                width,
                height,
            )

            last_timestamp = timestamp
            frame_index += 1
    finally:
        pose.close()
        capture.release()

    if frame_index == 0:
        raise RuntimeError(
            "Aucune frame n'a pu être lue dans la vidéo."
        )

    summary = feature_extractor.summary()
    if fps is not None:
        analyzed_duration = frame_index / fps
    else:
        analyzed_duration = max(
            summary.duration_seconds,
            last_timestamp,
        )
        if analyzed_duration <= 0:
            analyzed_duration = 1.0 / NOMINAL_FPS

    report_fps = fps if fps is not None else summary.fps_estimate
    if fps is not None and total_frames is not None:
        video_duration: Optional[float] = total_frames / fps
    elif max_frames is None:
        video_duration = analyzed_duration
    else:
        video_duration = None

    windows = feature_extractor.build_windows(analyzed_duration)

    return VideoAnalysis(
        path=video_path,
        fps=report_fps,
        video_duration=video_duration,
        analyzed_duration=analyzed_duration,
        width=width,
        height=height,
        total_frames=total_frames,
        processed_frames=frame_index,
        summary=summary,
        windows=windows,
    )


def build_parameters(
    feature_config: FeatureConfig,
    detector_config: DetectorConfig,
) -> AnalysisParameters:
    return AnalysisParameters(
        fenetre_s=feature_config.window_seconds,
        pas_s=feature_config.hop_seconds,
        couverture_min_pct=feature_config.min_window_valid_ratio * 100.0,
        duree_min_segment_s=detector_config.min_segment_seconds,
        lissage_fenetres=detector_config.smoothing_windows,
        hysteresis_fenetres=detector_config.hysteresis_windows,
        delai_rupture_s=feature_config.detection_gap_timeout,
        seuil_immobile_vitesse_torse_s=detector_config.immobile_speed_max,
        seuil_immobile_energie_torse_s=detector_config.immobile_energy_max,
        seuil_marche_vitesse_torse_s=detector_config.walk_speed_enter,
        seuil_marche_energie_torse_s=detector_config.walk_energy_enter,
        seuil_course_vitesse_torse_s=detector_config.run_speed_enter,
        seuil_course_energie_torse_s=detector_config.run_energy_enter,
    )


def build_warnings(
    analysis: VideoAnalysis,
    feature_config: FeatureConfig,
    segments: Sequence[BehaviorSegment],
) -> List[str]:
    """Build French data-quality and validation warnings."""

    warnings: List[str] = []
    summary = analysis.summary

    if summary.n_pose_frames == 0:
        warnings.append(
            "Aucune pose n'a été détectée dans la vidéo ; tous les "
            "segments sont INCONNU."
        )

    if summary.n_frames > 0:
        no_pose_ratio = summary.n_no_pose_frames / summary.n_frames
        if no_pose_ratio >= 0.20:
            warnings.append(
                "Perte de pose fréquente : "
                f"{no_pose_ratio * 100.0:.1f} % des frames sans pose."
            )
        if summary.valid_ratio < 0.50:
            warnings.append(
                "Couverture valide faible : "
                f"{summary.valid_ratio * 100.0:.1f} % des frames "
                "utilisables pour l'analyse."
            )

    if (
        summary.mean_key_visibility is not None
        and summary.mean_key_visibility < 0.50
    ):
        warnings.append(
            "Visibilité moyenne des articulations clés faible : "
            f"{summary.mean_key_visibility:.2f}."
        )

    if analysis.fps is not None and analysis.fps < 15.0:
        warnings.append(
            "Fréquence d'image faible : "
            f"{analysis.fps:.1f} ips ; les vitesses peuvent être bruitées."
        )

    if analysis.analyzed_duration < 3.0 * feature_config.window_seconds:
        warnings.append(
            "Vidéo courte par rapport à la fenêtre d'analyse ; les "
            "segments sont peu fiables."
        )

    if segments and all(
        segment.behavior == INCONNU for segment in segments
    ):
        warnings.append(
            "Aucune séquence exploitable : le rapport ne contient que "
            "des intervalles INCONNU."
        )

    if any(segment.behavior == COURSE for segment in segments):
        warnings.append(
            "La détection COURSE n'a pas été validée sur des clips "
            "annotés dédiés ; le résultat est indicatif."
        )

    if any(segment.behavior == IMMOBILE for segment in segments):
        warnings.append(
            "La détection IMMOBILE n'a pas été validée sur des clips "
            "annotés dédiés ; le résultat est indicatif."
        )

    warnings.append(
        "Les seuils de comportement sont heuristiques et n'ont pas été "
        "validés scientifiquement."
    )
    return warnings


def choose_output_dir(
    base: Path,
    stem: str,
    overwrite: bool,
) -> Path:
    """Create a unique report folder, or reuse it with ``--overwrite``."""

    base.mkdir(parents=True, exist_ok=True)

    if overwrite:
        target = base / stem
        target.mkdir(parents=True, exist_ok=True)
        return target

    index = 2
    candidate = base / stem
    while True:
        try:
            candidate.mkdir(parents=True, exist_ok=False)
            return candidate
        except FileExistsError:
            candidate = base / f"{stem}_{index}"
            index += 1


def build_video_info(
    analysis: VideoAnalysis,
    video_path: Path,
) -> VideoInfo:
    summary = analysis.summary
    return VideoInfo(
        nom_fichier=video_path.name,
        chemin=str(video_path.resolve()),
        fps=analysis.fps,
        duree_video_s=analysis.video_duration,
        duree_analysee_s=analysis.analyzed_duration,
        largeur=analysis.width,
        hauteur=analysis.height,
        nb_frames_total=analysis.total_frames,
        nb_frames_traitees=analysis.processed_frames,
        nb_frames_avec_pose=summary.n_pose_frames,
        nb_frames_valides=summary.n_valid_frames,
        nb_frames_sans_pose=summary.n_no_pose_frames,
        couverture_valide_pct=summary.valid_ratio * 100.0,
        visibilite_moyenne_articulations_cles=(
            summary.mean_key_visibility
        ),
    )


def print_report(
    report: BehaviorReport,
    csv_path: Path,
    json_path: Path,
    quiet: bool,
) -> None:
    """Print a concise French summary to the terminal."""

    if not quiet:
        video = report.video
        print()
        print("Analyse terminée.")
        print(f"Vidéo              : {video.nom_fichier}")
        print(
            "Durée analysée     : "
            f"{format_time(video.duree_analysee_s)}"
        )
        print(
            f"Frames traitées    : {video.nb_frames_traitees}"
        )
        print(
            "Couverture valide  : "
            f"{video.couverture_valide_pct:.1f} %"
        )
        print()
        print("Segments :")
        for index, segment in enumerate(report.segments, start=1):
            print(
                f"  {index:>3}. "
                f"{format_time(segment.start_seconds)} -> "
                f"{format_time(segment.end_seconds)}  "
                f"{segment.duration_seconds:7.3f} s  "
                f"{segment.behavior:<8}  "
                f"confiance {segment.confidence * 100.0:5.1f} %"
            )
        print()
        print("Totaux :")
        for total in report.totaux:
            print(
                f"  {total.comportement:<8} "
                f"{total.duree_s:8.3f} s  "
                f"{total.pourcentage:6.2f} %"
            )

    print()
    print(f"Rapport CSV  : {csv_path}")
    print(f"Rapport JSON : {json_path}")

    if report.avertissements and not quiet:
        print()
        print("Avertissements :")
        for warning in report.avertissements:
            print(f"  - {warning}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    video_path = args.video.expanduser()
    if not video_path.is_file():
        parser.error(f"Vidéo introuvable : {video_path}")
    if video_path.suffix.lower() != ".mp4":
        parser.error(
            "Une seule vidéo MP4 est attendue en entrée ; "
            f"extension reçue : {video_path.suffix or '(aucune)'}."
        )
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames doit être >= 1.")

    try:
        feature_config = FeatureConfig(
            window_seconds=args.window_seconds,
            hop_seconds=args.hop_seconds,
            min_window_valid_ratio=args.min_valid_ratio,
            detection_gap_timeout=args.detection_gap,
            max_pair_gap_seconds=args.max_pair_gap,
        )
        detector_config = DetectorConfig(
            immobile_speed_max=args.immobile_speed,
            immobile_energy_max=args.immobile_energy,
            walk_speed_enter=args.walk_speed,
            walk_energy_enter=args.walk_energy,
            run_speed_enter=args.run_speed,
            run_energy_enter=args.run_energy,
            smoothing_windows=args.smoothing_windows,
            hysteresis_windows=args.hysteresis_windows,
            min_segment_seconds=args.min_segment_seconds,
        )
    except ValueError as error:
        parser.error(str(error))

    try:
        analysis = analyze_video(
            video_path,
            feature_config,
            max_frames=args.max_frames,
        )
    except RuntimeError as error:
        print(f"Erreur : {error}", file=sys.stderr)
        return 1

    segments = detect_behaviors(
        analysis.windows,
        analysis.analyzed_duration,
        detector_config,
    )
    report = build_report(
        video=build_video_info(analysis, video_path),
        parametres=build_parameters(feature_config, detector_config),
        segments=segments,
        avertissements=build_warnings(
            analysis,
            feature_config,
            segments,
        ),
    )

    output_dir = choose_output_dir(
        args.output_dir.expanduser(),
        video_path.stem,
        overwrite=args.overwrite,
    )
    csv_path = output_dir / "behavior_report.csv"
    json_path = output_dir / "behavior_report.json"
    write_csv(report, csv_path)
    write_json(report, json_path)

    print_report(report, csv_path, json_path, quiet=args.quiet)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
