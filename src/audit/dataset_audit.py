"""Read-only audit of the external video datasets.

This tool inspects every video under ``data/raw/videos/external_dataset`` and
writes only to ``outputs/reports/dataset_audit``. Source videos are opened
read-only and are never modified or deleted.

Usage (Windows PowerShell, from the project root):

    .\.venv\Scripts\python.exe src\audit\dataset_audit.py

The run is resumable: a cache keyed by relative path, file size and mtime is
updated after every video. Re-running skips unchanged videos. Use
``--no-resume`` to ignore the cache, or ``--frame-stride`` for a quick pass.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from audit.audit_core import (  # noqa: E402
    AuditRecord,
    QualityAccumulator,
    QualityMetrics,
    VIDEO_SUFFIXES,
    VideoMetadata,
    VideoStatus,
    assess_video,
    classify_video,
    compute_durations,
    decode_fourcc,
    format_from_suffix,
    normalise_dimension,
    normalise_fps,
    normalise_frame_count,
    record_from_dict,
)
from audit.audit_reporting import (  # noqa: E402
    build_json_payload,
    build_summary,
    build_summary_text,
    write_csv_atomic,
    write_json_atomic,
    write_text_atomic,
)
from dataset.landmark_extractor import (  # noqa: E402
    DETECTOR_CONFIG,
    LandmarkExtractor,
)
from pose.pose_detector import (  # noqa: E402
    create_pose_detector,
    detect_pose,
)


DEFAULT_DATASET_ROOT = (
    PROJECT_ROOT / "data" / "raw" / "videos" / "external_dataset"
)
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT / "outputs" / "reports" / "dataset_audit"
)
CACHE_FILENAME = ".audit_cache.json"
CACHE_VERSION = 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Audit read-only des vidéos externes : métadonnées et qualité "
            "MediaPipe, sans entraînement ni classification de comportement."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=DEFAULT_DATASET_ROOT,
        help="Dossier racine des vidéos externes.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Dossier des rapports d'audit.",
    )
    parser.add_argument(
        "--visibility-threshold",
        type=float,
        default=0.5,
        help="Seuil de visibilité existant pour le masque MediaPipe.",
    )
    parser.add_argument(
        "--frame-stride",
        type=int,
        default=1,
        help=(
            "Analyser une frame sur N pour la qualité MediaPipe. "
            "Toutes les frames sont lues pour les métadonnées."
        ),
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Ignorer le cache et réanalyser toutes les vidéos.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limiter le nombre de vidéos (diagnostic uniquement).",
    )
    return parser


def find_videos(dataset_root: Path) -> List[Path]:
    """Return every supported video under the dataset root."""

    if not dataset_root.exists():
        return []
    videos = [
        path
        for path in dataset_root.rglob("*")
        if path.is_file()
        and path.suffix.lower() in VIDEO_SUFFIXES
    ]
    return sorted(
        videos,
        key=lambda path: path.relative_to(dataset_root).as_posix(),
    )


def _quality_with_error(
    quality: QualityMetrics,
    message: str,
) -> QualityMetrics:
    warnings = tuple(quality.avertissements) + (
        f"analyse interrompue : {message}",
    )
    status = quality.statut_qualite
    if status == "ok":
        status = "a_verifier"
    recommandation = {
        "ok": "conserver",
        "a_verifier": "verifier",
        "rejete": "exclure",
        "non_analyse": "exclure",
    }[status]
    return replace(
        quality,
        avertissements=warnings,
        statut_qualite=status,
        exclure=status == "rejete",
        a_verifier=status == "a_verifier",
        recommandation=recommandation,
    )


def _error_record(
    video_path: Path,
    relative_path: Path,
    message: str,
) -> AuditRecord:
    classe, dans_perimetre = classify_video(relative_path)
    try:
        file_size = video_path.stat().st_size
    except OSError:
        file_size = 0
    return AuditRecord(
        metadata=VideoMetadata(
            chemin_relatif=relative_path.as_posix(),
            nom_fichier=video_path.name,
            classe_attendue=classe,
            dans_perimetre=dans_perimetre,
            format=format_from_suffix(video_path.suffix),
            codec=None,
            taille_octets=file_size,
            fps=None,
            nb_frames_annonce=None,
            nb_frames_lus=0,
            duree_annoncee_s=None,
            duree_lue_s=None,
            largeur=None,
            hauteur=None,
            ouvrable=False,
            lisible=False,
            vide=file_size == 0,
            corrompu=file_size > 0,
            partiel=False,
            statut_traitement="erreur_analyse",
            message_erreur=message,
        ),
        qualite=None,
    )


def analyze_one_video(
    video_path: Path,
    relative_path: Path,
    visibility_threshold: float,
    frame_stride: int,
) -> AuditRecord:
    """Inspect one video sequentially and return its audit record."""

    classe, dans_perimetre = classify_video(relative_path)
    messages: List[str] = []

    try:
        file_size = video_path.stat().st_size
    except OSError as error:
        file_size = 0
        messages.append(f"statistiques du fichier : {error}")

    capture = None
    pose = None
    openable = False
    fps: Optional[float] = None
    reported_frames: Optional[int] = None
    width: Optional[int] = None
    height: Optional[int] = None
    codec: Optional[str] = None
    frames_read = 0
    analyzed = 0
    last_position_s: Optional[float] = None
    decode_error = False
    processing_error = ""
    accumulator = QualityAccumulator()

    try:
        capture = cv2.VideoCapture(str(video_path))
        openable = bool(capture.isOpened())

        if openable:
            fps = normalise_fps(capture.get(cv2.CAP_PROP_FPS))
            reported_frames = normalise_frame_count(
                capture.get(cv2.CAP_PROP_FRAME_COUNT)
            )
            width = normalise_dimension(
                capture.get(cv2.CAP_PROP_FRAME_WIDTH)
            )
            height = normalise_dimension(
                capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
            )
            codec = decode_fourcc(capture.get(cv2.CAP_PROP_FOURCC))

            try:
                pose = create_pose_detector()
            except Exception as error:
                processing_error = (
                    f"initialisation MediaPipe : {error}"
                )
                messages.append(processing_error)

            extractor = LandmarkExtractor(visibility_threshold)

            while pose is not None:
                try:
                    success, frame = capture.read()
                except Exception as error:
                    decode_error = True
                    messages.append(f"lecture vidéo : {error}")
                    break

                if not success or frame is None:
                    if (
                        reported_frames is not None
                        and frames_read < reported_frames - 2
                    ):
                        decode_error = True
                        messages.append(
                            "lecture interrompue avant la fin annoncée"
                        )
                    break

                frames_read += 1
                if width is None or height is None:
                    height, width = frame.shape[:2]

                position_ms = capture.get(cv2.CAP_PROP_POS_MSEC)
                if math.isfinite(position_ms) and position_ms >= 0:
                    position_s = position_ms / 1000.0
                    if (
                        last_position_s is None
                        or position_s > last_position_s
                    ):
                        last_position_s = position_s

                if (frames_read - 1) % frame_stride != 0:
                    continue

                try:
                    results = detect_pose(frame, pose)
                    extracted = extractor.extract(results)
                    accumulator.add_frame(extracted)
                    analyzed += 1
                except Exception as error:
                    processing_error = f"analyse MediaPipe : {error}"
                    messages.append(processing_error)
                    break

    except Exception as error:
        messages.append(f"ouverture vidéo : {error}")
    finally:
        if pose is not None:
            try:
                pose.close()
            except Exception:
                pass
        if capture is not None:
            capture.release()

    status = assess_video(
        file_size=file_size,
        openable=openable,
        frames_read=frames_read,
        reported_frames=reported_frames,
        decode_error=decode_error,
    )

    if processing_error and not status.vide:
        if frames_read == 0:
            status = VideoStatus(
                lisible=False,
                vide=False,
                corrompu=False,
                partiel=False,
                statut_traitement="erreur_analyse",
            )
        elif status.statut_traitement == "ok":
            status = VideoStatus(
                lisible=status.lisible,
                vide=status.vide,
                corrompu=status.corrompu,
                partiel=status.partiel,
                statut_traitement="erreur_analyse",
            )

    quality: Optional[QualityMetrics] = None
    if analyzed > 0:
        quality = accumulator.finalize()
        if processing_error:
            quality = _quality_with_error(
                quality, processing_error
            )

    announced, decoded = compute_durations(
        fps=fps,
        reported_frames=reported_frames,
        frames_read=frames_read,
        last_position_s=last_position_s,
    )

    return AuditRecord(
        metadata=VideoMetadata(
            chemin_relatif=relative_path.as_posix(),
            nom_fichier=video_path.name,
            classe_attendue=classe,
            dans_perimetre=dans_perimetre,
            format=format_from_suffix(video_path.suffix),
            codec=codec,
            taille_octets=file_size,
            fps=fps,
            nb_frames_annonce=reported_frames,
            nb_frames_lus=frames_read,
            duree_annoncee_s=announced,
            duree_lue_s=decoded,
            largeur=width,
            hauteur=height,
            ouvrable=openable,
            lisible=status.lisible,
            vide=status.vide,
            corrompu=status.corrompu,
            partiel=status.partiel,
            statut_traitement=status.statut_traitement,
            message_erreur=" | ".join(messages),
        ),
        qualite=quality,
    )


def _analysis_parameters(
    visibility_threshold: float,
    frame_stride: int,
) -> dict:
    return {
        "seuil_visibilite": visibility_threshold,
        "frame_stride": frame_stride,
        "echantillonnage": (
            "toutes les frames"
            if frame_stride == 1
            else f"1 frame sur {frame_stride}"
        ),
        "mediapipe": dict(DETECTOR_CONFIG),
        "seuils_qc": {
            "frames_minimum": 15,
            "couverture_revue": 0.70,
            "couverture_ok": 0.90,
            "hanches_visibles_pour_jambes": 0.80,
            "jambes_visibles_minimum": 0.50,
        },
    }


def _load_cache(
    path: Path,
    parametres: dict,
) -> Dict[str, dict]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return {}
    if (
        data.get("version") != CACHE_VERSION
        or data.get("parametres") != parametres
    ):
        return {}
    videos = data.get("videos")
    return videos if isinstance(videos, dict) else {}


def _cache_matches(entry: dict, video_path: Path) -> bool:
    try:
        stat = video_path.stat()
    except OSError:
        return False
    return (
        entry.get("taille_octets") == stat.st_size
        and entry.get("mtime_ns") == stat.st_mtime_ns
    )


def _write_cache(
    path: Path,
    parametres: dict,
    videos: Dict[str, dict],
) -> None:
    write_json_atomic(
        {
            "version": CACHE_VERSION,
            "parametres": parametres,
            "videos": videos,
        },
        path,
    )


def _progress_line(
    index: int,
    total: int,
    relative_path: Path,
    record: AuditRecord,
    elapsed: Optional[float],
    from_cache: bool,
) -> str:
    quality = record.qualite
    if quality is None:
        pose_text = "pose N/A"
        hip_text = "hanches N/A"
    else:
        pose_text = f"pose {quality.pct_frames_avec_pose:.1f}%"
        hip_text = (
            f"hanches {quality.pct_frames_hanches_valides:.1f}%"
        )
    duration_text = ""
    if elapsed is not None:
        duration_text = f" | {elapsed:.1f}s"
    cache_text = " | cache" if from_cache else ""
    return (
        f"[{index}/{total}] {relative_path.as_posix()} ... "
        f"{record.metadata.statut_traitement} | "
        f"{pose_text} | {hip_text}{duration_text}{cache_text}"
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    dataset_root = args.dataset_root.expanduser()
    output_dir = args.output_dir.expanduser()

    if not dataset_root.is_dir():
        print(
            f"Erreur : dossier dataset introuvable : {dataset_root}",
            file=sys.stderr,
        )
        return 2
    if not 0.0 <= args.visibility_threshold <= 1.0:
        parser.error("--visibility-threshold doit être entre 0 et 1.")
    if args.frame_stride < 1:
        parser.error("--frame-stride doit être >= 1.")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit doit être >= 1.")

    videos = find_videos(dataset_root)
    if args.limit is not None:
        videos = videos[: args.limit]
    if not videos:
        print(
            f"Aucune vidéo trouvée dans : {dataset_root}",
            file=sys.stderr,
        )
        return 1

    output_dir.mkdir(parents=True, exist_ok=True)
    cache_path = output_dir / CACHE_FILENAME
    parametres = _analysis_parameters(
        args.visibility_threshold, args.frame_stride
    )
    cache = (
        {}
        if args.no_resume
        else _load_cache(cache_path, parametres)
    )

    records: List[AuditRecord] = []
    reused = 0
    unreadable = 0
    total = len(videos)

    try:
        for index, video_path in enumerate(videos, start=1):
            relative_path = video_path.relative_to(dataset_root)
            key = relative_path.as_posix()
            record: Optional[AuditRecord] = None
            from_cache = False

            entry = cache.get(key)
            if entry is not None and _cache_matches(entry, video_path):
                try:
                    record = record_from_dict(entry["record"])
                    from_cache = True
                    reused += 1
                except (KeyError, TypeError, ValueError):
                    record = None

            if record is None:
                start = time.perf_counter()
                try:
                    record = analyze_one_video(
                        video_path,
                        relative_path,
                        args.visibility_threshold,
                        args.frame_stride,
                    )
                except Exception as error:
                    record = _error_record(
                        video_path,
                        relative_path,
                        f"erreur inattendue : {error}",
                    )
                elapsed = time.perf_counter() - start
                try:
                    stat = video_path.stat()
                    cache[key] = {
                        "taille_octets": stat.st_size,
                        "mtime_ns": stat.st_mtime_ns,
                        "record": record.to_dict(),
                    }
                except OSError as error:
                    cache[key] = {
                        "taille_octets": 0,
                        "mtime_ns": 0,
                        "record": record.to_dict(),
                    }
                    print(
                        f"  avertissement cache : {error}",
                        file=sys.stderr,
                    )
                _write_cache(cache_path, parametres, cache)
            else:
                elapsed = None

            if not record.metadata.lisible:
                unreadable += 1
            records.append(record)
            print(
                _progress_line(
                    index,
                    total,
                    relative_path,
                    record,
                    elapsed,
                    from_cache,
                ),
                flush=True,
            )
    except KeyboardInterrupt:
        print(
            "\nInterruption demandée. Le cache est à jour ; "
            "relancez la même commande pour reprendre.",
            file=sys.stderr,
        )
        return 130

    summary = build_summary(records)
    csv_path = output_dir / "dataset_audit.csv"
    json_path = output_dir / "dataset_audit.json"
    summary_path = output_dir / "dataset_summary.txt"

    write_csv_atomic(records, csv_path)
    write_json_atomic(
        build_json_payload(
            records,
            summary,
            dataset_root,
            parametres,
        ),
        json_path,
    )
    write_text_atomic(
        build_summary_text(
            summary,
            records,
            dataset_root,
            parametres,
        ),
        summary_path,
    )

    print()
    print("Audit terminé.")
    print(f"Vidéos traitées : {len(records)}")
    print(f"Vidéos reprises du cache : {reused}")
    print(f"Vidéos non lisibles : {unreadable}")
    print(f"Exclues (qualité) : {summary.total.nb_exclues}")
    print(f"À vérifier : {summary.total.nb_a_verifier}")
    print(f"Rapport CSV  : {csv_path}")
    print(f"Rapport JSON : {json_path}")
    print(f"Résumé       : {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
