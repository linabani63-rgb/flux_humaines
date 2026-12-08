"""French CSV/JSON reporting for offline behavior analysis."""

from __future__ import annotations

import csv
import json
import math
import os
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from events.event_detector import BEHAVIORS, INCONNU, BehaviorSegment


CSV_FIELDS: Tuple[str, ...] = (
    "id_segment",
    "début_s",
    "fin_s",
    "début",
    "fin",
    "durée_s",
    "pourcentage_video_pct",
    "comportement",
    "confiance_pct",
    "couverture_valide_pct",
    "vitesse_normalisée_torse_s",
    "vitesse_px_s",
    "énergie_corporelle_torse_s",
    "énergie_membres_inférieurs_torse_s",
    "angle_torse_degrés",
    "notes",
)


LIMITES_PAR_DEFAUT: Tuple[str, ...] = (
    "Hypothèse de caméra fixe : tout mouvement de caméra peut fausser "
    "la mesure du mouvement.",
    "Aucune calibration métrique : les vitesses sont relatives à la "
    "longueur du torse, pas exprimées en m/s.",
    "MediaPipe Pose suit une seule personne ; les scènes avec plusieurs "
    "personnes sont ambiguës.",
    "Les seuils de comportement sont heuristiques et n'ont pas été "
    "validés scientifiquement.",
    "La distinction MARCHE/COURSE peut confondre une marche rapide avec "
    "une course.",
    "La classe CHUTE n'est pas implémentée dans cette version "
    "(extension expérimentale).",
    "Aucune identification de personne ni reconnaissance de démarche "
    "n'est réalisée.",
    "Le calibrage utilise uniquement les vidéos marquées OK dans "
    "l'audit ; les vidéos À vérifier ou rejetées ne sont pas utilisées "
    "pour la calibration.",
    "Les étiquettes de dossier (MARCHE/COURSE/IMMOBILE) servent de "
    "référence approximative ; aucune annotation comportementale frame "
    "par frame n'est disponible.",
    "La détection COURSE et IMMOBILE reste indicative et n'a pas été "
    "validée sur des clips annotés dédiés.",
    "Les vidéos HANDWAVING constituent une classe séparée et ne sont "
    "jamais assimilées à IMMOBILE ; elles ne font pas partie des classes "
    "cibles de ce détecteur.",
    "La 'confiance' affichée correspond à la couverture de pose de la "
    "fenêtre, pas à une probabilité de classe.",
    "Les interruptions INCONNU plus courtes que la durée minimale de "
    "segment sont fusionnées avec le comportement voisin.",
)


@dataclass(frozen=True)
class VideoInfo:
    """Metadata and quality information for the analyzed video."""

    nom_fichier: str
    chemin: str
    fps: Optional[float]
    duree_video_s: Optional[float]
    duree_analysee_s: float
    largeur: int
    hauteur: int
    nb_frames_total: Optional[int]
    nb_frames_traitees: int
    nb_frames_avec_pose: int
    nb_frames_valides: int
    nb_frames_sans_pose: int
    couverture_valide_pct: float
    visibilite_moyenne_articulations_cles: Optional[float]


@dataclass(frozen=True)
class AnalysisParameters:
    """Parameters used for the analysis, exposed for reproducibility."""

    fenetre_s: float
    pas_s: float
    couverture_min_pct: float
    duree_min_segment_s: float
    lissage_fenetres: int
    hysteresis_fenetres: int
    delai_rupture_s: float
    seuil_immobile_vitesse_torse_s: float
    seuil_immobile_energie_torse_s: float
    seuil_marche_vitesse_torse_s: float
    seuil_marche_energie_torse_s: float
    seuil_course_vitesse_torse_s: float
    seuil_course_energie_torse_s: float


@dataclass(frozen=True)
class BehaviorTotal:
    """Total duration and percentage for one behavior."""

    comportement: str
    duree_s: float
    pourcentage: float

    def to_dict(self) -> dict:
        return {
            "comportement": self.comportement,
            "duree_s": self.duree_s,
            "pourcentage": self.pourcentage,
        }


@dataclass(frozen=True)
class BehaviorReport:
    """Complete behavior report."""

    video: VideoInfo
    parametres: AnalysisParameters
    segments: List[BehaviorSegment]
    totaux: List[BehaviorTotal]
    avertissements: List[str]
    limites: List[str]
    genere_le: str
    version_schema: str = "1.0"


def format_time(seconds: Optional[float]) -> str:
    """Format seconds as ``HH:MM:SS.mmm``."""

    if seconds is None or not math.isfinite(float(seconds)):
        return "N/A"
    total_ms = int(round(max(0.0, float(seconds)) * 1000.0))
    hours, remainder = divmod(total_ms, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    whole_seconds, milliseconds = divmod(remainder, 1000)
    return (
        f"{hours:02d}:{minutes:02d}:{whole_seconds:02d}."
        f"{milliseconds:03d}"
    )


def build_totals(
    segments: Sequence[BehaviorSegment],
    duration_seconds: float,
) -> List[BehaviorTotal]:
    """Aggregate segment durations and percentages per behavior."""

    duration = max(0.0, float(duration_seconds))
    totals = {behavior: 0.0 for behavior in BEHAVIORS}

    for segment in segments:
        behavior = (
            segment.behavior
            if segment.behavior in totals
            else INCONNU
        )
        totals[behavior] += max(0.0, segment.duration_seconds)

    result: List[BehaviorTotal] = []
    for behavior in BEHAVIORS:
        value = totals[behavior]
        percentage = (
            value / duration * 100.0 if duration > 0 else 0.0
        )
        result.append(
            BehaviorTotal(
                comportement=behavior,
                duree_s=round(value, 3),
                pourcentage=round(percentage, 2),
            )
        )
    return result


def build_report(
    video: VideoInfo,
    parametres: AnalysisParameters,
    segments: Sequence[BehaviorSegment],
    avertissements: Sequence[str],
    limites: Optional[Sequence[str]] = None,
) -> BehaviorReport:
    """Build a report with totals and default limitations."""

    segment_list = list(segments)
    return BehaviorReport(
        video=video,
        parametres=parametres,
        segments=segment_list,
        totaux=build_totals(
            segment_list, video.duree_analysee_s
        ),
        avertissements=list(avertissements),
        limites=(
            list(limites)
            if limites is not None
            else list(LIMITES_PAR_DEFAUT)
        ),
        genere_le=datetime.now().isoformat(timespec="seconds"),
    )


def _optional_round(
    value: Optional[float],
    digits: int,
) -> Optional[float]:
    if value is None or not math.isfinite(float(value)):
        return None
    return round(float(value), digits)


def _optional_percent(
    value: Optional[float],
    digits: int = 2,
) -> Optional[float]:
    if value is None or not math.isfinite(float(value)):
        return None
    return round(float(value) * 100.0, digits)


def _segment_row(
    segment: BehaviorSegment,
    index: int,
    total_duration: Optional[float] = None,
) -> dict:
    percentage = None
    if (
        total_duration is not None
        and math.isfinite(float(total_duration))
        and float(total_duration) > 0
    ):
        percentage = round(
            segment.duration_seconds / float(total_duration) * 100.0,
            2,
        )

    return {
        "id_segment": index,
        "début_s": round(segment.start_seconds, 3),
        "fin_s": round(segment.end_seconds, 3),
        "début": format_time(segment.start_seconds),
        "fin": format_time(segment.end_seconds),
        "durée_s": round(segment.duration_seconds, 3),
        "pourcentage_video_pct": percentage,
        "comportement": segment.behavior,
        "confiance_pct": _optional_percent(segment.confidence),
        "couverture_valide_pct": _optional_percent(
            segment.valid_ratio
        ),
        "vitesse_normalisée_torse_s": _optional_round(
            segment.mean_speed_norm, 3
        ),
        "vitesse_px_s": _optional_round(
            segment.mean_speed_px_s, 2
        ),
        "énergie_corporelle_torse_s": _optional_round(
            segment.mean_body_energy, 3
        ),
        "énergie_membres_inférieurs_torse_s": _optional_round(
            segment.mean_lower_body_energy, 3
        ),
        "angle_torse_degrés": _optional_round(
            segment.mean_torso_angle_deg, 2
        ),
        "notes": segment.notes,
    }


def _segment_dict(
    segment: BehaviorSegment,
    index: int,
    total_duration: Optional[float] = None,
) -> dict:
    row = _segment_row(segment, index, total_duration)
    return {
        "id_segment": row["id_segment"],
        "debut_s": row["début_s"],
        "fin_s": row["fin_s"],
        "debut": row["début"],
        "fin": row["fin"],
        "duree_s": row["durée_s"],
        "pourcentage_video_pct": row["pourcentage_video_pct"],
        "comportement": row["comportement"],
        "confiance_pct": row["confiance_pct"],
        "couverture_valide_pct": row[
            "couverture_valide_pct"
        ],
        "vitesse_normalisee_torse_s": row[
            "vitesse_normalisée_torse_s"
        ],
        "vitesse_px_s": row["vitesse_px_s"],
        "energie_corporelle_torse_s": row[
            "énergie_corporelle_torse_s"
        ],
        "energie_membres_inferieurs_torse_s": row[
            "énergie_membres_inférieurs_torse_s"
        ],
        "angle_torse_degres": row["angle_torse_degrés"],
        "notes": row["notes"],
    }


def _atomic_text_write(
    path: Path,
    suffix: str,
    writer,
    encoding: str,
    newline: Optional[str] = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.stem}.",
        suffix=suffix,
        dir=str(path.parent),
    )
    os.close(file_descriptor)
    temporary_path = Path(temporary_name)

    try:
        with open(
            temporary_path,
            "w",
            encoding=encoding,
            newline=newline,
        ) as handle:
            writer(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def write_csv(report: BehaviorReport, path: Path) -> None:
    """Write the French behavior report as UTF-8 CSV."""

    def writer(handle) -> None:
        csv_writer = csv.DictWriter(
            handle, fieldnames=list(CSV_FIELDS)
        )
        csv_writer.writeheader()
        for index, segment in enumerate(
            report.segments, start=1
        ):
            row = _segment_row(
                segment,
                index,
                report.video.duree_analysee_s,
            )
            csv_writer.writerow(
                {
                    key: (
                        "N/A"
                        if value is None
                        else value
                    )
                    for key, value in row.items()
                }
            )

    _atomic_text_write(
        Path(path),
        ".csv",
        writer,
        encoding="utf-8-sig",
        newline="",
    )


def write_json(report: BehaviorReport, path: Path) -> None:
    """Write the French behavior report as UTF-8 JSON."""

    data = {
        "version_schema": report.version_schema,
        "genere_le": report.genere_le,
        "video": asdict(report.video),
        "parametres": asdict(report.parametres),
        "segments": [
            _segment_dict(
                segment,
                index,
                report.video.duree_analysee_s,
            )
            for index, segment in enumerate(
                report.segments, start=1
            )
        ],
        "totaux": [total.to_dict() for total in report.totaux],
        "avertissements": list(report.avertissements),
        "limites": list(report.limites),
    }

    def writer(handle) -> None:
        json.dump(data, handle, ensure_ascii=False, indent=2)

    _atomic_text_write(
        Path(path),
        ".json",
        writer,
        encoding="utf-8",
    )
