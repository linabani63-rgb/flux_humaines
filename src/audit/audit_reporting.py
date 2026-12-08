"""French summary and CSV/JSON reporting for the dataset audit."""

from __future__ import annotations

import csv
import json
import math
import os
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from audit.audit_core import (
    AuditRecord,
    CLASSES_HORS_PERIMETRE,
    CLASSES_PERIMETRE,
    CLASSE_IMMOBILE,
)


CSV_FIELDS: Tuple[str, ...] = (
    "chemin_relatif",
    "nom_fichier",
    "classe_attendue",
    "dans_perimetre",
    "format",
    "codec",
    "taille_octets",
    "fps",
    "nb_frames_annonce",
    "nb_frames_lus",
    "nb_frames_analyses",
    "duree_annoncee_s",
    "duree_lue_s",
    "largeur",
    "hauteur",
    "ouvrable",
    "lisible",
    "vide",
    "corrompu",
    "partiel",
    "statut_traitement",
    "message_erreur",
    "nb_frames_avec_pose",
    "pct_frames_avec_pose",
    "nb_frames_hanches_valides",
    "pct_frames_hanches_valides",
    "ratio_visibilite_epaules",
    "visibilite_moyenne_epaules",
    "ratio_visibilite_hanches",
    "visibilite_moyenne_hanches",
    "ratio_visibilite_genoux",
    "visibilite_moyenne_genoux",
    "ratio_visibilite_chevilles",
    "visibilite_moyenne_chevilles",
    "pct_frames_epaules_completes",
    "pct_frames_hanches_completes",
    "pct_frames_genoux_completes",
    "pct_frames_chevilles_completes",
    "pct_frames_articulations_cles_completes",
    "pct_frames_articulations_cles_suffisantes",
    "visibilite_moyenne_articulations_cles",
    "statut_qualite",
    "exclure",
    "a_verifier",
    "recommandation",
    "avertissements",
)


@dataclass(frozen=True)
class ClassSummary:
    """Aggregated audit results for one expected class."""

    classe: str
    dans_perimetre: bool
    nb_videos: int
    nb_lisibles: int
    nb_exclues: int
    nb_a_verifier: int
    nb_ok: int
    nb_rejetes: int
    nb_non_analyses: int
    duree_totale_s: float
    nb_frames_analyses: int
    nb_frames_avec_pose: int
    nb_frames_hanches_valides: int
    nb_frames_articulations_completes: int
    pct_frames_avec_pose: float
    pct_frames_hanches_valides: float
    pct_frames_articulations_completes: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class DatasetSummary:
    """Whole-dataset summary grouped by class."""

    total: ClassSummary
    classes: Tuple[ClassSummary, ...]
    hors_perimetre: Tuple[ClassSummary, ...]
    genere_le: str

    def to_dict(self) -> dict:
        return asdict(self)


def _duration(record: AuditRecord) -> float:
    metadata = record.metadata
    if metadata.duree_annoncee_s is not None:
        return max(0.0, float(metadata.duree_annoncee_s))
    if metadata.duree_lue_s is not None:
        return max(0.0, float(metadata.duree_lue_s))
    return 0.0


def _make_class_summary(
    classe: str,
    records: Sequence[AuditRecord],
    dans_perimetre: bool,
) -> ClassSummary:
    nb_videos = len(records)
    nb_lisibles = sum(1 for record in records if record.metadata.lisible)
    nb_exclues = sum(
        1
        for record in records
        if record.qualite is None or record.qualite.exclure
    )
    nb_a_verifier = sum(
        1
        for record in records
        if record.qualite is not None and record.qualite.a_verifier
    )
    nb_ok = sum(
        1
        for record in records
        if record.qualite is not None
        and record.qualite.statut_qualite == "ok"
    )
    nb_rejetes = sum(
        1
        for record in records
        if record.qualite is not None
        and record.qualite.statut_qualite == "rejete"
    )
    nb_non_analyses = sum(
        1 for record in records if record.qualite is None
    )

    duree_totale = sum(_duration(record) for record in records)
    nb_frames_analyses = sum(
        record.qualite.n_frames_analyses
        for record in records
        if record.qualite is not None
    )
    nb_frames_pose = sum(
        record.qualite.n_frames_avec_pose
        for record in records
        if record.qualite is not None
    )
    nb_frames_hanches = sum(
        record.qualite.n_frames_hanches_valides
        for record in records
        if record.qualite is not None
    )
    nb_frames_articulations = sum(
        record.qualite.n_frames_articulations_cles_completes
        for record in records
        if record.qualite is not None
    )

    def percentage(value: int) -> float:
        if nb_frames_analyses <= 0:
            return 0.0
        return value / nb_frames_analyses * 100.0

    return ClassSummary(
        classe=classe,
        dans_perimetre=dans_perimetre,
        nb_videos=nb_videos,
        nb_lisibles=nb_lisibles,
        nb_exclues=nb_exclues,
        nb_a_verifier=nb_a_verifier,
        nb_ok=nb_ok,
        nb_rejetes=nb_rejetes,
        nb_non_analyses=nb_non_analyses,
        duree_totale_s=duree_totale,
        nb_frames_analyses=nb_frames_analyses,
        nb_frames_avec_pose=nb_frames_pose,
        nb_frames_hanches_valides=nb_frames_hanches,
        nb_frames_articulations_completes=nb_frames_articulations,
        pct_frames_avec_pose=percentage(nb_frames_pose),
        pct_frames_hanches_valides=percentage(nb_frames_hanches),
        pct_frames_articulations_completes=percentage(
            nb_frames_articulations
        ),
    )


def build_summary(
    records: Sequence[AuditRecord],
) -> DatasetSummary:
    """Build per-class and total summaries."""

    record_list = list(records)
    grouped: Dict[str, List[AuditRecord]] = {}
    for record in record_list:
        grouped.setdefault(
            record.metadata.classe_attendue, []
        ).append(record)

    classes = tuple(
        _make_class_summary(
            classe,
            grouped.get(classe, []),
            True,
        )
        for classe in CLASSES_PERIMETRE
    )
    hors_perimetre = tuple(
        _make_class_summary(
            classe,
            grouped[classe],
            False,
        )
        for classe in CLASSES_HORS_PERIMETRE
        if grouped.get(classe)
    )
    total = _make_class_summary("TOTAL", record_list, True)

    return DatasetSummary(
        total=total,
        classes=classes,
        hors_perimetre=hors_perimetre,
        genere_le=datetime.now().isoformat(timespec="seconds"),
    )


def format_duration(seconds: Optional[float]) -> str:
    """Format seconds as ``HH:MM:SS``."""

    if seconds is None or not math.isfinite(float(seconds)):
        return "N/A"
    total = int(round(max(0.0, float(seconds))))
    hours, remainder = divmod(total, 3600)
    minutes, seconds_value = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds_value:02d}"


def _class_block(summary: ClassSummary) -> List[str]:
    lines = [
        summary.classe,
        "-" * len(summary.classe),
    ]
    if summary.nb_videos == 0:
        lines.append("Aucune vidéo.")
        return lines

    lines.append(
        "Vidéos : "
        f"{summary.nb_videos} "
        f"(lisibles : {summary.nb_lisibles}, "
        f"non lisibles : "
        f"{summary.nb_videos - summary.nb_lisibles}, "
        f"exclues : {summary.nb_exclues}, "
        f"à vérifier : {summary.nb_a_verifier})"
    )
    lines.append(
        f"Durée totale : {format_duration(summary.duree_totale_s)}"
    )
    lines.append(
        f"Frames analysées : {summary.nb_frames_analyses}"
    )
    lines.append(
        "Pose détectée : "
        f"{summary.pct_frames_avec_pose:.2f} %"
    )
    lines.append(
        "Hanches valides : "
        f"{summary.pct_frames_hanches_valides:.2f} %"
    )
    lines.append(
        "Articulations clés complètes : "
        f"{summary.pct_frames_articulations_completes:.2f} %"
    )
    lines.append(
        "Qualité : "
        f"ok {summary.nb_ok}, "
        f"à vérifier {summary.nb_a_verifier}, "
        f"rejetés {summary.nb_rejetes}, "
        f"non analysés {summary.nb_non_analyses}"
    )
    return lines


def _record_reason(record: AuditRecord) -> str:
    if record.qualite is None:
        return (
            record.metadata.message_erreur
            or f"vidéo {record.metadata.statut_traitement}"
        )
    if record.qualite.avertissements:
        return "; ".join(record.qualite.avertissements)
    if record.qualite.statut_qualite == "a_verifier":
        return (
            "couverture des hanches valides "
            f"{record.qualite.pct_frames_hanches_valides:.1f} %"
        )
    return f"statut {record.qualite.statut_qualite}"


def build_summary_text(
    summary: DatasetSummary,
    records: Sequence[AuditRecord],
    dataset_root: Path,
    parametres: Dict[str, object],
) -> str:
    """Build the French ``dataset_summary.txt`` content."""

    lines: List[str] = [
        "AUDIT DU DATASET EXTERNE DE VIDÉOS",
        "==================================",
        f"Date de génération : {summary.genere_le}",
        f"Racine du dataset : {dataset_root}",
        f"Seuil de visibilité : {parametres.get('seuil_visibilite')}",
        (
            "Échantillonnage : "
            f"{parametres.get('echantillonnage')}"
        ),
        "",
        "TOTAL",
        "-----",
        f"Vidéos trouvées : {summary.total.nb_videos}",
        f"Vidéos lisibles : {summary.total.nb_lisibles}",
        f"Vidéos exclues : {summary.total.nb_exclues}",
        f"Vidéos à vérifier : {summary.total.nb_a_verifier}",
        (
            "Vidéos dans le périmètre "
            "(MARCHE, COURSE, HANDWAVING, CHUTE) : "
            f"{sum(item.nb_videos for item in summary.classes)}"
        ),
        (
            "Vidéos hors périmètre : "
            f"{sum(item.nb_videos for item in summary.hors_perimetre)}"
        ),
        (
            "Durée totale : "
            f"{format_duration(summary.total.duree_totale_s)}"
        ),
        (
            "Frames analysées : "
            f"{summary.total.nb_frames_analyses}"
        ),
        (
            "Pose détectée : "
            f"{summary.total.pct_frames_avec_pose:.2f} %"
        ),
        (
            "Hanches valides : "
            f"{summary.total.pct_frames_hanches_valides:.2f} %"
        ),
        (
            "Articulations clés complètes : "
            f"{summary.total.pct_frames_articulations_completes:.2f} %"
        ),
        "",
        "RÉPARTITION PAR CLASSE",
        "======================",
        "",
    ]

    for class_summary in summary.classes:
        lines.extend(_class_block(class_summary))
        lines.append("")

    if summary.hors_perimetre:
        lines.extend(
            [
                "HORS PÉRIMÈTRE",
                "==============",
                (
                    "Ces vidéos ne font pas partie des quatre classes "
                    "demandées. Elles sont auditées séparément."
                ),
                "",
            ]
        )
        for class_summary in summary.hors_perimetre:
            lines.extend(_class_block(class_summary))
            lines.append("")

        if any(
            item.classe == CLASSE_IMMOBILE
            for item in summary.hors_perimetre
        ):
            lines.extend(
                [
                    "Note : les vidéos d'immobilité réelles trouvées dans "
                    "le dossier hérité 'immobile/' sont classées IMMOBILE "
                    "hors périmètre. Elles ne sont pas des vidéos "
                    "HANDWAVING.",
                    "",
                ]
            )

    lines.extend(
        [
            "NOTE HANDWAVING",
            "===============",
            (
                "Les fichiers KTH '*handwaving*' du dossier hérité "
                "'immobile/' sont classés HANDWAVING et ne sont jamais "
                "comptés comme IMMOBILE."
            ),
            "",
            "NOTE QUALITÉ",
            "============",
            (
                "Les vidéos KTH sont en basse résolution (160x120) et "
                "peuvent produire une couverture MediaPipe faible, "
                "surtout pour la course. Un statut 'rejete' signale une "
                "qualité insuffisante pour l'analyse de pose, pas "
                "nécessairement une erreur du dataset."
            ),
            "",
            "VIDÉOS À EXCLURE (qualité insuffisante)",
            "=======================================",
        ]
    )

    excluded = [
        record
        for record in records
        if record.qualite is None or record.qualite.exclure
    ]
    if not excluded:
        lines.append("Aucune.")
    else:
        for record in sorted(
            excluded,
            key=lambda item: item.metadata.chemin_relatif,
        ):
            lines.append(
                f"  - {record.metadata.chemin_relatif} — "
                f"{_record_reason(record)}"
            )
    lines.append("")

    review = [
        record
        for record in records
        if record.qualite is not None
        and record.qualite.a_verifier
    ]
    lines.extend(
        [
            "VIDÉOS À VÉRIFIER",
            "=================",
        ]
    )
    if not review:
        lines.append("Aucune.")
    else:
        for record in sorted(
            review,
            key=lambda item: item.metadata.chemin_relatif,
        )[:100]:
            lines.append(
                f"  - {record.metadata.chemin_relatif} — "
                f"{_record_reason(record)}"
            )
        if len(review) > 100:
            lines.append(
                f"  ... et {len(review) - 100} autres "
                "(voir dataset_audit.csv)."
            )

    lines.append("")
    return "\n".join(lines)


def _na(value: object) -> object:
    return "N/A" if value is None else value


def _yes_no(value: bool) -> str:
    return "oui" if value else "non"


def _flat_row(record: AuditRecord) -> dict:
    metadata = record.metadata
    quality = record.qualite

    row = {
        "chemin_relatif": metadata.chemin_relatif,
        "nom_fichier": metadata.nom_fichier,
        "classe_attendue": metadata.classe_attendue,
        "dans_perimetre": _yes_no(metadata.dans_perimetre),
        "format": metadata.format,
        "codec": _na(metadata.codec),
        "taille_octets": metadata.taille_octets,
        "fps": (
            round(metadata.fps, 2)
            if metadata.fps is not None
            else "N/A"
        ),
        "nb_frames_annonce": _na(metadata.nb_frames_annonce),
        "nb_frames_lus": metadata.nb_frames_lus,
        "duree_annoncee_s": (
            round(metadata.duree_annoncee_s, 3)
            if metadata.duree_annoncee_s is not None
            else "N/A"
        ),
        "duree_lue_s": (
            round(metadata.duree_lue_s, 3)
            if metadata.duree_lue_s is not None
            else "N/A"
        ),
        "largeur": _na(metadata.largeur),
        "hauteur": _na(metadata.hauteur),
        "ouvrable": _yes_no(metadata.ouvrable),
        "lisible": _yes_no(metadata.lisible),
        "vide": _yes_no(metadata.vide),
        "corrompu": _yes_no(metadata.corrompu),
        "partiel": _yes_no(metadata.partiel),
        "statut_traitement": metadata.statut_traitement,
        "message_erreur": metadata.message_erreur.replace(
            "\n", " "
        ),
    }

    if quality is None:
        row.update(
            {
                "nb_frames_analyses": 0,
                "nb_frames_avec_pose": 0,
                "pct_frames_avec_pose": "N/A",
                "nb_frames_hanches_valides": 0,
                "pct_frames_hanches_valides": "N/A",
                "ratio_visibilite_epaules": "N/A",
                "visibilite_moyenne_epaules": "N/A",
                "ratio_visibilite_hanches": "N/A",
                "visibilite_moyenne_hanches": "N/A",
                "ratio_visibilite_genoux": "N/A",
                "visibilite_moyenne_genoux": "N/A",
                "ratio_visibilite_chevilles": "N/A",
                "visibilite_moyenne_chevilles": "N/A",
                "pct_frames_epaules_completes": "N/A",
                "pct_frames_hanches_completes": "N/A",
                "pct_frames_genoux_completes": "N/A",
                "pct_frames_chevilles_completes": "N/A",
                "pct_frames_articulations_cles_completes": "N/A",
                "pct_frames_articulations_cles_suffisantes": "N/A",
                "visibilite_moyenne_articulations_cles": "N/A",
                "statut_qualite": "non_analyse",
                "exclure": "oui",
                "a_verifier": "non",
                "recommandation": "exclure",
                "avertissements": "",
            }
        )
    else:
        row.update(
            {
                "nb_frames_analyses": quality.n_frames_analyses,
                "nb_frames_avec_pose": quality.n_frames_avec_pose,
                "pct_frames_avec_pose": round(
                    quality.pct_frames_avec_pose, 2
                ),
                "nb_frames_hanches_valides": (
                    quality.n_frames_hanches_valides
                ),
                "pct_frames_hanches_valides": round(
                    quality.pct_frames_hanches_valides, 2
                ),
                "ratio_visibilite_epaules": round(
                    quality.ratio_visibilite_epaules, 4
                ),
                "visibilite_moyenne_epaules": _na(
                    None
                    if quality.visibilite_moyenne_epaules is None
                    else round(
                        quality.visibilite_moyenne_epaules, 4
                    )
                ),
                "ratio_visibilite_hanches": round(
                    quality.ratio_visibilite_hanches, 4
                ),
                "visibilite_moyenne_hanches": _na(
                    None
                    if quality.visibilite_moyenne_hanches is None
                    else round(
                        quality.visibilite_moyenne_hanches, 4
                    )
                ),
                "ratio_visibilite_genoux": round(
                    quality.ratio_visibilite_genoux, 4
                ),
                "visibilite_moyenne_genoux": _na(
                    None
                    if quality.visibilite_moyenne_genoux is None
                    else round(
                        quality.visibilite_moyenne_genoux, 4
                    )
                ),
                "ratio_visibilite_chevilles": round(
                    quality.ratio_visibilite_chevilles, 4
                ),
                "visibilite_moyenne_chevilles": _na(
                    None
                    if quality.visibilite_moyenne_chevilles is None
                    else round(
                        quality.visibilite_moyenne_chevilles, 4
                    )
                ),
                "pct_frames_epaules_completes": round(
                    quality.pct_frames_epaules_completes, 2
                ),
                "pct_frames_hanches_completes": round(
                    quality.pct_frames_hanches_completes, 2
                ),
                "pct_frames_genoux_completes": round(
                    quality.pct_frames_genoux_completes, 2
                ),
                "pct_frames_chevilles_completes": round(
                    quality.pct_frames_chevilles_completes, 2
                ),
                "pct_frames_articulations_cles_completes": round(
                    quality.pct_frames_articulations_cles_completes,
                    2,
                ),
                "pct_frames_articulations_cles_suffisantes": round(
                    quality.pct_frames_articulations_cles_suffisantes,
                    2,
                ),
                "visibilite_moyenne_articulations_cles": _na(
                    None
                    if quality.visibilite_moyenne_articulations_cles
                    is None
                    else round(
                        quality.visibilite_moyenne_articulations_cles,
                        4,
                    )
                ),
                "statut_qualite": quality.statut_qualite,
                "exclure": _yes_no(quality.exclure),
                "a_verifier": _yes_no(quality.a_verifier),
                "recommandation": quality.recommandation,
                "avertissements": "; ".join(
                    quality.avertissements
                ),
            }
        )

    return row


def _atomic_text_write(
    path: Path,
    suffix: str,
    writer,
    encoding: str,
    newline: Optional[str] = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.stem}.",
        suffix=suffix,
        dir=str(path.parent),
    )
    os.close(descriptor)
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


def write_csv_atomic(
    records: Sequence[AuditRecord],
    path: Path,
) -> None:
    """Write one CSV row per video, using UTF-8 with BOM."""

    def writer(handle) -> None:
        csv_writer = csv.DictWriter(
            handle, fieldnames=list(CSV_FIELDS)
        )
        csv_writer.writeheader()
        for record in records:
            csv_writer.writerow(_flat_row(record))

    _atomic_text_write(
        Path(path),
        ".csv",
        writer,
        encoding="utf-8-sig",
        newline="",
    )


def write_json_atomic(data: dict, path: Path) -> None:
    """Write a UTF-8 JSON document atomically."""

    def writer(handle) -> None:
        json.dump(data, handle, ensure_ascii=False, indent=2)

    _atomic_text_write(
        Path(path),
        ".json",
        writer,
        encoding="utf-8",
    )


def write_text_atomic(text: str, path: Path) -> None:
    """Write a UTF-8 text document atomically."""

    def writer(handle) -> None:
        handle.write(text)

    _atomic_text_write(
        Path(path),
        ".txt",
        writer,
        encoding="utf-8-sig",
    )


def build_json_payload(
    records: Sequence[AuditRecord],
    summary: DatasetSummary,
    dataset_root: Path,
    parametres: Dict[str, object],
) -> dict:
    """Build the complete JSON audit document."""

    return {
        "version_schema": "1.0",
        "genere_le": summary.genere_le,
        "racine_dataset": str(dataset_root),
        "parametres": parametres,
        "resume": summary.to_dict(),
        "videos": [record.to_dict() for record in records],
    }
