"""Core calculations for the read-only external video dataset audit.

This module contains no OpenCV or MediaPipe calls. It defines the metadata
and quality data structures, class mapping, video-status assessment and
frame-level quality aggregation. The decoding CLI lives in
``audit.dataset_audit``.

The existing visibility convention is reused: a landmark is visible when its
mask value is 1, and a frame is valid for hip-centred analysis when both hips
are visible. Quality status thresholds are the existing STEP 1 constants.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

from dataset.gait_storage import (
    LEG_WARNING_HIP_RATIO,
    LEG_WARNING_LEG_RATIO,
    MIN_SEQUENCE_FRAMES,
    QC_OK_RATIO,
    QC_REVIEW_RATIO,
)
from dataset.landmark_extractor import (
    KEY_JOINT_GROUPS,
    KEY_JOINT_INDICES,
    FrameLandmarks,
)


CLASSES_PERIMETRE: Tuple[str, ...] = (
    "MARCHE",
    "COURSE",
    "HANDWAVING",
    "CHUTE",
)
CLASSE_IMMOBILE = "IMMOBILE"
CLASSE_AUTRE = "AUTRE"
CLASSES_HORS_PERIMETRE: Tuple[str, ...] = (
    CLASSE_IMMOBILE,
    CLASSE_AUTRE,
)

VIDEO_SUFFIXES: Tuple[str, ...] = (
    ".mp4",
    ".avi",
    ".mov",
    ".mkv",
    ".m4v",
    ".wmv",
)

SUFFICIENT_KEY_JOINTS = 6

FOLDER_TO_CLASS: Dict[str, str] = {
    "marche": "MARCHE",
    "course": "COURSE",
    "handwaving": "HANDWAVING",
    "chute": "CHUTE",
}

GROUPS_FR: Tuple[Tuple[str, str], ...] = (
    ("shoulders", "epaules"),
    ("hips", "hanches"),
    ("knees", "genoux"),
    ("ankles", "chevilles"),
)


@dataclass(frozen=True)
class VideoMetadata:
    """Container, decoding and read-status information for one video."""

    chemin_relatif: str
    nom_fichier: str
    classe_attendue: str
    dans_perimetre: bool
    format: str
    codec: Optional[str]
    taille_octets: int
    fps: Optional[float]
    nb_frames_annonce: Optional[int]
    nb_frames_lus: int
    duree_annoncee_s: Optional[float]
    duree_lue_s: Optional[float]
    largeur: Optional[int]
    hauteur: Optional[int]
    ouvrable: bool
    lisible: bool
    vide: bool
    corrompu: bool
    partiel: bool
    statut_traitement: str
    message_erreur: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class QualityMetrics:
    """MediaPipe pose-quality metrics over the analyzed frames."""

    n_frames_analyses: int
    n_frames_avec_pose: int
    pct_frames_avec_pose: float
    n_frames_hanches_valides: int
    pct_frames_hanches_valides: float
    n_frames_articulations_cles_completes: int
    pct_frames_articulations_cles_completes: float
    n_frames_articulations_cles_suffisantes: int
    pct_frames_articulations_cles_suffisantes: float
    ratio_visibilite_epaules: float
    visibilite_moyenne_epaules: Optional[float]
    ratio_visibilite_hanches: float
    visibilite_moyenne_hanches: Optional[float]
    ratio_visibilite_genoux: float
    visibilite_moyenne_genoux: Optional[float]
    ratio_visibilite_chevilles: float
    visibilite_moyenne_chevilles: Optional[float]
    pct_frames_epaules_completes: float
    pct_frames_hanches_completes: float
    pct_frames_genoux_completes: float
    pct_frames_chevilles_completes: float
    visibilite_moyenne_articulations_cles: Optional[float]
    statut_qualite: str
    exclure: bool
    a_verifier: bool
    recommandation: str
    avertissements: Tuple[str, ...]

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class AuditRecord:
    """One audited video: metadata plus optional quality metrics."""

    metadata: VideoMetadata
    qualite: Optional[QualityMetrics]

    def to_dict(self) -> dict:
        return {
            "metadata": self.metadata.to_dict(),
            "qualite": (
                self.qualite.to_dict()
                if self.qualite is not None
                else None
            ),
        }


def record_from_dict(data: dict) -> AuditRecord:
    """Rebuild an audit record from its JSON cache representation."""

    metadata = VideoMetadata(**data["metadata"])
    quality_data = data.get("qualite")
    quality: Optional[QualityMetrics] = None
    if quality_data:
        quality_values = dict(quality_data)
        quality_values["avertissements"] = tuple(
            quality_values.get("avertissements", ())
        )
        quality = QualityMetrics(**quality_values)
    return AuditRecord(metadata=metadata, qualite=quality)


@dataclass(frozen=True)
class VideoStatus:
    """Assessment of whether a file is empty, readable or corrupted."""

    lisible: bool
    vide: bool
    corrompu: bool
    partiel: bool
    statut_traitement: str


def normalise_fps(value: float) -> Optional[float]:
    """Return a plausible FPS value, or ``None`` when unavailable."""

    try:
        converted = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(converted) or not 0 < converted <= 240:
        return None
    return converted


def normalise_frame_count(value: float) -> Optional[int]:
    """Return a positive reported frame count, or ``None``."""

    try:
        converted = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(converted) or converted <= 0:
        return None
    return int(converted)


def normalise_dimension(value: float) -> Optional[int]:
    """Return a positive frame dimension, or ``None``."""

    try:
        converted = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(converted) or converted <= 0:
        return None
    return int(converted)


def decode_fourcc(value: float) -> Optional[str]:
    """Decode the integer returned by ``CAP_PROP_FOURCC``."""

    try:
        converted = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if converted <= 0:
        return None

    characters = []
    for shift in (0, 8, 16, 24):
        code = (converted >> shift) & 0xFF
        if 32 <= code < 127:
            characters.append(chr(code))
    text = "".join(characters).strip()
    return text or None


def format_from_suffix(suffix: str) -> str:
    """Return a human-readable container format from a file suffix."""

    cleaned = suffix.lstrip(".").upper()
    return cleaned or "INCONNU"


def classify_video(relative_path: Path) -> Tuple[str, bool]:
    """Return the expected class and whether it belongs to the four classes.

    KTH hand-waving files are always HANDWAVING, even when they are still
    located in the legacy ``immobile/`` folder. They are never IMMOBILE.
    Genuine immobility clips in ``immobile/`` are audited outside the
    four-class perimeter.
    """

    path = Path(relative_path)
    parts = path.parts
    top_folder = parts[0].lower() if len(parts) > 1 else ""
    stem = path.stem.lower()

    if top_folder == "handwaving" or "handwaving" in stem:
        return "HANDWAVING", True

    if top_folder in FOLDER_TO_CLASS:
        return FOLDER_TO_CLASS[top_folder], True

    if top_folder == "immobile":
        return CLASSE_IMMOBILE, False

    return CLASSE_AUTRE, False


def assess_video(
    file_size: int,
    openable: bool,
    frames_read: int,
    reported_frames: Optional[int],
    decode_error: bool,
) -> VideoStatus:
    """Classify a file as empty, unreadable, partial or fully readable."""

    lisible = bool(openable and frames_read > 0)
    vide = bool(
        file_size <= 0
        or (reported_frames == 0 and frames_read == 0)
    )
    corrompu = bool(not vide and not lisible)
    partiel = bool(
        lisible
        and (
            decode_error
            or (
                reported_frames is not None
                and frames_read < reported_frames - 2
            )
        )
    )

    if vide:
        status = "vide"
    elif not lisible:
        status = "illisible"
    elif partiel:
        status = "partiel"
    else:
        status = "ok"

    return VideoStatus(
        lisible=lisible,
        vide=vide,
        corrompu=corrompu,
        partiel=partiel,
        statut_traitement=status,
    )


def compute_durations(
    fps: Optional[float],
    reported_frames: Optional[int],
    frames_read: int,
    last_position_s: Optional[float],
) -> Tuple[Optional[float], Optional[float]]:
    """Return announced and decoded durations in seconds."""

    announced: Optional[float] = None
    if (
        fps is not None
        and reported_frames is not None
        and reported_frames > 0
    ):
        announced = reported_frames / fps

    decoded: Optional[float] = None
    if fps is not None and frames_read > 0:
        decoded = frames_read / fps
    elif (
        last_position_s is not None
        and math.isfinite(float(last_position_s))
        and last_position_s > 0
    ):
        decoded = float(last_position_s)

    return announced, decoded


class QualityAccumulator:
    """Accumulate frame-level MediaPipe quality metrics without storing frames."""

    def __init__(self) -> None:
        self._n_frames = 0
        self._n_pose = 0
        self._n_hips = 0
        self._n_key_complete = 0
        self._n_key_sufficient = 0
        self._group_visible = {
            group: 0 for group in KEY_JOINT_GROUPS
        }
        self._group_total = {
            group: 0 for group in KEY_JOINT_GROUPS
        }
        self._group_complete_frames = {
            group: 0 for group in KEY_JOINT_GROUPS
        }
        self._group_visibility_sum = {
            group: 0.0 for group in KEY_JOINT_GROUPS
        }
        self._group_visibility_count = {
            group: 0 for group in KEY_JOINT_GROUPS
        }
        self._key_visibility_sum = 0.0
        self._key_visibility_count = 0

    @property
    def n_frames(self) -> int:
        return self._n_frames

    def add_frame(self, extracted: FrameLandmarks) -> None:
        """Add one extracted frame to the running quality totals."""

        self._n_frames += 1
        if bool(extracted.pose_detected):
            self._n_pose += 1
        if bool(extracted.frame_valid):
            self._n_hips += 1

        n_key = int(getattr(extracted, "n_key_joints_visible", 0))
        if n_key >= len(KEY_JOINT_INDICES):
            self._n_key_complete += 1
        if n_key >= SUFFICIENT_KEY_JOINTS:
            self._n_key_sufficient += 1

        mask = extracted.mask
        group_visibility = getattr(
            extracted, "group_visibility", {}
        ) or {}

        for group, indices in KEY_JOINT_GROUPS.items():
            visible = sum(
                1 for index in indices if int(mask[index]) == 1
            )
            self._group_visible[group] += visible
            self._group_total[group] += len(indices)
            if visible == len(indices):
                self._group_complete_frames[group] += 1

            visibility = group_visibility.get(group)
            if visibility is not None:
                try:
                    value = float(visibility)
                except (TypeError, ValueError):
                    value = float("nan")
                if math.isfinite(value):
                    self._group_visibility_sum[group] += value
                    self._group_visibility_count[group] += 1

        mean_visibility = getattr(
            extracted, "mean_key_visibility", None
        )
        if mean_visibility is not None:
            try:
                value = float(mean_visibility)
            except (TypeError, ValueError):
                value = float("nan")
            if math.isfinite(value):
                self._key_visibility_sum += value
                self._key_visibility_count += 1

    def finalize(self) -> QualityMetrics:
        """Compute final percentages and a quality recommendation."""

        n_frames = self._n_frames
        if n_frames == 0:
            return QualityMetrics(
                n_frames_analyses=0,
                n_frames_avec_pose=0,
                pct_frames_avec_pose=0.0,
                n_frames_hanches_valides=0,
                pct_frames_hanches_valides=0.0,
                n_frames_articulations_cles_completes=0,
                pct_frames_articulations_cles_completes=0.0,
                n_frames_articulations_cles_suffisantes=0,
                pct_frames_articulations_cles_suffisantes=0.0,
                ratio_visibilite_epaules=0.0,
                visibilite_moyenne_epaules=None,
                ratio_visibilite_hanches=0.0,
                visibilite_moyenne_hanches=None,
                ratio_visibilite_genoux=0.0,
                visibilite_moyenne_genoux=None,
                ratio_visibilite_chevilles=0.0,
                visibilite_moyenne_chevilles=None,
                pct_frames_epaules_completes=0.0,
                pct_frames_hanches_completes=0.0,
                pct_frames_genoux_completes=0.0,
                pct_frames_chevilles_completes=0.0,
                visibilite_moyenne_articulations_cles=None,
                statut_qualite="non_analyse",
                exclure=True,
                a_verifier=False,
                recommandation="exclure",
                avertissements=("aucune frame analysée",),
            )

        pose_ratio = self._n_pose / n_frames
        hip_ratio = self._n_hips / n_frames
        key_complete_ratio = self._n_key_complete / n_frames
        key_sufficient_ratio = self._n_key_sufficient / n_frames

        group_ratios = {
            group: (
                self._group_visible[group] / self._group_total[group]
                if self._group_total[group]
                else 0.0
            )
            for group in KEY_JOINT_GROUPS
        }
        group_means = {
            group: (
                self._group_visibility_sum[group]
                / self._group_visibility_count[group]
                if self._group_visibility_count[group]
                else None
            )
            for group in KEY_JOINT_GROUPS
        }
        group_complete_pct = {
            group: (
                self._group_complete_frames[group] / n_frames * 100.0
            )
            for group in KEY_JOINT_GROUPS
        }

        warnings = []
        if n_frames < MIN_SEQUENCE_FRAMES:
            warnings.append(
                f"moins de {MIN_SEQUENCE_FRAMES} frames analysées"
            )
        if hip_ratio < QC_REVIEW_RATIO:
            warnings.append(
                "couverture des hanches valides inférieure à "
                f"{QC_REVIEW_RATIO * 100.0:.0f} %"
            )
        elif hip_ratio < QC_OK_RATIO:
            warnings.append(
                "couverture des hanches valides inférieure à "
                f"{QC_OK_RATIO * 100.0:.0f} %"
            )
        if (
            group_ratios["hips"] >= LEG_WARNING_HIP_RATIO
            and (
                group_ratios["knees"] < LEG_WARNING_LEG_RATIO
                or group_ratios["ankles"] < LEG_WARNING_LEG_RATIO
            )
        ):
            warnings.append("visibilité des jambes insuffisante")
        if self._n_pose == 0:
            warnings.append("aucune pose détectée")
        elif pose_ratio < 0.50:
            warnings.append(
                "pose détectée dans moins de 50 % des frames"
            )

        if (
            self._n_pose == 0
            or n_frames < MIN_SEQUENCE_FRAMES
            or hip_ratio < QC_REVIEW_RATIO
        ):
            status = "rejete"
        elif hip_ratio < QC_OK_RATIO or warnings:
            status = "a_verifier"
        else:
            status = "ok"

        recommandation = {
            "ok": "conserver",
            "a_verifier": "verifier",
            "rejete": "exclure",
        }[status]

        mean_key_visibility = (
            self._key_visibility_sum / self._key_visibility_count
            if self._key_visibility_count
            else None
        )

        return QualityMetrics(
            n_frames_analyses=n_frames,
            n_frames_avec_pose=self._n_pose,
            pct_frames_avec_pose=pose_ratio * 100.0,
            n_frames_hanches_valides=self._n_hips,
            pct_frames_hanches_valides=hip_ratio * 100.0,
            n_frames_articulations_cles_completes=self._n_key_complete,
            pct_frames_articulations_cles_completes=(
                key_complete_ratio * 100.0
            ),
            n_frames_articulations_cles_suffisantes=(
                self._n_key_sufficient
            ),
            pct_frames_articulations_cles_suffisantes=(
                key_sufficient_ratio * 100.0
            ),
            ratio_visibilite_epaules=group_ratios["shoulders"],
            visibilite_moyenne_epaules=group_means["shoulders"],
            ratio_visibilite_hanches=group_ratios["hips"],
            visibilite_moyenne_hanches=group_means["hips"],
            ratio_visibilite_genoux=group_ratios["knees"],
            visibilite_moyenne_genoux=group_means["knees"],
            ratio_visibilite_chevilles=group_ratios["ankles"],
            visibilite_moyenne_chevilles=group_means["ankles"],
            pct_frames_epaules_completes=group_complete_pct[
                "shoulders"
            ],
            pct_frames_hanches_completes=group_complete_pct["hips"],
            pct_frames_genoux_completes=group_complete_pct["knees"],
            pct_frames_chevilles_completes=group_complete_pct[
                "ankles"
            ],
            visibilite_moyenne_articulations_cles=(
                mean_key_visibility
            ),
            statut_qualite=status,
            exclure=status == "rejete",
            a_verifier=status == "a_verifier",
            recommandation=recommandation,
            avertissements=tuple(warnings),
        )
